//! A wide prompt layer's attention gather (the model's `attnGather`) on two exact changes. Each moves only which
//! threads compute a word, never how it is computed.
//!
//! pv at 64 output columns a threadgroup. The stock attn_pv.metal gives a threadgroup one row's 128 output columns of
//! all 64 heads: four simdgroups of 16 heads on the 16 x 128 x 32 tensor op, 32 keys a step staged in threadgroup
//! memory a step ahead (each thread 64 bytes of a key), a lane's accumulator 64 floats. Served: its text at DT 64
//! (`derivePv64`, at load, from the stock text the plugin compiles: the tile constant, the staging registers, and the
//! fetch and the store at 32 bytes a thread): the op 16 x 64 x 32, D / 64 threadgroups a row, a lane's accumulator 32
//! floats, the staging half. Every output word is the same contraction: the same 32 keys a step in the stock order on
//! the same tensor op, accumulated in f32, then the same epilogue on it (the inverse-roped tail and the grouped store,
//! or the plain store). The ring twin and the heads pv twin (scratch_attn.zig) derive from the DT-64 text as they
//! do from the stock one (their prologue, and the grouped store's one statement, which the DT-64 text keeps).
//!
//! The 3D launch. The gather's tensor-op launches (qk, Q_TAIL's qk_t and pv, fresh and as their ring and heads twins)
//! go as MLX's own NAX GEMMs do: threadgroup (32, 1, 4) over (x / 4, rows, 4) threads, not (128, 1, 1) over (x, rows,
//! 1). The threadgroups' positions are the same, a thread's `thread_index_in_threadgroup` is x + 32 z (its 1D index),
//! its simdgroup is z, and the twins' carrier is still written by the grid's one first thread. sm keeps its launch.
//!
//! pv1u (w-pv1u-20261102-0644: L5's late span, 8192 compressed rows, NK 640, GROUPED as served; A B B A twice): 0
//! differing words against the stock at DT 64, in 1D and in 3D; 425.6 -> 336.6 us a call at DT 64 (1.264x), 332.1 with
//! the 3D launch (1.285x). ls1u (w-ls1u-20261102-0630): the 3D launch alone 0 differing words, qk 1.066x, qk_t 1.064x,
//! pv 1.016x.

const std = @import("std");
const kernelSource = @import("../../../mlx/kernels.zig").source;

pub const Error = error{
    /// A statement `derivePv64` rewrites is not in the stock attn_pv text exactly once.
    AttnCorePvStatement,
};

/// A gather launch's grid and threadgroup. `grid`: the stock launch's threads (x, rows), at (128, 1, 1); `three_d`: MLX's
/// NAX GEMMs' shape, (32, 1, 4) over (x / 4, rows, 4), the same threadgroups.
pub const Launch = struct { grid: [3]c_int, tg: [3]c_int };
pub fn launch(grid: [2]c_int, three_d: bool) Launch {
    if (!three_d) return .{ .grid = .{ grid[0], grid[1], 1 }, .tg = .{ 128, 1, 1 } };
    return .{ .grid = .{ @divExact(grid[0], 4), grid[1], 4 }, .tg = .{ 32, 1, 4 } };
}
/// The 3D launch at `sgs` simdgroups a threadgroup: (32, 1, sgs) over `tgs` threadgroups a row.
pub fn launchSgs(tgs: c_int, rows: c_int, sgs: c_int) Launch {
    return .{ .grid = .{ 32 * tgs, rows, sgs }, .tg = .{ 32, 1, sgs } };
}

/// One statement `derivePv64` replaces and its DT-64 form.
pub const Sub = struct { old: []const u8, new: []const u8 };
/// The stock attn_pv statements at DT 64: the tile constant; the staging registers (2 uint4: 16 of a key's columns a
/// thread, the four `part`s of the 32 keys' `kk` covering 64); the fetch and the store at 16 columns a `part`.
pub const pv64_subs = [_]Sub{
    .{ .old = "constexpr int DT = 128;\n", .new = "constexpr int DT = 64;\n" },
    .{
        .old = "const int kk = int(lid >> 2);\nconst int part = int(lid & 3);\nuint4 reg[4];\n",
        .new = "const int kk = int(lid >> 2);\nconst int part = int(lid & 3);\nuint4 reg[2];\n",
    },
    .{
        .old = "  const device uint4* src = (const device uint4*)(vrow + dt * DT + part * 32);\n#pragma clang loop unroll(full)\n  for (int i = 0; i < 4; i++) reg[i] = live ? src[i] : uint4(0);\n",
        .new = "  const device uint4* src = (const device uint4*)(vrow + dt * DT + part * 16);\n#pragma clang loop unroll(full)\n  for (int i = 0; i < 2; i++) reg[i] = live ? src[i] : uint4(0);\n",
    },
    .{
        .old = "  threadgroup uint4* dst = (threadgroup uint4*)(Vs[buf] + kk * DT + part * 32);\n#pragma clang loop unroll(full)\n  for (int i = 0; i < 4; i++) dst[i] = reg[i];\n",
        .new = "  threadgroup uint4* dst = (threadgroup uint4*)(Vs[buf] + kk * DT + part * 16);\n#pragma clang loop unroll(full)\n  for (int i = 0; i < 2; i++) dst[i] = reg[i];\n",
    },
};

/// pv's DT-64 text from the stock one (the caller frees it): every `pv64_subs` statement replaced, the rest unchanged.
/// A statement missing, or there more than once, refuses by name (the load: the model builds pv at load).
pub fn derivePv64(a: std.mem.Allocator, stock: []const u8) (Error || error{OutOfMemory})![:0]u8 {
    return rewrite(a, stock, &pv64_subs);
}

/// `MLX_SERVE_DIAG=dsv41-attn-win=qk|pv|both|pv32|pv32win|qkpv32|all|frag|frag4`: which launches read a row's window keys
/// where they lie (`qk`, `pv`), whether a 32-head rank's heads take all 32 heads in one tensor-op call (`pv32`), or
/// (`frag`, in place of the others) a 32-head rank's scores and heads run on the fragment kernels below.
/// `qkpv32` = qk + pv32. `plant`: a test's control, the direct read one key off, the 32-head call's staged keys in
/// reverse order, a fragment kernel's four keys a lane in the wrong order.
pub const Win = struct {
    qk: bool = false,
    pv: bool = false,
    pv32: bool = false,
    frag: bool = false,
    frag4: bool = false,
    plant: bool = false,

    pub fn parse(v: ?[]const u8) ?Win {
        const t = v orelse return .{};
        if (std.mem.eql(u8, t, "qk")) return .{ .qk = true };
        if (std.mem.eql(u8, t, "pv")) return .{ .pv = true };
        if (std.mem.eql(u8, t, "both")) return .{ .qk = true, .pv = true };
        if (std.mem.eql(u8, t, "pv32")) return .{ .pv32 = true };
        if (std.mem.eql(u8, t, "pv32win")) return .{ .pv = true, .pv32 = true };
        if (std.mem.eql(u8, t, "qkpv32")) return .{ .qk = true, .pv32 = true };
        if (std.mem.eql(u8, t, "all")) return .{ .qk = true, .pv = true, .pv32 = true };
        if (std.mem.eql(u8, t, "frag4")) return .{ .frag4 = true };
        if (std.mem.eql(u8, t, "frag")) return .{ .frag = true };
        return null;
    }
};

/// The fragment kernels (kernels/attn_qk_frag.metal, attn_pv_frag.metal), for a rank of 32 heads: nothing is staged
/// in threadgroup memory and no step waits on a barrier. A lane loads its elements of the tensor op's right operand
/// (the keys, or the keys as values) straight from the rows they lie in, and the unit reads the left operand (the
/// queries, the probabilities) itself; the op is 32 x 32 x 32. Each output word is attn_qk_t's / attn_pv's
/// contraction: the same operands in the same order along the contracted axis into one f32 accumulator, then (pv) the
/// stock epilogue. A threadgroup is four simdgroups over 128 keys (scores) or 128 columns (heads): `launchSgs` at 4.
pub const frag_heads = 32;
pub const frag_tile = 128;
pub const qk_frag_source = kernelSource("plugins/deepseek_v41/kernels/attn_qk_frag.metal");
pub const pv_frag_source = kernelSource("plugins/deepseek_v41/kernels/attn_pv_frag.metal");
pub const qk_frag4_source = "#define DSV41_FRAG4 1\n" ++ qk_frag_source;
pub const pv_frag4_source = "#define DSV41_FRAG4 1\n" ++ pv_frag_source;

/// The grouped store rotates full groups of four adjacent channels.
pub fn frag4Shape(d: usize, groups: usize, rope: usize) bool {
    return d == 512 and groups == 4 and rope <= d and rope % 4 == 0;
}

/// The planted controls: a lane's four keys loaded in the reverse order.
pub const qk_frag_plant = [_]Sub{.{ .old = "  const int c = kt * KT + n0 + r8 + 8 * kq;\n", .new = "  const int c = kt * KT + n0 + r8 + 8 * (3 - kq);\n" }};
pub const pv_frag_plant = [_]Sub{.{ .old = "    const int c = ks * 32 + r8 + 8 * kq;\n", .new = "    const int c = ks * 32 + r8 + 8 * (3 - kq);\n" }};

/// pv at 64 columns for a rank of 32 heads with all 32 in a simdgroup's call: the op 32 x 32 x 32 (launched with HS 32,
/// NP 2), two simdgroups a threadgroup (`launchSgs` at 2), each 32 of the tile's 64 columns; a thread stages 32
/// columns of one of the step's 32 keys. Each output word is the same contraction over the same keys in the same
/// 32-key steps into one f32 accumulator; only the simdgroup that holds it changes. Applied to the DT-64 text.
pub const pv32_heads = 32;
pub const pv32_subs = [_]Sub{
    .{ .old = "const int h0 = (NP > 1 ? int(sg) % (4 / NP) : int(sg)) * HS;\n", .new = "const int h0 = 0;\n" },
    .{ .old = "const int n0 = NP > 1 ? int(sg) / (4 / NP) * (DT / NP) : 0;\n", .new = "const int n0 = int(sg) * (DT / NP);\n" },
    .{
        .old = "const int kk = int(lid >> 2);\nconst int part = int(lid & 3);\nuint4 reg[2];\n",
        .new = "const int kk = int(lid >> 1);\nconst int part = int(lid & 1);\nuint4 reg[4];\n",
    },
    .{
        .old = "  const device uint4* src = (const device uint4*)(vrow + dt * DT + part * 16);\n#pragma clang loop unroll(full)\n  for (int i = 0; i < 2; i++) reg[i] = live ? src[i] : uint4(0);\n",
        .new = "  const device uint4* src = (const device uint4*)(vrow + dt * DT + part * 32);\n#pragma clang loop unroll(full)\n  for (int i = 0; i < 4; i++) reg[i] = live ? src[i] : uint4(0);\n",
    },
    .{
        .old = "  threadgroup uint4* dst = (threadgroup uint4*)(Vs[buf] + kk * DT + part * 16);\n#pragma clang loop unroll(full)\n  for (int i = 0; i < 2; i++) dst[i] = reg[i];\n",
        .new = "  threadgroup uint4* dst = (threadgroup uint4*)(Vs[buf] + kk * DT + part * 32);\n#pragma clang loop unroll(full)\n  for (int i = 0; i < 4; i++) dst[i] = reg[i];\n",
    },
};
pub const pv32_plant = [_]Sub{.{ .old = "(Vs[buf] + kk * DT + part * 32);\n", .new = "(Vs[buf] + (31 - kk) * DT + part * 32);\n" }};

/// attn_qk_t's staged loop behind the direct read. A tile of 64 window keys that are all there (rows `wr` to `wr + 63`
/// of `kw`) is the tensor op's right operand straight from `kw`: the same bf16 words in the same 64-deep steps on the
/// same op, so the same scores. Any other tile is staged as before.
pub const win_qk_subs = [_]Sub{.{
    .old = "const int steps = D / DK;\nfetch(0);\nstore(0);\nthreadgroup_barrier(mem_flags::mem_threadgroup);\nfor (int ds = 0; ds < steps; ds++) {\n",
    .new = "const int steps = D / DK;\n" ++
        "const int wr = wp + l - (W - 1) + kt * KT;\n" ++
        "const bool direct = (kt + 1) * KT <= W && wr >= 0 && wr + KT <= Wk;\n" ++
        "if (direct) {\n" ++
        "  tensor<device T, dextents<int, 2>, tensor_inline> Kd((device T*)(kw + size_t(wr + n0) * D), dextents<int, 2>(D, KN));\n" ++
        "  auto k0 = Kd.template slice<DK, KN>(0, 0);\n" ++
        "  auto cD = op.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();\n" ++
        "#pragma clang loop unroll(full)\n" ++
        "  for (uint16_t i = 0; i < cD.get_capacity(); ++i) cD[i] = 0.0f;\n" ++
        "  for (int ds = 0; ds < steps; ds++) {\n" ++
        "    auto kd = Kd.template slice<DK, KN>(ds * DK, 0);\n" ++
        "    if (ds + 1 < steps) {\n" ++
        "      auto qa = Q.template slice<DK, HS>(ds * DK, h0);\n" ++
        "      op.run(qa, kd, cD);\n" ++
        "    } else {\n" ++
        "      auto qa = Qt.template slice<DK, HS>(0, h0);\n" ++
        "      op.run(qa, kd, cD);\n" ++
        "    }\n" ++
        "  }\n" ++
        "#pragma clang loop unroll(full)\n" ++
        "  for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = cD[i];\n" ++
        "} else {\n" ++
        "  fetch(0);\n" ++
        "  store(0);\n" ++
        "  threadgroup_barrier(mem_flags::mem_threadgroup);\n" ++
        "}\n" ++
        "for (int ds = 0; !direct && ds < steps; ds++) {\n",
}};

/// attn_pv's first steps behind the direct read. When a row's whole window is there (rows `wr` to `wr + W - 1` of
/// `kw`), its W / 32 window steps take their 32 keys' columns straight from `kw`; the picks' steps are staged from
/// step W / 32 on, in the buffer the stock text gives that step. The same operands in the same steps on the same op
/// and one f32 accumulator, so the same heads. Applied to the stock text, before `derivePv64`.
pub const win_pv_subs = [_]Sub{.{
    .old = "const int steps = NK / KS;\nfetch(0);\nstore(0);\nthreadgroup_barrier(mem_flags::mem_threadgroup);\nfor (int ks = 0; ks < steps; ks++) {\n",
    .new = "const int steps = NK / KS;\n" ++
        "const int wr = wp + l - (W - 1);\n" ++
        "const int ws = (W > 0 && W % KS == 0 && wr >= 0 && wr + W <= Wk) ? W / KS : 0;\n" ++
        "if (ws > 0) {\n" ++
        "  tensor<device T, dextents<int, 2>, tensor_inline> Vd((device T*)(kw + size_t(wr) * D + dt * DT + n0), dextents<int, 2>(DT / NP, W), array<int, 2>({1, D}));\n" ++
        "  auto v0 = Vd.template slice<DT / NP, KS>(0, 0);\n" ++
        "  auto cD = op.template get_destination_cooperative_tensor<decltype(p0), decltype(v0), float>();\n" ++
        "#pragma clang loop unroll(full)\n" ++
        "  for (uint16_t i = 0; i < cD.get_capacity(); ++i) cD[i] = 0.0f;\n" ++
        "  for (int ks = 0; ks < ws; ks++) {\n" ++
        "    auto pa = P.template slice<KS, HS>(ks * KS, h0);\n" ++
        "    auto vd = Vd.template slice<DT / NP, KS>(0, ks * KS);\n" ++
        "    op.run(pa, vd, cD);\n" ++
        "  }\n" ++
        "#pragma clang loop unroll(full)\n" ++
        "  for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = cD[i];\n" ++
        "}\n" ++
        "if (ws < steps) {\n" ++
        "  fetch(ws);\n" ++
        "  store(ws & 1);\n" ++
        "  threadgroup_barrier(mem_flags::mem_threadgroup);\n" ++
        "}\n" ++
        "for (int ks = ws; ks < steps; ks++) {\n",
}};

/// The planted control's statements: the direct read starts one key late.
pub const win_qk_plant = [_]Sub{.{ .old = "(kw + size_t(wr + n0) * D)", .new = "(kw + size_t(wr + n0 + 1) * D)" }};
pub const win_pv_plant = [_]Sub{.{ .old = "(kw + size_t(wr) * D + dt * DT + n0)", .new = "(kw + size_t(wr + 1) * D + dt * DT + n0)" }};

/// `stock` with every statement of `subs` replaced (the caller frees it). A statement missing, or there more than
/// once, refuses by name.
pub fn rewrite(a: std.mem.Allocator, stock: []const u8, subs: []const Sub) (Error || error{OutOfMemory})![:0]u8 {
    for (subs) |sb| if (std.mem.count(u8, stock, sb.old) != 1) return error.AttnCorePvStatement;
    var body = try a.dupe(u8, stock);
    for (subs) |sb| {
        const next = std.mem.replaceOwned(u8, a, body, sb.old, sb.new) catch |e| {
            a.free(body);
            return e;
        };
        a.free(body);
        body = next;
    }
    defer a.free(body);
    return a.dupeSentinel(u8, body, 0);
}

const testing = std.testing;
/// The stock text the plugin compiles (the model's `ATTN_PV_SOURCE`) and its header (`MPP_HEADER`).
const stock_pv = kernelSource("plugins/deepseek_v41/kernels/attn_pv.metal");
const mpp_header = kernelSource("kernels/common/mpp_tensor.metal");
const twins = @import("attn_twins.zig");

test "attn_core launch: the 3D launch keeps the stock threadgroups, 128 threads each" {
    for ([_][2]c_int{ .{ 1280, 1 }, .{ 1280, 256 }, .{ 1024, 7 }, .{ 512, 256 } }) |g| {
        const flat = launch(g, false);
        const tri = launch(g, true);
        try testing.expectEqual([3]c_int{ g[0], g[1], 1 }, flat.grid);
        try testing.expectEqual([3]c_int{ 128, 1, 1 }, flat.tg);
        try testing.expectEqual([3]c_int{ 32, 1, 4 }, tri.tg);
        for (0..3) |i| try testing.expectEqual(@divExact(flat.grid[i], flat.tg[i]), @divExact(tri.grid[i], tri.tg[i]));
        try testing.expectEqual(flat.tg[0] * flat.tg[1] * flat.tg[2], tri.tg[0] * tri.tg[1] * tri.tg[2]);
    }
}

test "attn_core pv64: the stock text at DT 64, every other statement unchanged" {
    const t = try derivePv64(testing.allocator, stock_pv);
    defer testing.allocator.free(t);
    try testing.expectEqual(@as(u8, 0), t.ptr[t.len]);
    for (pv64_subs) |sb| {
        try testing.expectEqual(@as(usize, 0), std.mem.count(u8, t, sb.old));
        try testing.expectEqual(@as(usize, 1), std.mem.count(u8, t, sb.new));
    }
    // the four statements put back give the stock text, byte for byte
    var back = try testing.allocator.dupe(u8, t);
    defer testing.allocator.free(back);
    for (pv64_subs) |sb| {
        const next = try std.mem.replaceOwned(u8, testing.allocator, back, sb.new, sb.old);
        testing.allocator.free(back);
        back = next;
    }
    try testing.expectEqualStrings(stock_pv, back);
    // what the rewrite rests on: 32 keys a step (kk, lid >> 2 of 128 threads), the stock op's shape from DT, a
    // simdgroup's columns and the tile's from DT in the epilogue and the plain store
    for ([_][]const u8{
        "constexpr int KS = 32;\n",
        "    HS, DT / NP, KS, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n",
        "const int n0 = NP > 1 ? int(sg) / (4 / NP) * (DT / NP) : 0;\n",
        "    const int d = dt * DT + n0 + int(ix[0]);\n",
        "  auto oo = O.template slice<DT / NP, HS>(dt * DT + n0, h0);\n",
        "threadgroup T Vs[2][KS * DT];\n",
    }) |w| try testing.expectEqual(@as(usize, 1), std.mem.count(u8, t, w));
    // a text without one of the statements is refused
    try testing.expectError(error.AttnCorePvStatement, derivePv64(testing.allocator, "constexpr int DT = 128;\n"));
    try testing.expectError(error.AttnCorePvStatement, derivePv64(testing.allocator, t));
}

test "attn_core pv64: the ring twin and the heads twin derive from the DT-64 text" {
    const t = try derivePv64(testing.allocator, stock_pv);
    defer testing.allocator.free(t);
    const p_io = [_]twins.Io{.{ .name = "p", .mtype = "float16_t" }};
    const ring = try twins.derive(testing.allocator, t, mpp_header, &.{}, &p_io);
    defer testing.allocator.free(ring);
    try testing.expect(std.mem.endsWith(u8, ring, t));
    // the model's heads twin (`GatherAttn.RingTwins.headsTwin`): the grouped store's one statement, kept at DT 64
    const subs = [_]twins.Sub{.{
        .old = "    device OT* dst = o + (size_t(h / hg) * L + l) * size_t(hg * D) + size_t(h % hg) * D + d;\n",
        .new = "    device OT* dst = o + (size_t(soff[1] + l) * G + size_t(h / hg)) * size_t(hg * D) + size_t(h % hg) * D + d;\n",
    }};
    const heads = try twins.deriveWith(testing.allocator, t, mpp_header, &.{.{ .name = "o", .mtype = "OT", .off = null }}, &p_io, &subs, &.{"dep2"});
    defer testing.allocator.free(heads);
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, heads, subs[0].new));
    try testing.expectEqual(@as(usize, 0), std.mem.count(u8, heads, subs[0].old));
    for (pv64_subs) |sb| try testing.expectEqual(@as(usize, 1), std.mem.count(u8, heads, sb.new));
}

test "attn_core win: the window reads rewrite the stock texts once, pv still derives at DT 64, the twins still derive" {
    const a = testing.allocator;
    const stock_qkt = kernelSource("plugins/deepseek_v41/kernels/attn_qk_t.metal");
    const qk = try rewrite(a, stock_qkt, &win_qk_subs);
    defer a.free(qk);
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, qk, "for (int ds = 0; !direct && ds < steps; ds++) {\n"));
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, qk, win_qk_plant[0].old));
    const qk_plant = try rewrite(a, qk, &win_qk_plant);
    defer a.free(qk_plant);
    try testing.expect(!std.mem.eql(u8, qk, qk_plant));
    const s_io = [_]twins.Io{.{ .name = "s", .mtype = "float" }};
    const ring = try twins.derive(a, qk, mpp_header, &s_io, &.{});
    defer a.free(ring);
    try testing.expect(std.mem.endsWith(u8, ring, qk));

    const pv = try rewrite(a, stock_pv, &win_pv_subs);
    defer a.free(pv);
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, pv, win_pv_plant[0].old));
    const pv64 = try derivePv64(a, pv);
    defer a.free(pv64);
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, pv64, "for (int ks = ws; ks < steps; ks++) {\n"));
    const p_io = [_]twins.Io{.{ .name = "p", .mtype = "float16_t" }};
    const pv_ring = try twins.derive(a, pv64, mpp_header, &.{}, &p_io);
    defer a.free(pv_ring);
    // no statement: the text as it is; a text already rewritten is refused
    const same = try rewrite(a, stock_pv, &.{});
    defer a.free(same);
    try testing.expectEqualStrings(stock_pv, same);
    try testing.expectError(error.AttnCorePvStatement, rewrite(a, pv, &win_pv_subs));
    // the 32-head call's text from the DT-64 one, with and without the window read; its twins derive
    const stock64 = try derivePv64(a, stock_pv);
    defer a.free(stock64);
    for ([_][]const u8{ pv64, stock64 }) |t64| {
        const t32 = try rewrite(a, t64, &pv32_subs);
        defer a.free(t32);
        const t32p = try rewrite(a, t32, &pv32_plant);
        defer a.free(t32p);
        const r32 = try twins.derive(a, t32, mpp_header, &.{}, &p_io);
        defer a.free(r32);
        try testing.expectEqual(@as(usize, 1), std.mem.count(u8, t32, "    device OT* dst = o + (size_t(h / hg) * L + l) * size_t(hg * D) + size_t(h % hg) * D + d;\n"));
    }
    try testing.expectEqual([3]c_int{ 32, 1, 2 }, launchSgs(8, 256, 2).tg);
    try testing.expectEqual([3]c_int{ 256, 256, 2 }, launchSgs(8, 256, 2).grid);
    try testing.expectEqual(Win{ .qk = true, .pv = true, .pv32 = true }, Win.parse("all").?);
    try testing.expectEqual(Win{ .qk = true, .pv32 = true }, Win.parse("qkpv32").?);
    try testing.expectEqual(Win{ .frag = true }, Win.parse("frag").?);
    // the fragment kernels: their planted controls rewrite once, their twins derive, the heads twin finds its store
    const qf = try rewrite(a, qk_frag_source, &qk_frag_plant);
    defer a.free(qf);
    const pf = try rewrite(a, pv_frag_source, &pv_frag_plant);
    defer a.free(pf);
    const qf_ring = try twins.derive(a, qk_frag_source, mpp_header, &s_io, &.{});
    defer a.free(qf_ring);
    const pf_ring = try twins.derive(a, pv_frag_source, mpp_header, &.{}, &p_io);
    defer a.free(pf_ring);
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, pv_frag_source, "    device OT* dst = o + (size_t(h / hg) * L + l) * size_t(hg * D) + size_t(h % hg) * D + d;\n"));
    try testing.expectEqual([3]c_int{ 32 * 5, 256, 4 }, launchSgs(640 / frag_tile, 256, 4).grid);
    try testing.expectEqual(Win{ .qk = true, .pv = true }, Win.parse("both").?);
    try testing.expectEqual(Win{}, Win.parse(null).?);
    try testing.expectEqual(@as(?Win, null), Win.parse("1"));
}

test "attn_core frag4: only the 512-channel shape with complete groups of four uses vector stores" {
    const w = Win.parse("frag4") orelse return error.MissingFrag4;
    try testing.expect(w.frag4 and !Win.parse("frag").?.frag4);
    try testing.expect(frag4Shape(512, 4, 64));
    try testing.expect(!frag4Shape(256, 4, 64));
    try testing.expect(!frag4Shape(512, 8, 64));
    try testing.expect(!frag4Shape(512, 4, 62));
}
