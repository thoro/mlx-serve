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

/// `MLX_SERVE_DIAG=dsv41-attn-win=qk|pv|both`: which launches read a row's window keys where they lie. `plant`: a
/// test's control, the direct read one key off.
pub const Win = struct {
    qk: bool = false,
    pv: bool = false,
    plant: bool = false,
    /// `MLX_SERVE_DIAG=dsv41-attn-run=R` (0: off): a run of R rows scores its first row's picks as one shared key
    /// list (`run_*` below). With `plant`, the shared list is read one key off.
    run: usize = 0,

    pub fn parse(v: ?[]const u8) ?Win {
        const t = v orelse return .{};
        if (std.mem.eql(u8, t, "qk")) return .{ .qk = true };
        if (std.mem.eql(u8, t, "pv")) return .{ .pv = true };
        if (std.mem.eql(u8, t, "both")) return .{ .qk = true, .pv = true };
        return null;
    }
};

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

/// Scores over a run's shared keys (`dsv41-attn-run`). A run is R consecutive query rows; its base is its first row.
/// Four launches stand in for attn_qk_t's one, and attn_sm reads through a map:
/// - kernels/attn_run_map.metal: each pick of each row is found in the base's picks (`map` < K) or is a miss
///   (`map` = K + its rank; `miss` the row's missed ids in pick order, -1 after them).
/// - the base's picked keys are copied out contiguous (`[runs * K, D]`, MLX's take), and `run_qk_subs` on the
///   window-read text scores every row of a run against them where they lie: `su` `[L, H, K]`, nothing staged.
/// - `run_miss_subs` on the window-read text: the stock kernel over the window and the row's misses (its `picks` the
///   miss list), a tile of misses with none left skipped: `s` `[L, H, W + K]`, written where a miss is.
/// - `run_sm_subs` on attn_sm: a picked key's score is read from `su` at its place in the base, or from `s` at its
///   miss rank. The softmax's statements, their order and its output are the stock ones.
/// Every score is its row's q against the same key words in the same 64-deep steps on the same op, whichever launch
/// makes it, so the probabilities and the heads are the stock words. A pick the search does not find is only staged.
pub const run_keys = 512;
pub const run_map_source = kernelSource("plugins/deepseek_v41/kernels/attn_run_map.metal");
pub const run_qk_subs = [_]Sub{.{
    .old = "const int wr = wp + l - (W - 1) + kt * KT;\nconst bool direct = (kt + 1) * KT <= W && wr >= 0 && wr + KT <= Wk;\n",
    .new = "const int wr = (l / Wk) * W + kt * KT;\nconst bool direct = true;\n",
}};
pub const run_miss_subs = [_]Sub{.{
    .old = "const int wr = wp + l - (W - 1) + kt * KT;\n",
    .new = "if (kt * KT >= W && picks[size_t(l) * K + (kt * KT - W)] < 0) return;\nconst int wr = wp + l - (W - 1) + kt * KT;\n",
}};
pub const run_sm_subs = [_]Sub{.{
    .old = "    if (picks[size_t(l) * K + c - W] >= 0) x = scale * s[rw + c];\n",
    .new = "    if (picks[size_t(l) * K + c - W] >= 0) {\n" ++
        "      const int mp = map[size_t(l) * K + c - W];\n" ++
        "      x = scale * (mp < K ? su[(size_t(l) * H + h) * K + mp] : s[rw + W + mp - K]);\n" ++
        "    }\n",
}};
/// The planted control: the shared list read one key off.
pub const run_qk_plant = [_]Sub{.{ .old = "const int wr = (l / Wk) * W + kt * KT;\n", .new = "const int wr = (l / Wk) * W + kt * KT + 1;\n" }};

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
    const qk_run = try rewrite(a, qk, &run_qk_subs);
    defer a.free(qk_run);
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, qk_run, "const bool direct = true;\n"));
    const qk_run_plant = try rewrite(a, qk_run, &run_qk_plant);
    defer a.free(qk_run_plant);
    const qk_miss = try rewrite(a, qk, &run_miss_subs);
    defer a.free(qk_miss);
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, qk_miss, "] < 0) return;\n"));
    const sm = try rewrite(a, kernelSource("plugins/deepseek_v41/kernels/attn_sm.metal"), &run_sm_subs);
    defer a.free(sm);
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, sm, "su[(size_t(l) * H + h) * K + mp]"));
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
    try testing.expectEqual(Win{ .qk = true, .pv = true }, Win.parse("both").?);
    try testing.expectEqual(Win{}, Win.parse(null).?);
    try testing.expectEqual(@as(?Win, null), Win.parse("1"));
}
