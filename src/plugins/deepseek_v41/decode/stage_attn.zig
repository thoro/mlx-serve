//! A DSpark stage's attention over a run of drafting states (`stageBlock`): what `dsparkHeads` builds for each state
//! runs once over the run. The ropes take a position a row (`DecBatch`), the keys and the products' outputs are joined
//! by a copy kernel (`dec_stage_rows.metal`), the softmax's ops run once over every row, and the two products stay
//! each state's own call: each state's heads are the words of its own `dsparkHeads`.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const kc = @import("../../../sdk/testing/kernel_contract/root.zig");
const kit = @import("../../deepseek_v4/contract_kit.zig");
const contract = @import("../contract.zig");
const dsv41 = @import("../deepseek_v41.zig");
const ggemm = @import("../prompt/gate_gemm.zig");
const device = @import("../../../mlx/device.zig");

const A = mlx.mlx_array;
const Scope = dsv41.Scope;

pub const SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_stage_rows.metal");
/// The sources one copy takes (`x0` .. `x16`): a run's rings and its window rows.
pub const SRCS = 17;
/// The most states one `heads` call takes.
pub const MAX_STATES = SRCS - 1;
pub const INS = perSrc() ++ [_][*:0]const u8{ "map", "meta" };
pub const OUTS = [_][*:0]const u8{"out"};

fn perSrc() [SRCS][*:0]const u8 {
    var out: [SRCS][*:0]const u8 = undefined;
    for (&out, 0..) |*o, i| o.* = std.fmt.comptimePrint("x{d}", .{i});
    return out;
}

pub const GEMM_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_stage_gemm.metal");
/// The products' launch: MLX's steel NAX headers and its loop (`ggemm.header`), then the kernel.
pub const gemm_body: [:0]const u8 = ggemm.sentinel(GEMM_SOURCE ++ "\n#undef kernel\n");
pub const GEMM_INS = [_][*:0]const u8{ "a", "b", "tab", "meta" };
pub const GEMM_OUTS = [_][*:0]const u8{"y"};
pub const SM_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_stage_softmax.metal");
pub const SM_INS = [_][*:0]const u8{ "l", "sink", "meta" };
pub const SM_OUTS = [_][*:0]const u8{ "p", "den" };

/// The copy kernel, the per-row rope and window-row kernels and the products' kernel, built when the stages load on
/// a GPU stream.
pub const Kernels = struct {
    rows: mlx.mlx_fast_metal_kernel,
    gemm: mlx.mlx_fast_metal_kernel,
    sm: mlx.mlx_fast_metal_kernel,
    batch: dsv41.DecBatch,

    pub fn build() !Kernels {
        const rows = try dsv41.buildKernel("dsv41_stage_rows", &INS, &OUTS, SOURCE, "");
        errdefer _ = mlx.mlx_fast_metal_kernel_free(rows);
        const gemm = try dsv41.buildKernel("dsv41_stage_gemm", &GEMM_INS, &GEMM_OUTS, gemm_body, ggemm.header);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(gemm);
        const sm = try dsv41.buildKernel("dsv41_stage_softmax", &SM_INS, &SM_OUTS, SM_SOURCE, "");
        errdefer _ = mlx.mlx_fast_metal_kernel_free(sm);
        return .{ .rows = rows, .gemm = gemm, .sm = sm, .batch = try dsv41.DecBatch.build() };
    }

    pub fn deinit(k: *Kernels) void {
        _ = mlx.mlx_fast_metal_kernel_free(k.rows);
        _ = mlx.mlx_fast_metal_kernel_free(k.gemm);
        _ = mlx.mlx_fast_metal_kernel_free(k.sm);
        k.batch.deinit();
    }
};

/// A products launch's tile (MLX's own for the call it stands for; no word depends on it), operand layout and
/// partitions (`dec_stage_gemm.metal`).
pub const Deal = struct { bm: u16, bn: u16, bk: u16, wm: u16, wn: u16, trb: bool, parts: u16 = 1, part_k: u32 = 0, pad: bool = false };

/// The logits' product q k^T of a state (M = its rows by heads, N = its keys, K = the head width) as MLX runs it
/// (matmul.cpp `steel_matmul_axpby` case 3, `steel_gemm_splitk_axpby_nax`): split K in two halves of K, each one
/// 256-wide step of 64 x 64 tiles. `pad`: the run's windows differ.
pub fn qkDeal(hd: usize, pad: bool) Deal {
    return .{ .bm = 64, .bn = 64, .bk = 256, .wm = 2, .wn = 2, .trb = true, .parts = 2, .part_k = @intCast(hd / 2), .pad = pad };
}
/// The values' product p k (M the same, N the head width, K the state's keys): MLX's regular NAX kernel
/// (`steel_matmul_regular_axpby_nax`, N > M on the Ultra).
pub const pv_deal: Deal = .{ .bm = 128, .bn = 64, .bk = 512, .wm = 4, .wn = 2, .trb = false };

/// Whether MLX runs a state's two products (`ms` rows by heads, at most `wk` keys, head width `hd`, f32) on the
/// kernels `qkDeal` and `pv_deal` copy: NAX with TF32 (an f32 matmul leaves NAX without it), the logits on split K
/// in halves of one 256-wide step (K > 2 max(M, N), K = 512), the values on the regular kernel (K < N).
pub fn gemmServes(nax: bool, tf32: bool, ms: usize, wk: usize, hd: usize) bool {
    return nax and tf32 and hd == 512 and 2 * @max(ms, wk) < hd and wk >= 2 and ms >= 2;
}

pub const GemmGeometry = struct { grid: [3]c_int, tg: [3]c_int, out: [3]c_int };

/// A products launch's grid, threadgroup and output for `g` states of `ms` rows and `nw` output columns.
pub fn gemmGeometry(d: Deal, g: usize, ms: usize, nw: usize) GemmGeometry {
    const tiles_n = (nw + d.bn - 1) / d.bn;
    const tiles_m = (ms + d.bm - 1) / d.bm;
    return .{
        .grid = .{ ci(tiles_n * 32), ci(@as(usize, d.parts) * g * tiles_m * d.wn), ci(d.wm) },
        .tg = .{ 32, ci(d.wn), ci(d.wm) },
        .out = .{ ci(d.parts), ci(g * ms), ci(nw) },
    };
}

/// The launch's template ints, in the wrapper's order.
pub fn gemmInts(d: Deal) [9]struct { [*:0]const u8, c_int } {
    return .{
        .{ "BM", d.bm },                 .{ "BN", d.bn },           .{ "BK", d.bk },
        .{ "WM", d.wm },                 .{ "WN", d.wn },           .{ "TRB", @intFromBool(d.trb) },
        .{ "P", d.parts },               .{ "KP", ci(d.part_k) },   .{ "PAD", @intFromBool(d.pad) },
    };
}

/// The table's rows for `g` states: at least two.
pub fn tabRows(g: usize) usize {
    return @max(g, 2);
}

/// Every state's product in one launch: `a` `[*, lda]` and `b` `[*, ldb]` (f32 or a half type), `tab` a state's (a's first row,
/// b's first row, N, K), `ms` rows a state, `nw` output columns: `[parts, g ms, nw]` f32, each word MLX's call's on
/// the state alone.
pub fn products(sc: *Scope, kern: mlx.mlx_fast_metal_kernel, a: A, b: A, tab: []const i32, ms: usize, nw: usize, d: Deal) !A {
    std.debug.assert(tab.len % 4 == 0 and tab.len >= 4);
    const g = tab.len / 4;
    const geo = gemmGeometry(d, g, ms, nw);
    const meta = [8]i32{ @intCast(g), @intCast(ms), @intCast(nw), mlx.getShape(a)[1], mlx.getShape(b)[1], 0, 0, 0 };
    // One state's table still holds two rows (the second unread), so MLX binds it as it binds every other.
    var one: [8]i32 = @splat(0);
    if (g == 1) @memcpy(one[0..4], tab);
    const ins = [_]A{ a, b, try sc.ints(if (g == 1) &one else tab, &.{ ci(tabRows(g)), 4 }), try sc.ints(&meta, &.{8}) };
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &geo.out, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, geo.grid[0], geo.grid[1], geo.grid[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, geo.tg[0], geo.tg[1], geo.tg[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "TA", mlx.mlx_array_dtype(a)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "TB", mlx.mlx_array_dtype(b)));
    for (gemmInts(d)) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], t[1]));
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

pub const Softmax = struct { p: A, den: A };

/// Whether the fused softmax serves rows of `w` elements: the two classes whose `sum` order it copies.
pub fn softmaxServes(w: usize) bool {
    return w >= 1 and w <= SUM_ONE_SIMD;
}

/// The joined rows' softmax terms in one launch: `l` `[rh, w]` f32 (the scaled logits, a pad -inf) and the heads'
/// `sink`: `p` `[rh, w]` = exp(l - m) and `den` `[rh]` = the row's sum of p plus exp(sink - m), m the larger of the
/// row's max and its sink: the words of MLX's max, maximum, subtract, exp, sum, exp and add over the rows.
pub fn softmax(sc: *Scope, kern: mlx.mlx_fast_metal_kernel, l: A, sink: A, heads_n: usize) !Softmax {
    const sh = mlx.getShape(l);
    const rh: usize = @intCast(sh[0]);
    const w: usize = @intCast(sh[1]);
    std.debug.assert(softmaxServes(w) and mlx.mlx_array_dtype(l) == .float32 and mlx.mlx_array_size(sink) == heads_n);
    const meta = [8]i32{ @intCast(w), @intCast(heads_n), 0, 0, 0, 0, 0, 0 };
    const ins = [_]A{ l, sink, try sc.ints(&meta, &.{8}) };
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(rh), ci(w) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ci(rh)}, 1, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, ci(rh), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SMALL", @intFromBool(w <= SUM_SMALL)));
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
    var p = mlx.mlx_array_new();
    var den = mlx.mlx_array_new();
    const pk = try sc.res(mlx.mlx_vector_array_get(&p, ov, 0), &p);
    return .{ .p = pk, .den = try sc.res(mlx.mlx_vector_array_get(&den, ov, 1), &den) };
}

/// The pipelines `heads` launches (the logits' with and without the pad, the values', the softmax's two), each run once over
/// zeros so MLX builds them at load: `hd` the head width, `ms` a state's rows by heads.
pub fn warmProducts(gpa: std.mem.Allocator, s: mlx.mlx_stream, k: *const Kernels, hd: usize, ms: usize) !void {
    var sc = Scope.init(gpa, s);
    defer sc.deinit();
    const wk = 8;
    const a = try sc.zeros(&.{ ci(2 * ms), ci(hd) }, .float32);
    const keys = try sc.zeros(&.{ ci(2 * wk), ci(hd) }, .float32);
    const p = try sc.zeros(&.{ ci(2 * ms), ci(wk) }, .float32);
    const qk = [_]i32{ 0, 0, wk, @intCast(hd), @intCast(ms), wk, wk - 1, @intCast(hd) };
    const pv = [_]i32{ 0, 0, @intCast(hd), wk, @intCast(ms), wk, @intCast(hd), wk - 1 };
    const sink = try sc.zeros(&.{8}, .float32);
    const small = try softmax(&sc, k.sm, p, sink, 8);
    const wide = try softmax(&sc, k.sm, try sc.zeros(&.{ 16, SUM_SMALL + 1 }, .float32), sink, 8);
    try dsv41.evalAll(&.{
        try products(&sc, k.gemm, a, keys, &qk, ms, wk, qkDeal(hd, false)),
        try products(&sc, k.gemm, a, keys, &qk, ms, wk, qkDeal(hd, true)),
        try products(&sc, k.gemm, p, keys, &pv, ms, hd, pv_deal),
        small.p,
        small.den,
        wide.p,
        wide.den,
    });
}

/// Runs of `heads` that took the products' launch since load (a test reads it to see the path engaged).
pub var gemm_calls: usize = 0;

/// `Dsv41Model.stage_gemm`: the run's products on `products` (`on`); `plant` its control (never served).
/// `Dsv41Model.stage_softmax`: the same for `softmax`.
pub const Gemm = enum { off, on, plant };

/// Which of a run's two products run once over its states as one batched MLX call (`heads`).
pub const Join = packed struct {
    qk: bool = false,
    pv: bool = false,

    /// `dsv41-draft-attn-join`'s value: "qk", "pv", or both for the bare token or "all".
    pub fn parse(v: ?[]const u8) Join {
        const t = v orelse return .{};
        if (std.mem.eql(u8, t, "qk")) return .{ .qk = true };
        if (std.mem.eql(u8, t, "pv")) return .{ .pv = true };
        if (std.mem.eql(u8, t, "0") or std.mem.eql(u8, t, "off")) return .{};
        return .{ .qk = true, .pv = true };
    }
};

fn ci(v: usize) c_int {
    return @intCast(v);
}

/// Rows of `srcs` (each `[*, width]`, one dtype) as one `[map.len / 2, width]` array: row r is row `map[2r + 1]` of
/// source `map[2r]`; source `SRCS - 1` is the last of `srcs` when it has `SRCS` of them.
pub fn copyRows(sc: *Scope, kern: mlx.mlx_fast_metal_kernel, srcs: []const A, map: []const i32, width: usize) !A {
    std.debug.assert(srcs.len >= 1 and srcs.len <= SRCS and map.len % 2 == 0);
    const R = map.len / 2;
    var inputs: [SRCS + 2]A = undefined;
    // A slot no row names repeats the first source.
    for (inputs[0..SRCS], 0..) |*x, s| x.* = srcs[if (s < srcs.len) s else 0];
    inputs[SRCS] = try sc.ints(map, &.{ ci(R), 2 });
    inputs[SRCS + 1] = try sc.ints(&.{@intCast(width)}, &.{1});
    const dt = mlx.mlx_array_dtype(srcs[0]);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(R), ci(width) }, 2, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(width), ci(R), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(@min(width, 256)), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    const iv = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

/// `parts` (each `[B, H, X]`, one a state) as one `[parts.len * B, H, X]` array.
fn join(sc: *Scope, kern: mlx.mlx_fast_metal_kernel, parts: []const A, B: usize) !A {
    const sh = mlx.getShape(parts[0]);
    const R = parts.len * B;
    var map: [2 * MAX_STATES * 16]i32 = undefined;
    for (0..parts.len) |g| for (0..B) |j| {
        map[2 * (g * B + j)] = @intCast(g);
        map[2 * (g * B + j) + 1] = @intCast(j);
    };
    const rows = try copyRows(sc, kern, parts, map[0 .. 2 * R], @intCast(sh[1] * sh[2]));
    return sc.reshape(rows, &.{ ci(R), sh[1], sh[2] });
}

/// The window a state's draft rows see: its last `sliding_window` committed rows.
pub fn window(m: *const dsv41.Dsv41Model, st: *const dsv41.State) usize {
    return @min(m.cfg.sliding_window, st.n);
}

/// The longest softmax row (a window and a block) MLX's `sum` reduces one element after the other
/// (reduce.cpp `row_reduce_general_dispatch`: `row_reduce_small` to 64 elements); a longer row, up to 512 elements,
/// is reduced by a threadgroup of 32 threads, thread t taking elements 4 t .. 4 t + 3 of each 128.
pub const SUM_SMALL: usize = 64;
pub const SUM_ONE_SIMD: usize = 512;

/// Whether two states' softmax rows (`a` and `b` keys) can share a padded call: both in the sequential class or both
/// in the one-simdgroup class. Zeros appended to a row then join each partial sum after its own elements, so the
/// row's sum keeps its bits; across the classes the order of a row's own elements would change.
pub fn sameSumClass(a: usize, b: usize) bool {
    if (a > SUM_ONE_SIMD or b > SUM_ONE_SIMD) return a == b;
    return (a <= SUM_SMALL) == (b <= SUM_SMALL);
}

/// Whether states `a` and `b` can share a `heads` call at a block of `B`: equal windows, or with `ragged` windows
/// whose softmax rows are of one sum class.
pub fn joins(m: *const dsv41.Dsv41Model, a: *const dsv41.State, b: *const dsv41.State, B: usize) bool {
    const wa = window(m, a);
    const wb = window(m, b);
    return wa == wb or (m.stage_ragged and sameSumClass(wa + B, wb + B));
}

/// Stage `si`'s heads (`ly`) for `states`' draft rows, `B` a state, from their projections `rows` (`[G * B, H, hd]`
/// queries, `[G * B, hd]` window rows), inverse-roped: each state's rows are its own `dsparkHeads`' words. Null where
/// the run does not serve: fewer than 2 or more than `MAX_STATES` states, windows the run cannot join (`joins`), or
/// a ring of another dtype than the window rows.
///
/// Windows of different lengths (`Dsv41Model.stage_ragged`): each state's products keep its own shapes; its logits
/// are padded with -inf to the run's longest row before the softmax's ops, so a pad is 0 after the exp and adds
/// nothing to the row's sum, and the values' product reads the row without its pad.
pub fn heads(sc: *Scope, m: *dsv41.Dsv41Model, k: *const Kernels, ly: *const dsv41.Layer, si: usize, states: []const *dsv41.State, rows: dsv41.Proj, B: usize) !?A {
    const G = states.len;
    // A state alone joins only with both launches on (`stage_softmax`): its own chain is as short otherwise.
    if (G < 1 or (G < 2 and m.stage_softmax == .off) or G > MAX_STATES or B == 0 or B > 16) return null;
    const dt = mlx.mlx_array_dtype(rows.kv);
    var wk: [MAX_STATES]usize = undefined;
    var off: [MAX_STATES + 1]usize = undefined;
    off[0] = 0;
    var Wk: usize = 0;
    var even = true;
    for (states, 0..) |st, g| {
        if (!joins(m, states[0], st, B) or mlx.mlx_array_dtype(st.ds[si].buf) != dt) return null;
        wk[g] = window(m, st) + B;
        off[g + 1] = off[g] + wk[g];
        Wk = @max(Wk, wk[g]);
        even = even and wk[g] == wk[0];
    }
    const R = G * B;
    const hd = m.cfg.head_dim;
    const a = sc.a;
    const pos_v = try a.alloc(i32, R);
    defer a.free(pos_v);
    for (states, 0..) |st, g| for (0..B) |j| {
        pos_v[g * B + j] = @intCast(st.n + j);
    };
    const pos = try sc.ints(pos_v, &.{ci(R)});
    const q = try dsv41.ropeRows(sc, m, &k.batch, rows.q, m.rope_plain.fwd, pos);
    const kv = try dsv41.kvRows(sc, m, &k.batch, ly, m.rope_plain.fwd, rows.kv, pos);
    // Each state's keys: its window's rows from its ring, then its draft rows.
    var srcs: [SRCS]A = undefined;
    const map = try a.alloc(i32, 2 * off[G]);
    defer a.free(map);
    for (states, 0..) |st, g| {
        const ring = &st.ds[si];
        srcs[g] = ring.buf;
        const W = wk[g] - B;
        for (0..wk[g]) |r| {
            const at = 2 * (off[g] + r);
            map[at] = if (r < W) @intCast(g) else SRCS - 1;
            map[at + 1] = @intCast(if (r < W) (st.n - W + r) % ring.cap else g * B + r - W);
        }
    }
    for (srcs[G .. SRCS - 1]) |*x| x.* = srcs[0];
    srcs[SRCS - 1] = kv;
    // The products' launch reads the stored types (each element cast to f32 as it loads: `astype`'s values); MLX's
    // calls read these casts, lazy until then.
    const keys_stored = try copyRows(sc, k.rows, &srcs, map, hd);
    const keys = try sc.astype(keys_stored, .float32);
    const qf = try sc.astype(q, .float32);
    var part: [MAX_STATES]A = undefined;
    const H: usize = @intCast(mlx.getShape(qf)[1]);
    const MS = B * H;
    // The products in one launch each (`products`), where MLX runs every state's on the kernels it copies.
    const gemm = m.stage_gemm != .off and gemmServes(device.naxAvailable(), device.tf32Matmul(), MS, Wk, hd);
    if (G < 2 and !(gemm and softmaxServes(Wk) and mlx.mlx_array_size(ly.sink) == H)) return null;
    var tab: [4 * MAX_STATES]i32 = undefined;
    const jn: Join = if (even and !gemm) m.stage_join else .{};
    // A state's keys as one batch entry: a batched product reads each state's own rows.
    const keys3 = if (jn.qk or jn.pv) try sc.reshape(keys, &.{ ci(G), ci(Wk), ci(hd) }) else keys;
    const raw = if (gemm) blk: {
        for (0..G) |g| tab[4 * g ..][0..4].* = .{ @intCast(g * MS), @intCast(off[g]), @intCast(wk[g]), @intCast(hd) };
        var deal = qkDeal(hd, !even);
        // The control: the logits summed in one pass over K, not MLX's two halves.
        if (m.stage_gemm == .plant) {
            deal.parts = 1;
            deal.part_k = 0;
        }
        const cs = try products(sc, k.gemm, try sc.reshape(q, &.{ ci(R * H), ci(hd) }), keys_stored, tab[0 .. 4 * G], MS, Wk, deal);
        // MLX's accumulate kernel (`gemm_splitk_accum`): 0, plus each partition in turn.
        var acc = try sc.f(0);
        for (0..@as(usize, deal.parts)) |pi| acc = try sc.add(acc, try sc.slice(cs, 0, pi, pi + 1));
        gemm_calls += 1;
        break :blk try sc.reshape(acc, &.{ ci(R), ci(H), ci(Wk) });
    } else if (jn.qk)
        try sc.reshape(try sc.matmul(try sc.reshape(qf, &.{ ci(G), ci(B * H), ci(hd) }), try sc.transpose(keys3, &.{ 0, 2, 1 })), &.{ ci(R), ci(H), ci(Wk) })
    else blk: {
        const fill: A = if (even) .{ .ctx = null } else try sc.f(if (m.stage_ragged_plant) std.math.inf(f32) else -std.math.inf(f32));
        for (part[0..G], 0..) |*x, g| {
            x.* = try sc.matmul(try sc.slice(qf, 0, g * B, (g + 1) * B), try sc.t2(try sc.slice(keys, 0, off[g], off[g + 1])));
            if (wk[g] < Wk) {
                var o = mlx.mlx_array_new();
                x.* = try sc.res(mlx.mlx_pad(&o, x.*, &[_]c_int{2}, 1, &[_]c_int{0}, 1, &[_]c_int{ci(Wk - wk[g])}, 1, fill, "constant", sc.s), &o);
            }
        }
        break :blk try join(sc, k.rows, part[0..G], B);
    };
    const logits = try sc.mul(raw, try sc.f(1.0 / @sqrt(@as(f32, @floatFromInt(hd)))));
    // The softmax's terms in one launch beside the products' (`softmax`), else MLX's ops over the joined rows.
    const fused = gemm and m.stage_softmax != .off and softmaxServes(Wk) and mlx.mlx_array_size(ly.sink) == H;
    var p: A = undefined;
    var denom: A = undefined;
    if (fused) {
        const r = try softmax(sc, k.sm, try sc.reshape(logits, &.{ ci(R * H), ci(Wk) }), ly.sink, H);
        p = try sc.reshape(r.p, &.{ ci(R), ci(H), ci(Wk) });
        const den = try sc.reshape(r.den, &.{ ci(R), ci(H), 1 });
        // The control: every sum doubled.
        denom = if (m.stage_softmax == .plant) try sc.add(den, den) else den;
    } else {
        const mx = try sc.op2(mlx.mlx_maximum, try sc.max(logits, -1, true), ly.sink);
        p = try sc.op1(mlx.mlx_exp, try sc.sub(logits, mx));
        denom = try sc.add(try sc.sum(p, -1, true), try sc.op1(mlx.mlx_exp, try sc.sub(ly.sink, mx)));
    }
    const pvs = if (gemm) blk: {
        for (0..G) |g| tab[4 * g ..][0..4].* = .{ @intCast(g * MS), @intCast(off[g]), @intCast(hd), @intCast(wk[g]) };
        const y = try products(sc, k.gemm, try sc.reshape(p, &.{ ci(R * H), ci(Wk) }), keys_stored, tab[0 .. 4 * G], MS, hd, pv_deal);
        break :blk try sc.reshape(y, &.{ ci(R), ci(H), ci(hd) });
    } else if (jn.pv)
        try sc.reshape(try sc.matmul(try sc.reshape(p, &.{ ci(G), ci(B * H), ci(Wk) }), keys3), &.{ ci(R), ci(H), ci(hd) })
    else blk: {
        for (part[0..G], 0..) |*x, g| {
            const pg = try sc.slice(p, 0, g * B, (g + 1) * B);
            x.* = try sc.matmul(if (wk[g] < Wk) try sc.slice(pg, 2, 0, wk[g]) else pg, try sc.slice(keys, 0, off[g], off[g + 1]));
        }
        break :blk try join(sc, k.rows, part[0..G], B);
    };
    const o = try sc.astype(try sc.div(pvs, denom), m.act);
    return try dsv41.ropeRows(sc, m, &k.batch, o, m.rope_plain.inv, pos);
}

// ── the kernel contract: the copy, exact ──

/// Rows each contract source holds.
const SRC_ROWS = 8;

pub const launch_decl = contract.launch("dsv41_stage_rows", &INS, &OUTS, SOURCE, "", 0, 1024, false);

/// `rows` output rows of `k` elements, each a row of one of `n` sources (`SRCS` bound), as `copyRows` lays them out.
const StageRows = struct {
    pub const Params = struct { dt: mlx.mlx_dtype };

    pub fn geometry(p: Params, s: kit.Shape) ?kit.metal.Geometry {
        if (s.rows == 0 or s.k == 0 or s.n == 0 or s.n > SRCS) return null;
        var g = kit.metal.Geometry{ .grid = .{ ci(s.k), ci(s.rows), 1 }, .tg = .{ ci(@min(s.k, 256)), 1, 1 } };
        g.out(&.{ ci(s.rows), ci(s.k) }, p.dt);
        g.dtype("T", p.dt);
        return g;
    }

    /// The sources, uniform; the map, random over the first `n` sources (the last source is the window rows' slot);
    /// non-finite values in source 0's first rows, which the first output rows copy.
    pub fn fill(c: anytype, f: kit.Fill, rng: std.Random) !void {
        const K = c.shape.k;
        for (0..SRCS) |_| kit.uniform(rng, try c.add(c.p.dt, &.{ SRC_ROWS, K }), -4, 4);
        const map = try c.add(.int32, &.{ c.shape.rows, 2 });
        const meta = try c.add(.int32, &.{1});
        meta[0] = @floatFromInt(K);
        for (0..c.shape.rows) |r| {
            const s = if (c.shape.n == SRCS and r % 3 == 2) SRCS - 1 else rng.uintLessThan(usize, @min(c.shape.n, SRCS - 1));
            map[2 * r] = @floatFromInt(s);
            map[2 * r + 1] = @floatFromInt(rng.uintLessThan(usize, SRC_ROWS));
        }
        if (f == .nonfinite) {
            kit.plantRows(c.in(0), SRC_ROWS, K);
            for (0..@min(4, c.shape.rows)) |r| {
                map[2 * r] = 0;
                map[2 * r + 1] = @floatFromInt(r);
            }
        }
    }

    pub fn count(_: Params, s: kit.Shape) usize {
        return s.rows * s.k;
    }

    pub fn compute(c: anytype, out: []f64, mag: []f64, _: kit.Sum) !void {
        const K = c.shape.k;
        const map = c.in(SRCS);
        for (0..c.shape.rows) |r| {
            const src = c.in(@intFromFloat(map[2 * r]));
            const row: usize = @intFromFloat(map[2 * r + 1]);
            @memcpy(out[r * K ..][0..K], src[row * K ..][0..K]);
        }
        @memset(mag, 0);
    }
};

// ── the kernel contract: the products, MLX's words a state ──

pub const gemm_decl = kit.metal.Launch{ .name = "dsv41_stage_gemm", .inputs = &GEMM_INS, .outputs = &GEMM_OUTS, .source = gemm_body, .header = ggemm.header, .tg_bytes = 0, .offline = false, .min_gen = 17 };

/// The contract's head width (the release's).
const HD = 512;

fn depthQk(_: kit.Shape) usize {
    return HD + 2;
}
fn depthPv(s: kit.Shape) usize {
    return s.k;
}

/// `rows` states of `n` rows by heads, the longest of `k` keys: the logits' product (`qk`) or the values', with
/// windows of one length or (`ragged`) of several, as `heads` launches them. The output is what the softmax reads:
/// the partitions added as MLX's accumulate kernel adds them.
const StageGemm = struct {
    /// `half`: the operands `heads` passes in their stored type (bf16: the logits' queries and every keys array).
    pub const Params = struct { qk: bool, ragged: bool = false, half: bool = false };

    fn aType(p: Params) mlx.mlx_dtype {
        return if (p.half and p.qk) .bfloat16 else .float32;
    }
    fn bType(p: Params) mlx.mlx_dtype {
        return if (p.half) .bfloat16 else .float32;
    }

    fn deal(p: Params) Deal {
        return if (p.qk) qkDeal(HD, p.ragged) else pv_deal;
    }

    /// State `g`'s keys: the longest for state 0, shorter by steps for the others of a ragged run.
    fn keysOf(p: Params, s: kit.Shape, g: usize) usize {
        return if (p.ragged) s.k - (g * 7) % (s.k / 2) else s.k;
    }

    pub fn geometry(p: Params, s: kit.Shape) ?kit.metal.Geometry {
        if (s.rows < 1 or s.rows > MAX_STATES or !gemmServes(true, true, s.n, s.k, HD)) return null;
        const d = deal(p);
        const geo = gemmGeometry(d, s.rows, s.n, if (p.qk) s.k else HD);
        var g = kit.metal.Geometry{ .grid = geo.grid, .tg = geo.tg };
        g.out(&geo.out, .float32);
        g.dtype("TA", aType(p));
        g.dtype("TB", bType(p));
        for (gemmInts(d)) |t| g.int(t[0], @as(usize, @intCast(t[1])));
        return g;
    }

    pub fn fill(c: anytype, f: kit.Fill, rng: std.Random) !void {
        const G = c.shape.rows;
        const MS = c.shape.n;
        var keys: usize = 0;
        for (0..G) |g| keys += keysOf(c.p, c.shape, g);
        const a = try c.add(aType(c.p), &.{ G * MS, if (c.p.qk) HD else c.shape.k });
        const b = try c.add(bType(c.p), &.{ keys, HD });
        const tab = try c.add(.int32, &.{ tabRows(G), 4 });
        @memset(tab, 0);
        const meta = try c.add(.int32, &.{8});
        // Sixteenths with 7 significant bits: every product is exact whatever the multiplier keeps of an f32 operand.
        for (a) |*v| v.* = @as(f64, @floatFromInt(rng.intRangeAtMost(i32, -64, 64))) / 16;
        for (b) |*v| v.* = @as(f64, @floatFromInt(rng.intRangeAtMost(i32, -64, 64))) / 16;
        var off: usize = 0;
        for (0..G) |g| {
            const w = keysOf(c.p, c.shape, g);
            tab[4 * g] = @floatFromInt(g * MS);
            tab[4 * g + 1] = @floatFromInt(off);
            tab[4 * g + 2] = @floatFromInt(if (c.p.qk) w else HD);
            tab[4 * g + 3] = @floatFromInt(if (c.p.qk) HD else w);
            off += w;
        }
        @memset(meta, 0);
        meta[0] = @floatFromInt(G);
        meta[1] = @floatFromInt(MS);
        meta[2] = @floatFromInt(if (c.p.qk) c.shape.k else HD);
        meta[3] = @floatFromInt(if (c.p.qk) HD else c.shape.k);
        meta[4] = HD;
        switch (f) {
            .random => {},
            .nonfinite => kit.plantRows(a, G * MS, if (c.p.qk) HD else c.shape.k),
            // Integer terms that cancel across the two halves of K (the logits' two partitions): exact in fp32 in any
            // order, far past fp16.
            .stress => if (c.p.qk) {
                try contract.stressDot(rng, a[0..HD], b, keys, HD, 64, 64, c.scratch());
                for (1..G * MS) |r| @memcpy(a[r * HD ..][0..HD], a[0..HD]);
            } else {
                const lda = c.shape.k;
                const x = try c.scratch().alloc(f64, lda);
                defer c.scratch().free(x);
                const wt = try c.scratch().alloc(f64, HD * lda);
                defer c.scratch().free(wt);
                @memset(a, 0);
                off = 0;
                for (0..G) |g| {
                    const K = keysOf(c.p, c.shape, g);
                    try contract.stressDot(rng, x[0..K], wt[0 .. HD * K], HD, K, 64, 64, c.scratch());
                    for (0..MS) |i| @memcpy(a[(g * MS + i) * lda ..][0..K], x[0..K]);
                    for (0..K) |k| for (0..HD) |n| {
                        b[(off + k) * HD + n] = wt[n * K + k];
                    };
                    off += K;
                }
            },
        }
    }

    pub fn count(p: Params, s: kit.Shape) usize {
        return s.rows * s.n * (if (p.qk) s.k else HD);
    }

    /// The launch's partitions added on the host as `gemm_splitk_accum` adds them: 0, plus each in turn, in f32.
    pub fn output(c: anytype, own: *std.ArrayList(u8)) !void {
        const n = count(c.p, c.shape);
        const raw = c.rig.outputBytes();
        const parts: usize = deal(c.p).parts;
        for (0..n) |i| {
            var acc: f32 = 0;
            for (0..parts) |pi| acc += @as(f32, @bitCast(std.mem.readInt(u32, raw[4 * (pi * n + i) ..][0..4], .little)));
            var w: [4]u8 = undefined;
            std.mem.writeInt(u32, &w, @bitCast(acc), .little);
            try own.appendSlice(c.scratch(), &w);
        }
    }

    pub fn compute(c: anytype, out: []f64, mag: []f64, sum: kit.Sum) !void {
        const G = c.shape.rows;
        const MS = c.shape.n;
        const NW = if (c.p.qk) c.shape.k else HD;
        const lda = if (c.p.qk) HD else c.shape.k;
        const d = deal(c.p);
        const a = c.in(0);
        const b = c.in(1);
        const tab = c.in(2);
        const t = try c.scratch().alloc(f64, HD);
        defer c.scratch().free(t);
        for (0..G) |g| {
            const b0: usize = @intFromFloat(tab[4 * g + 1]);
            const N: usize = @intFromFloat(tab[4 * g + 2]);
            const K: usize = @intFromFloat(tab[4 * g + 3]);
            const pk: usize = if (d.parts > 1) d.part_k else K;
            for (0..MS) |i| for (0..NW) |j| {
                const at = (g * MS + i) * NW + j;
                if (j >= N) {
                    out[at] = -kit.inf;
                    mag[at] = 0;
                    continue;
                }
                var v: f64 = 0;
                var m: f64 = 0;
                var k0: usize = 0;
                while (k0 < K) : (k0 += pk) {
                    const n = @min(pk, K - k0);
                    for (t[0..n], 0..) |*x, kk| {
                        const k = k0 + kk;
                        x.* = a[(g * MS + i) * lda + k] * (if (c.p.qk) b[(b0 + j) * HD + k] else b[(b0 + k) * HD + j]);
                        m += @abs(x.*);
                    }
                    v += sum.of(t[0..n]);
                }
                out[at] = v;
                mag[at] = m;
            };
        }
    }

    /// MLX's matmul of each state alone (the logits' pad -inf), the states' rows joined.
    pub fn replaced(c: anytype) ![]const u8 {
        var sc = Scope.init(c.rig.a, c.rig.stream());
        defer sc.deinit();
        const G = c.shape.rows;
        const MS = c.shape.n;
        var ys: [MAX_STATES]A = undefined;
        var off: usize = 0;
        for (ys[0..G], 0..) |*y, g| {
            const w = keysOf(c.p, c.shape, g);
            const ag = try sc.astype(try sc.slice(c.args[0], 0, g * MS, (g + 1) * MS), .float32);
            const bg = try sc.astype(try sc.slice(c.args[1], 0, off, off + w), .float32);
            if (c.p.qk) {
                y.* = try sc.matmul(ag, try sc.t2(bg));
                if (w < c.shape.k) {
                    var o = mlx.mlx_array_new();
                    y.* = try sc.res(mlx.mlx_pad(&o, y.*, &[_]c_int{1}, 1, &[_]c_int{0}, 1, &[_]c_int{ci(c.shape.k - w)}, 1, try sc.f(-std.math.inf(f32)), "constant", sc.s), &o);
                }
            } else y.* = try sc.matmul(if (w < c.shape.k) try sc.slice(ag, 1, 0, w) else ag, bg);
            off += w;
        }
        return c.rig.bytesOf(&.{try sc.concat(ys[0..G], 0)});
    }
};

pub const sm_decl = contract.launch("dsv41_stage_softmax", &SM_INS, &SM_OUTS, SM_SOURCE, "", 0, 1024, false);

const sm_sums: kit.spec.Sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "positive exp terms: the sum cannot cancel" };

fn depthSm(s: kit.Shape) usize {
    return s.k + 1;
}

/// `rows` joined rows of `k` scaled logits over `n` heads, the last quarter of the rows padded from half their width
/// (a run of windows of several lengths): p, then den.
const StageSoftmax = struct {
    pub const Params = struct {};

    pub fn geometry(_: Params, s: kit.Shape) ?kit.metal.Geometry {
        if (s.rows == 0 or s.n == 0 or !softmaxServes(s.k)) return null;
        var g = kit.metal.Geometry{ .grid = .{ 32, ci(s.rows), 1 }, .tg = .{ 32, 1, 1 } };
        g.out(&.{ ci(s.rows), ci(s.k) }, .float32);
        g.out(&.{ci(s.rows)}, .float32);
        g.int("SMALL", @as(usize, @intFromBool(s.k <= SUM_SMALL)));
        return g;
    }

    pub fn fill(c: anytype, f: kit.Fill, rng: std.Random) !void {
        const R = c.shape.rows;
        const W = c.shape.k;
        const l = try c.add(.float32, &.{ R, W });
        const sink = try c.add(.float32, &.{c.shape.n});
        const meta = try c.add(.int32, &.{8});
        kit.uniform(rng, l, -6, 6);
        kit.uniform(rng, sink, -3, 3);
        for (R - R / 4..R) |r| @memset(l[r * W + W / 2 ..][0 .. W - W / 2], -kit.inf);
        @memset(meta, 0);
        meta[0] = @floatFromInt(W);
        meta[1] = @floatFromInt(c.shape.n);
        if (f == .nonfinite) kit.plantRows(l, R, W);
    }

    pub fn count(_: Params, s: kit.Shape) usize {
        return s.rows * s.k + s.rows;
    }

    pub fn compute(c: anytype, out: []f64, mag: []f64, sum: kit.Sum) !void {
        const R = c.shape.rows;
        const W = c.shape.k;
        const t = try c.scratch().alloc(f64, W);
        defer c.scratch().free(t);
        for (0..R) |r| {
            const row = c.in(0)[r * W ..][0..W];
            const sk = c.in(1)[r % c.shape.n];
            var mx = -kit.inf;
            for (row) |v| mx = kit.maxN(mx, v);
            const m = kit.maxN(mx, sk);
            for (t, row, 0..) |*e, v, j| {
                e.* = @exp(v - m);
                out[r * W + j] = e.*;
                mag[r * W + j] = @abs(e.*);
            }
            const tail = @exp(sk - m);
            out[R * W + r] = sum.of(t) + tail;
            var total: f64 = @abs(tail);
            for (t) |e| total += @abs(e);
            mag[R * W + r] = total;
        }
    }

    /// MLX's ops over the rows, as `heads` runs them without the launch (each row against its head's sink).
    pub fn replaced(c: anytype) ![]const u8 {
        var sc = Scope.init(c.rig.a, c.rig.stream());
        defer sc.deinit();
        const R = c.shape.rows;
        const H = c.shape.n;
        const hs = try c.scratch().alloc(i32, R);
        defer c.scratch().free(hs);
        for (hs, 0..) |*h, r| h.* = @intCast(r % H);
        const sink = try sc.reshape(try sc.take(c.args[1], try sc.ints(hs, &.{ci(R)}), 0), &.{ ci(R), 1 });
        const l = c.args[0];
        const mx = try sc.op2(mlx.mlx_maximum, try sc.max(l, -1, true), sink);
        const p = try sc.op1(mlx.mlx_exp, try sc.sub(l, mx));
        const den = try sc.add(try sc.sum(p, -1, true), try sc.op1(mlx.mlx_exp, try sc.sub(sink, mx)));
        return c.rig.bytesOf(&.{ p, den });
    }
};

pub fn register(set: *kc.Set) !void {
    try kit.add(set, StageSoftmax, &sm_decl, .{}, .{
        .name = "dsv41 stage_softmax (a draft run's joined rows: exp terms and their sum with the sink)",
        .accum = .f32,
        .depth = depthSm,
        .ops = 4,
        .out = .f32,
        .replaces = "MLX's max, maximum, subtract, exp, sum, exp and add",
        .served = &.{ .{ .rows = 16 * 96, .n = 32, .k = 131 }, .{ .rows = 16 * 96, .n = 32, .k = 64 }, .{ .rows = 5 * 192, .n = 64, .k = 65 }, .{ .rows = 64, .n = 32, .k = 8 } },
        .sums = sm_sums,
    });
    inline for (.{ true, false }) |qk| inline for (.{ false, true }) |ragged| inline for (.{ false, true }) |half| {
        try kit.add(set, StageGemm, &gemm_decl, .{ .qk = qk, .ragged = ragged, .half = half }, .{
            .name = "dsv41 stage_gemm (a draft run's " ++ (if (qk) "logits" else "values") ++ (if (half) ", bf16 operands" else "") ++ (if (ragged) ", windows of several lengths)" else ")"),
            .accum = .f32,
            .depth = if (qk) depthQk else depthPv,
            .out = .f32,
            .nax = true,
            .replaces = if (qk) "MLX's matmul of each state alone (its NAX split K)" else "MLX's matmul of each state alone (its regular NAX kernel)",
            .served = &.{ .{ .rows = 16, .n = 96, .k = 131 }, .{ .rows = 16, .n = 160, .k = 133 }, .{ .rows = 5, .n = 192, .k = 70 }, .{ .rows = 1, .n = 160, .k = 133 } },
        });
    };
    try kit.add(set, StageRows, &launch_decl, .{ .dt = .bfloat16 }, .{
        .name = "dsv41 stage_rows bf16 (a draft run's keys: rings and window rows)",
        .accum = .none,
        .depth = kc.host.depthOne,
        .out = .bf16,
        .served = &.{ .{ .rows = 16 * 133, .n = SRCS, .k = 512 }, .{ .rows = 2 * 70, .n = SRCS, .k = 512 } },
    });
    try kit.add(set, StageRows, &launch_decl, .{ .dt = .float32 }, .{
        .name = "dsv41 stage_rows f32 (a draft run's products joined)",
        .accum = .none,
        .depth = kc.host.depthOne,
        .out = .f32,
        .served = &.{ .{ .rows = 16 * 5, .n = 16, .k = 64 * 133 }, .{ .rows = 16 * 5, .n = 16, .k = 64 * 512 }, .{ .rows = 2 * 5, .n = 2, .k = 32 * 133 } },
    });
}

// ── tests ──

const testing = std.testing;

test "dsv41 stage rows: the declared launch is the wrapper's, byte for byte" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    var sc = Scope.init(a, mlx.gpuStream());
    defer sc.deinit();
    const kern = try dsv41.buildKernel("dsv41_stage_rows", &INS, &OUTS, SOURCE, "");
    defer _ = mlx.mlx_fast_metal_kernel_free(kern);
    inline for (.{ .{ mlx.mlx_dtype.bfloat16, 2 * 70, SRCS, 512 }, .{ mlx.mlx_dtype.float32, 10, 2, 300 } }) |t| {
        const cs = try a.create(kit.Case(StageRows));
        defer {
            cs.deinit();
            a.destroy(cs);
        }
        cs.* = .init(a, &launch_decl, .{ .dt = t[0] });
        try testing.expect(try cs.prepare(.{ .rows = t[1], .n = t[2], .k = t[3] }, .random, 7));
        try cs.run();
        const map = try a.alloc(i32, 2 * t[1]);
        defer a.free(map);
        for (map, cs.in(SRCS)) |*m, v| m.* = @intFromFloat(v);
        const got = try copyRows(&sc, kern, cs.args[0..SRCS], map, t[3]);
        try testing.expectEqualSlices(u8, cs.rig.outputBytes(), try cs.rig.bytesOf(&.{got}));
    }
}

test "dsv41 stage gemm: the declared launch is the wrapper's, byte for byte, logits and values, windows of one length and of several" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const a = testing.allocator;
    var sc = Scope.init(a, mlx.gpuStream());
    defer sc.deinit();
    const kern = try dsv41.buildKernel("dsv41_stage_gemm", &GEMM_INS, &GEMM_OUTS, gemm_body, ggemm.header);
    defer _ = mlx.mlx_fast_metal_kernel_free(kern);
    inline for (.{ true, false }) |qk| inline for (.{ false, true }) |ragged| inline for (.{ false, true }) |half| {
        const cs = try a.create(kit.Case(StageGemm));
        defer {
            cs.deinit();
            a.destroy(cs);
        }
        const shape: kit.Shape = .{ .rows = 5, .n = 96, .k = 131 };
        cs.* = .init(a, &gemm_decl, .{ .qk = qk, .ragged = ragged, .half = half });
        try testing.expect(try cs.prepare(shape, .random, 7));
        try cs.run();
        var tab: [4 * 5]i32 = undefined;
        for (&tab, cs.in(2)) |*v, x| v.* = @intFromFloat(x);
        const got = try products(&sc, kern, cs.args[0], cs.args[1], &tab, shape.n, if (qk) shape.k else HD, StageGemm.deal(.{ .qk = qk, .ragged = ragged }));
        try testing.expectEqualSlices(u8, cs.rig.outputBytes(), try cs.rig.bytesOf(&.{got}));
    };
}

test "dsv41 stage softmax: the declared launch is the wrapper's, byte for byte, both sum classes" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    var sc = Scope.init(a, mlx.gpuStream());
    defer sc.deinit();
    const kern = try dsv41.buildKernel("dsv41_stage_softmax", &SM_INS, &SM_OUTS, SM_SOURCE, "");
    defer _ = mlx.mlx_fast_metal_kernel_free(kern);
    inline for (.{ 131, 40 }) |w| {
        const cs = try a.create(kit.Case(StageSoftmax));
        defer {
            cs.deinit();
            a.destroy(cs);
        }
        cs.* = .init(a, &sm_decl, .{});
        try testing.expect(try cs.prepare(.{ .rows = 96, .n = 32, .k = w }, .random, 7));
        try cs.run();
        const got = try softmax(&sc, kern, cs.args[0], cs.args[1], 32);
        try testing.expectEqualSlices(u8, cs.rig.outputBytes(), try cs.rig.bytesOf(&.{ got.p, got.den }));
    }
}

test "dsv41 stage gemm: gates 1-4 of the kernel contract hold for the registrations" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var set = kc.Set.init(testing.allocator);
    defer set.deinit();
    try register(&set);
    var t: kc.gates.Tally = .{};
    try kc.gates.runAll(testing.allocator, set.kernels.items, 0xc0de, &t);
    try testing.expectEqual(@as(usize, 0), t.problems());
}

test "dsv41 stage gemm: MLX runs a state's products on the copied kernels at the release's heads and blocks, and not past them" {
    const t = std.testing;
    // A pair rank's 32 heads at blocks of 1 to 7, the whole model's 64 at 1 to 3: K 512 > 2 max(M, N).
    try t.expect(gemmServes(true, true, 3 * 32, 131, 512) and gemmServes(true, true, 5 * 32, 133, 512) and gemmServes(true, true, 3 * 64, 131, 512));
    try t.expect(!gemmServes(true, true, 5 * 64, 133, 512) and !gemmServes(true, true, 8 * 32, 136, 512));
    try t.expect(!gemmServes(false, true, 96, 131, 512) and !gemmServes(true, false, 96, 131, 512) and !gemmServes(true, true, 96, 131, 256));
    const g = gemmGeometry(qkDeal(512, false), 16, 96, 131);
    try t.expectEqual([3]c_int{ 3 * 32, 2 * 16 * 2 * 2, 2 }, g.grid);
    try t.expectEqual([3]c_int{ 2, 16 * 96, 131 }, g.out);
}

test "dsv41 stage attn: softmax rows share a padded call only inside one of MLX's sum classes" {
    const t = std.testing;
    try t.expect(sameSumClass(4, 64) and sameSumClass(65, 133) and sameSumClass(133, 512));
    try t.expect(!sameSumClass(64, 65) and !sameSumClass(4, 133));
    try t.expect(sameSumClass(600, 600) and !sameSumClass(512, 513) and !sameSumClass(600, 700));
}

