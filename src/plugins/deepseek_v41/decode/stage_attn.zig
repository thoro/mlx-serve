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

/// The copy kernel and the per-row rope and window-row kernels, built when the stages load on a GPU stream.
pub const Kernels = struct {
    rows: mlx.mlx_fast_metal_kernel,
    batch: dsv41.DecBatch,

    pub fn build() !Kernels {
        const rows = try dsv41.buildKernel("dsv41_stage_rows", &INS, &OUTS, SOURCE, "");
        errdefer _ = mlx.mlx_fast_metal_kernel_free(rows);
        return .{ .rows = rows, .batch = try dsv41.DecBatch.build() };
    }

    pub fn deinit(k: *Kernels) void {
        _ = mlx.mlx_fast_metal_kernel_free(k.rows);
        k.batch.deinit();
    }
};

/// Which of a run's two products run once over its states (`heads`).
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
    if (G < 2 or G > MAX_STATES or B == 0 or B > 16) return null;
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
    const keys = try sc.astype(try copyRows(sc, k.rows, &srcs, map, hd), .float32);
    const qf = try sc.astype(q, .float32);
    var part: [MAX_STATES]A = undefined;
    const H: usize = @intCast(mlx.getShape(qf)[1]);
    const jn: Join = if (even) m.stage_join else .{};
    // A state's keys as one batch entry: a batched product reads each state's own rows.
    const keys3 = if (jn.qk or jn.pv) try sc.reshape(keys, &.{ ci(G), ci(Wk), ci(hd) }) else keys;
    const raw = if (jn.qk)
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
    const mx = try sc.op2(mlx.mlx_maximum, try sc.max(logits, -1, true), ly.sink);
    const p = try sc.op1(mlx.mlx_exp, try sc.sub(logits, mx));
    const denom = try sc.add(try sc.sum(p, -1, true), try sc.op1(mlx.mlx_exp, try sc.sub(ly.sink, mx)));
    const pvs = if (jn.pv)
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

pub fn register(set: *kc.Set) !void {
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

test "dsv41 stage attn: softmax rows share a padded call only inside one of MLX's sum classes" {
    const t = std.testing;
    try t.expect(sameSumClass(4, 64) and sameSumClass(65, 133) and sameSumClass(133, 512));
    try t.expect(!sameSumClass(64, 65) and !sameSumClass(4, 133));
    try t.expect(sameSumClass(600, 600) and !sameSumClass(512, 513) and !sameSumClass(600, 700));
}

