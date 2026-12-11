//! The int8 index scorer's Mac runs (idx_int8.zig has the arithmetic and its host proof). Each needs the matrix units.
//!
//! `exactness`: whether today's scorers keep a taken pair's sum exact. Queries and keys come from the model's own rope
//! and FP4 kernel, their blocks' scales up to 12 binades apart. One head a row is weighted 1 and the scale is 1, so a
//! score is one head's dot. Each of the wide NAX, tiled and scalar scorers is compared word for word with the
//! integer route's value where both vectors are taken, and with the correctly rounded sum elsewhere. A zero dot's
//! sign is read from rows whose 32 heads are one vector.
//!
//! `parity`: the int8 scorer's words and picks against the wide NAX scorer's (whose head sum is the butterfly the
//! int8 scorer's halving replaces), on inputs it takes, refuses and mixes, at small shapes and a launch's 128 rows deep
//! in a prompt, and the GPU coder's bytes against `idx_int8.encode`.
//!
//! `bench` (`DSV41_BENCH_IDX_INT8` = reps, then the pool cap in GiB, default 16): a tensor rank's 128 rows of a span
//! scored over 65k, 262k and 520k keys by both scorers, ps a cell, with the words and picks that differ counted. Its
//! inputs refuse some query rows, some key tiles, both or all, so a line shows what each kind of fallback costs.

const std = @import("std");
const dz = @import("../deepseek_v41.zig");
const mlx = @import("../../../mlx/ffi.zig");
const device = @import("../../../mlx/device.zig");
const env = @import("../../../env.zig");
const idx8 = @import("idx_int8.zig");
const pad_bench = @import("idx_pad_bench.zig");

const A = mlx.mlx_array;
const Scope = dz.Scope;
const gpa = std.testing.allocator;
const ch = idx8.channels;
const heads = idx8.heads;
const ws: f32 = 1.0 / @sqrt(@as(f32, heads * ch));

fn ci(n: usize) c_int {
    return @intCast(n);
}

/// The scorers, the coder, the rope kernel and the top-k on a model shell.
const Bed = struct {
    m: dz.Dsv41Model,
    sc: Scope,
    periods: A,
    draws: u64 = 0,

    fn init() !Bed {
        var b: Bed = .{ .m = undefined, .sc = Scope.init(gpa, mlx.gpuStream()), .periods = undefined };
        errdefer b.sc.deinit();
        b.m.idx_score_kernel = try dz.buildIdxScoreKernel();
        b.m.idx_tile_kernel = try dz.buildKernel("dsv41_index_tile", &dz.IDX_INS, &.{"scores"}, dz.IDX_TILE_SOURCE, "");
        b.m.idx_nax_kernel = null;
        b.m.idx_nax_wide_gather_kernel = null;
        b.m.idx_nax_wide_kernel = try dz.buildIdxNaxWideKernel();
        b.m.idx_nax_wide_i8_kernel = try dz.buildIdxNaxWideI8Kernel();
        b.m.idx_split7 = false;
        b.m.idx_i8_code_kernel = try dz.buildIdxI8CodeKernel();
        b.m.idx_i8_code_q_kernel = try dz.buildIdxI8CodeQKernel();
        b.m.topk_kernel = try dz.buildKernel("dsv41_topk", &.{"x"}, &.{"out"}, dz.TOPK_SOURCE, dz.TOPK_HEADER);
        b.m.topk_tg = 1024;
        b.periods = try fp4Shell(&b.m, &b.sc);
        return b;
    }

    fn deinit(b: *Bed) void {
        b.sc.deinit();
        for ([_]mlx.mlx_fast_metal_kernel{ b.m.idx_score_kernel, b.m.idx_tile_kernel, b.m.idx_nax_wide_kernel.?, b.m.idx_nax_wide_i8_kernel.?, b.m.idx_i8_code_kernel.?, b.m.idx_i8_code_q_kernel.?, b.m.topk_kernel, b.m.rope_kernel }) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
    }

    fn fp4(b: *Bed, sc: *Scope, shape: []const c_int, scales: ?[]const f32, dt: mlx.mlx_dtype) !A {
        b.draws += 1;
        return fp4Rows(sc, &b.m, b.periods, 0x1d8 + b.draws, shape, scales, dt);
    }
};

/// The rope kernel and the settings `fp4Rows` reads, on a model shell; the rope periods, kept in `sc`.
pub fn fp4Shell(m: *dz.Dsv41Model, sc: *Scope) !A {
    m.rope_kernel = try dz.buildKernel("dsv41_rope_tail", &.{ "x", "periods", "off", "scal" }, &.{"out"}, dz.ROPE_TAIL_SOURCE, dz.FP8_HEADER);
    m.cfg.dsv4_rope_head_dim = 64;
    m.qat_off = false;
    var periods: [32]f32 = undefined;
    for (&periods, 0..) |*p, i| p.* = std.math.pow(f32, 10000.0, @as(f32, @floatFromInt(i)) / 32.0);
    return sc.keep(mlx.mlx_array_new_data(&periods, &[_]c_int{32}, 1, .float32));
}

/// Vectors as the indexer makes them: normal draws from `seed`, vector v's block b scaled by `scales[4 v + b]` (null:
/// 1), then the model's rope and fp4 round trip. `shape` ends in 128; the result is `dt`.
pub fn fp4Rows(sc: *Scope, m: *const dz.Dsv41Model, periods: A, seed: u64, shape: []const c_int, scales: ?[]const f32, dt: mlx.mlx_dtype) !A {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, seed));
    var r = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_random_normal(&r, shape.ptr, shape.len, .float32, 0, 1, key, sc.s));
    var x = try sc.keep(r);
    if (scales) |s| {
        const n = s.len / 4;
        const by_block = try sc.keep(mlx.mlx_array_new_data(s.ptr, &[_]c_int{ ci(n), 4, 1 }, 3, .float32));
        x = try sc.reshape(try sc.mul(try sc.reshape(x, &.{ ci(n), 4, 32 }), by_block), shape);
    }
    return dz.ropeQat(sc, m, try sc.astype(x, .bfloat16), periods, try sc.i(7), 1.0, .fp4_ue8m0, dt);
}

/// Block scales for `n` vectors: flat, but vector v with `wide(v)` has one block 2^`up` larger.
pub fn blockScales(n: usize, up: i32, wide: *const fn (usize) bool) ![]f32 {
    const s = try gpa.alloc(f32, n * 4);
    @memset(s, 1.0);
    for (0..n) |v| if (wide(v)) {
        s[4 * v + v % 4] = idx8.pow2(up);
    };
    return s;
}

fn bits(x: f32) u32 {
    return @bitCast(x);
}

/// How many elements of two arrays of one shape differ as words (a float compare would call +0 and -0 equal).
fn wordsDiffer(sc: *Scope, a: A, b: A) !usize {
    const eq = try sc.op2(mlx.mlx_equal, try sc.view(a, .uint32), try sc.view(b, .uint32));
    var o = mlx.mlx_array_new();
    const same = try dz.hostI32(try sc.res(mlx.mlx_sum(&o, try sc.astype(eq, .int32), false, sc.s), &o));
    defer gpa.free(same);
    return mlx.mlx_array_size(a) - @as(usize, @intCast(same[0]));
}

/// How many elements of two integer arrays of one shape differ.
fn elemsDiffer(sc: *Scope, a: A, b: A) !usize {
    var o = mlx.mlx_array_new();
    const same = try dz.hostI32(try sc.res(mlx.mlx_sum(&o, try sc.astype(try sc.op2(mlx.mlx_equal, a, b), .int32), false, sc.s), &o));
    defer gpa.free(same);
    return mlx.mlx_array_size(a) - @as(usize, @intCast(same[0]));
}

fn skip() bool {
    return !mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable();
}

// ── exactness ────────────────────────────────────────────────────────────────────────────────

const Kernel = enum { wide_nax, tiled, scalar };
const n_kernels = std.enums.values(Kernel).len;

fn scoresOf(k: Kernel, sc: *Scope, m: *const dz.Dsv41Model, q: A, keys: A, w: A, p0: usize) !A {
    return switch (k) {
        .wide_nax => dz.indexScoresWideNax(sc, m, q, keys, w, 1.0, p0, 1),
        .tiled => dz.indexScoresTiled(sc, m, q, keys, w, 1.0, p0, 1),
        .scalar => dz.indexScoresScalar(sc, m, q, keys, w, 1.0, p0, 1),
    };
}

pub fn exactness() !void {
    if (skip()) return error.SkipZigTest;
    mlx.installErrorHandler();
    var bed = try Bed.init();
    defer bed.deinit();
    const m = &bed.m;
    var sc = Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();

    // `rows` distinct query rows, each repeated once a head with that head weighted 1; `nb` keys every row sees.
    const rows = 8;
    const L = rows * heads;
    const nb = 2048;
    var prng = std.Random.DefaultPrng.init(0xe1);
    const rnd = prng.random();
    const spreads = struct {
        fn draw(r: std.Random, n: usize) ![]f32 {
            const s = try gpa.alloc(f32, n * 4);
            for (0..n) |v| {
                // Half the vectors within 3 binades (taken), half up to 12.
                const spread = r.intRangeAtMost(i32, 0, if (v % 2 == 0) 3 else 12);
                for (s[4 * v ..][0..4]) |*x| x.* = idx8.pow2(r.intRangeAtMost(i32, 0, spread));
                s[4 * v + r.uintLessThan(usize, 4)] = idx8.pow2(spread);
            }
            return s;
        }
    };
    const q_scales = try spreads.draw(rnd, rows * heads);
    defer gpa.free(q_scales);
    const k_scales = try spreads.draw(rnd, nb);
    defer gpa.free(k_scales);
    const q1 = try bed.fp4(&sc, &.{ rows, heads, ch }, q_scales, .float32);
    const keys = try bed.fp4(&sc, &.{ nb, ch }, k_scales, .bfloat16);
    const qh = try dz.hostF32(q1);
    defer gpa.free(qh);
    const kh = try dz.hostF32(keys);
    defer gpa.free(kh);
    const w_h = try gpa.alloc(f32, L * heads);
    defer gpa.free(w_h);
    @memset(w_h, 0);
    for (0..L) |l| w_h[l * heads + l % heads] = 1.0;
    const w = try sc.keep(mlx.mlx_array_new_data(w_h.ptr, &[_]c_int{ L, heads }, 2, .float32));

    const qc = try gpa.alloc(idx8.Code, rows * heads);
    defer gpa.free(qc);
    const kc = try gpa.alloc(idx8.Code, nb);
    defer gpa.free(kc);
    for (qc, 0..) |*c, v| c.* = idx8.encode(qh[v * ch ..][0..ch]);
    for (kc, 0..) |*c, v| c.* = idx8.encode(kh[v * ch ..][0..ch]);

    // Cells by the two vectors' block spreads added (the last bin 24 and more): taken cells that differ from the
    // integer route's word, and refused cells that differ from the correctly rounded sum.
    const bins = 25;
    var cells: [bins][2]u64 = @splat(@splat(0));
    var bad: [n_kernels][bins][2]u64 = @splat(@splat(@splat(0)));
    var apart: [bins]u64 = @splat(0);
    for ([_]f32{ 1, -1 }) |sign| {
        var ssc = Scope.init(gpa, sc.s);
        defer ssc.deinit();
        // Each distinct row repeated a head: rows r * 32 + h are row r's 32 heads. Negated, the other half of the dots
        // passes the relu.
        const q = try ssc.reshape(try ssc.broadcast(try ssc.reshape(try ssc.mul(q1, try ssc.f(sign)), &.{ rows, 1, heads, ch }), &.{ rows, heads, heads, ch }), &.{ L, heads, ch });
        var got: [n_kernels][]f32 = undefined;
        for (std.enums.values(Kernel), &got) |k, *g| g.* = try dz.hostF32(try scoresOf(k, &ssc, m, q, keys, w, nb));
        defer for (got) |g| gpa.free(g);
        for (0..rows * heads) |v| for (0..nb) |n| {
            const qv = qh[v * ch ..][0..ch];
            const kv = kh[n * ch ..][0..ch];
            const taken = qc[v].taken() and kc[n].taken();
            var exact: f64 = 0;
            for (qv, kv) |a, b| exact += @as(f64, a) * @as(f64, b);
            const dot: f32 = if (taken) idx8.dotCoded(&qc[v], &kc[n]) else @floatCast(exact);
            if (taken) std.debug.assert(@as(f64, dot) == exact);
            const want: f32 = if (sign * dot > 0) sign * dot else 0.0;
            const bin = @min(bins - 1, @as(usize, idx8.blockSpread(qv)) + idx8.blockSpread(kv));
            cells[bin][@intFromBool(taken)] += 1;
            for (got, 0..) |g, k| bad[k][bin][@intFromBool(taken)] += @intFromBool(bits(g[v * nb + n]) != bits(want));
            apart[bin] += @intFromBool(bits(got[0][v * nb + n]) != bits(got[2][v * nb + n]));
        };
    }
    var taken_bad: [n_kernels]u64 = @splat(0);
    for (0..bins) |bin| {
        if (cells[bin][0] + cells[bin][1] == 0) continue;
        std.debug.print("[idx8-e1] spread_sum={d} taken_cells={d} taken_differ wide_nax={d} tiled={d} scalar={d} | refused_cells={d} not_rounded wide_nax={d} tiled={d} scalar={d} wide_nax_vs_scalar={d}\n", .{ bin, cells[bin][1], bad[0][bin][1], bad[1][bin][1], bad[2][bin][1], cells[bin][0], bad[0][bin][0], bad[1][bin][0], bad[2][bin][0], apart[bin] });
        for (&taken_bad, bad) |*t, b| t.* += b[bin][1];
    }

    // A zero dot's sign and the largest sum: rows whose 32 heads are all one vector, every weight 1, so a score is
    // 32 equal dots. Row r against key r is case r % 5.
    const n_cases = 5;
    const zrows = 8 * n_cases;
    var zq: [n_cases][ch]f32 = undefined;
    var zk: [n_cases][ch]f32 = undefined;
    for (0..ch / 2) |i| {
        // 0: products cancel in pairs. 1: every product -0. 2: every product +0. 3: half -0, half cancelling.
        // 4: every code 127 on both sides, the largest sum the route takes.
        const a: f32 = @floatFromInt(1 + i % 6);
        const half = i < ch / 4;
        inline for (.{ 0, 1 }) |odd| {
            zq[0][2 * i + odd] = a;
            zk[0][2 * i + odd] = if (odd == 0) 3 else -3;
            zq[1][2 * i + odd] = 0.0;
            zk[1][2 * i + odd] = -1 - @as(f32, odd);
            zq[2][2 * i + odd] = 0.0;
            zk[2][2 * i + odd] = 1 + @as(f32, odd);
            zq[3][2 * i + odd] = if (half) 0.0 else a;
            zk[3][2 * i + odd] = if (half or odd == 0) -3 else 3;
            zq[4][2 * i + odd] = 127 * 0.25;
            zk[4][2 * i + odd] = 127 * 8;
        }
    }
    const zq_h = try gpa.alloc(f32, zrows * heads * ch);
    defer gpa.free(zq_h);
    const zk_h = try gpa.alloc(f32, zrows * ch);
    defer gpa.free(zk_h);
    for (0..zrows) |r| {
        for (0..heads) |h| @memcpy(zq_h[(r * heads + h) * ch ..][0..ch], &zq[r % n_cases]);
        @memcpy(zk_h[r * ch ..][0..ch], &zk[r % n_cases]);
    }
    const zqa = try sc.keep(mlx.mlx_array_new_data(zq_h.ptr, &[_]c_int{ zrows, heads, ch }, 3, .float32));
    const zka = try sc.astype(try sc.keep(mlx.mlx_array_new_data(zk_h.ptr, &[_]c_int{ zrows, ch }, 2, .float32)), .bfloat16);
    const ones = try sc.ones(&.{ zrows, heads }, .float32);
    var zero_word: [n_kernels][n_cases]u32 = undefined;
    for (std.enums.values(Kernel), &zero_word) |k, *zw| {
        const g = try dz.hostF32(try scoresOf(k, &sc, m, zqa, zka, ones, zrows));
        defer gpa.free(g);
        // Every row of a case must agree.
        for (zw, 0..) |*x, case| {
            x.* = bits(g[case * zrows + case]);
            for (0..8) |rep| try std.testing.expectEqual(x.*, bits(g[(case + n_cases * rep) * zrows + case + n_cases * rep]));
        }
        std.debug.print("[idx8-e1] zero dots, {s}: cancel={x:0>8} all_minus_zero={x:0>8} all_plus_zero={x:0>8} half_minus_zero_half_cancel={x:0>8} | largest={x:0>8}\n", .{ @tagName(k), zw[0], zw[1], zw[2], zw[3], zw[4] });
    }
    // The integer route takes cases 0 and 4 (the others have too few nonzero channels): +0, and 32 dots of
    // 128 x 127 x 127 x 2.
    for ([_]usize{ 0, 4 }) |case| try std.testing.expect(idx8.encode(&zq[case]).taken() and idx8.encode(&zk[case]).taken());
    for ([_]usize{ 1, 2, 3 }) |case| try std.testing.expect(!idx8.encode(&zq[case]).taken());
    const largest = bits(32.0 * idx8.dotCoded(&idx8.encode(&zq[4]), &idx8.encode(&zk[4])));
    try std.testing.expectEqual(bits(@as(f32, 32 * 128 * 127 * 127 * 2)), largest);

    const go = taken_bad[0] == 0 and zero_word[0][0] == 0 and zero_word[0][4] == largest;
    std.debug.print("[idx8-e1] verdict: {s} (taken cells that differ: wide_nax={d} tiled={d} scalar={d}; on wide_nax a cancelled zero is {x:0>8} and the largest sum {x:0>8}, the route's {x:0>8})\n", .{ if (go) "GO, the wide NAX scorer's taken sums are exact" else "NO-GO, the wide NAX scorer's taken sums are not the integer route's", taken_bad[0], taken_bad[1], taken_bad[2], zero_word[0][0], zero_word[0][4], largest });
    try std.testing.expect(go);
    try std.testing.expectEqual(@as(u64, 0), taken_bad[1]);
    try std.testing.expectEqual(@as(u64, 0), taken_bad[2]);
}

// ── parity ───────────────────────────────────────────────────────────────────────────────────

/// What the scorer meets: every vector coded; some query rows refused; some key tiles refused; both; every vector
/// refused (block scales 10 binades apart); plain normal draws, which no FP4 code fits.
const Input = enum { coded, rows, tiles, mixed, refused, plain };

/// One vector of every third group of 32: some query rows and some key tiles hold a refused vector, most hold none.
fn someGroups(v: usize) bool {
    return (v / 32) % 3 == 1 and v % 32 == 5;
}
pub fn rare(v: usize) bool {
    return v % 211 == 17;
}
fn all(_: usize) bool {
    return true;
}

/// Queries `[L, 32, 128]` f32 and keys `[nb, 128]` bf16 of a kind, and head weights.
fn inputs(bed: *Bed, sc: *Scope, kind: Input, L: usize, nb: usize, some: *const fn (usize) bool) !struct { q: A, keys: A, w: A } {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 97));
    var wr = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_random_normal(&wr, &[_]c_int{ ci(L), heads }, 2, .bfloat16, 0, 1, key, sc.s));
    const w = try sc.keep(wr);
    if (kind == .plain) {
        var t: [2]A = undefined;
        for ([_][]const c_int{ &.{ ci(L), heads, ch }, &.{ ci(nb), ch } }, &t) |sh, *o| {
            var r = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_random_normal(&r, sh.ptr, sh.len, .bfloat16, 0, 1, key, sc.s));
            o.* = try sc.keep(r);
        }
        return .{ .q = try sc.astype(t[0], .float32), .keys = t[1], .w = w };
    }
    const qs: ?[]f32 = if (kind == .coded or kind == .tiles) null else try blockScales(L * heads, 10, if (kind == .refused) &all else some);
    defer if (qs) |s| gpa.free(s);
    const ks: ?[]f32 = if (kind == .coded or kind == .rows) null else try blockScales(nb, 10, if (kind == .refused) &all else some);
    defer if (ks) |s| gpa.free(s);
    return .{ .q = try bed.fp4(sc, &.{ ci(L), heads, ch }, qs, .float32), .keys = try bed.fp4(sc, &.{ ci(nb), ch }, ks, .bfloat16), .w = w };
}

/// Groups of 32 vectors (a query row, a key tile) whose codes are all taken, of all groups.
pub fn groupsTaken(sc: *Scope, exps: A) !struct { taken: usize, of: usize } {
    const e = try dz.hostI32(try sc.astype(try sc.reshape(exps, &.{-1}), .int32));
    defer gpa.free(e);
    var taken: usize = 0;
    var of: usize = 0;
    var i: usize = 0;
    while (i < e.len) : (i += 32) {
        of += 1;
        taken += @intFromBool(std.mem.indexOfScalar(i32, e[i..@min(e.len, i + 32)], idx8.refused) == null);
    }
    return .{ .taken = taken, .of = of };
}

pub fn unitParity() !void {
    if (skip()) return error.SkipZigTest;
    mlx.installErrorHandler();
    var bed = try Bed.init();
    defer bed.deinit();
    const m = &bed.m;
    const plain = m.idx_nax_wide_i8_kernel;
    defer m.idx_nax_wide_i8_kernel = plain;
    const unit = try dz.buildIdxUnitKernel();
    defer _ = mlx.mlx_fast_metal_kernel_free(unit);
    const topk = @import("../decode/topk.zig");
    var picks = try topk.Kernels.build();
    defer picks.deinit();
    try topk.probe(gpa, &picks, bed.sc.s);

    for ([_]usize{ 520 * 1024, 928 * 1024 }, [_]usize{ 25, 128 }) |p0, rows| {
        var sc = Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const nb = (p0 + rows) / 2 + 35;
        const in = try inputs(&bed, &sc, .mixed, rows, nb, &rare);
        const kc = try dz.indexCodes(&sc, m, in.keys);
        m.idx_nax_wide_i8_kernel = plain;
        const want = try dz.indexScoresWide(&sc, m, in.q, in.keys, kc, null, null, in.w, ws, p0, 2);
        m.idx_nax_wide_i8_kernel = unit;
        const got = try dz.indexScoresWide(&sc, m, in.q, in.keys, kc, null, want, in.w, ws, p0, 2);
        try std.testing.expectEqual(@as(usize, 0), try wordsDiffer(&sc, want, got));
        const wp = (try topk.selectWideG(&sc, .{}, &picks, want, p0, 2)) orelse return error.Declined;
        const gp = (try topk.selectWideG(&sc, .{}, &picks, got, p0, 2)) orelse return error.Declined;
        try std.testing.expectEqual(@as(usize, 0), try elemsDiffer(&sc, wp, gp));
        // Change just one visible coded key's unit. A scorer always falling back to bf16 misses the plant.
        const exps = try dz.hostI32(try sc.astype(kc.e, .int32));
        defer gpa.free(exps);
        exps[40] += 1;
        const bad = try sc.astype(try sc.ints(exps, &.{ci(nb)}), .int8);
        const moved = try dz.indexScoresWide(&sc, m, in.q, in.keys, .{ .c = kc.c, .e = bad, .n = nb }, null, null, in.w, ws, p0, 2);
        try std.testing.expect(try wordsDiffer(&sc, want, moved) > 0);
    }
    // With either bound removed the folded weight overflows or vanishes although the original score is finite.
    for ([_]i32{ -48, 48 }, [_]i32{ -120, 100 }) |eq, ew| {
        var sc = Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const q = try sc.broadcast(try sc.f(idx8.pow2(eq)), &.{ 25, heads, ch });
        const keys = try sc.broadcast(try sc.astype(try sc.f(idx8.pow2(-eq)), .bfloat16), &.{ 513, ch });
        const w = try sc.broadcast(try sc.astype(try sc.f(idx8.pow2(ew)), .bfloat16), &.{ 25, heads });
        const kc = try dz.indexCodes(&sc, m, keys);
        m.idx_nax_wide_i8_kernel = plain;
        const want = try dz.indexScoresWide(&sc, m, q, keys, kc, null, null, w, 1, 950272, 2);
        m.idx_nax_wide_i8_kernel = unit;
        const got = try dz.indexScoresWide(&sc, m, q, keys, kc, null, null, w, 1, 950272, 2);
        const expected = try sc.broadcast(try sc.f(idx8.pow2(ew + 12)), &.{ 25, 513 });
        try std.testing.expectEqual(@as(usize, 0), try wordsDiffer(&sc, want, expected));
        try std.testing.expectEqual(@as(usize, 0), try wordsDiffer(&sc, want, got));
    }
}

pub fn parity() !void {
    if (skip()) return error.SkipZigTest;
    mlx.installErrorHandler();
    var bed = try Bed.init();
    defer bed.deinit();
    const m = &bed.m;

    const Case = struct { L: usize, nb: usize, p0: usize, ratio: usize };
    const cases = [_]Case{
        .{ .L = 17, .nb = 5, .p0 = 0, .ratio = 2 },
        .{ .L = 23, .nb = 31, .p0 = 1, .ratio = 1 },
        .{ .L = 24, .nb = 32, .p0 = 0, .ratio = 1 },
        .{ .L = 25, .nb = 33, .p0 = 10, .ratio = 2 },
        .{ .L = 70, .nb = 130, .p0 = 37, .ratio = 2 },
        .{ .L = 128, .nb = 4131, .p0 = 8192, .ratio = 2 },
        .{ .L = 256, .nb = 4099, .p0 = 2000, .ratio = 2 },
        // A tensor rank's rows of a span at padded widths: every row seeing every key, and the reach inside the launch.
        .{ .L = 128, .nb = 16416, .p0 = 2 * 16416, .ratio = 2 },
        .{ .L = 128, .nb = 65568, .p0 = 2 * 65536 - 128, .ratio = 2 },
    };
    {
        // The largest sums the route takes: every code 127 or -127, units at both ends of the window.
        var sc = Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const L = 40;
        const nb = 70;
        const qh = try gpa.alloc(f32, L * heads * ch);
        defer gpa.free(qh);
        const kh = try gpa.alloc(f32, nb * ch);
        defer gpa.free(kh);
        for (qh, 0..) |*x, i| x.* = (if ((i / ch) % 3 == 0) @as(f32, -127) else 127) * idx8.pow2(@as(i32, @intCast((i / ch) % 5)) * 24 - idx8.exp_max);
        for (kh, 0..) |*x, i| x.* = (if ((i / ch) % 2 == 0) @as(f32, -127) else 127) * idx8.pow2(idx8.exp_max - @as(i32, @intCast((i / ch) % 4)) * 32);
        const q = try sc.keep(mlx.mlx_array_new_data(qh.ptr, &[_]c_int{ L, heads, ch }, 3, .float32));
        const keys = try sc.astype(try sc.keep(mlx.mlx_array_new_data(kh.ptr, &[_]c_int{ nb, ch }, 2, .float32)), .bfloat16);
        const w = (try inputs(&bed, &sc, .plain, L, nb, &all)).w;
        const kc = try dz.indexCodes(&sc, m, keys);
        const tiles = try groupsTaken(&sc, kc.e);
        try std.testing.expectEqual(tiles.of, tiles.taken);
        const want = try dz.indexScoresWideNax(&sc, m, q, keys, w, ws, 2 * nb, 1);
        try std.testing.expectEqual(@as(usize, 0), try wordsDiffer(&sc, want, try dz.indexScoresWide(&sc, m, q, keys, kc, null, null, w, ws, 2 * nb, 1)));
    }
    {
        // The query coder's cast is MLX's own on rows that bf16 does not hold exactly, and its codes are of that cast.
        var sc = Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        var key = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(key);
        try mlx.check(mlx.mlx_random_key(&key, 71));
        var r = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_normal(&r, &[_]c_int{ 150, heads, ch }, 3, .float32, 0, 1, key, sc.s));
        const q = try sc.keep(r);
        const cast = try sc.astype(q, .bfloat16);
        const got = try dz.queryCodes(&sc, m, q);
        const want = try dz.indexCodes(&sc, m, cast);
        try std.testing.expectEqual(@as(usize, 0), try elemsDiffer(&sc, try sc.view(cast, .uint16), try sc.view(got.x, .uint16)));
        try std.testing.expectEqual(@as(usize, 0), try elemsDiffer(&sc, want.c, got.c));
        try std.testing.expectEqual(@as(usize, 0), try elemsDiffer(&sc, want.e, got.e));
    }
    for (std.enums.values(Input)) |kind| for (cases) |cs| {
        var sc = Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const in = try inputs(&bed, &sc, kind, cs.L, cs.nb, &someGroups);
        const kc = try dz.indexCodes(&sc, m, in.keys);
        const want = try dz.indexScoresWideNax(&sc, m, in.q, in.keys, in.w, ws, cs.p0, cs.ratio);
        const got = try dz.indexScoresWide(&sc, m, in.q, in.keys, kc, null, null, in.w, ws, cs.p0, cs.ratio);
        try std.testing.expectEqual(@as(usize, 0), try wordsDiffer(&sc, want, got));
        // Chained on another launch's scores, which it does not read: the same words.
        try std.testing.expectEqual(@as(usize, 0), try wordsDiffer(&sc, want, try dz.indexScoresWide(&sc, m, in.q, in.keys, kc, null, got, in.w, ws, cs.p0, cs.ratio)));
        const k = @min(512, cs.nb);
        const pw = try dz.hostI32(try dz.topkRows(&sc, m, want, k));
        defer gpa.free(pw);
        const pg = try dz.hostI32(try dz.topkRows(&sc, m, got, k));
        defer gpa.free(pg);
        try std.testing.expectEqualSlices(i32, pw, pg);
        if (kind == .coded and cs.nb == 65568) {
            // A planted control: key 40's unit one binade up. Every row and tile is coded, so the int8 unit reads it
            // and the scores move; a scorer that left the cells to the bf16 arm would not.
            const e = try dz.hostI32(try sc.astype(kc.e, .int32));
            defer gpa.free(e);
            e[40] += 1;
            const e8 = try sc.astype(try sc.keep(mlx.mlx_array_new_data(e.ptr, &[_]c_int{ci(cs.nb)}, 1, .int32)), .int8);
            const moved = try dz.indexScoresWide(&sc, m, in.q, in.keys, .{ .c = kc.c, .e = e8, .n = kc.n }, null, null, in.w, ws, cs.p0, cs.ratio);
            try std.testing.expect(try wordsDiffer(&sc, want, moved) > 0);
        }

        // The GPU coder's bytes are the host's, for the keys and for the queries as the scorer reads them.
        const qb = try sc.astype(in.q, .bfloat16);
        const qc = try dz.indexCodes(&sc, m, qb);
        for ([_]A{ in.keys, qb }, [_]dz.IdxCodes{ kc, qc }) |x, codes| {
            const xh = try dz.hostF32(x);
            defer gpa.free(xh);
            const ch_h = try dz.hostI32(try sc.astype(try sc.reshape(codes.c, &.{-1}), .int32));
            defer gpa.free(ch_h);
            const eh = try dz.hostI32(try sc.astype(try sc.reshape(codes.e, &.{-1}), .int32));
            defer gpa.free(eh);
            for (eh, 0..) |e, v| {
                const host = idx8.encode(xh[v * ch ..][0..ch]);
                try std.testing.expectEqual(@as(i32, host.e), e);
                for (host.c, ch_h[v * ch ..][0..ch]) |a, b| try std.testing.expectEqual(@as(i32, a), b);
            }
        }
        // The query coder makes the same codes from the rows as the scorer is handed them, and the same cast.
        const qq = try dz.queryCodes(&sc, m, in.q);
        try std.testing.expectEqual(@as(usize, 0), try elemsDiffer(&sc, qc.c, qq.c));
        try std.testing.expectEqual(@as(usize, 0), try elemsDiffer(&sc, qc.e, qq.e));
        try std.testing.expectEqual(@as(usize, 0), try elemsDiffer(&sc, try sc.view(qb, .uint16), try sc.view(qq.x, .uint16)));
        // Each kind runs the arm it is for.
        const rows = try groupsTaken(&sc, qc.e);
        const tiles = try groupsTaken(&sc, kc.e);
        switch (kind) {
            .coded => try std.testing.expect(rows.taken == rows.of and tiles.taken == tiles.of),
            .refused, .plain => try std.testing.expect(rows.taken == 0 and tiles.taken == 0),
            .rows, .tiles, .mixed => if (cs.L >= 64 and cs.nb >= 96) {
                const some_rows = rows.taken > 0 and rows.taken < rows.of;
                const some_tiles = tiles.taken > 0 and tiles.taken < tiles.of;
                try std.testing.expect(if (kind == .tiles) rows.taken == rows.of else some_rows);
                try std.testing.expect(if (kind == .rows) tiles.taken == tiles.of else some_tiles);
            },
        }
    };
}

// ── bench ────────────────────────────────────────────────────────────────────────────────────

pub fn bench() !void {
    const spec = env.span(.DSV41_BENCH_IDX_INT8) orelse return error.SkipZigTest;
    if (skip()) return error.SkipZigTest;
    mlx.installErrorHandler();
    var fields = std.mem.splitScalar(u8, spec, ',');
    const max_reps = 31;
    const reps = std.math.clamp(try std.fmt.parseInt(usize, fields.first(), 10), 1, max_reps);
    const gib = if (fields.next()) |f| try std.fmt.parseInt(usize, f, 10) else 16;
    const io = std.Io.Threaded.global_single_threaded.io();
    var bed = try Bed.init();
    defer bed.deinit();
    const m = &bed.m;
    const cap_was = pad_bench.setCap(gib << 30);
    defer {
        _ = pad_bench.setCap(cap_was);
        _ = mlx.mlx_clear_cache();
    }
    const L = dz.SPAN / 2;
    var differ: usize = 0;
    for ([_]usize{ 65536, 262144, 520192 }) |nb| for ([_]Input{ .coded, .rows, .tiles, .mixed, .refused }) |kind| {
        _ = mlx.mlx_clear_cache();
        var sc = Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const in = try inputs(&bed, &sc, kind, L, nb, &rare);
        try dz.evalAll(&.{ in.q, in.keys, in.w });
        // Every row sees every key, as a span deep in a prompt does.
        const p0 = 2 * nb;
        var t0 = std.Io.Timestamp.now(io, .awake);
        const kc = try dz.indexCodes(&sc, m, in.keys);
        try dz.evalAll(&.{ kc.c, kc.e });
        const code_ms = pad_bench.msSince(io, t0);
        var ms: [2][max_reps]f64 = undefined;
        // Rep 0 compiles and warms; the arms alternate.
        for (0..reps + 1) |rep| for ([_]?dz.IdxCodes{ null, kc }, 0..) |codes, arm| {
            var rsc = Scope.init(gpa, sc.s);
            defer rsc.deinit();
            t0 = std.Io.Timestamp.now(io, .awake);
            try dz.evalAll(&.{try dz.indexScoresWide(&rsc, m, in.q, in.keys, codes, null, null, in.w, ws, p0, 2)});
            if (rep > 0) ms[arm][rep - 1] = pad_bench.msSince(io, t0);
        };
        const want = try dz.indexScoresWideNax(&sc, m, in.q, in.keys, in.w, ws, p0, 2);
        const got = try dz.indexScoresWide(&sc, m, in.q, in.keys, kc, null, null, in.w, ws, p0, 2);
        const words = try wordsDiffer(&sc, want, got);
        const picks = try wordsDiffer(&sc, try dz.topkRows(&sc, m, want, 512), try dz.topkRows(&sc, m, got, 512));
        differ += words + picks;
        const rows = try groupsTaken(&sc, (try dz.indexCodes(&sc, m, try sc.astype(in.q, .bfloat16))).e);
        const tiles = try groupsTaken(&sc, kc.e);
        const cells: f64 = @floatFromInt(L * nb);
        const wide = pad_bench.median(ms[0][0..reps]);
        const int8 = pad_bench.median(ms[1][0..reps]);
        std.debug.print("[idx8-bench] cap_gib={d} keys={d} input={s} rows_taken={d}/{d} tiles_taken={d}/{d} wide_ms={d:.3} int8_ms={d:.3} wide_ps_cell={d:.1} int8_ps_cell={d:.1} ratio={d:.3} words_differ={d} picks_differ={d} key_code_ms={d:.2} reps={d}\n", .{ gib, nb, @tagName(kind), rows.taken, rows.of, tiles.taken, tiles.of, wide, int8, wide * 1e9 / cells, int8 * 1e9 / cells, int8 / wide, words, picks, code_ms, reps });
    };
    // Every line is printed first.
    try std.testing.expectEqual(@as(usize, 0), differ);
}

// ── split7 (`dsv41-idx-split7`) ──────────────────────────────────────────────────────────────

/// Block scales for `L` query rows of 32 heads: by `row % 8`, a row is coded (0, 4-7), has one head with a block 2^`up`
/// larger in the low half (1), the high half (2) or both (3); every row with `row % 13 == 5` also has head 10's block
/// 2^10 larger (refused for range). `up` 4 puts a head one binade past the span on most draws, some take or refuse.
fn splitScales(L: usize, up: i32, every: usize) ![]f32 {
    const s = try gpa.alloc(f32, L * heads * 4);
    @memset(s, 1.0);
    for (0..L) |r| {
        const kind = (r / every) % 8;
        const hs: []const usize = switch (kind) {
            1 => &.{3},
            2 => &.{21},
            3 => &.{ 3, 21 },
            else => &.{},
        };
        for (hs) |h| s[4 * (r * heads + h) + (r + h) % 4] = idx8.pow2(up);
        if (r % 13 == 5) s[4 * (r * heads + 10) + 1] = idx8.pow2(10);
    }
    return s;
}

/// The split kernels on a bed, and today's factored scorer and query coder to switch back to.
const SplitArms = struct {
    plain_q: mlx.mlx_fast_metal_kernel,
    unit: mlx.mlx_fast_metal_kernel,
    split: mlx.mlx_fast_metal_kernel,
    plant: mlx.mlx_fast_metal_kernel,
    coder: mlx.mlx_fast_metal_kernel,

    fn init(m: *const dz.Dsv41Model) !SplitArms {
        return .{ .plain_q = m.idx_i8_code_q_kernel.?, .unit = try dz.buildIdxUnitKernel(), .split = try dz.buildIdxSplitKernel(false), .plant = try dz.buildIdxSplitKernel(true), .coder = try dz.buildIdxI8CodeQSplitKernel() };
    }

    /// Back to the bed's own kernels (its deinit frees `plain` and `plain_q`), then frees the arms'.
    fn deinit(a: *SplitArms, m: *dz.Dsv41Model, plain: mlx.mlx_fast_metal_kernel) void {
        m.idx_split7 = false;
        m.idx_i8_code_q_kernel = a.plain_q;
        m.idx_nax_wide_i8_kernel = plain;
        for ([_]mlx.mlx_fast_metal_kernel{ a.unit, a.split, a.plant, a.coder }) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
    }

    const Arm = enum { today, split, plant };

    /// `today` is the factored scorer with today's coder (the switch off).
    fn use(a: *const SplitArms, m: *dz.Dsv41Model, arm: Arm) void {
        m.idx_split7 = arm != .today;
        m.idx_i8_code_q_kernel = if (arm == .today) a.plain_q else a.coder;
        m.idx_nax_wide_i8_kernel = switch (arm) {
            .today => a.unit,
            .split => a.split,
            .plant => a.plant,
        };
    }
};

/// Query rows whose exponent bytes hold a split head in one half only, of all rows.
fn rowsSplitOneHalf(sc: *Scope, exps: A) !usize {
    const e = try dz.hostI32(try sc.astype(try sc.reshape(exps, &.{-1}), .int32));
    defer gpa.free(e);
    var n: usize = 0;
    var i: usize = 0;
    while (i + heads <= e.len) : (i += heads) {
        var lo = false;
        var hi = false;
        var refused = false;
        for (e[i..][0..heads], 0..) |b, h| {
            if (b >= idx8.split_first) {
                if (h < 16) lo = true else hi = true;
            }
            refused = refused or b == idx8.refused;
        }
        n += @intFromBool(!refused and lo != hi);
    }
    return n;
}

pub fn split7Parity() !void {
    if (skip()) return error.SkipZigTest;
    mlx.installErrorHandler();
    var bed = try Bed.init();
    defer bed.deinit();
    const m = &bed.m;
    const plain = m.idx_nax_wide_i8_kernel.?;
    var arms = try SplitArms.init(m);
    defer arms.deinit(m, plain);
    const topk = @import("../decode/topk.zig");
    var picks = try topk.Kernels.build();
    defer picks.deinit();
    try topk.probe(gpa, &picks, bed.sc.s);

    const Case = struct { L: usize, nb: usize, p0: usize };
    const cases = [_]Case{
        .{ .L = 25, .nb = 33, .p0 = 10 },
        .{ .L = 70, .nb = 130, .p0 = 37 },
        .{ .L = 128, .nb = 4131, .p0 = 8192 },
        .{ .L = 128, .nb = 16416, .p0 = 2 * 16416 },
        .{ .L = 128, .nb = 65568, .p0 = 2 * 65536 - 128 },
    };
    var split_rows: usize = 0;
    for (cases) |cs| {
        var sc = Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const qsc = try splitScales(cs.L, 4, 1);
        defer gpa.free(qsc);
        const ksc = try blockScales(cs.nb, 10, &rare);
        defer gpa.free(ksc);
        const q = try bed.fp4(&sc, &.{ ci(cs.L), heads, ch }, qsc, .float32);
        const keys = try bed.fp4(&sc, &.{ ci(cs.nb), ch }, ksc, .bfloat16);
        const w = (try inputs(&bed, &sc, .plain, cs.L, cs.nb, &all)).w;
        const kc = try dz.indexCodes(&sc, m, keys);
        arms.use(m, .today);
        const want = try dz.indexScoresWide(&sc, m, q, keys, kc, null, null, w, ws, cs.p0, 2);
        arms.use(m, .split);
        const qs = try dz.queryCodes(&sc, m, q);
        try std.testing.expect(qs.lo.ctx != null);
        const got = try dz.indexScoresWide(&sc, m, q, keys, kc, qs, null, w, ws, cs.p0, 2);
        try std.testing.expectEqual(@as(usize, 0), try wordsDiffer(&sc, want, got));
        const k = @min(512, cs.nb);
        if (cs.L == 128 and cs.nb >= 16416) {
            const wp = (try topk.selectWideG(&sc, .{}, &picks, want, cs.p0, 2)) orelse return error.Declined;
            const gp = (try topk.selectWideG(&sc, .{}, &picks, got, cs.p0, 2)) orelse return error.Declined;
            try std.testing.expectEqual(@as(usize, 0), try elemsDiffer(&sc, wp, gp));
        } else {
            const pw = try dz.hostI32(try dz.topkRows(&sc, m, want, k));
            defer gpa.free(pw);
            const pg = try dz.hostI32(try dz.topkRows(&sc, m, got, k));
            defer gpa.free(pg);
            try std.testing.expectEqualSlices(i32, pw, pg);
        }
        // The split coder's bytes are the host's: split vectors as `encodeSplit`, the rest as `encode`, `qlo` 0.
        const qb = try dz.hostF32(qs.x);
        defer gpa.free(qb);
        const c_h = try dz.hostI32(try sc.astype(try sc.reshape(qs.c, &.{-1}), .int32));
        defer gpa.free(c_h);
        const l_h = try dz.hostI32(try sc.astype(try sc.reshape(qs.lo, &.{-1}), .int32));
        defer gpa.free(l_h);
        const e_h = try dz.hostI32(try sc.astype(try sc.reshape(qs.e, &.{-1}), .int32));
        defer gpa.free(e_h);
        for (e_h, 0..) |e, v| {
            const x = qb[v * ch ..][0..ch];
            if (idx8.encodeSplit(x)) |sp| {
                try std.testing.expectEqual(@as(i32, sp.byte), e);
                for (sp.hi, sp.lo, c_h[v * ch ..][0..ch], l_h[v * ch ..][0..ch]) |a, b, ga, gb| {
                    try std.testing.expectEqual(@as(i32, a), ga);
                    try std.testing.expectEqual(@as(i32, b), gb);
                }
            } else {
                const host = idx8.encode(x);
                try std.testing.expectEqual(@as(i32, host.e), e);
                for (host.c, c_h[v * ch ..][0..ch], l_h[v * ch ..][0..ch]) |a, ga, gb| {
                    try std.testing.expectEqual(@as(i32, a), ga);
                    try std.testing.expectEqual(@as(i32, 0), gb);
                }
            }
        }
        const n_split = try rowsSplitOneHalf(&sc, qs.e);
        split_rows += n_split;
        // A planted control: a row's 16-row call lands on the other half. Rows that run it change their words.
        if (n_split > 0) {
            arms.use(m, .plant);
            const moved = try dz.indexScoresWide(&sc, m, q, keys, kc, qs, null, w, ws, cs.p0, 2);
            try std.testing.expect(try wordsDiffer(&sc, want, moved) > 0);
        }
        arms.use(m, .today);
        std.debug.print("[split7] L={d} keys={d} rows split in one half {d}, words and picks equal\n", .{ cs.L, cs.nb, n_split });
    }
    try std.testing.expect(split_rows > 20);
}

/// `DSV41_BENCH_IDX_SPLIT7` = reps: a rank's 128 rows of a span over 262k and 491k keys, today's factored scorer against
/// the split one, on coded rows only (the split build's cost where it takes nothing) and on rows with one split head
/// in one of eight (`splitScales`, every row kind in runs of 4): ms and ps a cell, words that differ.
pub fn split7Bench() !void {
    const spec = env.span(.DSV41_BENCH_IDX_SPLIT7) orelse return error.SkipZigTest;
    if (skip()) return error.SkipZigTest;
    mlx.installErrorHandler();
    const max_reps = 31;
    const reps = std.math.clamp(try std.fmt.parseInt(usize, spec, 10), 1, max_reps);
    const io = std.Io.Threaded.global_single_threaded.io();
    var bed = try Bed.init();
    defer bed.deinit();
    const m = &bed.m;
    const plain = m.idx_nax_wide_i8_kernel.?;
    var arms = try SplitArms.init(m);
    defer arms.deinit(m, plain);
    const cap_was = pad_bench.setCap(16 << 30);
    defer {
        _ = pad_bench.setCap(cap_was);
        _ = mlx.mlx_clear_cache();
    }
    const L = dz.SPAN / 2;
    var differ: usize = 0;
    for ([_]usize{ 262144, 491520 }) |nb| for ([_]bool{ false, true }) |with_split| {
        _ = mlx.mlx_clear_cache();
        var sc = Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const qsc = try splitScales(L, if (with_split) 4 else 0, 4);
        defer gpa.free(qsc);
        if (!with_split) @memset(qsc, 1.0);
        const ksc = try blockScales(nb, 10, &rare);
        defer gpa.free(ksc);
        const q = try bed.fp4(&sc, &.{ ci(L), heads, ch }, qsc, .float32);
        const keys = try bed.fp4(&sc, &.{ ci(nb), ch }, ksc, .bfloat16);
        const w = (try inputs(&bed, &sc, .plain, L, nb, &all)).w;
        const kc = try dz.indexCodes(&sc, m, keys);
        try dz.evalAll(&.{ q, keys, w, kc.c, kc.e });
        const p0 = 2 * nb;
        var codes: [2]dz.IdxCodes = undefined;
        for ([_]SplitArms.Arm{ .today, .split }, &codes) |arm, *c| {
            arms.use(m, arm);
            c.* = try dz.queryCodes(&sc, m, q);
            try dz.evalAll(&.{ c.c, c.e });
        }
        var ms: [2][max_reps]f64 = undefined;
        for (0..reps + 1) |rep| for ([_]SplitArms.Arm{ .today, .split }, 0..) |arm, i| {
            arms.use(m, arm);
            var rsc = Scope.init(gpa, sc.s);
            defer rsc.deinit();
            const t0 = std.Io.Timestamp.now(io, .awake);
            try dz.evalAll(&.{try dz.indexScoresWide(&rsc, m, q, keys, kc, codes[i], null, w, ws, p0, 2)});
            if (rep > 0) ms[i][rep - 1] = pad_bench.msSince(io, t0);
        };
        arms.use(m, .today);
        const want = try dz.indexScoresWide(&sc, m, q, keys, kc, codes[0], null, w, ws, p0, 2);
        arms.use(m, .split);
        const got = try dz.indexScoresWide(&sc, m, q, keys, kc, codes[1], null, w, ws, p0, 2);
        arms.use(m, .today);
        const words = try wordsDiffer(&sc, want, got);
        differ += words;
        const rows_today = try groupsTaken(&sc, codes[0].e);
        const split_rows = try rowsSplitOneHalf(&sc, codes[1].e);
        const cells: f64 = @floatFromInt(L * nb);
        const t = pad_bench.median(ms[0][0..reps]);
        const s = pad_bench.median(ms[1][0..reps]);
        std.debug.print("[split7-bench] keys={d} input={s} rows_taken_today={d}/{d} rows_split={d} today_ms={d:.3} split_ms={d:.3} today_ps_cell={d:.2} split_ps_cell={d:.2} ratio={d:.4} words_differ={d} reps={d}\n", .{ nb, if (with_split) "split" else "coded", rows_today.taken, rows_today.of, split_rows, t, s, t * 1e9 / cells, s * 1e9 / cells, s / t, words, reps });
    };
    try std.testing.expectEqual(@as(usize, 0), differ);
}
