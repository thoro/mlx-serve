//! The int8 index scorer's kernels in the kernel contract (idx_int8.zig has the arithmetic and its host proof): the
//! coder and the query coder, exact against `idx8.encode`, and the scorer, bit-equal to the wide NAX scorer.
const std = @import("std");
const dz = @import("../deepseek_v41.zig");
const mlx = @import("../../../mlx/ffi.zig");
const device = @import("../../../mlx/device.zig");
const kit = @import("../../deepseek_v4/contract_kit.zig");
const kc = @import("../../../sdk/testing/kernel_contract/root.zig");
const base = @import("../contract.zig");
const idx8 = @import("idx_int8.zig");
const Shape = kit.Shape;

const ch = idx8.channels;
const heads = idx8.heads;
const refused: f64 = @floatFromInt(idx8.refused);

fn ci(v: usize) c_int {
    return @intCast(v);
}

/// `x`'s vectors as the kernels read them (rounded to bf16) through `idx8.encode`: their codes and exponents.
fn encodeInto(x: []const f64, codes: []f64, exps: []f64, balance: idx8.Balance, query: bool) void {
    var v: [ch]f32 = undefined;
    for (exps, 0..) |*e, i| {
        for (&v, x[i * ch ..][0..ch]) |*d, s| d.* = @floatCast(kc.host.rt(.bfloat16, s));
        const c = idx8.encodeBalanced(&v, balance, query);
        e.* = @floatFromInt(c.e);
        for (codes[i * ch ..][0..ch], c.c) |*d, s| d.* = @floatFromInt(s);
    }
}

// ── the coders: a simdgroup a vector, its int8 codes and unit exponent ──

/// kernels/idx_i8_code.metal over `rows * n` vectors (a layer's keys: n 1; a launch's query rows: n 32 heads). With
/// `cast` it is the query coder, which also writes the vectors as bf16 (kernels/idx_i8_code_xb.metal).
const Code = struct {
    pub const Params = struct { dt: mlx.mlx_dtype = .bfloat16, cast: bool = false, balance: idx8.Balance = .off };

    fn vectors(s: Shape) usize {
        return s.rows * s.n;
    }

    pub fn geometry(p: Params, s: Shape) ?kit.metal.Geometry {
        if (s.rows == 0 or s.n == 0 or s.k != ch) return null;
        const n = vectors(s);
        var g = kit.metal.Geometry{ .grid = .{ ci(n * 32), 1, 1 }, .tg = .{ ci(@min(n * 32, 256)), 1, 1 } };
        // As the wrapper shapes them: the codes like the vectors, an exponent a vector.
        const keys = [_]c_int{ ci(s.rows), ch };
        const rows = [_]c_int{ ci(s.rows), ci(s.n), ch };
        const like: []const c_int = if (s.n == 1) &keys else &rows;
        g.out(like, .int8);
        g.out(like[0 .. like.len - 1], .int8);
        if (p.cast) g.out(like, .bfloat16);
        g.int("NZ", idx8.min_nonzero);
        g.int("SPAN", idx8.span_max);
        g.int("EMAX", idx8.exp_max);
        g.int("BALANCE", @backingInt(p.balance));
        g.flag("QUERY", p.cast);
        return g;
    }

    /// Of every eight vectors one is refused for its range, one for its nonzero count or taken at the least count,
    /// one for its unit, and (an f32 input) one holds values bf16 does not. The rest are taken, at any unit.
    pub fn fill(k: anytype, f: kit.Fill, rng: std.Random) !void {
        const s = k.shape;
        const n = vectors(s);
        const x = try k.add(k.p.dt, if (s.n == 1) &.{ s.rows, ch } else &.{ s.rows, s.n, ch });
        for (0..n) |i| {
            const v = x[i * ch ..][0..ch];
            const e = rng.intRangeAtMost(i32, -idx8.exp_max, idx8.exp_max);
            switch (i % 8) {
                4 => if (k.p.dt == .float32) kit.uniform(rng, v, -2, 2) else idx8.drawVector(rng, v, 0, false),
                5 => idx8.drawVector(rng, v, e, true),
                6 => {
                    const keep = [_]usize{ idx8.min_nonzero + 1, idx8.min_nonzero, 0 };
                    idx8.drawVector(rng, v, e, false);
                    @memset(v[keep[i % 3]..], 0);
                },
                7 => idx8.drawVector(rng, v, (if (e < 0) @as(i32, -1) else 1) * (idx8.exp_max + rng.intRangeAtMost(i32, 1, 6)), false),
                else => idx8.drawVector(rng, v, e, false),
            }
        }
        if (f == .nonfinite) kit.plantRows(x, n, ch);
    }

    pub fn count(p: Params, s: Shape) usize {
        return vectors(s) * (ch + 1 + if (p.cast) @as(usize, ch) else 0);
    }

    /// The codes, the exponents, then (the query coder) the vectors rounded to bf16.
    pub fn compute(k: anytype, out: []f64, _: []f64, _: kit.Sum) !void {
        const n = vectors(k.shape);
        encodeInto(k.in(0), out[0 .. n * ch], out[n * ch ..][0..n], k.p.balance, k.p.cast);
        if (k.p.cast) for (out[n * (ch + 1) ..], k.in(0)) |*d, v| {
            d.* = kc.host.rt(.bfloat16, v);
        };
    }

    /// Exact at every gate: each byte is the host encoder's, each bf16 value the input's rounding (a NaN stays a NaN).
    pub fn check(k: anytype, _: kit.spec.Gate) !?[]const u8 {
        const n = vectors(k.shape);
        const want = try k.scratch().alloc(f64, count(k.p, k.shape));
        defer k.scratch().free(want);
        try compute(k, want, &.{}, .{});
        const got = k.rig.outputBytes();
        for (want[0 .. n * (ch + 1)], 0..) |w, i| {
            const g = kit.spec.read(.i8, got, i);
            if (g != w) return try std.fmt.bufPrint(&k.msg, "{s} {d} is {d} where the host encoder gives {d}", .{ if (i < n * ch) "code" else "exponent", if (i < n * ch) i else i - n * ch, g, w });
        }
        for (want[n * (ch + 1) ..], 0..) |w, i| {
            const g = kit.spec.read(.bf16, got[n * (ch + 1) ..], i);
            if (g != w and !(std.math.isNan(g) and std.math.isNan(w))) return try std.fmt.bufPrint(&k.msg, "bf16 value {d} is {e} where the input rounds to {e}", .{ i, g, w });
        }
        return null;
    }
};

// ── the scorer: the wide NAX scorer with its coded rows and key tiles on the int8 unit ──

/// kernels/idx_nax_wide_i8.metal: the wide scorer's inputs, then the codes and exponents of q and of the keys, and the
/// scores of a launch before, which it does not read.
const Score = struct {
    pub const Params = struct { ih: usize = heads, pairs: bool = false, maxima: bool = false };

    pub fn geometry(p: Params, s: Shape) ?kit.metal.Geometry {
        var g = base.IdxNaxWide.geometry(.{ .ih = p.ih }, s) orelse return null;
        if (p.pairs) {
            if (s.n % 32 != 0) return null;
            if (p.maxima) g.out(&.{ ci(s.rows), ci(s.n / 8) }, .float32);
            const grid = idx8.pairGrid(s.rows, @intCast(g.grid[0]));
            g.grid = .{ ci(grid.gx), ci(grid.gy), 1 };
        }
        return g;
    }

    pub fn count(p: Params, s: Shape) usize {
        const n = s.rows * s.n;
        return if (p.maxima) n + n / 8 else n;
    }

    pub fn compute(k: anytype, out: []f64, mag: []f64, sum: kit.Sum) !void {
        const n = k.shape.rows * k.shape.n;
        try base.idxCompute(k, out[0..n], mag[0..n], sum);
        for (out[n..], mag[n..], 0..) |*peak, *m, i| {
            const b = i * 8;
            peak.* = -std.math.inf(f64);
            m.* = 0;
            for (out[b..][0..8], mag[b..][0..8]) |x, y| {
                peak.* = @max(peak.*, x);
                m.* = @max(m.*, y);
            }
        }
    }

    /// A row in five has a head the coder refuses and a key in 131 is refused, so both units run and a threadgroup
    /// meets both kinds of row. The stress rows and keys are whole numbers under 128 in every channel, which the
    /// coder takes: the int8 unit runs gate 4's sums.
    pub fn fill(k: anytype, f: kit.Fill, rng: std.Random) !void {
        const L = k.shape.rows;
        const nb = k.shape.n;
        const q = try k.add(.bfloat16, &.{ L, heads, ch });
        const keys = try k.add(.bfloat16, &.{ nb, ch });
        const w = try k.add(base.act, &.{ L, heads });
        const meta = try k.add(.int32, &.{3});
        const wsc = try k.add(.float32, &.{1});
        const q8 = try k.add(.int8, &.{ L, heads, ch });
        const qe = try k.add(.int8, &.{ L, heads });
        const k8 = try k.add(.int8, &.{ nb, ch });
        const ke = try k.add(.int8, &.{nb});
        // Eight zeros, as the wrapper binds for a launch that waits for none.
        _ = try k.add(.float32, &.{8});
        kit.uniform(rng, w, -1, 1);
        // Every query sees most keys; the last few are past the latest ones' reach.
        meta[1] = 1;
        meta[0] = @floatFromInt(nb -| L -| 3);
        meta[2] = @floatFromInt(dz.idxNaxWideGeom(L, nb).it);
        wsc[0] = 1 / @sqrt(@as(f64, @floatFromInt(ch * heads)));
        switch (f) {
            .random, .nonfinite => {
                for (0..L * heads) |v| {
                    const l = v / heads;
                    idx8.drawVector(rng, q[v * ch ..][0..ch], rng.intRangeAtMost(i32, -3, 3), l % 5 == 2 and v % heads == l % heads);
                }
                for (0..nb) |n| idx8.drawVector(rng, keys[n * ch ..][0..ch], rng.intRangeAtMost(i32, -3, 3), n % 131 == 7);
                if (f == .nonfinite) kit.plantRows(keys, nb, ch);
            },
            .stress => {
                @memset(w, 1);
                wsc[0] = 1;
                const xs = try k.scratch().alloc(f64, ch);
                defer k.scratch().free(xs);
                // Mirrored as `stressDot` makes them, in every head; keys negated so relu passes the small total.
                try base.stressDot(rng, xs, keys, nb, ch, 126, 127, k.scratch());
                for (keys) |*v| v.* = -v.*;
                for (0..L * heads) |v| @memcpy(q[v * ch ..][0..ch], xs);
            },
        }
        encodeInto(q, q8, qe, .off, true);
        encodeInto(keys, k8, ke, .off, false);
    }

    /// Compare each pipeline with the scorer it replaces on the same inputs.
    pub fn replaced(k: anytype) ![]const u8 {
        var wide = kit.metal.Rig.init(k.scratch());
        defer wide.deinit();
        const previous = if (k.launch == &max_l) &pair_l else if (k.launch == &pair_l) &direct_l else if (k.launch == &unit_l) &score_l else if (k.launch == &direct_l) &unit_l else &base.idx_nax_wide_l;
        try wide.launch(previous, geometry(.{ .pairs = previous == &pair_l }, k.shape).?, k.args[0..previous.inputs.len]);
        const bytes = wide.outputBytes();
        const a = k.arena.allocator();
        if (!k.p.maxima) return a.dupe(u8, bytes);
        const result = try a.alloc(u8, bytes.len + bytes.len / 8);
        @memcpy(result[0..bytes.len], bytes);
        const peaks = std.mem.bytesAsSlice(u32, result[bytes.len..]);
        const scores = std.mem.bytesAsSlice(u32, bytes);
        for (peaks, 0..) |*peak, i| {
            var best: u32 = 0;
            for (scores[i * 8 ..][0..8]) |u| {
                const key = if (u >> 31 == 1) ~u else u | 0x80000000;
                if (key >= best) {
                    best = key;
                    peak.* = u;
                }
            }
        }
        return result;
    }
};

fn codeBytes(s: Shape) usize {
    return s.rows * s.n * (ch + 1);
}

fn castValues(s: Shape) usize {
    return s.rows * s.n * ch;
}

// A pair's load builds the three on NAX only, so no M1/M2 limit is recorded.
const code_l = kit.metal.Launch{ .name = "dsv41_index_i8_code", .inputs = &.{"x"}, .outputs = &.{ "codes", "exps" }, .source = dz.IDX_I8_CODE_SOURCE, .tg_bytes = 0, .offline = false, .min_gen = 17 };
const code_q_l = kit.metal.Launch{ .name = "dsv41_index_i8_code_q", .inputs = &.{"x"}, .outputs = &.{ "codes", "exps", "xb" }, .source = dz.IDX_I8_CODE_Q_SOURCE, .tg_bytes = 0, .offline = false, .min_gen = 17 };
/// Threadgroup arrays: two key tiles as bf16 and as int8, the rows' kinds (8 words), the block's order, its counts.
const score_l = kit.metal.Launch{ .name = "dsv41_index_nax_wide_i8", .inputs = &dz.IDX_I8_INS, .outputs = &.{"scores"}, .source = dz.IDX_NAX_WIDE_I8_SOURCE, .header = @import("../decode/attn.zig").HEADER, .tg_bytes = 2 * 32 * ch * (2 + 1) + 4 * 8 + idx8.block_rows + 4 * 16, .offline = false, .min_gen = 17 };

const unit_l = unit: {
    var l = score_l;
    l.name = "dsv41_index_nax_wide_i8_unit";
    l.header = dz.IDX_UNIT_HEADER;
    break :unit l;
};

/// `dsv41-idx-keys-direct`: the factored scorer reading its key tiles where they lie, at key counts in whole tiles.
const direct_l = direct: {
    var l = unit_l;
    l.name = "dsv41_index_nax_wide_i8_direct";
    l.header = dz.IDX_DIRECT_HEADER;
    break :direct l;
};

const pair_l = pairs: {
    var l = direct_l;
    l.name = "dsv41_index_nax_wide_i8_pairs";
    l.header = dz.IDX_PAIR_HEADER;
    l.tg_bytes = 0;
    break :pairs l;
};

const max_l = maxima: {
    var l = pair_l;
    l.name = "dsv41_index_nax_wide_i8_max";
    l.header = dz.IDX_BLOCK_MAX_HEADER;
    l.outputs = &.{ "scores", "peaks" };
    break :maxima l;
};

const refused_rule: kit.spec.Nan = .{ .stated = "a vector holding a NaN or an infinity is refused (exponent -128, codes 0); its bf16 copy keeps the value" };

pub fn register(set: *kc.Set) !void {
    try kit.add(set, Score, &max_l, .{ .pairs = true, .maxima = true }, .{
        .name = "dsv41 idx block max (scores and maximum per eight keys)",
        .accum = .f32,
        .depth = base.depthIdx,
        .out = .f32,
        .replaces = "dsv41 idx row pairs (wide indexer, two rows per simdgroup)",
        .tiles = .{ .{ .size = 16, .step = 1, .min = 1 }, .{ .size = 64, .step = 32, .min = 32 }, .{} },
        .served = &.{ .{ .rows = 15, .n = 320, .k = ch }, .{ .rows = 16, .n = 256, .k = ch }, .{ .rows = 17, .n = 64, .k = ch }, .{ .rows = 128, .n = 224, .k = ch }, .{ .rows = 145, .n = 96, .k = ch } },
        .nax = true,
    });
    try kit.add(set, Score, &pair_l, .{ .pairs = true }, .{
        .name = "dsv41 idx row pairs (wide indexer, two rows per simdgroup)",
        .accum = .f32,
        .depth = base.depthIdx,
        .out = .f32,
        .replaces = "dsv41 idx keys direct (wide indexer, key tiles read where they lie)",
        .tiles = .{ .{ .size = 16, .step = 1, .min = 1 }, .{ .size = 64, .step = 32, .min = 32 }, .{} },
        .served = &.{ .{ .rows = 15, .n = 320, .k = ch }, .{ .rows = 16, .n = 256, .k = ch }, .{ .rows = 17, .n = 64, .k = ch }, .{ .rows = 128, .n = 224, .k = ch }, .{ .rows = 145, .n = 96, .k = ch } },
        .nax = true,
    });
    try kit.add(set, Score, &direct_l, .{}, .{
        .name = "dsv41 idx keys direct (wide indexer, key tiles read where they lie)",
        .accum = .f32,
        .depth = base.depthIdx,
        .out = .f32,
        .replaces = "dsv41 idx unit scale (wide indexer, bounded head sum)",
        // Key counts in whole tiles only (the wrapper takes the staged scorer for the rest).
        .tiles = .{ .{ .size = 24, .step = 1, .min = 1 }, .{ .size = 64, .step = 32, .min = 32 }, .{} },
        .served = &.{ .{ .rows = 17, .n = 320, .k = ch }, .{ .rows = 24, .n = 256, .k = ch }, .{ .rows = 25, .n = 64, .k = ch }, .{ .rows = 128, .n = 224, .k = ch }, .{ .rows = 145, .n = 96, .k = ch } },
        .nax = true,
    });
    inline for (std.enums.values(idx8.Balance)) |balance| {
        const suffix = if (balance == .off) "" else " " ++ @tagName(balance);
        try kit.add(set, Code, &code_l, .{ .balance = balance }, .{
            .name = "dsv41 idx_i8_code (index keys to int8 codes)" ++ suffix,
            .accum = .none,
            .depth = base.depthOne,
            .out = .i8,
            .nan = refused_rule,
            // A threadgroup codes eight vectors.
            .tiles = .{ .{ .size = 8, .step = 1, .min = 1 }, .{}, .{} },
            .served = &.{ .{ .rows = 300, .n = 1, .k = ch }, .{ .rows = 4131, .n = 1, .k = ch } },
            .nax = true,
        });
        try kit.add(set, Code, &code_q_l, .{ .balance = balance, .dt = .float32, .cast = true }, .{
            .name = "dsv41 idx_i8_code_q (a launch's query rows to int8 codes and bf16)" ++ suffix,
            .accum = .none,
            .depth = base.depthOne,
            .out = .i8,
            .outs = &.{ .{ .elem = .i8, .count = codeBytes }, .{ .elem = .bf16, .count = castValues } },
            .nan = refused_rule,
            .served = &.{ .{ .rows = 128, .n = heads, .k = ch }, .{ .rows = 17, .n = heads, .k = ch }, .{ .rows = 1, .n = heads, .k = ch } },
            .nax = true,
        });
    }
    for ([_]*const kit.metal.Launch{ &score_l, &unit_l }) |launch| try kit.add(set, Score, launch, .{}, .{
        .name = if (launch == &score_l) "dsv41 idx_nax_wide_i8 (wide indexer, int8 where coded)" else "dsv41 idx unit scale (wide indexer, bounded head sum)",
        .accum = .f32,
        .depth = base.depthIdx,
        .out = .f32,
        .replaces = if (launch == &score_l) "dsv41 idx_nax_wide (wide indexer, NAX 32x32x128)" else "dsv41 idx_nax_wide_i8 (wide indexer, int8 where coded)",
        .tiles = .{ .{ .size = 24, .step = 1, .min = 1 }, .{ .size = 32, .step = 1, .min = 1 }, .{} },
        // The wide scorer's shapes, a launch's 128 rows, then rows at and past an order block of 144.
        .served = &.{ .{ .rows = 17, .n = 300, .k = ch }, .{ .rows = 24, .n = 256, .k = ch }, .{ .rows = 25, .n = 33, .k = ch }, .{ .rows = 48, .n = 200, .k = ch }, .{ .rows = 128, .n = 200, .k = ch }, .{ .rows = 144, .n = 40, .k = ch }, .{ .rows = 145, .n = 96, .k = ch }, .{ .rows = 290, .n = 70, .k = ch } },
        .nax = true,
    });
}

// ── tests ──

/// `c`'s inputs for `shape` with no device: `D.fill`, then each rounded to its type as `prepare` rounds it.
fn filled(comptime D: type, c: *kit.Case(D), shape: Shape, f: kit.Fill) !void {
    var prng = std.Random.DefaultPrng.init(11);
    c.shape = shape;
    c.n_in = 0;
    try D.fill(c, f, prng.random());
    for (c.ins[0..c.n_in]) |x| for (x.v) |*v| {
        v.* = kc.host.rt(x.dt, v.*);
    };
}

/// How many of `exps`'s groups of `per` vectors (a row's heads, a key tile) hold no refused one.
fn codedGroups(exps: []const f64, per: usize) usize {
    var n: usize = 0;
    var i: usize = 0;
    while (i < exps.len) : (i += per) n += @intFromBool(std.mem.indexOfScalar(f64, exps[i..@min(exps.len, i + per)], refused) == null);
    return n;
}

test "dsv41 idx int8 contract inputs: the scorer's rows and key tiles are of both kinds, its stress ones all coded" {
    var c = kit.Case(Score).init(std.testing.allocator, &score_l, .{});
    defer c.deinit();
    const shape: Shape = .{ .rows = 17, .n = 300, .k = ch };
    const tiles = (shape.n + 31) / 32;
    try filled(Score, &c, shape, .random);
    const rows8 = codedGroups(c.in(6), heads);
    const tiles8 = codedGroups(c.in(8), 32);
    try std.testing.expect(rows8 > 0 and rows8 < shape.rows and tiles8 > 0 and tiles8 < tiles);
    try filled(Score, &c, shape, .stress);
    try std.testing.expectEqual(shape.rows, codedGroups(c.in(6), heads));
    try std.testing.expectEqual(tiles, codedGroups(c.in(8), 32));
}

test "dsv41 idx int8 contract inputs: the coders meet taken vectors and every reason to refuse one" {
    var c = kit.Case(Code).init(std.testing.allocator, &code_q_l, .{ .dt = .float32, .cast = true });
    defer c.deinit();
    const shape: Shape = .{ .rows = 8, .n = heads, .k = ch };
    try filled(Code, &c, shape, .nonfinite);
    var why: [std.enums.values(idx8.Why).len]usize = @splat(0);
    var v: [ch]f32 = undefined;
    for (0..shape.rows * shape.n) |i| {
        for (&v, c.in(0)[i * ch ..][0..ch]) |*d, s| d.* = @floatCast(kc.host.rt(.bfloat16, s));
        why[@backingInt(idx8.encode(&v).why)] += 1;
    }
    for (why) |n| try std.testing.expect(n > 0);
}

test "kernel contract dsv41 idx int8: each declared launch is the shipped wrapper's, and a wrong unit moves the scores" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var m: dz.Dsv41Model = undefined;
    m.idx_nax_wide_kernel = try dz.buildIdxNaxWideKernel();
    defer _ = mlx.mlx_fast_metal_kernel_free(m.idx_nax_wide_kernel.?);
    m.idx_nax_wide_i8_kernel = try dz.buildIdxNaxWideI8Kernel();
    m.idx_direct_kernel = null;
    m.idx_direct_mode = .direct;
    defer _ = mlx.mlx_fast_metal_kernel_free(m.idx_nax_wide_i8_kernel.?);
    m.idx_i8_code_kernel = try dz.buildIdxI8CodeKernel();
    defer _ = mlx.mlx_fast_metal_kernel_free(m.idx_i8_code_kernel.?);
    m.idx_i8_code_q_kernel = try dz.buildIdxI8CodeQKernel();
    defer _ = mlx.mlx_fast_metal_kernel_free(m.idx_i8_code_q_kernel.?);
    var sc = dz.Scope.init(a, mlx.gpuStream());
    defer sc.deinit();
    for (std.enums.values(idx8.Balance)) |balance| {
        var c = kit.Case(Code).init(a, &code_l, .{ .balance = balance });
        defer c.deinit();
        try std.testing.expect(try c.prepare(.{ .rows = 300, .n = 1, .k = ch }, .random, 7));
        try c.run();
        const mine = try a.dupe(u8, c.outBytes());
        defer a.free(mine);
        const theirs = try dz.codeVectors(&sc, &m, c.args[0], false, balance);
        try std.testing.expectEqualSlices(u8, try c.rig.bytesOf(&.{ theirs.c, theirs.e }), mine);
    }
    for (std.enums.values(idx8.Balance)) |balance| {
        var c = kit.Case(Code).init(a, &code_q_l, .{ .balance = balance, .dt = .float32, .cast = true });
        defer c.deinit();
        try std.testing.expect(try c.prepare(.{ .rows = 17, .n = heads, .k = ch }, .random, 7));
        try c.run();
        const mine = try a.dupe(u8, c.outBytes());
        defer a.free(mine);
        const theirs = try dz.codeVectors(&sc, &m, c.args[0], true, balance);
        try std.testing.expectEqualSlices(u8, try c.rig.bytesOf(&.{ theirs.c, theirs.e, theirs.x }), mine);
    }
    {
        const shape: Shape = .{ .rows = 25, .n = 200, .k = ch };
        var c = kit.Case(Score).init(a, &score_l, .{});
        defer c.deinit();
        try std.testing.expect(try c.prepare(shape, .random, 7));
        try c.run();
        const mine = try a.dupe(u8, c.outBytes());
        defer a.free(mine);
        const keys8: dz.IdxCodes = .{ .c = c.args[7], .e = c.args[8], .n = shape.n };
        const q8: dz.IdxCodes = .{ .c = c.args[5], .e = c.args[6], .n = shape.rows * heads, .x = c.args[0] };
        const theirs = try dz.indexScoresWide(&sc, &m, c.args[0], c.args[1], keys8, q8, null, c.args[2], @floatCast(c.in(4)[0]), @intFromFloat(c.in(3)[0]), @intFromFloat(c.in(3)[1]));
        try std.testing.expectEqualSlices(u8, try c.rig.bytesOf(&.{theirs}), mine);
        const unit = try dz.buildIdxUnitKernel();
        defer _ = mlx.mlx_fast_metal_kernel_free(unit);
        const plain = m.idx_nax_wide_i8_kernel;
        m.idx_nax_wide_i8_kernel = unit;
        defer m.idx_nax_wide_i8_kernel = plain;
        const factored = try dz.indexScoresWide(&sc, &m, c.args[0], c.args[1], keys8, q8, null, c.args[2], @floatCast(c.in(4)[0]), @intFromFloat(c.in(3)[0]), @intFromFloat(c.in(3)[1]));
        try c.rig.launch(&unit_l, Score.geometry(.{}, shape).?, c.args[0..c.n_in]);
        try std.testing.expectEqualSlices(u8, mine, c.rig.outputBytes());
        try std.testing.expectEqualSlices(u8, mine, try c.rig.bytesOf(&.{factored}));
        {
            // The direct build through the wrapper at a whole-tile key count: the declared launch's bytes, and the
            // staged factored scorer's.
            const wshape: Shape = .{ .rows = 25, .n = 224, .k = ch };
            var d = kit.Case(Score).init(a, &direct_l, .{});
            defer d.deinit();
            try std.testing.expect(try d.prepare(wshape, .random, 9));
            try d.run();
            const direct_bytes = try a.dupe(u8, d.outBytes());
            defer a.free(direct_bytes);
            try d.rig.launch(&unit_l, Score.geometry(.{}, wshape).?, d.args[0..d.n_in]);
            try std.testing.expectEqualSlices(u8, direct_bytes, d.rig.outputBytes());
            const dk8: dz.IdxCodes = .{ .c = d.args[7], .e = d.args[8], .n = wshape.n };
            const dq8: dz.IdxCodes = .{ .c = d.args[5], .e = d.args[6], .n = wshape.rows * heads, .x = d.args[0] };
            for ([_]bool{ false, true }) |pairs| {
                const kd = if (pairs) try dz.buildIdxPairKernel() else try dz.buildIdxDirectKernel();
                defer _ = mlx.mlx_fast_metal_kernel_free(kd);
                m.idx_direct_kernel = kd;
                defer m.idx_direct_kernel = null;
                m.idx_direct_mode = if (pairs) .pairs else .direct;
                defer m.idx_direct_mode = .direct;
                if (pairs) {
                    try d.rig.launch(&pair_l, Score.geometry(.{ .pairs = true }, wshape).?, d.args[0..d.n_in]);
                    try std.testing.expectEqualSlices(u8, direct_bytes, d.rig.outputBytes());
                }
                const via = try dz.indexScoresWide(&sc, &m, d.args[0], d.args[1], dk8, dq8, null, d.args[2], @floatCast(d.in(4)[0]), @intFromFloat(d.in(3)[0]), @intFromFloat(d.in(3)[1]));
                try std.testing.expectEqualSlices(u8, direct_bytes, try d.rig.bytesOf(&.{via}));
            }
        }
        // A planted fault: key 40's unit doubled. Row 0 is coded and sees the key, whose tile is coded, so the int8
        // unit reads the unit and the scores change; a scorer that left the cell to bf16 would not.
        try std.testing.expectEqual(@as(usize, 1), codedGroups(c.in(6)[0..heads], heads));
        try std.testing.expectEqual(@as(usize, 1), codedGroups(c.in(8)[32..64], 32));
        const wrong = try a.dupe(f64, c.in(8));
        defer a.free(wrong);
        wrong[40] += 1;
        var args = c.args;
        args[8] = try c.rig.input(.int8, &.{ci(shape.n)}, wrong);
        try c.rig.launch(&score_l, Score.geometry(.{}, shape).?, args[0..c.n_in]);
        try std.testing.expect(!std.mem.eql(u8, c.rig.outputBytes(), mine));
    }
}
