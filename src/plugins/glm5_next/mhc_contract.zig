//! Fused pair expand and the next sublayer's mixes, including both BF16 rounding points.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const Graph = @import("../../mlx/ops.zig").Graph;
const kc = @import("../../sdk/testing/kernel_contract/root.zig");
const spec = kc.spec;
const metal = kc.metal;
const hc = @import("glm5_next.zig");
const Array = mlx.mlx_array;
const launch = metal.Launch{
    .name = "glm5_hc_expand_mixes",
    .inputs = hc.fused_inputs,
    .outputs = hc.fused_outputs,
    .source = hc.MIXES_SOURCE,
    .header = hc.fused_header,
    .tg_bytes = (8 * 8 * 24 + 8 * 32 + 8) * 4,
    .m1 = 256,
    .m2 = 256,
};

fn streamCount(z: spec.Shape) usize {
    return z.rows * z.k;
}

fn mixCount(z: spec.Shape) usize {
    return z.rows * z.n;
}

const Case = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &launch,
    control: bool,
    z: spec.Shape = undefined,
    args: [7]Array = undefined,
    eps: f32 = undefined,
    values: []f64 = &.{},

    pub fn deinit(c: *Case) void {
        c.rig.a.free(c.values);
        c.rig.deinit();
    }
    pub fn geometry(c: *const Case, z: spec.Shape) ?metal.Geometry {
        if (z.n != 24 or z.k % 64 != 0) return null;
        const rows: c_int = @intCast(z.rows);
        const d: c_int = @intCast(z.k / 4);
        var g = metal.Geometry{ .grid = .{ @divTrunc(rows + 7, 8) * 256, 1, 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{ 1, rows, 24 }, .float32);
        g.out(&.{ 1, rows, 4, d }, .bfloat16);
        g.dtype("T", .bfloat16);
        g.int("HC", 4);
        g.int("D", d);
        g.int("SG", 8);
        g.int("PAIR", 1);
        g.dtype("X", .float32);
        g.int("PLANT", @intFromBool(c.control));
        return g;
    }
    fn parts(c: *const Case) [5][]f64 {
        const rows = c.z.rows;
        const stream = c.values[0..streamCount(c.z)];
        const x = c.values[stream.len..][0 .. stream.len / 4];
        const gates = c.values[stream.len + x.len ..];
        return .{ stream, x, gates[0 .. rows * 4], gates[rows * 4 .. rows * 20], gates[rows * 20 ..] };
    }
    pub fn prepare(c: *Case, z: spec.Shape, fill: spec.Fill, seed: u64) !bool {
        if (c.geometry(z) == null) return false;
        c.rig.reset();
        c.z = z;
        c.rig.a.free(c.values);
        c.values = &.{};
        c.values = try c.rig.a.alloc(f64, streamCount(z) * 5 / 4 + z.rows * 20 + z.n * z.k);
        const res, const x, const post, const comb, const weights = c.parts();
        var rng = std.Random.DefaultPrng.init(seed);
        for (c.values) |*v| v.* = rng.random().floatNorm(f32);
        for (res) |*v| v.* = spec.roundTo(.bf16, v.*);
        c.eps = 1e-5;
        if (fill == .stress) {
            @memset(res, 0);
            @memset(x, 1);
            @memset(post, 1);
            @memset(weights, 0);
            for (0..z.n) |i| {
                weights[i * z.k] = 4096;
                weights[i * z.k + 1] = 1;
                weights[(i + 1) * z.k - 1] = -4096;
            }
            c.eps = 0;
        } else if (fill == .nonfinite) {
            x[0] = std.math.nan(f64);
            x[z.k / 4] = std.math.inf(f64);
            x[z.k / 2] = -std.math.inf(f64);
        }
        const rows: c_int = @intCast(z.rows);
        const d: c_int = @intCast(z.k / 4);
        c.args = .{
            try c.rig.input(.bfloat16, &.{ 1, rows, 4, d }, res),
            try c.rig.input(.float32, &.{ 24, 4 * d }, weights),
            try c.rig.inputRaw(.int32, &.{}, std.mem.asBytes(&rows)),
            try c.rig.input(.float32, &.{1}, &.{c.eps}),
            try c.rig.input(.float32, &.{ 1, rows, d }, x),
            try c.rig.input(.float32, &.{ 1, rows, 4 }, post),
            try c.rig.input(.float32, &.{ 1, rows, 4, 4 }, comb),
        };
        return true;
    }
    pub fn run(c: *Case) !void {
        try c.rig.launch(c.launch, c.geometry(c.z).?, &c.args);
    }
    pub fn count(c: *const Case) usize {
        return streamCount(c.z) + mixCount(c.z);
    }
    pub fn reference(c: *const Case, want: []f64, mag: []f64) !void {
        const z = c.z;
        const d = z.k / 4;
        const res, const x, const post, const comb, const weights = c.parts();
        const stream = want[mixCount(z)..];
        for (0..z.rows) |r| {
            const row = stream[r * z.k ..][0..z.k];
            var ss: f64 = 0;
            for (row, 0..) |*v, i| {
                const col = i % d;
                const h = i / d;
                var e: f64 = 0;
                for (0..4) |j| e += comb[16 * r + 4 * j + h] * res[r * z.k + j * d + col];
                v.* = spec.roundTo(.bf16, e + post[r * 4 + h] * spec.roundTo(.bf16, x[r * d + col]));
                ss += v.* * v.*;
            }
            for (0..z.n) |i| {
                var dot: f64 = 0;
                for (row, weights[i * z.k ..][0..z.k]) |v, w| dot += v * w;
                want[r * z.n + i] = dot / @sqrt(ss / @as(f64, @floatFromInt(z.k)) + c.eps);
            }
        }
        for (mag, want) |*m, v| m.* = @abs(v);
    }
    pub fn simulate(c: *const Case, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        @memset(out[0..mixCount(c.z)], spec.sumIn(acc, order, c.parts()[4][0..c.z.k]));
        @memset(out[mixCount(c.z)..], 1);
    }
    fn collapsed(c: *const Case) hc.Collapsed {
        return .{ .x = c.args[4], .post = c.args[5], .comb = c.args[6] };
    }
    pub fn replaced(c: *Case) ![]const u8 {
        const s = c.rig.stream();
        const stream = try hc.expandPair(s, c.args[4], c.args[0], &c.collapsed());
        defer _ = mlx.mlx_array_free(stream);
        const m = try hc.mixes(s, stream, c.args[1], c.eps, true);
        defer _ = mlx.mlx_array_free(m);
        return c.rig.bytesOf(&.{ m, stream });
    }
};

fn depth(z: spec.Shape) usize {
    return z.k + 5;
}

pub fn register(set: *kc.Set) !void {
    inline for (.{ false, true }) |control| {
        try set.add(Case, .{ .rig = metal.Rig.init(set.a), .control = control }, .{
            .name = "glm5_next pair: fused mHC" ++ if (control) " unrounded mixes" else "",
            .accum = .f32,
            .depth = depth,
            .ops = 4,
            .out = .f32,
            .outs = &.{ .{ .elem = .f32, .count = mixCount }, .{ .elem = .bf16, .count = streamCount } },
            .replaces = "expand then pair mixes",
            .tiles = .{ .{ .size = 8, .min = 17 }, .{}, .{} },
            .served = &.{ .{ .rows = 17, .n = 24, .k = 512 }, .{ .rows = 32, .n = 24, .k = 16384 } },
        }, if (control) .shapes else null);
    }
}

pub fn checkFused() !void {
    const t = std.testing;
    var set = kc.Set.init(t.allocator);
    defer set.deinit();
    try register(&set);
    var tally: kc.gates.Tally = .{};
    try kc.gates.runAll(t.allocator, set.kernels.items, 47, &tally);
    try t.expectEqual(1, tally.passed);
    try t.expectEqual(1, tally.caught);
    const c: *Case = @ptrCast(@alignCast(set.kernels.items[0].ctx));
    const s = c.rig.stream();
    for (set.kernels.items[0].spec.served) |z| {
        try t.expect(try c.prepare(z, .random, 77));
        try c.run();
        var m: ?Array = null;
        const stream = try hc.expandMixes(s, c.args[4], c.args[0], &c.collapsed(), c.args[1], c.eps, &m);
        defer _ = mlx.mlx_array_free(stream);
        defer _ = mlx.mlx_array_free(m.?);
        try t.expectEqualSlices(u8, c.rig.outputBytes(), try c.rig.bytesOf(&.{ m.?, stream }));
    }
    for ([_]c_int{ 4096, 8192 }) |rows| {
        for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
            var g = Graph.init(t.allocator, s);
            defer g.deinit();
            const res = try repeatRows(&g, c.args[0], rows);
            const x = try g.astype(try repeatRows(&g, c.args[4], rows), dt);
            const gates = hc.Collapsed{ .x = x, .post = try repeatRows(&g, c.args[5], rows), .comb = try repeatRows(&g, c.args[6], rows) };
            const old = try g.adopt(try hc.expandPair(s, x, res, &gates));
            const want = try g.adopt(try hc.mixes(s, old, c.args[1], c.eps, true));
            var m: ?Array = null;
            const stream = try g.adopt(try hc.expandMixes(s, x, res, &gates, c.args[1], c.eps, &m));
            defer _ = mlx.mlx_array_free(m.?);
            try @import("../../mlx/ops.zig").evalMany(&.{ old, want, stream, m.? });
            try t.expectEqualSlices(u16, mlx.mlx_array_data_bfloat16(old).?[0..mlx.mlx_array_size(old)], mlx.mlx_array_data_bfloat16(stream).?[0..mlx.mlx_array_size(stream)]);
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(mlx.mlx_array_data_float32(want).?[0..mlx.mlx_array_size(want)]), std.mem.sliceAsBytes(mlx.mlx_array_data_float32(m.?).?[0..mlx.mlx_array_size(m.?)]));
        }
    }
}

fn repeatRows(g: *Graph, a: Array, rows: c_int) !Array {
    const sh = mlx.getShape(a);
    var dims: [4]c_int = undefined;
    @memcpy(dims[0..sh.len], sh);
    dims[0] = @divExact(rows, sh[1]);
    const v = try g.broadcast(a, dims[0..sh.len]);
    dims[0] = 1;
    dims[1] = rows;
    return g.reshape(v, dims[0..sh.len]);
}
