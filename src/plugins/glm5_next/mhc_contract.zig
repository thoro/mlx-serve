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
    one: bool = false,
    counter: bool = false,
    base: [24]f64 = undefined,
    nw: [4096]f64 = undefined,
    z: spec.Shape = undefined,
    args: [10]Array = undefined,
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
        if (c.one) {
            if (d > 4096 or @rem(d, 128) != 0) return null;
            g.out(&.{ 1, rows, d }, .bfloat16);
        } else g.out(&.{ 1, rows, 24 }, .float32);
        g.out(&.{ 1, rows, 4, d }, .bfloat16);
        g.dtype("T", .bfloat16);
        g.int("HC", 4);
        g.int("D", d);
        g.int("SG", 8);
        g.int("PAIR", 1);
        g.dtype("X", .float32);
        g.int("PLANT", @intFromBool(c.control));
        if (c.one) {
            g.out(&.{ 1, rows, 4 }, .float32);
            g.out(&.{ 1, rows, 4, 4 }, .float32);
            g.int("ITERS", 20);
            g.int("EPS_INT", 1000);
            if (c.counter) {
                g.grid[0] = 160 * 256;
                g.out(&.{1}, .uint32);
                g.unread = 1 << 4;
                g.poison = 0;
            }
        }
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
        if (c.one) {
            for (weights) |*w| w.* = spec.roundTo(.bf16, w.*);
        }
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
        c.args[0..7].* = .{
            try c.rig.input(.bfloat16, &.{ 1, rows, 4, d }, res),
            try c.rig.input(if (c.one) .bfloat16 else .float32, &.{ 24, 4 * d }, weights),
            try c.rig.inputRaw(.int32, &.{}, std.mem.asBytes(&rows)),
            try c.rig.input(.float32, &.{1}, &.{c.eps}),
            try c.rig.input(.float32, &.{ 1, rows, d }, x),
            try c.rig.input(.float32, &.{ 1, rows, 4 }, post),
            try c.rig.input(.float32, &.{ 1, rows, 4, 4 }, comb),
        };
        if (c.one) {
            for (&c.base) |*b| b.* = if (fill == .stress) 0 else 0.1 * rng.random().floatNorm(f32);
            for (c.nw[0 .. z.k / 4]) |*w| w.* = if (fill == .stress) 1 else spec.roundTo(.bf16, 1 + 0.1 * rng.random().floatNorm(f32));
            c.args[7] = try c.rig.input(.float32, &.{3}, &c.scales());
            c.args[8] = try c.rig.input(.float32, &.{24}, &c.base);
            c.args[9] = try c.rig.input(.bfloat16, &.{d}, c.nw[0 .. z.k / 4]);
        }
        return true;
    }
    pub fn run(c: *Case) !void {
        try c.rig.launch(c.launch, c.geometry(c.z).?, c.args[0..if (c.one) 10 else 7]);
    }
    pub fn count(c: *const Case) usize {
        return streamCount(c.z) + if (c.one) normCount(c.z) + gateCount(c.z) else mixCount(c.z);
    }
    pub fn reference(c: *const Case, want: []f64, mag: []f64) !void {
        const z = c.z;
        const d = z.k / 4;
        const res, const x, const post, const comb, const weights = c.parts();
        const stream = want[if (c.one) normCount(z) else mixCount(z)..];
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
            var mix: [24]f64 = undefined;
            for (0..z.n) |i| {
                var dot: f64 = 0;
                for (row, weights[i * z.k ..][0..z.k]) |v, w| dot += v * w;
                mix[i] = dot / @sqrt(ss / @as(f64, @floatFromInt(z.k)) + c.eps);
            }
            if (c.one) c.finishRow(want, r, row, mix) else @memcpy(want[r * z.n ..][0..24], &mix);
        }
        for (mag, want) |*m, v| m.* = @abs(v);
    }
    fn finishRow(c: *const Case, out: []f64, r: usize, row: []const f64, mix: [24]f64) void {
        const d = row.len / 4;
        const x = out[r * d ..][0..d];
        const gates = out[normCount(c.z) + streamCount(c.z) ..];
        const post = gates[4 * r ..][0..4];
        const comb = gates[4 * c.z.rows + 16 * r ..][0..16];
        const scale = c.scales();
        var logits: [24]f64 = undefined;
        for (&logits, mix, c.base, 0..) |*v, m, b, i| v.* = m * scale[@min(i / 4, 2)] + b;
        var pre: [4]f64 = undefined;
        for (0..4) |i| {
            pre[i] = 1 / (1 + @exp(-logits[i])) + 1e-6;
            post[i] = 2 / (1 + @exp(-logits[4 + i]));
            const z = logits[8 + 4 * i ..][0..4];
            const mx = @reduce(.Max, @as(@Vector(4, f64), z.*));
            for (0..4) |j| comb[i * 4 + j] = @exp(z[j] - mx);
        }
        for (0..20) |iter| {
            for (0..4) |i| {
                const v = comb[4 * i ..][0..4];
                const sum = @reduce(.Add, @as(@Vector(4, f64), v.*)) + 1e-6;
                for (v) |*w| w.* = w.* / sum + (if (iter == 0) @as(f64, 1e-6) else 0);
            }
            for (0..4) |j| {
                var sum: f64 = 1e-6;
                for (0..4) |i| sum += comb[4 * i + j];
                for (0..4) |i| comb[4 * i + j] /= sum;
            }
        }
        var ss: f64 = 0;
        for (x, 0..) |*v, col| {
            var sum: f64 = 0;
            for (pre, 0..) |a, i| sum += a * row[i * d + col];
            v.* = spec.roundTo(.bf16, sum);
            ss += v.* * v.*;
        }
        const inv = 1 / @sqrt(ss / @as(f64, @floatFromInt(d)) + c.eps);
        for (x, c.nw[0..d]) |*v, w| v.* = w * spec.roundTo(.bf16, v.* * inv);
    }

    fn scales(c: *const Case) [3]f64 {
        return if (c.eps == 0) .{ 0, 1, 0 } else .{ 0.015625, 0.03125, 0.0078125 };
    }

    pub fn simulate(c: *const Case, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        const dot = spec.sumIn(acc, order, c.parts()[4][0..c.z.k]);
        if (c.one) {
            const stream = out[normCount(c.z)..][0..streamCount(c.z)];
            @memset(stream, 1);
            for (0..c.z.rows) |r| c.finishRow(out, r, stream[0..c.z.k], @splat(dot));
        } else {
            @memset(out[0..mixCount(c.z)], dot);
            @memset(out[mixCount(c.z)..], 1);
        }
    }
    fn collapsed(c: *const Case) hc.Collapsed {
        return .{ .x = c.args[4], .post = c.args[5], .comb = c.args[6] };
    }
    pub fn replaced(c: *Case) ![]const u8 {
        const s = c.rig.stream();
        const stream = try hc.expandPair(s, c.args[4], c.args[0], &c.collapsed());
        defer _ = mlx.mlx_array_free(stream);
        var graph = Graph.init(c.rig.a, s);
        defer graph.deinit();
        const rows = if (c.one) try graph.astype(c.args[1], .float32) else c.args[1];
        const m = try hc.mixes(s, stream, rows, c.eps, true);
        defer _ = mlx.mlx_array_free(m);
        if (!c.one) return c.rig.bytesOf(&.{ m, stream });
        var result = try hc.collapseMixed(s, stream, m, c.args[7], c.args[8], 20, 1e-6);
        defer result.deinit();
        const norm = try graph.rmsNorm(result.x, c.args[9], c.eps);
        return c.rig.bytesOf(&.{ norm, stream, result.post, result.comb });
    }
};

fn depth(z: spec.Shape) usize {
    return z.k + 5;
}

pub fn register(set: *kc.Set) !void {
    try registerMixes(set);
    try registerOne(set);
}

fn registerMixes(set: *kc.Set) !void {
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
    try registerMixes(&set);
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
    dims[0] = @divTrunc(rows + sh[1] - 1, sh[1]);
    const v = try g.broadcast(a, dims[0..sh.len]);
    dims[1] *= dims[0];
    dims[0] = 1;
    return g.sliceAxis(try g.reshape(v, dims[0..sh.len]), 1, 0, rows);
}

fn oneLaunch(comptime counter: bool) metal.Launch {
    return .{
        .name = if (counter) "glm5_hc_one_counter" else "glm5_hc_one",
        .inputs = hc.one_inputs,
        .outputs = hc.oneOutputs(counter),
        .source = hc.MIXES_SOURCE,
        .header = hc.oneHeader(counter),
        .tg_bytes = 8112,
        .m1 = 256,
        .m2 = 256,
    };
}

fn normCount(z: spec.Shape) usize {
    return streamCount(z) / 4;
}

fn gateCount(z: spec.Shape) usize {
    return z.rows * 20;
}

const one_launches = [_]metal.Launch{ oneLaunch(false), oneLaunch(true) };

fn registerOne(set: *kc.Set) !void {
    inline for (.{ false, true }) |counter| {
        inline for (.{ false, true }) |plant| {
            const l = &one_launches[@intFromBool(counter)];
            try set.add(Case, .{ .rig = metal.Rig.init(set.a), .launch = l, .control = plant, .one = true, .counter = counter }, .{
                .name = "glm5_next pair: one-launch mHC" ++ (if (counter) " counter" else " plain") ++ (if (plant) " unrounded" else ""),
                .accum = .f32,
                .depth = depth,
                .ops = 128,
                .out = .bf16,
                .outs = &.{ .{ .elem = .bf16, .count = normCount }, .{ .elem = .bf16, .count = streamCount }, .{ .elem = .f32, .count = gateCount } },
                .replaces = "expand, mixes, collapse and RMS norm",
                .tiles = .{ .{ .size = 8, .min = 17 }, .{}, .{} },
                .served = &.{ .{ .rows = 17, .n = 24, .k = 512 }, .{ .rows = 35, .n = 24, .k = 16384 } },
            }, if (plant) .shapes else null);
        }
    }
}

pub fn checkOne() !void {
    const t = std.testing;
    var set = kc.Set.init(t.allocator);
    defer set.deinit();
    try registerOne(&set);
    var tally: kc.gates.Tally = .{};
    try kc.gates.runAll(t.allocator, set.kernels.items, 47, &tally);
    try t.expectEqual(2, tally.passed);
    try t.expectEqual(2, tally.caught);
    for (set.kernels.items) |k| {
        if (k.control != null) continue;
        const c: *Case = @ptrCast(@alignCast(k.ctx));
        const s = c.rig.stream();
        for (k.spec.served) |z| {
            try t.expect(try c.prepare(z, .random, 77));
            try c.run();
            var next: ?hc.Collapsed = null;
            const stream = try hc.expandNorm(s, c.args[4], c.args[0], &c.collapsed(), c.args[1], c.eps, .{
                .scale = c.args[7],
                .base = c.args[8],
                .nw = c.args[9],
                .iters = 20,
                .hc_eps = 1e-6,
                .counter = c.counter,
                .next = &next,
            });
            defer _ = mlx.mlx_array_free(stream);
            defer next.?.deinit();
            try t.expectEqualSlices(u8, c.rig.outputBytes(), try c.rig.bytesOf(&.{ next.?.x, stream, next.?.post, next.?.comb }));
        }
        for ([_]c_int{ 17, 35, 1023, 2048, 2049, 4096, 8192 }) |rows| {
            if (c.counter != (rows < 4096)) continue;
            for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }, 0..) |dt, direction| {
                try t.expect(try c.prepare(.{ .rows = 35, .n = 24, .k = 16384 }, .random, 151 + direction));
                var g = Graph.init(t.allocator, s);
                defer g.deinit();
                const res = try repeatRows(&g, c.args[0], rows);
                const x = try g.astype(try repeatRows(&g, c.args[4], rows), dt);
                const gates = hc.Collapsed{ .x = x, .post = try repeatRows(&g, c.args[5], rows), .comb = try repeatRows(&g, c.args[6], rows) };
                const old = try g.adopt(try hc.expandPair(s, x, res, &gates));
                try t.expectEqual(.bfloat16, mlx.mlx_array_dtype(c.args[1]));
                const wide = try g.astype(c.args[1], .float32);
                const mix = try g.adopt(try hc.mixes(s, old, wide, c.eps, true));
                var want = try hc.collapseMixed(s, old, mix, c.args[7], c.args[8], 20, 1e-6);
                defer want.deinit();
                const norm = try g.rmsNorm(want.x, c.args[9], c.eps);
                var next: ?hc.Collapsed = null;
                const stream = try g.adopt(try hc.expandNorm(s, x, res, &gates, c.args[1], c.eps, .{
                    .scale = c.args[7],
                    .base = c.args[8],
                    .nw = c.args[9],
                    .iters = 20,
                    .hc_eps = 1e-6,
                    .counter = c.counter,
                    .next = &next,
                }));
                defer next.?.deinit();
                const ops = @import("../../mlx/ops.zig");
                try ops.expectBitEqual(old, stream);
                try ops.expectBitEqual(want.post, next.?.post);
                try ops.expectBitEqual(want.comb, next.?.comb);
                try ops.expectBitEqual(norm, next.?.x);
            }
        }
    }
}
