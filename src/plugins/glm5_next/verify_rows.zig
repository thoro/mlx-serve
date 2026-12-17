//! Exact dense row tiles for the GLM tensor pair.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const Graph = @import("../../mlx/ops.zig").Graph;
const fp = @import("../../sdk/quant/fp8_dynamic.zig");
const Array = mlx.mlx_array;

// Split before quantizing. The dense FP8 activation interleaves its rows inside each block.
pub fn tiled(s: mlx.mlx_stream, x: Array, limit: c_int, call: anytype) !Array {
    const sh = mlx.getShape(x);
    const axis = sh.len - 2;
    const rows = sh[axis];
    std.debug.assert(rows >= 1 and rows <= 16 and (limit == 8 or limit == 16));
    if (rows <= limit and std.math.isPowerOfTwo(@as(u32, @intCast(rows)))) return call.run(x);
    var g = Graph.init(std.heap.c_allocator, s);
    defer g.deinit();
    var parts: [2]Array = undefined;
    var start: c_int = 0;
    for (&parts) |*part| {
        const live = @min(limit, rows - start);
        const width = std.math.ceilPowerOfTwoAssert(u32, @intCast(live));
        const pad = @as(c_int, @intCast(width)) - live;
        const span = if (live == rows) x else try g.sliceAxis(x, axis, start, start + live);
        const input = if (pad == 0) span else try g.padAxis(span, @intCast(axis), 0, pad);
        const y = try g.adopt(try call.run(input));
        part.* = if (pad == 0) y else try g.sliceAxis(y, axis, 0, live);
        if (live == rows) return g.escape(part.*);
        start += live;
    }
    return g.escape(try g.concat(&parts, @intCast(axis)));
}

pub const Dense = struct {
    s: mlx.mlx_stream,
    w: fp.Weight,
    up: ?fp.Weight = null,
    down: ?fp.Weight = null,
    dtype: mlx.mlx_dtype,

    fn run(c: Dense, x: Array) !Array {
        if (c.down) |down| return @import("moe_fused.zig").fp8PartialsTimed(c.s, x, null, c.w, c.up.?, down, .{ .dtype = c.dtype });
        const q = try fp.quantize(x, false, c.s);
        defer _ = mlx.mlx_array_free(q);
        return fp.project(q, c.w, c.up, null, if (c.up != null) 10 else 0, c.dtype, c.s);
    }

    pub fn project(c: Dense, x: Array) !Array {
        return tiled(c.s, x, 8, c);
    }
};

const t = std.testing;

test "glm5_next pair: verify tiles cover the input once and discard only zero padding" {
    const Recorder = struct {
        widths: [2]c_int = .{ 0, 0 },
        count: usize = 0,
        remaining: usize,
        s: mlx.mlx_stream,
        fn run(c: *@This(), x: Array) !Array {
            const sh = mlx.getShape(x);
            c.widths[c.count] = sh[sh.len - 2];
            c.count += 1;
            try mlx.check(mlx.mlx_array_eval(x));
            const values = mlx.mlx_array_data_float32(x).?[0..mlx.mlx_array_size(x)];
            const live = @min(values.len, c.remaining);
            try t.expect(std.mem.allEqual(f32, values[live..], 0));
            c.remaining -= live;
            var g = Graph.init(t.allocator, c.s);
            defer g.deinit();
            return g.escape(x);
        }
    };
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(t.allocator, s);
    defer g.deinit();
    var data: [32]f32 = undefined;
    for (&data, 1..) |*x, i| x.* = @floatFromInt(i);
    for (1..17) |r| {
        const n: c_int = @intCast(r);
        const x = try g.fromSlice(f32, data[0 .. r * 2], &.{ 1, n, 2 });
        for ([_]c_int{ 8, 16 }) |limit| {
            var c: Recorder = .{ .s = s, .remaining = r * 2 };
            const y = try g.adopt(try tiled(s, x, limit, &c));
            try t.expectEqual(0, c.remaining);
            const w = [_]c_int{ 0, 1, 2, 4, 4, 8, 8, 8, 8, 16, 16, 16, 16, 16, 16, 16, 16 };
            try t.expectEqual([2]c_int{ @min(w[r], limit), w[r -| @as(usize, @intCast(limit))] }, c.widths);
            try t.expectEqualSlices(c_int, mlx.getShape(x), mlx.getShape(y));
            try mlx.check(mlx.mlx_array_eval(y));
            try t.expectEqualSlices(f32, data[0 .. r * 2], mlx.mlx_array_data_float32(y).?[0 .. r * 2]);
        }
    }
}

fn words(x: Array) ![]const u8 {
    try mlx.check(mlx.mlx_array_eval(x));
    try @import("../../sdk/testing/kernel_contract/root.zig").metal.latched();
    const n = mlx.mlx_array_size(x);
    return switch (mlx.mlx_array_dtype(x)) {
        .bfloat16 => std.mem.sliceAsBytes(mlx.mlx_array_data_bfloat16(x).?[0..n]),
        .float32 => std.mem.sliceAsBytes(mlx.mlx_array_data_float32(x).?[0..n]),
        else => error.InvalidFp8Projection,
    };
}

fn randomWeight(g: *Graph, rng: std.Random, k: c_int, n: c_int) !fp.Weight {
    const codes = try t.allocator.alloc(u8, @intCast(k * n));
    defer t.allocator.free(codes);
    rng.bytes(codes);
    for (codes) |*v| if (v.* & 127 == 127) {
        v.* ^= 1;
    };
    const scales = try t.allocator.alloc(f32, codes.len / (128 * 128));
    defer t.allocator.free(scales);
    for (scales) |*v| v.* = 0.0001 + 0.001 * rng.float(f32);
    return .{
        .codes = try g.adopt(mlx.mlx_array_new_data(codes.ptr, &.{ n, k }, 2, .uint8)),
        .grid = try g.fromSlice(f32, scales, &.{ @divExact(n, 128), @divExact(k, 128) }),
    };
}

test "glm5_next pair: verify FP8 tiles match one call and serial words at all eight rank shapes" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var prng = std.Random.DefaultPrng.init(5116);
    const rng = prng.random();
    const Shape = struct { c_int, c_int, mlx.mlx_dtype, bool };
    for ([_]Shape{
        .{ 4096, 1024, .bfloat16, true },  .{ 1024, 4096, .float32, false },
        .{ 4096, 6144, .bfloat16, true },  .{ 6144, 4096, .float32, false },
        .{ 4096, 1536, .bfloat16, false }, .{ 4096, 512, .bfloat16, false },
        .{ 1536, 8192, .bfloat16, false }, .{ 8192, 4096, .float32, false },
    }) |shape| {
        const k, const n, const dtype, const gate = shape;
        var g = Graph.init(t.allocator, s);
        defer g.deinit();
        const c: Dense = .{ .s = s, .w = try randomWeight(&g, rng, k, n), .up = if (gate) try randomWeight(&g, rng, k, n) else null, .dtype = dtype };
        const data = try t.allocator.alloc(f32, @intCast(16 * k));
        defer t.allocator.free(data);
        for (data) |*v| v.* = rng.floatNorm(f32);
        const x = try g.astype(try g.fromSlice(f32, data, &.{ 16, k }), .bfloat16);
        var parts: [16]Array = undefined;
        for (&parts, 0..) |*part, i| {
            const r: c_int = @intCast(i);
            part.* = try g.adopt(try c.run(try g.sliceAxis(x, 0, r, r + 1)));
        }
        const ref = try words(try g.concat(&parts, 0));
        for (2..17) |width| {
            var step = g.scope();
            defer step.deinit();
            const input = try step.sliceAxis(x, 0, 0, @intCast(width));
            const whole = try step.adopt(try c.run(input));
            const split = try step.adopt(try tiled(s, input, 8, c));
            const want = ref[0 .. width * (ref.len / 16)];
            try t.expectEqualSlices(u8, want, try words(whole));
            try t.expectEqualSlices(u8, want, try words(split));
        }
        const shifted = try g.adopt(try tiled(s, try g.sliceAxis(x, 0, 1, 14), 8, c));
        try t.expect(!std.mem.eql(u8, ref[0 .. 13 * (ref.len / 16)], try words(shifted)));
    }
}
