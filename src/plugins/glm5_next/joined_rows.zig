const std = @import("std");
const t = std.testing;
const mlx = @import("../../mlx/ffi.zig");
const Graph = @import("../../mlx/ops.zig").Graph;
const glm = @import("glm5_next.zig");
const Array = mlx.mlx_array;

const max_rows = @import("../../sdk/bases/kda_hybrid/pair_state.zig").max_rows;

const trunk = @import("../../sdk/bases/kda_hybrid/trunk.zig");
pub var test_attention: usize = 0;
pub var test_heads: usize = 0;
pub var test_narrow: usize = 0;
var logged: [4]bool = @splat(false);

pub fn note(m: *const trunk.Model, path: enum { join_attn, join_heads, join_narrow, sparse_rows }) void {
    const seen = &logged[@backingInt(path)];
    if (seen.*) return;
    seen.* = true;
    @import("../../sdk/util/log.zig").info("[glm5-decode] rank={d} {s} engaged\n", .{ m.dist.?.rank, @tagName(path) });
}

pub fn dense(l: *const trunk.Linear, shape: []const c_int) bool {
    return l.s.ctx == null and l.b.ctx == null and l.ext == null and l.lora_count == 0 and
        l.w.ctx != null and mlx.mlx_array_dtype(l.w) == .bfloat16 and std.mem.eql(c_int, mlx.getShape(l.w), shape);
}

pub fn gates(g: *Graph, m: *const trunk.Model, x: Array, la: *const trunk.Kda) !?[3]Array {
    if (!m.pair_options.join_proj or !mlx.streamIsGpu(g.s) or mlx.mlx_array_dtype(x) != .bfloat16) return null;
    const k = mlx.getShape(x)[2];
    const fixture = @import("builtin").is_test and k == 128;
    if ((!fixture and k != 4096) or !dense(&la.z, &.{ k, 128 }) or !dense(&la.a, &.{ k, 128 }) or
        !dense(&la.b, &.{ k, if (fixture) 1 else 32 })) return null;
    // Undo the loader's transposes before MLX makes the kernel inputs contiguous.
    var weights: [3]Array = undefined;
    for (&weights, [_]Array{ la.z.w, la.a.w, la.b.w }) |*dst, src| dst.* = try g.transpose(src, &.{ 1, 0 });
    // Feed the compact one-head live fixture through the release kernel.
    if (fixture) {
        for (&weights) |*w| w.* = try g.padAxis(w.*, 1, 0, 4096 - k);
        weights[2] = try g.padAxis(weights[2], 0, 0, 31);
        var fixture_out = try narrow(g, try g.padAxis(x, 2, 0, 4096 - k), weights);
        fixture_out[2] = try g.sliceAxis(fixture_out[2], 2, 0, 1);
        return fixture_out;
    }
    const y = try narrow(g, x, weights);
    note(m, .join_narrow);
    return y;
}

// With 512 output columns NAX switches to split-K at 1025 keys and changes partitions at 2049.
pub fn samePath(pos: u32, rows: c_int) bool {
    if (rows < 1 or rows > 15 or pos >= 2048) return false;
    const end = pos + @as(u32, @intCast(rows));
    return end <= 1024 or (pos >= 1024 and end <= 2048);
}

/// Row-major queries [R,32,1,512] and a single [1,T,512] cache.
pub fn attend(g: *Graph, q: Array, keys: Array) !Array {
    const rows = mlx.getShape(q)[0];
    const end = mlx.getShape(keys)[1];
    const together = samePath(@intCast(end - rows), rows);
    var parts: [max_rows]Array = undefined;
    const span = parts[0..@intCast(rows)];
    for (span, 0..) |*part, i| {
        const r: c_int = @intCast(i);
        const query = try g.sliceAxis(q, 0, r, r + 1);
        const len = end - rows + r + 1;
        const prefix = try g.sliceAxis(keys, 1, 0, len);
        if (!together) {
            part.* = try g.adopt(try glm.latentAttendFolded(g.s, query, prefix, null, 0.0625));
            continue;
        }
        const p = try g.adopt(try glm.latentWeights(g.s, query, prefix, null, 0.0625));
        part.* = if (len == end) p else try g.padAxis(p, 2, 0, end - len);
    }
    const stacked = try g.concat(span, 0);
    if (!together) return stacked;
    if (@import("builtin").is_test) test_attention += 1;
    const out = try g.matmul(try g.reshape(stacked, &.{ rows * 32, end }), try g.reshape(keys, &.{ end, 512 }));
    return g.reshape(out, &.{ rows, 32, 1, 512 });
}

const metal = @import("../../sdk/quant/fp8_block128.zig");
const kernels = @import("../../mlx/kernels.zig");
pub const head_source = kernels.source("plugins/glm5_next/kernels/join_heads.metal");
pub const narrow_source = kernels.source("plugins/glm5_next/kernels/join_narrow.metal");
pub const head_inputs: []const [*:0]const u8 = &.{ "x", "weight" };
pub const narrow_inputs: []const [*:0]const u8 = &.{ "x", "wz", "wa", "wb" };
var head_kernel: ?mlx.mlx_fast_metal_kernel = null;
var narrow_kernel: ?mlx.mlx_fast_metal_kernel = null;
pub const threadsPerOutput = @import("bf16_rows.zig").threadsPerOutput;

/// [R,32,K] by [32,N,K], with tokens contiguous outside heads.
pub fn heads(g: *Graph, x: Array, w: Array) !Array {
    const rows = mlx.getShape(x)[0];
    const n = mlx.getShape(w)[1];
    const k = mlx.getShape(w)[2];
    const kernel = try metal.kernel(&head_kernel, "glm5_join_heads", head_inputs, "out", head_source, "");
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, n * threadsPerOutput(@intCast(rows)), 32, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{ rows, 32, n }, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "R", rows));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", n));
    if (@import("builtin").is_test) test_heads += 1;
    return g.adopt(try metal.applyKernel(kernel, cfg, &.{ x, w }, g.s));
}

// Keep each projection contiguous so the KDA tail can read its view directly.
fn splitGates(g: *Graph, out: Array, rows: c_int) ![3]Array {
    var parts: [3]Array = undefined;
    var start: c_int = 0;
    for (&parts, [_]c_int{ 128, 128, 32 }) |*part, width| {
        const end = start + rows * width;
        part.* = try g.reshape(try g.sliceAxis(out, 0, start, end), &.{ 1, rows, width });
        start = end;
    }
    return parts;
}

fn narrow(g: *Graph, x: Array, w: [3]Array) ![3]Array {
    const rows = mlx.getShape(x)[1];
    const kernel = try metal.kernel(&narrow_kernel, "glm5_join_narrow", narrow_inputs, "out", narrow_source, "");
    var parts: [2][3]Array = undefined;
    for (&parts, 0..) |*part, i| {
        const start: c_int = @intCast(8 * i);
        const size = @min(8, rows - start);
        const data = if (size == rows) x else try g.sliceAxis(x, 1, start, start + size);
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 72 * 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{size * 288}, 1, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "R", size));
        if (@import("builtin").is_test) test_narrow += 1;
        const out = try g.adopt(try metal.applyKernel(kernel, cfg, &.{ data, w[0], w[1], w[2] }, g.s));
        part.* = try splitGates(g, out, size);
        if (size == rows) return part.*;
    }
    var result: [3]Array = undefined;
    for (&result, parts[0], parts[1]) |*y, first, rest| y.* = try g.concat(&.{ first, rest }, 1);
    return result;
}

test "glm5_next pair: joined attention stays on one MLX path" {
    for (1..17) |width| {
        for ([_]usize{ 1024, 2048 }) |limit| {
            for (limit - 16..limit + 17) |pos| {
                const end = pos + width;
                const same = end <= 1024 or (pos >= 1024 and end <= 2048);
                try t.expectEqual(width <= 15 and same, samePath(@intCast(pos), @intCast(width)));
            }
        }
    }
}

fn words(x: Array) ![]const u16 {
    try mlx.check(mlx.mlx_array_eval(x));
    try @import("../../sdk/testing/kernel_contract/root.zig").metal.latched();
    return (mlx.mlx_array_data_bfloat16(x) orelse return error.NoData)[0..mlx.mlx_array_size(x)];
}

test "glm5_next pair: joined attention matches causal MLX rows and rejects a future key" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !@import("../../mlx/device.zig").naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var root = Graph.init(t.allocator, s);
    defer root.deinit();
    const data = try t.allocator.alloc(f32, 2064 * 512);
    defer t.allocator.free(data);
    var rng = std.Random.DefaultPrng.init(5378);
    for (data) |*v| v.* = rng.random().floatNorm(f32);
    const cache = try root.astype(try root.fromSlice(f32, data, &.{ 1, 2064, 512 }), .bfloat16);
    const queries = data[0 .. 16 * 32 * 512];
    for (queries) |*v| v.* = rng.random().floatNorm(f32);
    const q = try root.astype(try root.fromSlice(f32, queries, &.{ 16, 32, 1, 512 }), .bfloat16);
    for (1..17) |width| {
        const rows: c_int = @intCast(width);
        for ([_]c_int{ 600, 1024 - rows, 1023, 1024, 1700, 2048 - rows, 2047, 2048 }) |pos| {
            var g = root.scope();
            defer g.deinit();
            var parts: [16]Array = undefined;
            for (parts[0..width], 0..) |*part, i| {
                const r: c_int = @intCast(i);
                const keys = try g.sliceAxis(cache, 1, 0, pos + r + 1);
                part.* = try g.adopt(try glm.latentAttendFolded(s, try g.sliceAxis(q, 0, r, r + 1), keys, null, 0.0625));
            }
            const ref = try words(try g.concat(parts[0..width], 0));
            const input = try g.sliceAxis(q, 0, 0, rows);
            const keys = try g.sliceAxis(cache, 1, 0, pos + rows);
            const got = try attend(&g, input, keys);
            try t.expectEqualSlices(u16, ref, try words(got));
            if (width == 7 and pos == 1700) {
                const future = try g.sliceAxis(keys, 1, 0, pos + 2);
                const bad = try words(try g.adopt(try glm.latentAttendFolded(s, try g.sliceAxis(input, 0, 0, 1), future, null, 0.0625)));
                try t.expect(!std.mem.eql(u16, ref[0 .. 32 * 512], bad[0 .. 32 * 512]));
            }
        }
    }
}

test "glm5_next pair: joined attention pads after each prefix softmax" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(t.allocator, s);
    defer g.deinit();
    const q = try g.zeros(&.{ 3, 32, 1, 512 }, .bfloat16);
    var values: [4 * 512]f32 = undefined;
    for (&values, 0..) |*x, i| x.* = @floatFromInt(i / 512 + 1);
    const keys = try g.astype(try g.fromSlice(f32, &values, &.{ 1, 4, 512 }), .bfloat16);
    const out = try g.astype(try attend(&g, q, keys), .float32);
    try mlx.check(mlx.mlx_array_eval(out));
    const data = mlx.mlx_array_data_float32(out).?;
    for ([_]f32{ 1.5, 2, 2.5 }, 0..) |mean, r| {
        try t.expect(std.mem.allEqual(f32, data[r * 32 * 512 ..][0 .. 32 * 512], mean));
    }
}

test "glm5_next pair: joined KDA outputs are contiguous views for the tail" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(t.allocator, s);
    defer g.deinit();
    const rows = 5;
    var data: [rows * 288]f32 = undefined;
    for (&data, 0..) |*x, i| x.* = @floatFromInt(i);
    const out = try g.fromSlice(f32, &data, &.{data.len});
    const projections = try splitGates(&g, out, rows);
    for (projections, [_]usize{ 128, 128, 32 }, 0..) |p, width, i| {
        try mlx.check(mlx.mlx_array_eval(p));
        try t.expectEqualSlices(c_int, &.{ 1, rows, @intCast(width) }, mlx.getShape(p));
        if (mlx.arrayStridesIfAvailable(p)) |st| try t.expectEqual(width, st[1]);
        try t.expectEqualSlices(f32, data[rows * 128 * i ..][0 .. rows * width], mlx.mlx_array_data_float32(p).?[0 .. rows * width]);
    }
}
