const std = @import("std");
const t = std.testing;
const mlx = @import("../../mlx/ffi.zig");
const Graph = @import("../../mlx/ops.zig").Graph;
const glm = @import("glm5_next.zig");
const Array = mlx.mlx_array;

const Operands = struct { weights: Array, keys: Array };

const max_rows = @import("../../sdk/bases/kda_hybrid/pair_state.zig").max_rows;

// Each mask and softmax sees one query, even though the gather sees all of them.
fn operands(g: *Graph, q: Array, latent: Array, ids: Array) !Operands {
    const shape = mlx.getShape(ids);
    const safe = try g.maximum(ids, try g.adopt(mlx.mlx_array_new_int(0)));
    const valid = try g.greater(ids, try g.adopt(mlx.mlx_array_new_int(-1)));
    const masks = try g.reshape(valid, &.{ shape[0], 1, shape[1] });
    const data = try g.reshape(latent, &.{ -1, mlx.getShape(latent)[3] });
    const keys = try g.take(data, safe, 0);
    var p: [max_rows]Array = undefined;
    const span = p[0..@intCast(shape[0])];
    for (span, 0..) |*part, i| {
        const r: c_int = @intCast(i);
        const query = try g.sliceAxis(q, 0, r, r + 1);
        const k = try g.sliceAxis(keys, 0, r, r + 1);
        const mask = try g.sliceAxis(masks, 0, r, r + 1);
        part.* = try g.adopt(try glm.latentWeights(g.s, query, k, mask, 0.0625));
    }
    return .{ .weights = try g.concat(span, 0), .keys = keys };
}

const metal = @import("../../sdk/quant/fp8_block128.zig");
const source = @import("../../mlx/kernels.zig").source;
pub const split_inputs: []const [*:0]const u8 = &.{ "weights", "keys" };
pub const sum_inputs: []const [*:0]const u8 = &.{ "partials", "parts" };
pub const split_source = source("plugins/glm5_next/kernels/sparse_split.metal");
pub const sum_source = source("plugins/glm5_next/kernels/sparse_sum.metal");
var split_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sum_kernel: ?mlx.mlx_fast_metal_kernel = null;
var split_header: ?[:0]const u8 = null;
pub var test_rows: usize = 0;

pub fn header() ![:0]const u8 {
    if (split_header) |h| return h;
    const steel = @import("mlx_steel_sources");
    const tiles = try @import("../../sdk/blocks/qmm/lane_qmm.zig").prefillHeader();
    // The pinned gemm_loop uses only the tile definitions. Drop its local includes.
    const start = std.mem.indexOf(u8, steel.gemm_nax, "using namespace metal;") orelse return error.MissingGemmLoop;
    const h = try std.mem.concatWithSentinel(std.heap.c_allocator, u8, &.{
        tiles, steel.gemm_nax[start..], "\n#define kernel kernel, max_total_threads_per_threadgroup(128)\n",
    }, 0);
    split_header = h;
    return h;
}

pub fn split(g: *Graph, weights: Array, keys: Array) !Array {
    const rows = mlx.getShape(weights)[0];
    const k = try metal.kernel(&split_kernel, "glm5_sparse_split", split_inputs, "out", split_source, (try header()).ptr);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32 * 32, 2, 2 * rows));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 2, 2));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{ rows, 2, 32, 512 }, 4, .float32));
    return g.adopt(try metal.applyKernel(k, cfg, &.{ weights, keys }, g.s));
}

pub fn sum(g: *Graph, partials: Array) !Array {
    const rows = mlx.getShape(partials)[0];
    const k = try metal.kernel(&sum_kernel, "glm5_sparse_sum", sum_inputs, "out", sum_source, "");
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 512, 32, rows));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 32, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{ rows, 32, 512 }, 3, .bfloat16));
    const parts = try g.fromSlice(i32, &.{2}, &.{1});
    return g.adopt(try metal.applyKernel(k, cfg, &.{ partials, parts }, g.s));
}

pub fn attend(g: *Graph, q: Array, latent: Array, ids: Array) !Array {
    const a = try operands(g, q, latent, ids);
    const result = try sum(g, try split(g, a.weights, a.keys));
    if (@import("builtin").is_test) test_rows += @intCast(mlx.getShape(q)[0]);
    return g.reshape(result, &.{ -1, 32, 1, 512 });
}

pub fn warm(s: mlx.mlx_stream) !void {
    if (!mlx.streamIsGpu(s) or !@import("../../mlx/device.zig").naxAvailable()) return;
    var g = Graph.init(std.heap.c_allocator, s);
    defer g.deinit();
    const weights = try g.zeros(&.{ 2, 32, 2051 }, .bfloat16);
    const keys = try g.zeros(&.{ 2, 2051, 512 }, .bfloat16);
    try mlx.check(mlx.mlx_array_eval(try sum(&g, try split(&g, weights, keys))));
}

test "glm5_next pair: sparse gather preserves each query's masked slots and key order" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(t.allocator, s);
    defer g.deinit();
    const ids = try g.fromSlice(i32, &.{ 0, 3, -1, 2, -1, -1, 1, 2, 0 }, &.{ 3, 3 });
    const data = try g.fromSlice(f32, &.{ 1, 2, 3, 4, 5, 6, 7, 8 }, &.{ 1, 1, 4, 2 });
    const q = try g.zeros(&.{ 3, 1, 1, 2 }, .float32);
    const a = try operands(&g, q, data, ids);
    try mlx.check(mlx.mlx_array_eval(a.keys));
    try mlx.check(mlx.mlx_array_eval(a.weights));
    try t.expectEqualSlices(f32, &.{ 1, 2, 7, 8, 1, 2, 5, 6, 1, 2, 1, 2, 3, 4, 5, 6, 1, 2 }, mlx.mlx_array_data_float32(a.keys).?[0..18]);
    try t.expectEqualSlices(f32, &.{ 0.5, 0.5, 0, 1, 0, 0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0 }, mlx.mlx_array_data_float32(a.weights).?[0..9]);
}
