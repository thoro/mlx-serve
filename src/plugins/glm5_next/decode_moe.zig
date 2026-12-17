//! One-row kernels and their MLX baselines for the FP8 tensor pair.
const mlx = @import("../../mlx/ffi.zig");
const Graph = @import("../../mlx/ops.zig").Graph;
const block = @import("../../sdk/quant/fp8_block128.zig");
const source = @import("../../mlx/kernels.zig").source;
const Array = mlx.mlx_array;
const Kernel = mlx.mlx_fast_metal_kernel;
const Config = mlx.mlx_fast_metal_kernel_config;
const Names = []const [*:0]const u8;

pub const router_source = source("plugins/glm5_next/kernels/router1.metal");
pub const route_source = source("plugins/glm5_next/kernels/route1.metal");
pub const combine_source = source("plugins/glm5_next/kernels/combine1.metal");
pub const router_inputs: Names = &.{ "x", "w" };
pub const route_inputs: Names = &.{ "logits", "bias", "scale" };
pub const route_outputs: Names = &.{ "ids", "weights" };
pub const combine_inputs: Names = &.{ "down", "weights" };
pub var test_windows: usize = 0;
var router_kernel: ?Kernel = null;
var route_kernel: ?Kernel = null;
var combine_kernel: ?Kernel = null;

fn config(grid: c_int, group: c_int, rows: c_int, n: c_int, dt: mlx.mlx_dtype) !Config {
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, grid, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, group, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{ rows, n }, 2, dt));
    return c;
}

pub fn router(g: *Graph, row: Array, wt: Array) !Array {
    const sh = mlx.getShape(wt);
    const k = try block.kernel(&router_kernel, "glm5_router1", router_inputs, "out", router_source, "");
    const rows = mlx.getShape(row)[0];
    if (@import("builtin").is_test and rows > 1) test_windows += 1;
    const c = try config(sh[1] * 32, 32, rows, sh[1], .float32);
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "WIDTH", sh[0]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", mlx.mlx_array_dtype(row)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROWS", rows));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "EXPERTS", sh[1]));
    // Undo the loader's transpose view so MLX sees the contiguous expert rows.
    const w = try g.transpose(wt, &.{ 1, 0 });
    return g.adopt(try block.applyKernel(k, c, &.{ row, w }, g.s));
}

const Selection = struct { ids: Array, weights: Array };

pub fn routeOps(g: *Graph, logits: Array, bias: Array, k: c_int, scale: f32) !Selection {
    const scores = try g.sigmoid(logits);
    const order = try g.argsort(try g.neg(try g.add(scores, bias)), -1);
    const ids = try g.sliceAxis(order, 1, 0, k);
    const picked = try g.takeAlong(scores, ids, -1);
    const denom = try g.addScalar(try g.sum(picked, -1, true), 1e-20);
    return .{ .ids = ids, .weights = try g.mulScalar(try g.div(picked, denom), scale) };
}

fn output(g: *Graph, outs: mlx.mlx_vector_array, i: usize) !Array {
    var a = mlx.mlx_array_new();
    mlx.check(mlx.mlx_vector_array_get(&a, outs, i)) catch |err| {
        _ = mlx.mlx_array_free(a);
        return err;
    };
    return g.adopt(a);
}

pub fn route(g: *Graph, logits: Array, bias: Array, k: c_int, scale: f32) !Selection {
    if (route_kernel == null) {
        const iv = mlx.mlx_vector_string_new_data(route_inputs.ptr, route_inputs.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(route_outputs.ptr, route_outputs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const kern = mlx.mlx_fast_metal_kernel_new("glm5_route1", iv, ov, route_source, "", true, false);
        if (kern.ctx == null) return error.MetalKernelCompileFailed;
        route_kernel = kern;
    }
    const c = try config(32, 32, 1, k, .uint32);
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{ 1, k }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "EXPERTS", mlx.getShape(logits)[1]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOP", k));
    const inputs = mlx.mlx_vector_array_new_data(&.{ logits, bias, try g.scalar(scale, .float32) }, 3);
    defer _ = mlx.mlx_vector_array_free(inputs);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, route_kernel.?, inputs, c, g.s));
    return .{ .ids = try output(g, outs, 0), .weights = try output(g, outs, 1) };
}

pub fn combineOps(g: *Graph, full: Array, weights: Array) !Array {
    const k = mlx.getShape(weights)[1];
    const down = try g.astype(full, .bfloat16);
    const slots = try g.astype(try g.sliceAxis(down, 0, 0, k), .float32);
    const weighted = try g.mul(slots, try g.reshape(weights, &.{ k, 1 }));
    const total = try g.astype(try g.sum(weighted, 0, true), .bfloat16);
    return g.add(total, try g.sliceAxis(down, 0, k, k + 1));
}

pub fn combine(g: *Graph, down: Array, weights: Array) !Array {
    const n = mlx.getShape(down)[1];
    const grid = @divExact(n, 4);
    const k = try block.kernel(&combine_kernel, "glm5_combine1", combine_inputs, "out", combine_source, "");
    const c = try config(grid, @min(grid, 128), 1, n, .bfloat16);
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOP", mlx.getShape(weights)[1]));
    return g.adopt(try block.applyKernel(k, c, &.{ down, weights }, g.s));
}
