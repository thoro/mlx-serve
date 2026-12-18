//! S=1 GB10 indexer. Keep MLX's float32 GEMV, reduction and tie handling.
const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const source = @import("../../../mlx/kernels.zig").source;
const log = @import("../../../sdk/util/log.zig");
const Trunk = @import("../trunk.zig").Trunk;
const slots = @import("batched_slots.zig");
const Array = mlx.mlx_array;

pub const threads = 256;
pub const max_blocks = 2048;

pub fn enabled(s: mlx.mlx_stream) bool {
    // Both indexing and attention stay opt-in until long cold batches preserve every token.
    return mlx.cudaAvailable() and Trunk.gb10() and @import("../../../env.zig").one(.MLX_SERVE_CUDA_QSA_SLOTS) and mlx.streamOnGpuDevice(s);
}

var ring_kernel: ?mlx.mlx_fast_cuda_kernel = null;
var score_kernel: ?mlx.mlx_fast_cuda_kernel = null;

fn run(g: *ops.Graph, comptime ring: bool, first: Array, xs: []const Array, shape: []const c_int, grid: [3]c_int) !Array {
    const cached = if (ring) &ring_kernel else &score_kernel;
    const names = if (ring) &slots.QSA_RING_SLOTS_INPUTS else slots.QSA_SCORE_SLOTS_INPUTS[1..];
    if (cached.* == null) {
        const ins = mlx.mlx_vector_string_new_data(names.ptr, names.len);
        defer _ = mlx.mlx_vector_string_free(ins);
        const outs = mlx.mlx_vector_string_new_data(&.{"out"}, 1);
        defer _ = mlx.mlx_vector_string_free(outs);
        const body = if (ring) source("plugins/qwen4_exp/kernels/qsa_ring_slots.cu") else source("plugins/qwen4_exp/kernels/qsa_score_slots.cu");
        const name = if (ring) "msv_qsa_ring_slots_cuda" else "msv_qsa_score_slots";
        const k = mlx.mlx_fast_cuda_kernel_new(name, ins, outs, body, "", true, 0);
        if (k.ctx == null) return error.CudaKernelCreateFailed;
        cached.* = k;
        log.info("[batched] {s} engaged\n", .{name});
    }
    const c = mlx.mlx_fast_cuda_kernel_config_new();
    defer mlx.mlx_fast_cuda_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(c, shape.ptr, shape.len, if (ring) .bfloat16 else .float32));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(c, threads * grid[0], grid[1], grid[2]));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(c, threads, 1, 1));
    var args: [names.len]Array = @splat(xs[0]);
    args[0] = first;
    @memcpy(args[1..][0..xs.len], xs);
    const ins = mlx.mlx_vector_array_new_data(&args, args.len);
    defer _ = mlx.mlx_vector_array_free(ins);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outs, cached.*.?, ins, c, g.s));
    return g.call(mlx.mlx_vector_array_get, .{ outs, 0 });
}

pub fn append(s: mlx.mlx_stream, keys: Array, rings: []const Array) !Array {
    const n: c_int = @intCast(rings.len);
    var g = ops.Graph.init(std.heap.page_allocator, s);
    defer g.deinit();
    return g.escape(try run(&g, true, keys, rings, &.{ n, 32, 128 }, .{ n, 1, 1 }));
}

pub fn scores(s: mlx.mlx_stream, q: Array, banks: []const Array, nbs: []const c_int, cols: c_int) !Array {
    const n: c_int = @intCast(banks.len);
    var g = ops.Graph.init(std.heap.page_allocator, s);
    defer g.deinit();
    var meta: [slots.QSA_SCORE_SLOTS_MAX + 1]i32 = undefined;
    meta[0] = cols;
    @memcpy(meta[1..][0..nbs.len], nbs);
    const info = try g.fromSlice(i32, meta[0 .. nbs.len + 1], &.{n + 1});
    // Preserve each GEMV's original matrix strides and batch count.
    const q32 = try g.astype(q, .float32);
    var dots: [slots.QSA_SCORE_SLOTS_MAX]Array = undefined;
    for (banks, 0..) |bank, i| {
        const j: c_int = @intCast(i);
        dots[i] = try g.matmul(try g.sliceAxis(q32, 0, j, j + 1), bank);
    }
    return g.escape(try run(&g, false, info, dots[0..banks.len], &.{ 1, n, cols }, .{ @divTrunc(cols + threads - 1, threads), 1, n }));
}

test "qwen4_exp qsa_slots_cuda: packed decode requires explicit opt-in" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !Trunk.gb10()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    try std.testing.expectEqual(@import("../../../env.zig").one(.MLX_SERVE_CUDA_QSA_SLOTS), enabled(s));
}
