//! GB10 projections that keep the one-row reduction order for DFlash verify and oQ4e batch decode.
const mlx = @import("../../../mlx/ffi.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const Trunk = @import("../trunk.zig").Trunk;
const Array = mlx.mlx_array;

pub inline fn enabled(self: *const Trunk) bool {
    if (!self.spec_capture_ssm or !self.config.dflash_bound or !self.config.modelopt) return false;
    const cc = @import("../../../mlx/device.zig").device().cuda_cc;
    return cc[0] == 12 and cc[1] == 1 and mlx.streamOnGpuDevice(self.s);
}

// MLX row_dot_tpr for a single row on GB10 (48 SMs). Changing the lane count changes the sum.
fn lanes(k: c_int, n: c_int) c_int {
    const chunks = @divExact(k, 8);
    var t: c_int = 32;
    while (t > 8 and 2 * t > chunks) t = @divExact(t, 2);
    while (t < 256 and 2 * t <= chunks and n * t < 256 * 4 * 48) t *= 2;
    return t;
}

const dense_threads = 256;
const affine_threads = 128;

var dense_kernel: ?mlx.mlx_fast_cuda_kernel = null;
var affine_kernel: ?mlx.mlx_fast_cuda_kernel = null;

fn make(comptime affine: bool) !mlx.mlx_fast_cuda_kernel {
    const names: []const [*:0]const u8 = if (affine) &.{ "x", "w", "scales", "biases" } else &.{ "x", "w" };
    const ins = mlx.mlx_vector_string_new_data(names.ptr, names.len);
    defer _ = mlx.mlx_vector_string_free(ins);
    const outs = mlx.mlx_vector_string_new_data(&.{"out"}, 1);
    defer _ = mlx.mlx_vector_string_free(outs);
    const f = if (affine)
        mlx.mlx_fast_cuda_kernel_new("qwen4_affine_rows", ins, outs, kernelSource("plugins/qwen4_exp/kernels/affine_rows.cu"), "", true, 0)
    else
        mlx.mlx_fast_cuda_kernel_new("qwen4_verify_dense", ins, outs, kernelSource("plugins/qwen4_exp/kernels/verify_dense.cu"), "#include \"mlx/backend/cuda/device/row_dot_ops.cuh\"\n", true, 0);
    if (f.ctx == null) return error.CudaKernelCreateFailed;
    return f;
}

/// x [1, rows, k], [rows, 1, k] or [rows, k], w [n, k].
pub fn project(s: mlx.mlx_stream, x: Array, w: Array) !?Array {
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(w);
    if ((xs.len != 2 and xs.len != 3) or ws.len != 2) return null;
    const m = xs[0] * if (xs.len == 3) xs[1] else @as(c_int, 1);
    const k = ws[1];
    const n = ws[0];
    if (m < 2 or m > 64 or @rem(k, 8) != 0 or xs[xs.len - 1] != k) return null;
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w) != .bfloat16) return null;
    if (dense_kernel == null) dense_kernel = try make(false);
    return try launch(s, dense_kernel.?, &.{ x, w }, m, n, lanes(k, n), 0);
}

pub fn affineRows(s: mlx.mlx_stream, x: Array, w: Array, sc: Array, bi: Array, bits: u32, group_size: u32) !?Array {
    if ((group_size != 64 and group_size != 128) or (bits != 6 and bits != 8) or sc.ctx == null or bi.ctx == null) return null;
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(w);
    if ((xs.len != 2 and xs.len != 3) or ws.len != 2) return null;
    const m = xs[0] * if (xs.len == 3) xs[1] else @as(c_int, 1);
    const k = xs[xs.len - 1];
    const n = ws[0];
    if (m < 2 or m > 64 or k <= 0 or @rem(k, 256) != 0 or ws[1] != @divExact(k, 32) * @as(c_int, @intCast(bits))) return null;
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w) != .uint32 or
        mlx.mlx_array_dtype(sc) != .bfloat16 or mlx.mlx_array_dtype(bi) != .bfloat16) return null;
    const ss = mlx.getShape(sc);
    if (ss.len != 2 or ss[0] != n or ss[1] * @as(c_int, @intCast(group_size)) != k or
        mlx.mlx_array_size(sc) != mlx.mlx_array_size(bi)) return null;
    if (affine_kernel == null) affine_kernel = try make(true);
    return try launch(s, affine_kernel.?, &.{ x, w, sc, bi }, m, n, 32, @intCast(bits));
}

fn launch(s: mlx.mlx_stream, kernel: mlx.mlx_fast_cuda_kernel, arrays: []const Array, m: c_int, n: c_int, t: c_int, bits: c_int) !Array {
    const xs = mlx.getShape(arrays[0]);
    const rows: c_int = if (m <= 4 or n < 128) 4 else if (m <= 8) 8 else 16;
    const tg: c_int = if (bits == 0) dense_threads else if (n < 128) 32 else affine_threads;
    const c = mlx.mlx_fast_cuda_kernel_config_new();
    defer mlx.mlx_fast_cuda_kernel_config_free(c);
    const shape = [_]c_int{ xs[0], xs[xs.len - 2], n };
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(c, shape[3 - xs.len ..].ptr, xs.len, .bfloat16));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(c, @divTrunc(n * t + tg - 1, tg) * tg, @divTrunc(m + rows - 1, rows), 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(c, tg, 1, 1));
    if (bits == 0) {
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_dtype(c, "T", .bfloat16));
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(c, "TPR", t));
    } else try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(c, "BITS", bits));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(c, "ROWS", rows));
    const inputs = mlx.mlx_vector_array_new_data(arrays.ptr, arrays.len);
    defer _ = mlx.mlx_vector_array_free(inputs);
    var outputs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outputs, kernel, inputs, c, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, outputs, 0));
    return y;
}

test "qwen4_exp CUDA: GB10 affine batched projection launch limits" {
    const std = @import("std");
    const limits = @import("../../../sdk/testing/kernel_contract/root.zig").limits;
    var notes: std.ArrayList(u8) = .empty;
    defer notes.deinit(std.testing.allocator);
    const gb10 = limits.target(121).?;
    for ([_]limits.CudaLaunch{
        .{ .name = "qwen4_affine_rows", .threads = affine_threads },
        .{ .name = "qwen4_verify_dense", .threads = dense_threads },
    }) |info| {
        const shared: u32 = if (info.threads == dense_threads) 16 * 8 * @sizeOf(f32) else 0;
        const problems = try limits.cuda(info, .{ .regs = gb10.regs_thread, .static = shared }, gb10, &notes, std.testing.allocator);
        try std.testing.expectEqual(0, problems);
    }
}
