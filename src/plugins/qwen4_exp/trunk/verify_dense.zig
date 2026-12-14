//! GB10 DFlash verification of ModelOpt's unquantized linears. A cuBLAS GEMM can round
//! differently from the single-token gemv even at two rows.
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

var kernel: ?mlx.mlx_fast_cuda_kernel = null;

fn make() !mlx.mlx_fast_cuda_kernel {
    const ins = mlx.mlx_vector_string_new_data(&.{ "x", "w" }, 2);
    defer _ = mlx.mlx_vector_string_free(ins);
    const outs = mlx.mlx_vector_string_new_data(&.{"out"}, 1);
    defer _ = mlx.mlx_vector_string_free(outs);
    const f = mlx.mlx_fast_cuda_kernel_new("qwen4_verify_dense", ins, outs, kernelSource("plugins/qwen4_exp/kernels/verify_dense.cu"), "#include \"mlx/backend/cuda/device/row_dot_ops.cuh\"\n", true, 0);
    if (f.ctx == null) return error.CudaKernelCreateFailed;
    return f;
}

/// x [1, rows, k] or [rows, k], w [n, k].
pub fn project(s: mlx.mlx_stream, x: Array, w: Array) !?Array {
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(w);
    if ((xs.len != 2 and !(xs.len == 3 and xs[0] == 1)) or ws.len != 2) return null;
    const m = xs[xs.len - 2];
    const k = ws[1];
    const n = ws[0];
    if (m < 2 or m > 16 or @rem(k, 8) != 0 or xs[xs.len - 1] != k) return null;
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w) != .bfloat16) return null;
    if (kernel == null) kernel = try make();
    const t = lanes(k, n);
    const c = mlx.mlx_fast_cuda_kernel_config_new();
    defer mlx.mlx_fast_cuda_kernel_config_free(c);
    const shape = [_]c_int{ 1, m, n };
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(c, shape[3 - xs.len ..].ptr, xs.len, .bfloat16));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(c, @divTrunc(n * t + 255, 256) * 256, 1, 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(c, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_dtype(c, "T", .bfloat16));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(c, "TPR", t));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(c, "ROWS", if (m <= 4) 4 else if (m <= 8) 8 else 16));
    const inputs = mlx.mlx_vector_array_new_data(&.{ x, w }, 2);
    defer _ = mlx.mlx_vector_array_free(inputs);
    var outputs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outputs, kernel.?, inputs, c, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, outputs, 0));
    return y;
}
