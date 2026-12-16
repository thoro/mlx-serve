//! Touch the physical prefix of a rank's dense BF16 KDA projection.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const Array = mlx.mlx_array;

pub const source = @import("../../mlx/kernels.zig").source("plugins/glm5_next/kernels/prefetch.metal");
pub const inputs: []const [*:0]const u8 = &.{ "weight", "producer" };
pub const outputs: []const [*:0]const u8 = &.{"checksum"};
var kernel: ?mlx.mlx_fast_metal_kernel = null;

pub fn groups(mb: u32, bytes: usize) c_int {
    return @intCast(@min(@as(u64, mb) * 16, bytes >> 16, std.math.maxInt(u32) / 4096));
}

pub fn read(s: mlx.mlx_stream, w: Array, producer: Array, n: c_int) !Array {
    if (kernel == null) {
        const iv = mlx.mlx_vector_string_new_data(inputs.ptr, inputs.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(outputs.ptr, outputs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        // The loader transposes the matrix as a view. Forcing row contiguity copies the whole projection.
        const k = mlx.mlx_fast_metal_kernel_new("glm5_kda_prefetch", iv, ov, source, "", false, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        kernel = k;
    }
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{n}, 1, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, n * 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    return @import("../../sdk/quant/fp8_block128.zig").applyKernel(kernel.?, cfg, &.{ w, producer }, s);
}
