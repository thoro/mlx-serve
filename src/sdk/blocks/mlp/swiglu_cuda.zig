//! `silu(gate) * up` over a joined gate|up projection in one CUDA kernel (MLX's op chain runs three passes), its
//! output rows optionally padded (the model's `Shared.row_pad`) so the down projection reads a non-power-of-two
//! stride. On the measured GPU only (`embed_device`).

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../util/log.zig");
const embed_device = @import("../embed_device.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;

const SOURCE = kernelSource("kernels/mlp/swiglu_rows.cu");

var kernel: ?mlx.mlx_fast_cuda_kernel = null;
var logged = false;


fn free(a: mlx.mlx_array) void {
    if (a.ctx != null) _ = mlx.mlx_array_free(a);
}

/// How `both` holds gate and up: gate's columns then up's, or in blocks of 8 (`gemm_bf16_cuda.interleaveGateUp`).
pub const Layout = enum(c_int) { halves = 0, interleave8 = 1 };

/// `both` `[..., 2F]` bf16/f16 (gate and up in `layout`) → `[..., F]`, a view of `[rows, F + pad]` rows when `pad` > 0.
/// Null off CUDA, or for a shape the kernel does not take (F not a multiple of 8, a non-contiguous input).
pub fn joined(s: mlx.mlx_stream, both: mlx.mlx_array, pad: c_int, layout: Layout) !?mlx.mlx_array {
    if (!embed_device.measured(s)) return null;
    const dt = mlx.mlx_array_dtype(both);
    if (dt != .bfloat16 and dt != .float16) return null;
    const sh = mlx.getShape(both);
    if (sh.len == 0 or sh.len > 4) return null;
    const two_f = sh[sh.len - 1];
    if (@rem(two_f, 16) != 0 or pad < 0 or @rem(pad, 8) != 0) return null;
    const f = @divExact(two_f, 2);
    var rows: i64 = 1;
    for (sh[0 .. sh.len - 1]) |d| rows *= d;
    if (rows <= 0 or rows * @divExact(f, 8) > std.math.maxInt(c_int)) return null;
    const m: c_int = @intCast(rows);

    if (kernel == null) {
        const in_names = [_][*:0]const u8{"both"};
        const out_names = [_][*:0]const u8{"y"};
        const in_vec = mlx.mlx_vector_string_new_data(&in_names, in_names.len);
        defer _ = mlx.mlx_vector_string_free(in_vec);
        const out_vec = mlx.mlx_vector_string_new_data(&out_names, out_names.len);
        defer _ = mlx.mlx_vector_string_free(out_vec);
        const k = mlx.mlx_fast_cuda_kernel_new("msv_swiglu_joined", in_vec, out_vec, SOURCE, "", true, 0);
        if (k.ctx == null) return error.CudaKernelCreateFailed;
        kernel = k;
    }

    var flat = mlx.mlx_array_new();
    defer free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, both, &[_]c_int{ m, two_f }, 2, s));

    const config = mlx.mlx_fast_cuda_kernel_config_new();
    defer mlx.mlx_fast_cuda_kernel_config_free(config);
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(config, &[_]c_int{ m, f + pad }, 2, dt));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(config, m * @divExact(f, 8), 1, 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(config, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_dtype(config, "T", dt));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(config, "F", f));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(config, "PAD", pad));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(config, "IL8", @intFromEnum(layout)));
    const ins = [_]mlx.mlx_array{flat};
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outs, kernel.?, in_vec, config, s));
    var y = mlx.mlx_array_new();
    defer free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, outs, 0));
    if (!logged) {
        logged = true;
        log.info("[embed] SwiGLU CUDA kernel engaged: rows={d} F={d} pad={d}\n", .{ m, f, pad });
    }

    var cols = mlx.mlx_array_new();
    defer free(cols);
    if (pad > 0) {
        const lo = [_]c_int{ 0, 0 };
        const hi = [_]c_int{ m, f };
        const st = [_]c_int{ 1, 1 };
        try mlx.check(mlx.mlx_slice(&cols, y, &lo, 2, &hi, 2, &st, 2, s));
    } else try mlx.check(mlx.mlx_array_set(&cols, y));

    var out_shape: [4]c_int = undefined;
    @memcpy(out_shape[0..sh.len], sh);
    out_shape[sh.len - 1] = f;
    var out = mlx.mlx_array_new();
    errdefer free(out);
    try mlx.check(mlx.mlx_reshape(&out, cols, &out_shape, sh.len, s));
    return out;
}

const testing = std.testing;

test "swiglu_cuda: PyTorch-order SwiGLU is no further from f32 truth than MLX's bf16 chain; padding and the 8-block layout move no bit" {
    const hc = @import("../hc/hc_cuda.zig");
    const s = mlx.gpuStream();
    if (!embed_device.measured(s)) return error.SkipZigTest;
    var b: hc.Bag = .{};
    defer b.free();
    var prng = std.Random.DefaultPrng.init(5);
    const both = b.keep(try hc.randArr(prng.random(), &.{ 37, 2 * 1024 }, 12.0, 0.0, .bfloat16, s));
    var gu: [2]mlx.mlx_array = undefined;
    for (&gu, 0..) |*p, i| {
        const lo: c_int = @intCast(i * 1024);
        p.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(p, both, &[_]c_int{ 0, lo }, 2, &[_]c_int{ 37, lo + 1024 }, 2, &[_]c_int{ 1, 1 }, 2, s));
        _ = b.keep(p.*);
    }
    var chain: [2]mlx.mlx_array = undefined;
    for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }, 0..) |dt, i| {
        var g = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&g, gu[0], dt, s));
        var u = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&u, gu[1], dt, s));
        var sig = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_sigmoid(&sig, b.keep(g), s));
        var act = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_multiply(&act, g, b.keep(sig), s));
        var y = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_multiply(&y, b.keep(act), b.keep(u), s));
        chain[i] = b.keep(y);
    }
    const plain = b.keep((try joined(s, both, 0, .halves)) orelse return error.SwigluDeclined);
    const padded = b.keep((try joined(s, both, 64, .halves)) orelse return error.SwigluDeclined);
    try testing.expectEqual(@as(f32, 0), try hc.rmsDiff(&b, s, padded, plain));
    // The same columns in 8-blocks (an interleaved gate|up projection's output) give the same bits.
    var cols: [2]mlx.mlx_array = undefined;
    for (&cols, gu) |*c, h| {
        c.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_transpose(c, h, s));
        _ = b.keep(c.*);
    }
    const il_t = b.keep(try @import("../linear/gemm_bf16_cuda.zig").interleaveGateUp(cols[0], cols[1], s));
    var il_v = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_transpose(&il_v, il_t, s));
    var il = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_contiguous(&il, b.keep(il_v), false, s));
    const from_il = b.keep((try joined(s, b.keep(il), 0, .interleave8)) orelse return error.SwigluDeclined);
    try testing.expectEqual(@as(f32, 0), try hc.rmsDiff(&b, s, from_il, plain));
    try testing.expect(try hc.rmsDiff(&b, s, plain, chain[0]) <= try hc.rmsDiff(&b, s, chain[1], chain[0]));
    // Gate|up one element into its buffer (off 16-byte alignment) gives what its aligned copy gives.
    const n: c_int = 37 * 2 * 1024;
    const flat = b.keep(try hc.randArr(prng.random(), &.{n + 1}, 12.0, 0.0, .bfloat16, s));
    var tail = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(&tail, flat, &[_]c_int{1}, 1, &[_]c_int{n + 1}, 1, &[_]c_int{1}, 1, s));
    var off = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_reshape(&off, b.keep(tail), &[_]c_int{ 37, 2 * 1024 }, 2, s));
    _ = b.keep(off);
    // `x * 1` in bf16: the same values in a fresh (aligned) buffer.
    const one_f = b.keep(mlx.mlx_array_new_float(1.0));
    var one = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&one, one_f, .bfloat16, s));
    var aligned = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_multiply(&aligned, off, b.keep(one), s));
    _ = b.keep(aligned);
    const from_off = b.keep((try joined(s, off, 0, .halves)) orelse return error.SwigluDeclined);
    const from_aligned = b.keep((try joined(s, aligned, 0, .halves)) orelse return error.SwigluDeclined);
    try testing.expectEqual(@as(f32, 0), try hc.rmsDiff(&b, s, from_off, from_aligned));
}
