//! The pair keeps its BF16 projections for decode. Prompt copies store signed bytes and F32 scales.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const Graph = @import("../../mlx/ops.zig").Graph;
const trunk = @import("../../sdk/bases/kda_hybrid/trunk.zig");
const block = @import("../../sdk/quant/fp8_block128.zig");
const kernelSource = @import("../../mlx/kernels.zig").source;
const Array = mlx.mlx_array;
pub const quant_source = kernelSource("plugins/glm5_next/kernels/kda_int8_quant.metal");
pub const source = kernelSource("plugins/glm5_next/kernels/kda_int8.metal");
pub const header = kernelSource("plugins/glm5_next/kernels/kda_int8_header.metal");

var quant_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gemm_kernel: ?mlx.mlx_fast_metal_kernel = null;
var engaged = false;

pub fn bytes(w: Array) !u64 {
    if (w.ctx == null) return error.InvalidKdaInt8;
    return @import("rank_pack.zig").int8Bytes(mlx.mlx_array_size(w));
}

pub fn bind(m: *trunk.Model, la: *trunk.Kda) !void {
    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    var copies: [2]Array = undefined;
    try m.owned.ensureUnusedCapacity(std.heap.c_allocator, copies.len);
    for ([_]*const trunk.Linear{ &la.qkv, &la.out }, &copies) |l, *copy| {
        if (l.w.ctx == null or l.s.ctx != null or l.lora_count != 0) return error.InvalidKdaInt8;
        // The dense loader already transposed the stored [out, in] rows as a view.
        const w = try g.transpose(l.w, &.{ 1, 0 });
        const q = try g.adopt(try quantize(m.s, w, true));
        try mlx.check(mlx.mlx_array_eval(q));
        copy.* = g.escape(q);
        m.owned.appendAssumeCapacity(copy.*);
    }
    la.prompt = .{ .qkv = copies[0], .out = copies[1], .project = project };
}

pub fn quantize(s: mlx.mlx_stream, x: Array, weight: bool) !Array {
    if (!mlx.streamIsGpu(s)) return error.KdaInt8NeedsMetal;
    const sh = mlx.getShape(x);
    const height: c_int = if (weight) 128 else 1;
    if (sh.len != 2 or mlx.mlx_array_dtype(x) != .bfloat16 or sh[0] < 1 or sh[1] < 1 or
        @rem(sh[0], height) != 0 or @rem(sh[1], 128) != 0) return error.InvalidKdaInt8;
    const rows = @divExact(sh[0], height);
    const blocks = @divExact(sh[1], 128);
    const threads: c_int = if (weight) 256 else 32;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{ rows, blocks * (32 * height + 1) }, 2, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, blocks * threads, rows, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "WEIGHT", @intFromBool(weight)));
    const k = try block.kernel(&quant_kernel, "glm5_kda_int8_quant", &.{"x"}, "y", quant_source, "");
    return block.applyKernel(k, cfg, &.{x}, s);
}

pub fn project(s: mlx.mlx_stream, x: Array, w: Array) !Array {
    const sh = mlx.getShape(x);
    const ws = mlx.getShape(w);
    if (sh.len != 3 or sh[0] != 1 or sh[1] <= 16 or ws.len != 2 or ws[1] != @divTrunc(sh[2], 128) * 4097) return error.InvalidKdaInt8;
    var g = Graph.init(std.heap.c_allocator, s);
    defer g.deinit();
    const rows = sh[1];
    const n = ws[0] * 128;
    const q = try g.adopt(try quantize(s, try g.reshape(x, sh[1..]), false));
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{ rows, n }, 2, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, @divExact(n, 32), @divTrunc(rows + 31, 32)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 4, 1));
    const k = try block.kernel(&gemm_kernel, "glm5_kda_int8", &.{ "x", "w" }, "y", source, header);
    const out = try g.adopt(try block.applyKernel(k, cfg, &.{ q, w }, s));
    if (!engaged) {
        engaged = true;
        @import("../../sdk/util/log.zig").info("[glm5-prefill] KDA int8 engaged\n", .{});
    }
    return g.escape(try g.reshape(out, &.{ 1, rows, n }));
}
