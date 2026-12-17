//! Dense S=1 QSA on GB10. The two batch modes have different rounding contracts.
const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const source = @import("../../../mlx/kernels.zig").source;
const log = @import("../../../sdk/util/log.zig");
const cuda = @import("../../../sdk/blocks/attention/sparse_block/decode_cuda.zig");
const DenseKVView = @import("../../../sdk/blocks/attention/kv_view.zig").DenseKVView;
const Trunk = @import("../trunk.zig").Trunk;
const Array = mlx.mlx_array;

pub const max_slots = 32;
pub const threads = 256;
const ratio = 4;
const kb = 512;
const hq = 16;
const hk = 2;
const dim = 256;
var parts_kernel: ?mlx.mlx_fast_cuda_kernel = null;
var gather_kernel: ?mlx.mlx_fast_cuda_kernel = null;

fn kernel(comptime solo: bool) !mlx.mlx_fast_cuda_kernel {
    @setEvalBranchQuota(50000);
    const cached = if (solo) &parts_kernel else &gather_kernel;
    if (cached.*) |k| return k;
    const prefix = source("plugins/qwen4_exp/kernels/qsa_slots.cu");
    const names = if (solo) [_][*:0]const u8{ "q", "scl", "blocks" } else [_][*:0]const u8{"blocks"};
    var inputs: [names.len + 2 * max_slots][*:0]const u8 = undefined;
    @memcpy(inputs[0..names.len], &names);
    inline for (0..max_slots) |i| {
        inputs[names.len + i * 2] = std.fmt.comptimePrint("k{d}", .{i});
        inputs[names.len + i * 2 + 1] = std.fmt.comptimePrint("v{d}", .{i});
    }
    cached.* = if (solo)
        try cuda.newKernel("msv_qsa_slots_split", &inputs, &.{ "pacc", "pml" }, prefix ++ source("kernels/attention/qsa_decode_parts.cu"))
    else
        try cuda.newKernel("msv_qsa_slots_gather", &inputs, &.{ "keys", "values", "mask" }, prefix ++ source("plugins/qwen4_exp/kernels/qsa_slots_gather.cu"));
    log.info("[batched] CUDA QSA slots {s} engaged\n", .{if (solo) "split" else "gather"});
    return cached.*.?;
}

fn bind(args: []Array, views: []const DenseKVView) void {
    for (0..max_slots) |i| {
        const view = views[if (i < views.len) i else 0];
        args[2 * i] = view.k;
        args[2 * i + 1] = view.v;
    }
}

fn gather(g: *ops.Graph, q: Array, views: []const DenseKVView, blocks: []const Array, scale: f32) !Array {
    const n: c_int = @intCast(views.len);
    var args: [1 + max_slots * 2]Array = undefined;
    args[0] = try g.concat(blocks, 0);
    bind(args[1..], views);
    const c = mlx.mlx_fast_cuda_kernel_config_new();
    defer mlx.mlx_fast_cuda_kernel_config_free(c);
    const cap = kb * ratio + ratio - 1;
    for (0..2) |_| try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(c, &[_]c_int{ n * hk * cap, dim }, 2, .bfloat16));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(c, &[_]c_int{ 1, 1, 1, n * cap }, 4, .bfloat16));
    const warps = threads / 32;
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(c, @divTrunc(cap + warps - 1, warps) * threads, hk, n));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(c, threads, 1, 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_dtype(c, "T", .bfloat16));
    inline for (.{ .{ "KB", kb }, .{ "RATIO", ratio }, .{ "CAP", cap } }) |a|
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(c, a[0], a[1]));
    const ins = mlx.mlx_vector_array_new_data(&args, args.len);
    defer _ = mlx.mlx_vector_array_free(ins);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outs, try kernel(false), ins, c, g.s));
    const k = try g.call(mlx.mlx_vector_array_get, .{ outs, 0 });
    const v = try g.call(mlx.mlx_vector_array_get, .{ outs, 1 });
    const mask = try g.call(mlx.mlx_vector_array_get, .{ outs, 2 });
    // Match take_axis's token-major storage, transpose and batch count. All three affect cuBLAS rounding.
    const perm = &[_]c_int{ 0, 2, 1, 3 };
    var outputs: [max_slots]Array = undefined;
    for (views, 0..) |view, i| {
        const slot: c_int = @intCast(i);
        const length = kb * ratio + @rem(ops.shape(view.k)[2], ratio);
        const start = slot * hk * cap;
        const stop = start + hk * length;
        const qi = try g.sliceAxis(q, 0, slot, slot + 1);
        const ki = try g.reshape(try g.sliceAxis(k, 0, start, stop), &.{ 1, length, hk, dim });
        const vi = try g.reshape(try g.sliceAxis(v, 0, start, stop), &.{ 1, length, hk, dim });
        const mi = try g.sliceAxis(mask, 3, slot * cap, slot * cap + length);
        outputs[i] = try g.sdpa(qi, try g.transpose(ki, perm), try g.transpose(vi, perm), scale, .{ .array = mi });
    }
    return g.concat(outputs[0..views.len], 0);
}

pub fn attend(allocator: std.mem.Allocator, s: mlx.mlx_stream, q: Array, views: []const DenseKVView, blocks: []const Array, compression: c_int, scale: f32, solo: bool) !?Array {
    if (!mlx.cudaAvailable() or !mlx.streamOnGpuDevice(s) or !Trunk.gb10()) return null;
    // The byte sweep covers this QSA geometry and the scheduler's two rounding regimes.
    const n = views.len;
    if (n < 2 or n > max_slots or blocks.len != n or compression != ratio or solo != (n <= Trunk.OQ4E_SOLO_MAX_SLOTS)) return null;
    if (ops.dtype(q) != .bfloat16 or !std.mem.eql(c_int, ops.shape(q), &.{ @intCast(n), hq, 1, dim })) return null;
    for (views, blocks) |v, b| {
        if (v.has_split_prefix or v.has_quant_triple or v.k.ctx == null or v.v.ctx == null or b.ctx == null) return null;
        if (ops.dtype(v.k) != .bfloat16 or ops.dtype(v.v) != .bfloat16 or ops.dtype(b) != .int32) return null;
        if (!std.mem.eql(c_int, ops.shape(b), &.{ 1, 1, kb })) return null;
        const ks = ops.shape(v.k);
        if (ks.len != 4 or ks[0] != 1 or ks[1] != hk or ks[2] < (kb + 1) * ratio or ks[3] != dim or !std.mem.eql(c_int, ks, ops.shape(v.v))) return null;
    }
    var g = ops.Graph.init(allocator, s);
    defer g.deinit();
    if (solo) {
        var args: [3 + max_slots * 2]Array = undefined;
        args[0] = try g.transpose(try g.contiguous(q), &.{ 2, 1, 0, 3 });
        args[1] = try g.fromSlice(f32, &.{scale}, &.{1});
        args[2] = try g.reshape(try g.concat(blocks, 0), &.{ 1, @intCast(n), kb });
        bind(args[3..], views);
        return try cuda.splitMerge(s, try kernel(true), &args, @intCast(n), hq, 1, hk, kb, ratio);
    }

    return g.escape(try gather(&g, q, views, blocks, scale));
}
