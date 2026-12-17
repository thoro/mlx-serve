//! A batched forward's attention reads over its slots' KV views: each slot's rows against its own view, or every view
//! padded to the longest and stacked under one array mask. Shared by the decoder and gated attention blocks.
//! copied_from: sdk/blocks/attention/batched.zig (`perSlotBatchedAttn`, `stackedBatchedAttn`).

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const da = @import("decoder_attention.zig");
const batched = @import("../../blocks/attention/batched.zig");
const DenseKVView = @import("../../blocks/attention/kv_view.zig").DenseKVView;

const Array = ops.Array;
const Graph = ops.Graph;
const sdpaRaw = da.sdpaRaw;

/// Slots a batched forward takes (the engine's `MAX_BATCH_ROWS`).
pub const MAX_SLOTS = 32;

/// Each slot's query rows attend its own view: descriptor multi-slot dispatch where eligible, per-slot fallback elsewhere.
pub fn perSlot(parent: *Graph, q: Array, views: []const DenseKVView, packed_reads: []const bool, seq: c_int, scale: f32) !Array {
    var t = parent.scope();
    defer t.deinit();
    const g = &t;
    return parent.keep(try g.adopt(try batched.perSlotAttn(g.s, .{ .ctx = q.ctx }, views, packed_reads, seq, scale)));
}

/// Every slot's view padded to the longest and stacked, one array-masked read (`stackedBatchedAttn`).
pub fn stacked(parent: *Graph, q: Array, views: []const DenseKVView, seq: c_int, scale: f32) !Array {
    var t = parent.scope();
    defer t.deinit();
    const g = &t;
    var lens: [MAX_SLOTS]i32 = undefined;
    var kv_max: c_int = 0;
    for (views, 0..) |dv, i| {
        lens[i] = ops.shape(dv.k)[2];
        kv_max = @max(kv_max, lens[i]);
    }
    const k = try cudaStack(g, views, true, kv_max) orelse try padStack(g, views, true, kv_max);
    const v = try cudaStack(g, views, false, kv_max) orelse try padStack(g, views, false, kv_max);
    const mask = try decodeMask(g, lens[0..views.len], kv_max, seq, ops.dtype(q));
    return parent.keep(try sdpaRaw(g, q, k, v, scale, "array", mask, false));
}

fn padStack(parent: *Graph, views: []const DenseKVView, keys: bool, kv_max: c_int) !Array {
    var t = parent.scope();
    defer t.deinit();
    const g = &t;
    const zero = try g.scalar(0, .bfloat16);
    var padded: [MAX_SLOTS]Array = undefined;
    for (views, 0..) |dv, i| {
        const x = if (keys) dv.k else dv.v;
        const hi = [_]c_int{kv_max - ops.shape(x)[2]};
        padded[i] = try g.call(mlx.mlx_pad, .{ x, &[_]c_int{2}, @as(usize, 1), &[_]c_int{0}, @as(usize, 1), &hi, @as(usize, 1), zero, "constant" });
    }
    return parent.keep(try g.concat(padded[0..views.len], 0));
}

/// Additive `[N, 1, S, kv_max]` mask: row j of slot n sees positions below `len_n - S + 1 + j`.
fn decodeMask(parent: *Graph, lens: []const i32, kv_max: c_int, seq: c_int, dt: mlx.mlx_dtype) !Array {
    var t = parent.scope();
    defer t.deinit();
    const g = &t;
    const n: c_int = @intCast(lens.len);
    const pos = try g.reshape(try g.arange(0, @floatFromInt(kv_max), 1, .int32), &.{ 1, 1, 1, kv_max });
    var lim: [MAX_SLOTS * 16]i32 = undefined;
    const rows: usize = @intCast(seq);
    if (lens.len * rows > lim.len) return error.BatchedMaskTooWide;
    for (lens, 0..) |l, i| for (0..rows) |j| {
        lim[i * rows + j] = l - seq + 1 + @as(i32, @intCast(j));
    };
    const limits = try g.fromSlice(i32, lim[0 .. lens.len * rows], &.{ n, 1, seq, 1 });
    const valid = try g.less(pos, limits);
    return parent.keep(try g.where(valid, try g.scalar(0, dt), try g.scalar(-std.math.inf(f32), dt)));
}

const GB10_STACK_MIN = 16;
const CUDA_STACK_INPUTS = 32;
pub const stack_threads = 256;
var stack_kernel: ?mlx.mlx_fast_cuda_kernel = null;

pub fn cudaStack(parent: *Graph, views: []const DenseKVView, keys: bool, kv_max: c_int) !?Array {
    if (views.len < GB10_STACK_MIN or views.len > CUDA_STACK_INPUTS or kv_max > 1024 or !mlx.cudaAvailable() or !mlx.streamOnGpuDevice(parent.s)) return null;
    const cc = @import("../../../mlx/device.zig").device().cuda_cc;
    if (cc[0] != 12 or cc[1] != 1) return null;
    var inputs: [CUDA_STACK_INPUTS]Array = undefined;
    for (views, 0..) |dv, i| {
        const x = if (keys) dv.k else dv.v;
        const s = ops.shape(x);
        if (ops.dtype(x) != .bfloat16 or s.len != 4 or s[0] != 1 or s[1] != 2 or s[3] != stack_threads) return null;
        inputs[i] = x;
    }
    // One kernel signature for every batch. The grid only addresses live slots.
    @memset(inputs[views.len..], inputs[0]);
    const c = mlx.mlx_fast_cuda_kernel_config_new();
    defer mlx.mlx_fast_cuda_kernel_config_free(c);
    const n: c_int = @intCast(views.len);
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(c, &[_]c_int{ n, 2, kv_max, stack_threads }, 4, .bfloat16));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(c, 2 * stack_threads, kv_max, n));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(c, stack_threads, 1, 1));
    const args = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(args);
    var outputs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outputs, try stackKernel(), args, c, parent.s));
    return try parent.call(mlx.mlx_vector_array_get, .{ outputs, 0 });
}

fn stackKernel() !mlx.mlx_fast_cuda_kernel {
    if (stack_kernel) |k| return k;
    const source = @import("../../../mlx/kernels.zig").source("kernels/attention/stack_slots.cu");
    @setEvalBranchQuota(20000);
    var names: [CUDA_STACK_INPUTS][*:0]const u8 = undefined;
    inline for (&names, 0..) |*name, i| name.* = std.fmt.comptimePrint("x{d}", .{i});
    const ins = mlx.mlx_vector_string_new_data(&names, names.len);
    defer _ = mlx.mlx_vector_string_free(ins);
    const outs = mlx.mlx_vector_string_new_data(&[_][*:0]const u8{"out"}, 1);
    defer _ = mlx.mlx_vector_string_free(outs);
    const k = mlx.mlx_fast_cuda_kernel_new("msv_stack_slots", ins, outs, source, "", false, 0);
    if (k.ctx == null) return error.CudaKernelCreateFailed;
    stack_kernel = k;
    @import("../../util/log.zig").info("[batched] CUDA KV stack engaged\n", .{});
    return k;
}

test "slots_cuda: stack strided keys and values with exact right padding" {
    if (!mlx.cudaAvailable() or mlx.cudaComputeCapability(.major) != 12 or mlx.cudaComputeCapability(.minor) != 1) return error.SkipZigTest;
    var g = Graph.init(std.testing.allocator, mlx.gpuStream());
    defer g.deinit();
    const key = try g.call(mlx.mlx_random_key, .{@as(u64, 59)});
    const all = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 2 * MAX_SLOTS, 2, 128, 256 }, 4, .bfloat16, 0, 1, key });
    var views: [MAX_SLOTS]DenseKVView = undefined;
    for (&views, 0..) |*dv, i| {
        const j: c_int = @intCast(i * 2);
        const len = 109 - @mod(j, 13);
        dv.* = .{
            .k = try g.slice(all, &.{ j, 0, 0, 0 }, &.{ j + 1, 2, len, 256 }),
            .v = try g.slice(all, &.{ j + 1, 0, 0, 0 }, &.{ j + 2, 2, len, 256 }),
            .owned = false,
        };
    }
    try std.testing.expect(try cudaStack(&g, views[0..15], true, 109) == null);
    for (16..MAX_SLOTS + 1) |n| {
        for ([_]bool{ true, false }) |keys| {
            const got = (try cudaStack(&g, views[0..n], keys, 109)) orelse return error.Declined;
            try std.testing.expect(stack_kernel != null);
            try ops.expectBitEqual(got, try padStack(&g, views[0..n], keys, 109));
        }
    }
}
