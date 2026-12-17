//! GB10 BF16 prefill for the Qwen4 trunk.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const source = @import("../../mlx/kernels.zig").source;
const Array = mlx.mlx_array;
const Trunk = @import("trunk.zig").Trunk;

pub const threads = 256;

var gather_kernel: ?mlx.mlx_fast_cuda_kernel = null;
var mix_kernel: ?mlx.mlx_fast_cuda_kernel = null;

fn launch(slot: *?mlx.mlx_fast_cuda_kernel, name: [*:0]const u8, names: []const [*:0]const u8, body: [:0]const u8, header: [:0]const u8, s: mlx.mlx_stream, args: []const Array, shape: []const c_int, groups: [2]c_int) !Array {
    if (slot.* == null) {
        const ins = mlx.mlx_vector_string_new_data(names.ptr, names.len);
        defer _ = mlx.mlx_vector_string_free(ins);
        const outs = mlx.mlx_vector_string_new_data(&.{"out"}, 1);
        defer _ = mlx.mlx_vector_string_free(outs);
        const k = mlx.mlx_fast_cuda_kernel_new(name, ins, outs, body, header, true, 0);
        if (k.ctx == null) return error.CudaKernelCreateFailed;
        slot.* = k;
    }
    const c = mlx.mlx_fast_cuda_kernel_config_new();
    defer mlx.mlx_fast_cuda_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(c, shape.ptr, shape.len, .bfloat16));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(c, groups[0] * threads, groups[1], 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(c, threads, 1, 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_dtype(c, "T", .bfloat16));
    const inputs = mlx.mlx_vector_array_new_data(args.ptr, args.len);
    defer _ = mlx.mlx_vector_array_free(inputs);
    var outputs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outputs, slot.*.?, inputs, c, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, outputs, 0));
    return y;
}

pub fn denseUpMix(s: mlx.mlx_stream, act: Array, w: Array, normed: Array) !?Array {
    if (!Trunk.gb10() or !mlx.streamOnGpuDevice(s)) return null;
    const a = mlx.getShape(act);
    if (a.len != 3 or a[0] != 1 or a[1] < 240 or a[1] > 8192 or a[2] != 256) return null;
    if (!std.mem.eql(c_int, mlx.getShape(w), &.{ 8192, 128 }) or !std.mem.eql(c_int, mlx.getShape(normed), &.{ 1, a[1], 4, 2048 })) return null;
    if (mlx.mlx_array_dtype(act) != .bfloat16 or mlx.mlx_array_dtype(normed) != .bfloat16 or mlx.mlx_array_dtype(w) != .uint32) return null;
    const body = source("plugins/qwen4_exp/kernels/up_mix.cu");
    const header = source("kernels/moe/moe_prefill_cuda_header.cu");
    const grid = [2]c_int{ @divTrunc(a[1] + 127, 128), 64 };
    return try launch(&mix_kernel, "qwen4_up_mix", &.{ "act", "w", "normed" }, body, header, s, &.{ act, w, normed }, &.{ 1, a[1], 2048 }, grid);
}

var mask_kernel: ?mlx.mlx_fast_cuda_kernel = null;
pub const mask_max_blocks = 4096;
const mask_ratio = 4;
const mask_top_k = 512;

/// The sm_121 parity test covers the full Clef prefill geometry. One byte
/// of shared memory per complete block bounds the supported context.
pub fn supportsQsaMask(n: c_int, blocks: c_int, ratio: c_int, k: c_int) bool {
    return ratio == mask_ratio and k == mask_top_k and blocks > k and
        blocks == @divTrunc(n, mask_ratio) and n <= mask_max_blocks * mask_ratio;
}

pub fn qsaMask(s: mlx.mlx_stream, picks: Array) !Array {
    const sh = mlx.getShape(picks);
    std.debug.assert(sh.len == 3 and sh[0] == 1 and supportsQsaMask(sh[1], sh[2], mask_ratio, mask_top_k));
    const header = std.fmt.comptimePrint("constexpr int maskRatio = {d}, maskTopK = {d}, maskMaxBlocks = {d};\n", .{ mask_ratio, mask_top_k, mask_max_blocks });
    const body = source("plugins/qwen4_exp/kernels/clef_qsa_mask.cu");
    return launch(&mask_kernel, "clef_qsa_mask", &.{"picks"}, body, header, s, &.{picks}, &.{ 1, 1, sh[1], sh[1] }, .{ sh[1], 1 });
}

/// The route sort supplies one valid token index per assignment, with repetition.
pub fn gatherDenseRows(s: mlx.mlx_stream, x: Array, rows: Array) !?Array {
    if (!Trunk.gb10() or !mlx.streamOnGpuDevice(s)) return null;
    const xs = mlx.getShape(x);
    const rs = mlx.getShape(rows);
    if (xs.len != 2 or xs[0] < 128 or xs[1] != 2048 or rs.len != 1 or rs[0] < 1 or rs[0] > std.math.maxInt(c_int) / threads) return null;
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(rows) != .int64) return null;
    const body = source("plugins/qwen4_exp/kernels/gather_rows.cu");
    return try launch(&gather_kernel, "qwen4_gather_rows", &.{ "x", "rows" }, body, "", s, &.{ x, rows }, &.{ rs[0], 2048 }, .{ rs[0], 1 });
}

test "qwen4_cuda: dense expert input rows match take, including offset inputs" {
    if (!Trunk.gb10()) return error.SkipZigTest;
    const ops = @import("../../mlx/ops.zig");
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    for ([_]c_int{ 128, 319, 320, 530, 4114 }, 0..) |n, offset| {
        var g = ops.Graph.init(std.testing.allocator, s);
        defer g.deinit();
        const key = try g.call(mlx.mlx_random_key, .{@as(u64, 42)});
        const len = n * 2048;
        const raw = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{len + 8}, 1, .bfloat16, 0, 1, key });
        const start: c_int = if (n >= 530) 0 else @intCast(offset);
        const x = try g.reshape(try g.sliceAxis(raw, 0, start, start + len), &.{ n, 2048 });
        const rows = try g.a.alloc(u32, @intCast(n * 8));
        defer g.a.free(rows);
        for (rows, 0..) |*row, i| row.* = @intCast((i * 17 + i / 8) % @as(usize, @intCast(n)));
        const map = try g.astype(try g.fromSlice(u32, rows, &.{n * 8}), .int64);
        const got = try g.adopt(try gatherDenseRows(s, x, map) orelse return error.Declined);
        try std.testing.expect(try @import("../../sdk/testing/parity.zig").bf16BitEqual(got, try g.take(x, map, 0), s));
        try std.testing.expect(try gatherDenseRows(s, try g.sliceAxis(x, 1, 0, 2047), map) == null);
    }
}

test "qwen4_cuda: dense hyper-connection up and mix match cuBLAS and the CUDA mix" {
    if (!Trunk.gb10()) return error.SkipZigTest;
    const ops = @import("../../mlx/ops.zig");
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var g = ops.Graph.init(std.testing.allocator, s);
    defer g.deinit();
    const key = try g.call(mlx.mlx_random_key, .{@as(u64, 82)});
    const w = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 8192, 256 }, 2, .bfloat16, 0, 0.06, key });
    const packed_w = try g.call(mlx.mlx_view, .{ w, mlx.mlx_dtype.uint32 });
    const wt = try g.transpose(w, &.{ 1, 0 });
    for ([_]c_int{ 239, 240, 256, 257, 319, 320, 336, 513, 530, 1024, 2047, 2048, 2049, 4095, 4096, 4114, 8192, 8193 }) |n| {
        var t = g.scope();
        defer t.deinit();
        const offset: c_int = if (n == 257) 1 else 0;
        const raw = try t.call(mlx.mlx_random_normal, .{ &[_]c_int{n * 256 + offset}, 1, .bfloat16, 0, 1, key });
        const act = try t.reshape(try t.sliceAxis(raw, 0, offset, n * 256 + offset), &.{ 1, n, 256 });
        const streams = [_]c_int{ 1, n, 4, 2048 };
        // Contiguous BF16 slices can start halfway through a packed pair.
        const start: c_int = if (n == 513 or n == 2049) 1 else 0;
        const len = n * 8192;
        const buf = try t.call(mlx.mlx_random_normal, .{ &[_]c_int{len + start}, 1, .bfloat16, 0, 1, key });
        const normed = try t.reshape(try t.sliceAxis(buf, 0, start, start + len), &streams);
        const result = try denseUpMix(s, act, packed_w, normed);
        if (n == 239 or n == 8193) {
            try std.testing.expect(result == null);
            continue;
        }
        const got = try t.adopt(result orelse return error.Declined);
        // cuBLAS requires an aligned base even when a slice has contiguous strides.
        const aligned = if (offset == 0) act else try t.take(act, try t.arange(0, @floatFromInt(n), 1, .uint32), 1);
        const up = try t.reshape(try t.matmul(aligned, wt), &streams);
        const want = try t.adopt(try @import("../../sdk/blocks/hc/hc_prefill_cuda.zig").mix(s, up, normed) orelse return error.NoReference);
        if (!try @import("../../sdk/testing/parity.zig").bf16BitEqual(got, want, s)) {
            std.debug.print("up mix mismatch at {d} tokens\n", .{n});
            return error.TestUnexpectedResult;
        }
    }
}
