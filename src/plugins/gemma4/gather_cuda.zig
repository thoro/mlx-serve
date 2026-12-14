//! Gemma 4's 704-wide routed projections miss the 128-wide sorted GEMM.
//! Reuse a weight row across adjacent assignments with MLX gather_qmv's bf16 reduction.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const log = @import("../../sdk/util/log.zig");
const prefillComputeDtype = @import("../../sdk/blocks/linear/prefill_dq_gemm.zig").prefillComputeDtype;
const Bank = @import("moe.zig").Bank;
const Graph = ops.Graph;
const Array = ops.Array;

const source = @import("../../mlx/kernels.zig").source("plugins/gemma4/kernels/gather.cu");
pub const threads = 64;
const tile_rows = 3;
const tile_cols = 4;
var cached: ?mlx.mlx_fast_cuda_kernel = null;

fn kernel() !mlx.mlx_fast_cuda_kernel {
    if (cached) |k| return k;
    const inputs = [_][*:0]const u8{ "x", "w", "sc", "bi", "inds" };
    const outputs = [_][*:0]const u8{"out"};
    const ins = mlx.mlx_vector_string_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_string_free(ins);
    const outs = mlx.mlx_vector_string_new_data(&outputs, outputs.len);
    defer _ = mlx.mlx_vector_string_free(outs);
    const k = mlx.mlx_fast_cuda_kernel_new("msv_gemma4_gather", ins, outs, source, "#include <cooperative_groups/reduce.h>\n", true, 0);
    if (k.ctx == null) return error.CudaKernelCreateFailed;
    cached = k;
    log.info("[gemma4] CUDA sorted affine gather engaged\n", .{});
    return k;
}

/// x [assignments, 1, K] in expert order, with one uint32 expert id per assignment.
pub fn sorted(g: *Graph, x: Array, bank: *const Bank, inds: Array) !?Array {
    if (!mlx.cudaAvailable()) return null;
    const qp = bank.qp;
    if (qp.mode != .affine or qp.bits != 4 or qp.group_size != 64 or bank.s.ctx == null or bank.b.ctx == null) return null;
    if (ops.dtype(x) != .bfloat16 or prefillComputeDtype(.bfloat16, .affine, true) != .bfloat16) return null;
    if (ops.dtype(bank.w) != .uint32 or ops.dtype(bank.s) != .bfloat16 or ops.dtype(bank.b) != .bfloat16 or ops.dtype(inds) != .uint32) return null;
    const xs = ops.shape(x);
    const ws = ops.shape(bank.w);
    if (xs.len != 3 or xs[1] != 1 or ws.len != 3 or ws[0] > 128 or !std.mem.eql(c_int, ops.shape(inds), xs[0..1])) return null;
    const rows = xs[0];
    const k = xs[2];
    const n = ws[1];
    if (!((k == 2816 and n == 704) or (k == 704 and n == 2816))) return null;
    if (ws[2] != @divExact(k, 8) or !std.mem.eql(c_int, ops.shape(bank.s), &.{ ws[0], n, @divExact(k, 64) })) return null;
    if (!std.mem.eql(c_int, ops.shape(bank.b), ops.shape(bank.s))) return null;
    if (rows < 128 or rows > tile_rows * 65535) return null;
    const cc = @import("../../mlx/device.zig").device().cuda_cc;
    if (cc[0] != 12 or cc[1] != 1 or !mlx.streamOnGpuDevice(g.s)) return null;

    const c = mlx.mlx_fast_cuda_kernel_config_new();
    defer mlx.mlx_fast_cuda_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(c, &[_]c_int{ rows, 1, n }, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(c, @divExact(n, tile_cols) * 32, @divTrunc(rows + tile_rows - 1, tile_rows), 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(c, threads, 1, 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(c, "K", k));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(c, "N", n));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(c, "ROWS", tile_rows));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(c, "COLS", tile_cols));
    const args = [_]Array{ x, bank.w, bank.s, bank.b, inds };
    const inputs = mlx.mlx_vector_array_new_data(&args, args.len);
    defer _ = mlx.mlx_vector_array_free(inputs);
    var outputs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outputs, try kernel(), inputs, c, g.s));
    return try g.call(mlx.mlx_vector_array_get, .{ outputs, 0 });
}

test "gemma4_cuda: sorted gate, up and down match gather_qmm bit for bit across expert boundaries" {
    if (!mlx.cudaAvailable() or mlx.cudaComputeCapability(.major) != 12 or mlx.cudaComputeCapability(.minor) != 1) return error.SkipZigTest;
    for ([_][2]c_int{ .{ 2816, 704 }, .{ 704, 2816 } }) |kn| {
        var g = Graph.init(std.testing.allocator, mlx.gpuStream());
        defer g.deinit();
        const k, const n = kn;
        const key = try g.call(mlx.mlx_random_key, .{@as(u64, 8001)});
        const weights = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 8, n, k }, 3, .bfloat16, 0, 0.04, key });
        const gs = mlx.mlx_optional_int.some(64);
        const bits = mlx.mlx_optional_int.some(4);
        var q = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(q);
        try mlx.check(mlx.mlx_quantize(&q, weights, gs, bits, "affine", .{}, g.s));
        const bank = Bank{
            .w = try g.call(mlx.mlx_vector_array_get, .{ q, 0 }),
            .s = try g.call(mlx.mlx_vector_array_get, .{ q, 1 }),
            .b = try g.call(mlx.mlx_vector_array_get, .{ q, 2 }),
            .qp = .{ .bits = 4, .group_size = 64 },
        };
        var ids: [133]u32 = undefined;
        for (&ids, 0..) |*id, i| id.* = if (i == 0) 0 else if (i < 38) 1 else if (i < 48) 3 else if (i < 121) 4 else if (i < 132) 6 else 7;
        const inds = try g.fromSlice(u32, &ids, &.{ids.len});
        const x = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ ids.len, 1, k }, 3, .bfloat16, 0, 1, key });
        const want = try g.call(mlx.mlx_gather_qmm, .{ x, bank.w, bank.s, bank.b, Array{}, inds, true, gs, bits, "affine", Array{}, true });
        const got = (try sorted(&g, x, &bank, inds)) orelse return error.Declined;
        try ops.expectBitEqual(got, want);
    }
}
