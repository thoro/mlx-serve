//! GB10 affine expert mat-vecs. Share activations across columns and, for long runs
//! on one expert, weights across rows. Keep MLX gather_qmv's bf16 reduction.
const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const log = @import("../../util/log.zig");
const prefillComputeDtype = @import("../linear/prefill_dq_gemm.zig").prefillComputeDtype;
const Bank = @import("../../bases/blocks/moe.zig").Bank;
const Graph = ops.Graph;
const Array = ops.Array;

// The supported row widths preserve the alignment of the vector loads.
const source = @import("../../../mlx/kernels.zig").source("kernels/moe/gather_affine.cu");
pub const max_decode_rows = 4;
pub const threads = 64;
pub const decode_threads = 256;
const Tile = struct { rows: c_int = 1, cols: c_int = 1, threads: c_int = decode_threads };
var cached: [2]?mlx.mlx_fast_cuda_kernel = .{ null, null };

fn kernel(paired: bool) !mlx.mlx_fast_cuda_kernel {
    const slot = &cached[@intFromBool(paired)];
    if (slot.*) |k| return k;
    const inputs = [_][*:0]const u8{ "x", "w", "sc", "bi", "inds", "w2", "sc2", "bi2" };
    const outputs = [_][*:0]const u8{ "out", "out2" };
    const ins = mlx.mlx_vector_string_new_data(&inputs, if (paired) 8 else 5);
    defer _ = mlx.mlx_vector_string_free(ins);
    const outs = mlx.mlx_vector_string_new_data(&outputs, if (paired) 2 else 1);
    defer _ = mlx.mlx_vector_string_free(outs);
    const header = "#include <cooperative_groups/reduce.h>\n#define PAIRED ";
    const name: [*:0]const u8 = if (paired) "msv_affine4_gate_up" else "msv_affine4_gather";
    const k = mlx.mlx_fast_cuda_kernel_new(name, ins, outs, source, if (paired) header ++ "1\n" else header ++ "0\n", true, 0);
    if (k.ctx == null) return error.CudaKernelCreateFailed;
    slot.* = k;
    log.info("[moe] CUDA {s} engaged\n", .{name});
    return k;
}

fn supported(g: *Graph, x: Array, inds: Array) bool {
    if (!mlx.cudaAvailable() or ops.dtype(x) != .bfloat16 or ops.dtype(inds) != .uint32) return false;
    const cc = @import("../../../mlx/device.zig").device().cuda_cc;
    return cc[0] == 12 and cc[1] == 1 and prefillComputeDtype(.bfloat16, .affine, true) == .bfloat16 and mlx.streamOnGpuDevice(g.s);
}

fn eligible(bank: *const Bank, e: c_int, k: c_int, n: c_int) bool {
    const qp = bank.qp;
    if (qp.mode != .affine or qp.bits != 4 or qp.group_size != 64 or bank.s.ctx == null or bank.b.ctx == null) return false;
    if (ops.dtype(bank.w) != .uint32 or ops.dtype(bank.s) != .bfloat16 or ops.dtype(bank.b) != .bfloat16) return false;
    return std.mem.eql(c_int, ops.shape(bank.w), &.{ e, n, @divExact(k, 8) }) and
        std.mem.eql(c_int, ops.shape(bank.s), &.{ e, n, @divExact(k, 64) }) and
        std.mem.eql(c_int, ops.shape(bank.b), ops.shape(bank.s));
}

/// x [assignments, 1, K] in expert order, with one uint32 expert id per assignment.
pub fn sorted(g: *Graph, x: Array, bank: *const Bank, inds: Array) !?Array {
    if (!supported(g, x, inds)) return null;
    const xs = ops.shape(x);
    const ws = ops.shape(bank.w);
    if (xs.len != 3 or xs[1] != 1 or ws.len != 3 or !std.mem.eql(c_int, ops.shape(inds), xs[0..1])) return null;
    const k = xs[2];
    const n = ws[1];
    const tile: Tile = if (ws[0] <= 128 and ((k == 2816 and n == 704) or (k == 704 and n == 2816))) blk: {
        if (xs[0] < 128 or xs[0] > 3 * 65535) return null;
        break :blk .{ .rows = 3, .cols = 4, .threads = threads };
    } else if (ws[0] == 256 and ((k == 2048 and n == 512) or (k == 512 and n == 2048))) blk: {
        if (xs[0] <= 64 or @import("moe_prefill_cuda.zig").mlxTakesExpertPath(xs[0], ws[0])) return null;
        break :blk .{ .cols = if (k == 512) 4 else 2, .threads = 128 };
    } else return null;
    if (!eligible(bank, ws[0], k, n)) return null;
    return (try launch(g, x, bank, null, inds, tile))[0];
}

pub fn decodeGateUp(g: *Graph, x: Array, w: anytype, inds: Array) !?[2]Array {
    if (!supported(g, x, inds) or w.top_k != 8) return null;
    const xs = ops.shape(x);
    if (xs.len != 3 or xs[1] != 1 or !std.mem.eql(c_int, ops.shape(inds), &.{xs[0] * 8})) return null;
    const k = xs[2];
    const n: c_int = if (k == 2816 and w.experts >= 8 and w.experts <= 128 and xs[0] >= 1 and xs[0] <= max_decode_rows)
        704
    else if (k == 2048 and w.experts == 256 and xs[0] >= 2 and xs[0] <= 8)
        512
    else
        return null;
    if (!eligible(&w.gate, w.experts, k, n) or !eligible(&w.up, w.experts, k, n) or !eligible(&w.down, w.experts, n, k)) return null;
    const tile: Tile = if (k == 2048) .{ .cols = 2, .threads = 128 } else .{};
    return try launch(g, x, &w.gate, &w.up, inds, tile);
}

/// Called with the down bank validated by decodeGateUp and the same flattened indices.
pub fn decodeDown(g: *Graph, act: Array, down: *const Bank, inds: Array) !Array {
    const tile: Tile = if (ops.shape(down.w)[1] == 2048) .{ .cols = 4, .threads = 128 } else .{};
    return (try launch(g, act, down, null, inds, tile))[0];
}

fn launch(g: *Graph, x: Array, bank: *const Bank, up: ?*const Bank, inds: Array, tile: Tile) ![2]Array {
    const n = ops.shape(bank.w)[1];
    const k = ops.shape(bank.w)[2] * 8;
    const rows = ops.shape(inds)[0];
    const tr = tile.rows;
    const tc = tile.cols;
    const count: c_int = if (up != null) 2 else 1;
    const c = mlx.mlx_fast_cuda_kernel_config_new();
    defer mlx.mlx_fast_cuda_kernel_config_free(c);
    for (0..@intCast(count)) |_| try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(c, &[_]c_int{ rows, 1, n }, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(c, @divExact(n, tc) * 32, @divTrunc(rows + tr - 1, tr), count));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(c, tile.threads, 1, 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(c, "K", k));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(c, "N", n));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(c, "ROWS", tr));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(c, "COLS", tc));
    const other = up orelse bank;
    const args = [_]Array{ x, bank.w, bank.s, bank.b, inds, other.w, other.s, other.b };
    const inputs = mlx.mlx_vector_array_new_data(&args, if (up != null) 8 else 5);
    defer _ = mlx.mlx_vector_array_free(inputs);
    var outputs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outputs, try kernel(up != null), inputs, c, g.s));
    return .{
        try g.call(mlx.mlx_vector_array_get, .{ outputs, 0 }),
        if (up != null) try g.call(mlx.mlx_vector_array_get, .{ outputs, 1 }) else .{},
    };
}

test "gemma4_cuda: sorted gate, up and down match gather_qmm bit for bit across expert boundaries" {
    if (!mlx.cudaAvailable() or mlx.cudaComputeCapability(.major) != 12 or mlx.cudaComputeCapability(.minor) != 1) return error.SkipZigTest;
    for ([_][2]c_int{ .{ 2816, 704 }, .{ 704, 2816 } }) |kn| {
        var g = Graph.init(std.testing.allocator, mlx.gpuStream());
        defer g.deinit();
        const k, const n = kn;
        const key = try g.call(mlx.mlx_random_key, .{@as(u64, 8001)});
        const gs = mlx.mlx_optional_int.some(64);
        const bits = mlx.mlx_optional_int.some(4);
        const bank = try testBank(&g, k, n, key);
        for ([_]c_int{ 128, 133, 136, 144, 256, 512, 1024, 4056, 4096, 32720 }) |rows| {
            var t = g.scope();
            defer t.deinit();
            const ids = try std.testing.allocator.alloc(u32, @intCast(rows));
            defer std.testing.allocator.free(ids);
            // Quadratic spacing leaves empty experts and runs that straddle tile boundaries.
            const last = ids.len - 1;
            for (ids, 0..) |*id, i| id.* = @intCast(i * i * 127 / (last * last));
            const inds = try t.fromSlice(u32, ids, &.{rows});
            const x = try t.call(mlx.mlx_random_normal, .{ &[_]c_int{ rows, 1, k }, 3, .bfloat16, 0, 1, key });
            const want = try t.call(mlx.mlx_gather_qmm, .{ x, bank.w, bank.s, bank.b, Array{}, inds, true, gs, bits, "affine", Array{}, true });
            const got = (try sorted(&t, x, &bank, inds)) orelse return error.Declined;
            try ops.expectBitEqual(got, want);
        }
    }
}

pub fn testBank(g: *Graph, k: c_int, n: c_int, key: Array) !Bank {
    return testBankN(g, 128, k, n, key);
}

fn testBankN(g: *Graph, experts: c_int, k: c_int, n: c_int, key: Array) !Bank {
    const weights = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ experts, n, k }, 3, .bfloat16, 0, 0.04, key });
    const gs = mlx.mlx_optional_int.some(64);
    const bits = mlx.mlx_optional_int.some(4);
    var q = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q);
    try mlx.check(mlx.mlx_quantize(&q, weights, gs, bits, "affine", .{}, g.s));
    return .{
        .w = try g.call(mlx.mlx_vector_array_get, .{ q, 0 }),
        .s = try g.call(mlx.mlx_vector_array_get, .{ q, 1 }),
        .b = try g.call(mlx.mlx_vector_array_get, .{ q, 2 }),
        .qp = .{ .bits = 4, .group_size = 64 },
    };
}

test "moe_cuda: Qwen affine gathers keep MLX's bits below the sorted GEMM threshold" {
    if (!mlx.cudaAvailable() or mlx.cudaComputeCapability(.major) != 12 or mlx.cudaComputeCapability(.minor) != 1) return error.SkipZigTest;
    for ([_][2]c_int{ .{ 2048, 512 }, .{ 512, 2048 } }) |kn| {
        var g = Graph.init(std.testing.allocator, mlx.gpuStream());
        defer g.deinit();
        const k, const n = kn;
        const key = try g.call(mlx.mlx_random_key, .{@as(u64, 8002)});
        const bank = try testBankN(&g, 256, k, n, key);
        var ids: [1024]u32 = undefined;
        for (9..129) |rows| {
            var t = g.scope();
            defer t.deinit();
            const r: c_int = @intCast(rows * 8);
            for (ids[0 .. rows * 8], 0..) |*id, i| id.* = @intCast(i * 255 / (rows * 8 - 1));
            const inds = try t.fromSlice(u32, ids[0 .. rows * 8], &.{r});
            const x = try t.call(mlx.mlx_random_normal, .{ &[_]c_int{ r, 1, k }, 3, .bfloat16, 0, 1, key });
            const got = try sorted(&t, x, &bank, inds);
            if (rows == 128) {
                try std.testing.expect(got == null);
                continue;
            }
            const y = got orelse return error.Declined;
            const want = try t.call(mlx.mlx_gather_qmm, .{ x, bank.w, bank.s, bank.b, Array{}, inds, true, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", Array{}, true });
            try ops.expectBitEqual(y, want);
        }
    }
}
