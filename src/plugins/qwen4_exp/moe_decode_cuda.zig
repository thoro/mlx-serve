//! Qwen4's top-8 affine experts on GB10.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const Bank = @import("../../sdk/bases/blocks/moe.zig").Bank;
const Shared = @import("../../sdk/blocks/moe/moe_affine4.zig").Shared;
const Graph = ops.Graph;
const Array = ops.Array;

const Result = struct { act: Array, sum: Array };

const source = @import("../../mlx/kernels.zig").source;
const log = @import("../../sdk/util/log.zig");
const act_ops = @import("../../sdk/blocks/mlp/fused_activations.zig");
const prefillComputeDtype = @import("../../sdk/blocks/linear/prefill_dq_gemm.zig").prefillComputeDtype;

const Stage = enum { gate, down };
pub const gate_threads = 128;
pub const down_threads = 256;
var cached: [2]?mlx.mlx_fast_cuda_kernel = .{ null, null };

fn launch(g: *Graph, comptime stage: Stage, args: []const Array, shape: []const c_int, shared: bool) !Array {
    const gate = stage == .gate;
    const slot = &cached[@backingInt(stage)];
    if (slot.* == null) {
        const names: []const [*:0]const u8 = if (gate)
            &.{ "x", "gw", "gs", "gb", "uw", "us", "ub", "inds", "sigtab" }
        else
            &.{ "act", "dw", "ds", "db", "inds", "scores", "sd", "logit", "sigtab" };
        const ins = mlx.mlx_vector_string_new_data(names.ptr, names.len);
        defer _ = mlx.mlx_vector_string_free(ins);
        const outs = mlx.mlx_vector_string_new_data(&[_][*:0]const u8{"out"}, 1);
        defer _ = mlx.mlx_vector_string_free(outs);
        const name = if (gate) "msv_qwen4_affine_swiglu" else "msv_qwen4_affine_down_sum";
        const body = if (gate) source("plugins/qwen4_exp/kernels/moe_decode_gate.cu") else source("plugins/qwen4_exp/kernels/moe_decode_down.cu");
        const k = mlx.mlx_fast_cuda_kernel_new(name, ins, outs, body, source("plugins/qwen4_exp/kernels/moe_decode_header.cu"), true, 0);
        if (k.ctx == null) return error.CudaKernelCreateFailed;
        slot.* = k;
        log.info("[moe] CUDA {s} engaged\n", .{name});
    }
    const cfg = mlx.mlx_fast_cuda_kernel_config_new();
    defer _ = mlx.mlx_fast_cuda_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(cfg, shape.ptr, shape.len, .bfloat16));
    if (!gate) try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(cfg, "SHARED", @intFromBool(shared)));
    const threads = if (gate) gate_threads else down_threads;
    const blocks = if (gate) 512 * 32 / gate_threads else 2048 / 4;
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(cfg, blocks * threads, if (gate) shape[0] else shape[0] * shape[1], 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(cfg, threads, 1, 1));
    const inputs = mlx.mlx_vector_array_new_data(args.ptr, args.len);
    defer _ = mlx.mlx_vector_array_free(inputs);
    var outputs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outputs, slot.*.?, inputs, cfg, g.s));
    return g.call(mlx.mlx_vector_array_get, .{ outputs, 0 });
}

fn matches(bank: Bank, comptime k: c_int, comptime n: c_int) bool {
    if (bank.qp.mode != .affine or bank.qp.bits != 4 or bank.qp.group_size != 64 or bank.expert_scale.ctx != null) return false;
    if (bank.w.ctx == null or bank.s.ctx == null or bank.b.ctx == null or ops.dtype(bank.w) != .uint32 or ops.dtype(bank.s) != .bfloat16 or ops.dtype(bank.b) != .bfloat16) return false;
    return std.mem.eql(c_int, ops.shape(bank.w), &.{ 256, n, k / 8 }) and
        std.mem.eql(c_int, ops.shape(bank.s), &.{ 256, n, k / 64 }) and std.mem.eql(c_int, ops.shape(bank.b), ops.shape(bank.s));
}

// mtpMoeRows retains the folded logit but clears the gate weight to apply the shared expert itself.
pub fn sharedTail(gate_w: ?Array, down: ?Array, logit: Array) ?Shared {
    if (gate_w == null) return null;
    return .{ .down = down orelse return null, .logit = logit };
}

pub fn decode(g: *Graph, x: Array, gate: Bank, up: Bank, down: Bank, inds: Array, scores: Array, shared: ?Shared) !?Result {
    const cc = @import("../../mlx/device.zig").device().cuda_cc;
    if (cc[0] != 12 or cc[1] != 1 or !mlx.streamOnGpuDevice(g.s)) return null;
    const xs = ops.shape(x);
    if (xs.len != 3 or xs[2] != 2048 or ops.dtype(x) != .bfloat16) return null;
    const rows = xs[0] * xs[1];
    if (rows < 1 or rows > 8 or !act_ops.swigluFusedEnabled()) return null;
    if (rows > 1 and prefillComputeDtype(.bfloat16, .affine, true) != .bfloat16) return null;
    if (!matches(gate, 2048, 512) or !matches(up, 2048, 512) or !matches(down, 512, 2048)) return null;
    if (ops.dtype(inds) != .uint32 or ops.dtype(scores) != .bfloat16 or !std.mem.eql(c_int, ops.shape(inds), &.{ xs[0], xs[1], 8 }) or !std.mem.eql(c_int, ops.shape(scores), ops.shape(inds))) return null;
    if (shared) |sh| {
        if (sh.down.ctx == null or sh.logit.ctx == null) return null;
        if (ops.dtype(sh.down) != .bfloat16 or ops.dtype(sh.logit) != .bfloat16 or !std.mem.eql(c_int, ops.shape(sh.down), xs) or mlx.mlx_array_size(sh.logit) != rows) return null;
    }
    const table = try act_ops.sigmoidTableFor(g.s, .bfloat16);
    const act = try launch(g, .gate, &.{ x, gate.w, gate.s, gate.b, up.w, up.s, up.b, inds, table }, &.{ rows * 8, 512 }, false);
    const sh = shared orelse Shared{ .down = x, .logit = scores };
    const sum = try launch(g, .down, &.{ act, down.w, down.s, down.b, inds, scores, sh.down, sh.logit, table }, xs, shared != null);
    return .{ .act = act, .sum = sum };
}

fn random(g: *Graph, shape: []const c_int, seed: u64, scale: f32) !Array {
    const key = try g.call(mlx.mlx_random_key, .{seed});
    return g.call(mlx.mlx_random_normal, .{ shape.ptr, shape.len, .bfloat16, 0, scale, key });
}

fn testBank(g: *Graph, k: c_int, n: c_int, seed: u64) !Bank {
    const w = try random(g, &.{ 256, n, k }, seed, 0.04);
    var q = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q);
    try mlx.check(mlx.mlx_quantize(&q, w, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{}, g.s));
    return .{
        .w = try g.call(mlx.mlx_vector_array_get, .{ q, 0 }),
        .s = try g.call(mlx.mlx_vector_array_get, .{ q, 1 }),
        .b = try g.call(mlx.mlx_vector_array_get, .{ q, 2 }),
        .qp = .{ .bits = 4, .group_size = 64 },
    };
}

fn gather(g: *Graph, x: Array, w: Bank, ids: Array, sorted: bool) !Array {
    const opt = mlx.mlx_optional_int;
    return g.call(mlx.mlx_gather_qmm, .{ x, w.w, w.s, w.b, Array{}, ids, true, opt.some(64), opt.some(4), "affine", Array{}, sorted });
}

test "qwen4_exp q4fuse_cuda: affine gate, up, SwiGLU, down and weighted sum match MLX bytes" {
    if (!mlx.cudaAvailable() or mlx.cudaComputeCapability(.major) != 12 or mlx.cudaComputeCapability(.minor) != 1) return error.SkipZigTest;
    var g = Graph.init(std.testing.allocator, mlx.gpuStream());
    defer g.deinit();
    const gate = try testBank(&g, 2048, 512, 9);
    const up = try testBank(&g, 2048, 512, 10);
    const down = try testBank(&g, 512, 2048, 11);
    for ([_][2]c_int{ .{ 1, 1 }, .{ 1, 2 }, .{ 1, 3 }, .{ 1, 4 }, .{ 4, 1 }, .{ 1, 5 }, .{ 2, 3 }, .{ 7, 1 }, .{ 2, 4 } }) |bs| {
        var t = g.scope();
        defer t.deinit();
        const b, const s = bs;
        const x = try random(&t, &.{ b, s, 2048 }, 12, 1);
        var ids: [64]u32 = undefined;
        for (&ids, 0..) |*id, i| id.* = if (i % 8 == 0) 255 else @intCast((67 * (i % 8) + i / 8) % 256);
        const inds = try t.fromSlice(u32, ids[0..@intCast(b * s * 8)], &.{ b, s, 8 });
        const scores = try random(&t, &.{ b, s, 8 }, 13, 0.2);
        const shared = Shared{ .down = try random(&t, ops.shape(x), 14, 1), .logit = try random(&t, &.{b * s}, 15, 1) };
        const sorted = b * s > 1;
        const pairs = b * s * 8;
        const flat = try t.reshape(inds, &.{pairs});
        const order = if (sorted) try t.argsort(flat, 0) else try t.arange(0, 8, 1, .uint32);
        const inverse = try t.argsort(order, 0);
        const rhs = if (sorted) try t.take(flat, order, 0) else inds;
        const x5 = try t.reshape(x, &.{ b, s, 1, 1, 2048 });
        const lhs = if (sorted) try t.take(try t.reshape(try t.broadcast(x5, &.{ b, s, 8, 1, 2048 }), &.{ pairs, 1, 2048 }), order, 0) else x5;
        const a = try gather(&t, lhs, gate, rhs, sorted);
        const u = try gather(&t, lhs, up, rhs, sorted);
        const product = try t.mul(try t.mul(a, try t.sigmoid(a)), u);
        const d = try gather(&t, product, down, rhs, sorted);
        const act = try t.take(try t.reshape(product, &.{ pairs, 512 }), inverse, 0);
        const projected = try t.reshape(try t.take(try t.reshape(d, &.{ pairs, 2048 }), inverse, 0), &.{ b, s, 8, 2048 });
        const sum = try t.sum(try t.mul(projected, try t.expandDims(scores, -1)), 2, false);
        const gl = try t.reshape(try t.sigmoid(shared.logit), &.{ b, s, 1 });
        const want = try t.add(sum, try t.mul(gl, shared.down));
        for ([_]?Array{ null, gate.w }) |gate_w| {
            const extra = sharedTail(gate_w, shared.down, shared.logit);
            const got = (try decode(&t, x, gate, up, down, inds, scores, extra)) orelse return error.AffineDecodeDeclined;
            try ops.expectBitEqual(got.act, act);
            try ops.expectBitEqual(got.sum, if (gate_w != null) want else sum);
        }
        var wrong = up;
        wrong.qp.group_size = 32;
        try std.testing.expect(try decode(&t, x, gate, wrong, down, inds, scores, shared) == null);
    }
}
