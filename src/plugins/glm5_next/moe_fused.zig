//! GLM-5.3-Flash's one-kernel MoE decode (`glm5.moeDecode`, affine banks, up to `MOE_DECODE_MAX_ROWS` rows), the
//! shared `Moe` block's `fused` arm on GLM's routed layers (the trunk's `Hooks.fused_decode`).

const mlx = @import("../../mlx/ffi.zig");
const moe = @import("../../sdk/bases/blocks/moe.zig");
const Linear = @import("../../sdk/bases/blocks/linear.zig").Linear;
const glm5 = @import("glm5_next.zig");

const fp = @import("../../sdk/quant/fp8_dynamic.zig");
const Array = mlx.mlx_array;

/// GLM's routed + shared experts in two dispatches; null (another quant mode, geometry or device) takes the block's
/// arms.
pub fn fusedDecode(f: *const moe.Fused, w: *const moe.Moe.Weights, s: mlx.mlx_stream, x: Array, inds: Array, scores: Array) !?Array {
    const se = &(w.shared orelse return null);
    inline for (.{ w.gate.qp, w.up.qp, w.down.qp }) |qp| if (qp.mode != .affine) return null;
    inline for (.{ se.gate, se.up, se.down }) |l| if (l.mode != .affine or l.s.ctx == null) return null;
    const k: c_int = @intCast(mlx.mlx_array_size(inds));
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, inds, &[_]c_int{k}, 1, s));
    var ids = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids);
    try mlx.check(mlx.mlx_astype(&ids, flat, .uint32, s));
    var sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc);
    try mlx.check(mlx.mlx_reshape(&sc, scores, &[_]c_int{k}, 1, s));
    const y = (try glm5.moeDecode(s, x, ids, sc, qb(w.gate), qb(w.up), qb(w.down), ql(se.gate), ql(se.up), ql(se.down), f.limit)) orelse return null;
    defer _ = mlx.mlx_array_free(y);
    const xs = mlx.getShape(x);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, y, xs.ptr, xs.len, s));
    return out;
}

fn qb(b: moe.Bank) glm5.QBank {
    return .{ .w = b.w, .s = b.s, .b = b.b, .bits = b.qp.bits, .gs = b.qp.group_size };
}

fn ql(l: Linear) glm5.QBank {
    return .{ .w = l.w, .s = l.s, .b = l.b, .bits = l.bits, .gs = l.group_size };
}

/// The one-row path sums each F32 partial across ranks before weighting.
pub fn fp8Partials(s: mlx.mlx_stream, x: Array, ids: ?Array, gate: fp.Weight, up: fp.Weight, down: fp.Weight) !Array {
    return fp8PartialsTimed(s, x, ids, gate, up, down, .{});
}

pub const Prompt = struct {
    routes: ?fp.Routes = null,
    profile: ?*@import("../../sdk/bases/kda_hybrid/pair_prefill.zig").Profile = null,
    quant: ?Array = null,
    submit_gate: bool = false,
    shared: ?Array = null,
    paired_down: bool = false,
    wide_quant: ?*u32 = null,
    mode: fp.Gemm = .baseline,
    dtype: mlx.mlx_dtype = .float32,
};

pub fn fp8PartialsTimed(s: mlx.mlx_stream, x: Array, ids: ?Array, gate: fp.Weight, up: fp.Weight, down: fp.Weight, prompt: Prompt) !Array {
    const profile = prompt.profile;
    const mode: fp.Gemm = if (mlx.getShape(x)[0] > 16) prompt.mode else .baseline;
    const routes = if (prompt.routes) |r| r else if (ids) |v| try fp.Routes.initPrompt(v, mlx.getShape(gate.codes)[0], mode, prompt.paired_down, s) else null;
    defer if (prompt.routes == null) {
        if (routes) |r| r.deinit();
    };
    if (profile) |p| if (routes) |r| {
        if (r.starts) |a| try p.mark(.moe_sort, &.{ r.order.?, a[0], a[1] }) else if (r.order) |order| try p.mark(.moe_sort, &.{order});
    };
    const q = prompt.quant orelse try fp.quantizeGrouped(x, ids != null, mode, prompt.wide_quant, s);
    defer if (prompt.quant == null) {
        _ = mlx.mlx_array_free(q);
    };
    if (prompt.quant == null) if (profile) |p| try p.mark(.moe_quant, &.{q});
    const mid = try fp.projectFor(q, gate, up, routes, 10, .bfloat16, mode, s);
    defer _ = mlx.mlx_array_free(mid);
    if (prompt.submit_gate) {
        const asyncMany = @import("../../mlx/ops.zig").asyncMany;
        if (prompt.shared) |shared| try asyncMany(&.{ mid, shared }) else try asyncMany(&.{mid});
    }
    if (profile) |p| try p.mark(.moe_gate_up, &.{mid});
    const hidden = try fp.quantizeGrouped(mid, ids != null, mode, prompt.wide_quant, s);
    defer _ = mlx.mlx_array_free(hidden);
    if (profile) |p| try p.mark(.moe_quant, &.{hidden});
    const result = try fp.project(hidden, down, null, routes, 0, prompt.dtype, s);
    errdefer _ = mlx.mlx_array_free(result);
    if (profile) |p| try p.mark(.moe_down, &.{result});
    return result;
}

pub const combine_source = @import("../../mlx/kernels.zig").source("plugins/glm5_next/kernels/combine.metal");
pub const combine_inputs: []const [*:0]const u8 = &.{ "down", "weights", "shared" };
var combine_kernel: ?mlx.mlx_fast_metal_kernel = null;

pub fn combine(s: mlx.mlx_stream, down: Array, weights: Array, shared: Array, dt: mlx.mlx_dtype) !Array {
    const block = @import("../../sdk/quant/fp8_block128.zig");
    const sh = mlx.getShape(shared);
    const ws = mlx.getShape(weights);
    const ds = mlx.getShape(down);
    if (!mlx.streamIsGpu(s) or sh.len != 2 or ws.len != 2 or ds.len != 2 or
        sh[0] != ws[0] or sh[0] < 2 or ws[1] < 1 or ws[1] > 8 or @rem(sh[1], 4) != 0 or
        ds[0] != sh[0] * ws[1] or ds[1] != sh[1] or (dt != .float32 and dt != .bfloat16)) return error.InvalidFp8Combine;
    for ([_]Array{ down, weights, shared }) |v| if (mlx.mlx_array_dtype(v) != .float32) return error.InvalidFp8Combine;
    const k = try block.kernel(&combine_kernel, "glm5_fp8_combine", combine_inputs, "out", combine_source, "");
    const c = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, sh.ptr, sh.len, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divExact(sh[1], 4), sh[0], 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, @min(128, @divExact(sh[1], 4)), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOP", ws[1]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
    return block.applyKernel(k, c, &.{ down, weights, shared }, s);
}

pub fn combineOps(g: *@import("../../mlx/ops.zig").Graph, routed: Array, weights: Array, shared: Array) !Array {
    const ws = mlx.getShape(weights);
    const slots = try g.reshape(routed, &.{ ws[0], ws[1], -1 });
    const weighted = try g.mul(slots, try g.reshape(weights, &.{ ws[0], ws[1], 1 }));
    return g.add(try g.sum(weighted, 1, false), shared);
}

test "fp8 dynamic: GLM shared and routed down stay unweighted F32 before the rank sum" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const t = @import("std").testing;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var w: [2 * 128 * 128]u8 = @splat(0);
    for (0..256) |i| w[i * 128] = 0x38;
    const sc = [_]f32{ 1, 2 };
    const bank = fp.Weight{ .codes = mlx.mlx_array_new_data(&w, &.{ 2, 128, 128 }, 3, .uint8), .grid = mlx.mlx_array_new_data(&sc, &.{ 2, 1, 1 }, 3, .float32) };
    defer bank.deinit();
    const shared = fp.Weight{ .codes = mlx.mlx_array_new_data(&w, &.{ 128, 128 }, 2, .uint8), .grid = mlx.mlx_array_new_data(&sc, &.{ 1, 1 }, 2, .float32) };
    defer shared.deinit();
    const input: [128]u16 = @splat(0x4140);
    const x = mlx.mlx_array_new_data(&input, &.{ 1, 128 }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(x);
    const ids = mlx.mlx_array_new_data(&[_]u32{ 1, 0 }, &.{ 1, 2 }, 2, .uint32);
    defer _ = mlx.mlx_array_free(ids);
    for ([_]bool{ false, true }) |routed| {
        const a = if (routed) bank else shared;
        const y = try fp8Partials(s, x, if (routed) ids else null, a, a, a);
        defer _ = mlx.mlx_array_free(y);
        try mlx.check(mlx.mlx_array_eval(y));
        try t.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(y));
        const values = mlx.mlx_array_data_float32(y).?;
        for (0..mlx.mlx_array_size(y)) |i| try t.expectEqual(@as(f32, if (routed and i < 128) 200 else 100), values[i]);
    }
}
