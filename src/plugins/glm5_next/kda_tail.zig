//! Dense BF16 second stages, conv, recurrence and gated norm for GLM pair rows.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const Graph = @import("../../mlx/ops.zig").Graph;
const log = @import("../../sdk/util/log.zig");
const trunk = @import("../../sdk/bases/kda_hybrid/trunk.zig");
const Slots = @import("../../sdk/bases/kda_hybrid/slots.zig").Slots;
const recur = @import("../../sdk/blocks/kda/recurrence.zig");
const gdn = @import("../../sdk/blocks/gdn/decode_fused.zig");
const Array = mlx.mlx_array;

pub const source = @import("../../mlx/kernels.zig").source("plugins/glm5_next/kernels/kda_tail.metal");
pub const inputs = [_][*:0]const u8{ "qkv", "conv_state", "conv_w", "a1", "z1", "b_in", "a2", "z2", "A_log", "dt_bias", "state_in", "norm_w", "lower_bound", "eps" };
pub const outputs = [_][*:0]const u8{ "out", "conv_out", "state_out" };

pub const Inputs = struct {
    qkv: Array,
    conv_state: Array,
    conv_w: Array,
    a1: Array,
    z1: Array,
    b_in: Array,
    a2: Array,
    z2: Array,
    A_log: Array,
    dt_bias: Array,
    state_in: Array,
    norm_w: Array,
    lower_bound: Array,
    eps: Array,

    pub fn arrays(x: Inputs) [inputs.len]Array {
        var args: [inputs.len]Array = undefined;
        inline for (inputs, &args) |name, *a| a.* = @field(x, std.mem.span(name));
        return args;
    }
};

var kernel: ?mlx.mlx_fast_metal_kernel = null;
pub var test_windows: usize = 0;
var launchable: [4]?bool = @splat(null);
var engaged = false;

fn getKernel() !mlx.mlx_fast_metal_kernel {
    if (kernel) |k| return k;
    const iv = mlx.mlx_vector_string_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outputs, outputs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    // Keep MLX's Safe math mode. Fast math changes BF16 output words.
    const k = mlx.mlx_fast_metal_kernel_new("glm5_kda_tail", iv, ov, source, "", true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    kernel = k;
    return k;
}

pub fn launch(g: *Graph, heads: c_int, x: Inputs) !?[3]Array {
    if (!mlx.streamIsGpu(g.s)) return null;
    const rows = mlx.getShape(x.qkv)[1];
    const window = rows > 1;
    const ok = &launchable[@as(usize, @intFromBool(heads == 1)) + (if (window) @as(usize, 2) else 0)];
    if (ok.* == false) return null;
    const w = heads * 128;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, heads * 1024, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 1024, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{ 1, rows, w }, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{ 1, if (window) rows + 3 else 3, 3 * w }, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{ rows, heads, 128, 128 }, 4, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HEADS", heads));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "WINDOW", @intFromBool(window)));
    const iv = mlx.mlx_vector_array_new_data(&x.arrays(), inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, try getKernel(), iv, cfg, g.s));
    if (mlx.mlx_vector_array_size(ov) != outputs.len) return error.MetalKernelBadOutputCount;
    var out: [3]Array = undefined;
    for (&out, 0..) |*a, i| a.* = try g.call(mlx.mlx_vector_array_get, .{ ov, i });
    if (ok.* == null) {
        mlx.check(mlx.mlx_array_eval(out[2])) catch |err| {
            if (err != error.MlxError or !mlx.takeErrorIf("Thread group size")) return err;
            ok.* = false;
            log.info("[glm5-decode] kda_tail declined at 1024 threads\n", .{});
            return null;
        };
        ok.* = true;
        if (window) log.info("[glm5-decode] kda_rows engaged heads={d}\n", .{heads});
    }
    if (@import("builtin").is_test and window) test_windows += 1;
    return out;
}

fn matches(a: Array, dt: mlx.mlx_dtype, shape: []const c_int) bool {
    return a.ctx != null and mlx.mlx_array_dtype(a) == dt and std.mem.eql(c_int, mlx.getShape(a), shape);
}

fn dense(l: *const trunk.Linear, w: c_int) bool {
    return l.s.ctx == null and l.b.ctx == null and l.ext == null and l.lora_count == 0 and
        matches(l.w, .bfloat16, &.{ 128, w });
}

pub fn step(m: *trunk.Model, sl: Slots, li: u32, x: Array, la: *const trunk.Kda) !?Array {
    return projected(m, sl, li, x, la, null);
}

pub fn projected(m: *trunk.Model, sl: Slots, li: u32, x: Array, la: *const trunk.Kda, given: ?@import("../../sdk/bases/kda_hybrid/kda.zig").Pre) !?Array {
    const c = m.c;
    const heads = c.linear_num_value_heads;
    if (heads != 32 and !(@import("builtin").is_test and heads == 1)) return null;
    if (launchable[@intFromBool(heads == 1)] == false or c.linear_num_key_heads != heads or
        c.linear_key_head_dim != 128 or c.linear_value_head_dim != 128 or c.linear_conv_kernel_dim != 4 or
        c.kda_gate_lower_bound == 0 or la.in.built() or la.qkv.w.ctx == null) return null;
    const h: c_int = @intCast(heads);
    const w = h * 128;
    const conv = sl.state(0, li, .conv);
    const state = sl.state(0, li, .ssm);
    if (!matches(conv, .bfloat16, &.{ 1, 3, 3 * w }) or !matches(state, .float32, &.{ 1, h, 128, 128 }) or
        !matches(la.conv_w, .bfloat16, &.{ 3 * w, 4, 1 }) or !matches(la.norm_w, .bfloat16, &.{128}) or
        !matches(la.a_log_h, .float32, &.{h}) or !matches(la.dt_f32, .float32, &.{w}) or
        !dense(&la.a2, w) or !dense(&la.z2, w)) return null;
    if (!gdn.gdnDecodeFusedEnabled() or gdn.gdn_prework_override == false or
        !recur.serves(m.s, h, h, 128, 128, .bfloat16, .float32)) return null;

    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    const qkv = if (given) |p| p.qkv else try g.adopt(try m.mm(&la.qkv, x));
    const z1 = if (given) |p| p.z else try g.adopt(try m.mm(&la.z, x));
    const a1 = if (given) |p| p.a else try g.adopt(try m.mm(&la.a, x));
    const b = if (given) |p| p.b else try g.adopt(try m.mm(&la.b, x));
    const rows = mlx.getShape(x)[1];
    if (!matches(qkv, .bfloat16, &.{ 1, rows, 3 * w }) or !matches(a1, .bfloat16, &.{ 1, rows, 128 }) or
        !matches(z1, .bfloat16, &.{ 1, rows, 128 }) or !matches(b, .bfloat16, &.{ 1, rows, h })) return null;
    const out = try launch(&g, h, .{
        .qkv = qkv,
        .conv_state = conv,
        .conv_w = la.conv_w,
        .a1 = a1,
        .z1 = z1,
        .b_in = b,
        // Undo the loader's transpose views so the kernel reads contiguous rows.
        .a2 = try g.transpose(la.a2.w, &.{ 1, 0 }),
        .z2 = try g.transpose(la.z2.w, &.{ 1, 0 }),
        .A_log = la.a_log_h,
        .dt_bias = la.dt_f32,
        .state_in = state,
        .norm_w = la.norm_w,
        .lower_bound = try g.scalar(c.kda_gate_lower_bound, .float32),
        .eps = try g.scalar(c.rms_norm_eps, .float32),
    }) orelse return null;
    const y = if (given != null) g.escape(out[0]) else try m.mm(&la.out, out[0]);
    errdefer _ = mlx.mlx_array_free(y);
    if (rows > 1) {
        const saved = &m.pair_state.saved[li];
        for (saved[0..@intCast(rows)], 0..) |*entry, i| {
            const r: c_int = @intCast(i);
            const conv_view = try g.sliceAxis(out[1], 1, r + 1, r + 4);
            const state_view = try g.sliceAxis(out[2], 0, r, r + 1);
            entry.* = .{ .conv_state = g.escape(conv_view), .ssm_state = g.escape(state_view), .initialized = true };
        }
        const last = saved[@intCast(rows - 1)];
        try sl.setState(0, li, .conv, last.conv_state);
        try sl.setState(0, li, .ssm, last.ssm_state);
    } else {
        try sl.setState(0, li, .conv, out[1]);
        try sl.setState(0, li, .ssm, out[2]);
    }
    if (!engaged) {
        engaged = true;
        log.info("[glm5-decode] rank={d} kda_tail engaged\n", .{m.dist.?.rank});
    }
    @import("pair.zig").Trace.note(m, li, .kda_tail);
    return y;
}
