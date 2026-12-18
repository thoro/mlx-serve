//! Dense projections for GLM pair verification. The weight is the loader's [K,N] transpose view.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const Graph = @import("../../mlx/ops.zig").Graph;
const trunk = @import("../../sdk/bases/kda_hybrid/trunk.zig");
const eachRows = @import("../../sdk/bases/blocks/linear.zig").eachRows;
const Array = mlx.mlx_array;

const log = @import("../../sdk/util/log.zig");
pub const source = @import("../../mlx/kernels.zig").source("plugins/glm5_next/kernels/bf16_rows.metal");
pub const inputs: []const [*:0]const u8 = &.{ "x", "weight" };
pub const outputs: []const [*:0]const u8 = &.{"out"};
var kernel: ?mlx.mlx_fast_metal_kernel = null;
pub const max_rows = @import("../../sdk/bases/kda_hybrid/pair_state.zig").max_rows;
var logged: [max_rows - 1]u8 = @splat(0);
pub var test_launches: usize = 0;
pub var test_last_width: usize = 0;

pub fn supported(k: usize, n: usize) bool {
    // MLX changes the lane layout for short K and splits K for narrow outputs.
    return n >= 4096 and n % 32 == 0 and k >= 128 and k % 128 == 0 and
        k < 16 * n and k <= std.math.maxInt(u32) / n;
}

pub fn threadsPerOutput(rows: usize) c_int {
    return if (rows <= 4) 8 else if (rows <= 8) 16 else 32;
}

const Call = struct {
    s: mlx.mlx_stream,
    wt: Array,

    fn one(c: Call, x: Array) !Array {
        var y = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(y);
        try mlx.check(mlx.mlx_matmul(&y, x, c.wt, c.s));
        return y;
    }

    pub fn run(c: Call, x: Array) !Array {
        if (kernel == null) {
            const iv = mlx.mlx_vector_string_new_data(inputs.ptr, inputs.len);
            defer _ = mlx.mlx_vector_string_free(iv);
            const ov = mlx.mlx_vector_string_new_data(outputs.ptr, outputs.len);
            defer _ = mlx.mlx_vector_string_free(ov);
            const handle = mlx.mlx_fast_metal_kernel_new("glm5_bf16_rows", iv, ov, source, "", true, false);
            if (handle.ctx == null) return error.MetalKernelCompileFailed;
            kernel = handle;
        }
        const sh = mlx.getShape(x);
        const r = sh[sh.len - 2];
        const k = sh[sh.len - 1];
        const n = mlx.getShape(c.wt)[1];
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, n * threadsPerOutput(@intCast(r)), 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
        const shape = [_]c_int{ 1, r, n };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, shape[3 - sh.len ..].ptr, sh.len, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "R", r));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", n));
        // Undo the loader's view before MLX enforces contiguous kernel inputs.
        var g = Graph.init(std.heap.c_allocator, c.s);
        defer g.deinit();
        const w = try g.transpose(c.wt, &.{ 1, 0 });
        if (@import("builtin").is_test) {
            test_launches += 1;
            test_last_width = @intCast(r);
        }
        return @import("../../sdk/quant/fp8_block128.zig").applyKernel(kernel.?, cfg, &.{ x, w }, c.s);
    }
};

/// One weight read for the whole verify window.
pub fn project(s: mlx.mlx_stream, x: Array, wt: Array) !?Array {
    return projectFor(s, x, wt, false);
}

fn projectFor(s: mlx.mlx_stream, x: Array, wt: Array, pad: bool) !?Array {
    const sh = mlx.getShape(x);
    const w = mlx.getShape(wt);
    if ((sh.len != 2 and !(sh.len == 3 and sh[0] == 1)) or w.len != 2 or
        sh[sh.len - 1] != w[0] or !supported(@intCast(w[0]), @intCast(w[1])) or
        mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(wt) != .bfloat16 or !mlx.streamIsGpu(s)) return null;
    const rows = sh[sh.len - 2];
    if (rows < 1 or rows > max_rows) return null;
    if (mlx.arrayStridesIfAvailable(wt)) |st| {
        if (st[0] != 1 or st[1] != w[0]) return null;
    }
    const call: Call = .{ .s = s, .wt = wt };
    return if (pad) try @import("verify_rows.zig").tiled(s, x, max_rows, call) else try call.run(x);
}

/// Pair verify only. Return an owned array with the same shape and words as one MLX matmul per row.
pub fn matmul(m: *const trunk.Model, x: Array, wt: Array) !Array {
    const sh = mlx.getShape(x);
    const rows = sh[sh.len - 2];
    if (m.pair_options.exact_rows and rows >= 2 and rows <= max_rows and m.dist != null and m.dist.?.world_size == 2) {
        if (try projectFor(m.s, x, wt, m.pair_options.copy_enabled)) |y| {
            const w = mlx.getShape(wt);
            const bit: u8 = switch (w[1]) {
                12288 => 1,
                77440 => 2,
                else => if (w[0] == 4096) 4 else 8,
            };
            const seen = &logged[@intCast(rows - 2)];
            if (seen.* & bit == 0) {
                seen.* |= bit;
                log.info("[glm5-decode] rank={d} exact_rows engaged rows={d} k={d} n={d}\n", .{ m.dist.?.rank, rows, w[0], w[1] });
            }
            return y;
        }
    }
    return eachRows(x, 1, m.s, Call{ .s = m.s, .wt = wt }, Call.one);
}

test "glm5_next pair: exact BF16 rows select the unsplit one-row GEMV geometry" {
    const t = std.testing;
    for ([_]usize{ 4096, 12288, 77440 }) |n| try t.expect(supported(4096, n));
    try t.expect(supported(1536, 4096));
    try t.expect(supported(128, 4096));
    try t.expect(!supported(64, 4096));
    try t.expect(!supported(4096, 128));
    try t.expect(!supported(4096, 32));
    try t.expect(!supported(65536, 4096));
    try t.expect(!supported(4095, 4096));
    try t.expect(!supported(4096, 4097));
}

test "glm5_next pair: exact BF16 rows fall back to serial matmul on CPU" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(t.allocator, s);
    defer g.deinit();
    var m: trunk.Model = undefined;
    m.s = s;
    m.dist = .{ .world_size = 2, .all_sum = undefined, .all_gather = undefined };
    const x = try g.fromSlice(f32, &.{ 1, 2, 3, 4, 5, 6 }, &.{ 1, 3, 2 });
    const wt = try g.fromSlice(f32, &.{ 2, -3, 1, 2 }, &.{ 2, 2 });
    for ([_]bool{ false, true }) |on| {
        m.pair_options = .{ .exact_rows = on };
        for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }) |dt| {
            const y = try g.adopt(try matmul(&m, try g.astype(x, dt), try g.astype(wt, dt)));
            try t.expectEqual(dt, mlx.mlx_array_dtype(y));
            try t.expectEqualSlices(c_int, &.{ 1, 3, 2 }, mlx.getShape(y));
            const out = try g.astype(y, .float32);
            try mlx.check(mlx.mlx_array_eval(out));
            try t.expectEqualSlices(f32, &.{ 4, 1, 10, -1, 16, -3 }, mlx.mlx_array_data_float32(out).?[0..6]);
        }
    }
}
