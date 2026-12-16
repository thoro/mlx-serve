//! Optional GB10 block-scaled FP4 prefill for Clef-2 ModelOpt experts.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const A = mlx.mlx_array;
const S = mlx.mlx_stream;

pub const Gate = struct { rows: A, up: A, scales: A, global: A };

const source = @import("../../mlx/kernels.zig").source;
const Kind = enum { pack, gate_up, down };
pub const threads = 128;
pub const names = [_][:0]const u8{ "clef_w4a4_pack", "clef_w4a4_gate_up", "clef_w4a4_down" };
var kernels: [3]?mlx.mlx_fast_cuda_kernel = @splat(null);

fn launch(s: S, kind: Kind, args: []const A, k: c_int, shape: []const c_int, grid: [3]c_int) !A {
    const idx = @backingInt(kind);
    const packing = kind == .pack;
    if (kernels[idx] == null) {
        const inputs: []const [*:0]const u8 = if (packing) &.{"x"} else &.{ "p", "ids", "w", "sc", "rows", "up", "us", "gs" };
        const ins = mlx.mlx_vector_string_new_data(inputs.ptr, inputs.len);
        defer _ = mlx.mlx_vector_string_free(ins);
        const outs = mlx.mlx_vector_string_new_data(&.{"out"}, 1);
        defer _ = mlx.mlx_vector_string_free(outs);
        const body: [:0]const u8 = if (packing) source("plugins/qwen4_exp/kernels/w4a4_pack.cu") else source("plugins/qwen4_exp/kernels/w4a4.cu");
        const header = source("kernels/moe/moe_prefill_cuda_header.cu");
        const kernel = mlx.mlx_fast_cuda_kernel_new(names[idx], ins, outs, body, header, true, 0);
        if (kernel.ctx == null) return error.CudaKernelCreateFailed;
        kernels[idx] = kernel;
    }
    const c = mlx.mlx_fast_cuda_kernel_config_new();
    defer mlx.mlx_fast_cuda_kernel_config_free(c);
    const block = if (packing) @divExact(k, 16) else threads;
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(c, shape.ptr, shape.len, if (packing) .uint32 else .bfloat16));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(c, block * grid[0], grid[1], grid[2]));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(c, block, 1, 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_dtype(c, "T", .bfloat16));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(c, "K", k));
    if (!packing) {
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(c, "N", shape[shape.len - 1]));
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(c, "GU", @intFromBool(kind == .gate_up)));
    }
    const inputs = mlx.mlx_vector_array_new_data(args.ptr, args.len);
    defer _ = mlx.mlx_vector_array_free(inputs);
    var outputs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outputs, kernels[idx].?, inputs, c, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, outputs, 0));
    return y;
}

fn pack(s: S, x: A) !A {
    const m, const k = mlx.getShape(x)[0..2].*;
    // The aligned row holds K nibbles, K/16 scale bytes and the FP32 multiplier.
    return launch(s, .pack, &.{x}, k, &.{ m, @divExact(k, 8) + @divExact(k, 64) + 4 }, .{ m, 1, 1 });
}

fn bank(w: A, sc: A, e: c_int, n: c_int, k: c_int) bool {
    return mlx.mlx_array_dtype(w) == .uint32 and mlx.mlx_array_dtype(sc) == .uint8 and
        std.mem.eql(c_int, mlx.getShape(w), &.{ e, n, @divExact(k, 8) }) and
        std.mem.eql(c_int, mlx.getShape(sc), &.{ e, n, @divExact(k, 16) });
}

/// Sorted ids index contiguous expert banks. Gate and up share a token map and return the SwiGLU product.
pub fn project(s: S, x: A, ids: A, w: A, scales: A, gate: ?Gate) !A {
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(w);
    const is = mlx.getShape(ids);
    if (xs.len != 2 or ws.len != 3 or is.len != 1 or mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(ids) != .uint32) return error.InvalidW4A4Input;
    const k = xs[1];
    const e = ws[0];
    const n = ws[1];
    const r = is[0];
    if ((k != 512 and k != 2048) or n <= 0 or @rem(n, 128) != 0 or e <= 0 or !bank(w, scales, e, n, k)) return error.InvalidW4A4Bank;
    if (gate) |g| {
        if (!bank(g.up, g.scales, e, n, k) or mlx.mlx_array_dtype(g.global) != .bfloat16 or mlx.mlx_array_size(g.global) != e or
            mlx.mlx_array_dtype(g.rows) != .uint32 or !std.mem.eql(c_int, mlx.getShape(g.rows), is)) return error.InvalidW4A4Gate;
    } else if (xs[0] != r) return error.InvalidW4A4Input;
    const p = try pack(s, x);
    defer _ = mlx.mlx_array_free(p);
    const tiles = @divExact(n, if (gate != null) @as(c_int, 64) else 128);
    const splits = std.math.clamp(@divTrunc(r + 32 * e - 1, 32 * e), 1, 8);
    const grid = [3]c_int{ tiles, e, splits };
    if (gate) |g| return launch(s, .gate_up, &.{ p, ids, w, scales, g.rows, g.up, g.scales, g.global }, k, &.{ r, n }, grid);
    return launch(s, .down, &.{ p, ids, w, scales, ids, w, scales, x }, k, &.{ r, 1, n }, grid);
}

const ref = @import("../../sdk/testing/kernel_contract/host.zig");
const bf = @import("qwen4_exp.zig");

fn rounded(x: f64) f64 {
    return bf.bf16ToF32(bf.bf16Rne(@floatCast(x)));
}

fn fixture(g: *ops.Graph, n: usize, k: usize) !A {
    const values = try g.a.alloc(f32, n * k);
    defer g.a.free(values);
    for (values, 0..) |*x, i| {
        const row = i / k;
        const code = if (i % 16 == 0) 7 else (i * 7 + i / 5 + row) % 16;
        const sc = if (i % k < 16) 126 else 78 + (i / 16) % 48;
        x.* = if (row == 0) 0 else @floatCast(ref.e2m1(@intCast(code)) * ref.e4m3(@intCast(sc)) * rowScale(row));
    }
    return g.astype(try g.fromSlice(f32, values, &.{ @intCast(n), @intCast(k) }), .bfloat16);
}

fn rowScale(row: usize) f64 {
    return @as(f64, @floatFromInt(1 + row % 4)) / 256;
}

test "kernel contract qwen4_cuda: clef W4A4 block scales and E2M1 nibbles reconstruct the exact FP4 grid" {
    if (!@import("trunk.zig").Trunk.gb10()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    for ([_]usize{ 512, 2048 }) |k| {
        var g = ops.Graph.init(std.testing.allocator, s);
        defer g.deinit();
        const x = try fixture(&g, 9, k);
        const packed_x = try g.adopt(try pack(s, x));
        const values = try g.astype(x, .float32);
        try ops.evalMany(&.{ packed_x, values });
        const expected = mlx.mlx_array_data_float32(values).?;
        const words = mlx.mlx_array_data_uint32(packed_x).?;
        const stride = k / 8 + k / 64 + 4;
        try std.testing.expectEqual(9 * stride, mlx.mlx_array_size(packed_x));
        for (0..9) |r| {
            const row = words + r * stride;
            const sc: [*]const u8 = @ptrCast(row + k / 8);
            const factor: f32 = @bitCast(row[k / 8 + k / 64]);
            for (0..k) |i| {
                const code = (row[i / 8] >> @intCast((i % 8) * 4)) & 15;
                try std.testing.expectEqual(@as(f64, expected[r * k + i]), ref.e2m1(@intCast(code)) * ref.e4m3(sc[i / 16]) * factor);
            }
        }
    }
}

test "kernel contract qwen4_cuda: clef W4A4 rounds off-grid BF16 activations to the nearest representable value" {
    if (!@import("trunk.zig").Trunk.gb10()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var g = ops.Graph.init(std.testing.allocator, s);
    defer g.deinit();
    var values: [512]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(71);
    for (&values) |*v| v.* = rng.random().float(f32) * 11 - 5;
    const input = try g.astype(try g.fromSlice(f32, &values, &.{ 1, 512 }), .bfloat16);
    const packed_x = try g.adopt(try pack(s, input));
    try ops.evalMany(&.{packed_x});
    const words = mlx.mlx_array_data_uint32(packed_x).?;
    const scales: [*]const u8 = @ptrCast(words + 512 / 8);
    const global: f32 = @bitCast(words[512 / 8 + 512 / 64]);
    var peak: f64 = 0;
    for (values) |v| peak = @max(peak, @abs(rounded(v)));
    try std.testing.expectApproxEqRel(peak / (6 * 448), @as(f64, global), 1e-6);
    for (0..32) |block| {
        var top: f64 = 0;
        for (values[block * 16 ..][0..16]) |v| top = @max(top, @abs(rounded(v)));
        const scale = ref.e4m3(scales[block]) * global;
        for (0..127) |c| try std.testing.expect(@abs(top - 6 * scale) <= @abs(top - 6 * ref.e4m3(@intCast(c)) * global) + 1e-6);
        for (block * 16..block * 16 + 16) |i| {
            const code: u8 = @intCast((words[i / 8] >> @intCast((i % 8) * 4)) & 15);
            const err = @abs(rounded(values[i]) - ref.e2m1(code) * scale);
            for (0..16) |c| try std.testing.expect(err <= @abs(rounded(values[i]) - ref.e2m1(@intCast(c)) * scale) + 1e-6);
        }
    }
}

test "kernel contract qwen4_cuda: clef W4A4 mapped gate and up and contiguous down agree with f64 across empty experts and tails" {
    if (!@import("trunk.zig").Trunk.gb10()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    for ([_]bool{ true, false }) |gu| {
        var g = ops.Graph.init(std.testing.allocator, s);
        defer g.deinit();
        const k: usize = if (gu) 2048 else 512;
        const n: usize = if (gu) 512 else 2048;
        const e = 3;
        const r = 99;
        var ids: [r]u32 = undefined;
        var rows: [r]u32 = undefined;
        for (0..r) |i| {
            ids[i] = if (i < 17) 0 else 2;
            rows[i] = @intCast(if (gu) i * 11 % 23 else i);
        }
        const x = try fixture(&g, if (gu) 23 else r, k);
        const map = try g.fromSlice(u32, &rows, &.{r});
        const sorted = try g.fromSlice(u32, &ids, &.{r});
        const global = try g.astype(try g.fromSlice(f32, &.{ 1.0 / 128.0, 1, 1.0 / 256.0 }, &.{e}), .bfloat16);
        const weights = try g.a.alloc(u32, e * n * k / 8);
        defer g.a.free(weights);
        var rng = std.Random.DefaultPrng.init(19);
        rng.random().bytes(std.mem.sliceAsBytes(weights));
        const scales = try g.a.alloc(u8, e * n * k / 16);
        defer g.a.free(scales);
        for (scales) |*v| v.* = rng.random().intRangeAtMost(u8, 12, 44);
        const w = try g.fromSlice(u32, weights, &.{ e, @intCast(n), @intCast(k / 8) });
        const sc = try g.adopt(mlx.mlx_array_new_data(scales.ptr, &.{ e, @as(c_int, @intCast(n)), @as(c_int, @intCast(k / 16)) }, 3, .uint8));
        const up = try g.call(mlx.mlx_bitwise_xor, .{ w, try g.fromSlice(u32, &.{0xffffffff}, &.{1}) });
        const gate: ?Gate = if (gu) .{ .rows = map, .up = up, .scales = sc, .global = global } else null;
        const output = try g.adopt(try project(s, x, sorted, w, sc, gate));
        const actual = try g.astype(output, .float32);
        const values = try g.astype(x, .float32);
        try ops.evalMany(&.{ actual, values });
        const inputs = mlx.mlx_array_data_float32(values).?;
        const got = mlx.mlx_array_data_float32(actual).?;
        try std.testing.expectEqual(r * n, mlx.mlx_array_size(output));
        for ([_]usize{ 0, 1, 8, 15, 16, 17, 18, 31, 32, 63, 64, 80, 81, 98 }) |i| {
            for (0..33) |j| {
                const col = if (j == 32) n - 1 else (j * 131) % n;
                var a: f64 = 0;
                var b: f64 = 0;
                for (0..k) |l| {
                    const p = (ids[i] * n + col) * k + l;
                    const code: u8 = @intCast((weights[p / 8] >> @intCast((l % 8) * 4)) & 15);
                    const scaled = inputs[rows[i] * k + l] * ref.e4m3(scales[p / 16]);
                    a += scaled * ref.e2m1(code);
                    b += scaled * ref.e2m1(code ^ 15);
                }
                const want = if (gu) blk: {
                    const v = rounded(rounded(a) / (if (ids[i] == 0) @as(f64, 128) else 256));
                    break :blk rounded(rounded(v * rounded(1 / (1 + @exp(-v)))) * rounded(b));
                } else rounded(a);
                try std.testing.expectApproxEqAbs(want, @as(f64, got[i * n + col]), 0.001 + 0.02 * @abs(want));
            }
        }
    }
}
