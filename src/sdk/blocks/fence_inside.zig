//! Kernels that ring for the CPU or wait for it inside their own launch, in place of MLX's launch before or behind them
//! (patches/mlx-metal-fence-inside.patch). MLX goes by the text: one that names `Y_fence_ring` signals its output Y itself, one
//! that names `X_fence_wait` waits itself for its input X. Where the array does not cross, the value is 0 and both do nothing.
//! A text that names a fence and does not serve it would hang the pair or read too early: build every such kernel behind `check`.
const std = @import("std");
const kernelSource = @import("../../mlx/kernels.zig").source;
const mlx = @import("../../mlx/ffi.zig");

/// Goes before the kernel's own header.
pub const HEADER = kernelSource("kernels/common/fence_inside.metal");

/// How many arrays crossed with their kernel waiting (`[0]`) or ringing (`[1]`) itself since the process began. Null: this MLX
/// has no such kernels, and their texts do not compile.
pub fn counts() ?[2]u64 {
    const S = struct {
        var looked: bool = false;
        var f: ?*const fn (*u64, *u64) callconv(.c) void = null;
    };
    if (!S.looked) {
        S.looked = true;
        if (std.c.dlopen(null, .{ .LAZY = true })) |self| S.f = @ptrCast(@alignCast(std.c.dlsym(self, "mlx_metal_fence_inside_counts")));
    }
    var n: [2]u64 = undefined;
    (S.f orelse return null)(&n[0], &n[1]);
    return n;
}

pub const Fences = struct {
    /// Outputs the kernel rings for.
    rings: []const []const u8 = &.{},
    /// Inputs it waits for.
    waits: []const []const u8 = &.{},
};

/// Whether `text` serves the fences it is said to serve, and no other: the call with its own buffer and value once each, the
/// values through `mlxserve_ring_put` or `mlxserve_wait_get`, the wait before the first of them.
pub fn check(text: []const u8, f: Fences) error{FenceTextMismatch}!void {
    if (rows(text, "_fence_ring") != f.rings.len or rows(text, "_fence_wait") != f.waits.len) return error.FenceTextMismatch;
    var buf: [256]u8 = undefined;
    for (f.rings) |y| {
        const call = std.fmt.bufPrint(&buf, "mlxserve_ring({s}_fence_ring, {s}_fence_ring_value, ", .{ y, y }) catch return error.FenceTextMismatch;
        const at = only(text, call) orelse return error.FenceTextMismatch;
        const put = std.fmt.bufPrint(&buf, "mlxserve_ring_put({s} + ", .{y}) catch return error.FenceTextMismatch;
        const last = lastCode(text, put) orelse return error.FenceTextMismatch;
        if (last > at) return error.FenceTextMismatch;
    }
    for (f.waits) |x| {
        const call = std.fmt.bufPrint(&buf, "mlxserve_wait({s}_fence_wait, {s}_fence_wait_value)", .{ x, x }) catch return error.FenceTextMismatch;
        const at = only(text, call) orelse return error.FenceTextMismatch;
        const get = std.fmt.bufPrint(&buf, "mlxserve_wait_get({s}, ", .{x}) catch return error.FenceTextMismatch;
        const first = nextCode(text, get, 0) orelse return error.FenceTextMismatch;
        const all = std.mem.indexOfPos(u8, text, at, "threadgroup_barrier(metal::mem_flags::mem_device);\nmlxserve_fence_system();") orelse return error.FenceTextMismatch;
        if (first < all) return error.FenceTextMismatch;
    }
}

/// How often `suffix` ends a name, in comments too: MLX does not tell them from code. A value's name goes on behind it.
fn rows(text: []const u8, suffix: []const u8) usize {
    var n: usize = 0;
    var at: usize = 0;
    while (std.mem.indexOfPos(u8, text, at, suffix)) |i| {
        at = i + suffix.len;
        if (at == text.len or !(std.ascii.isAlphanumeric(text[at]) or text[at] == '_')) n += 1;
    }
    return n;
}

/// The next `what` that is not behind `//` on its line.
fn nextCode(text: []const u8, what: []const u8, from: usize) ?usize {
    var at = from;
    while (std.mem.indexOfPos(u8, text, at, what)) |i| : (at = i + 1) if (!inComment(text, i)) return i;
    return null;
}

fn lastCode(text: []const u8, what: []const u8) ?usize {
    var last: ?usize = null;
    var at: usize = 0;
    while (nextCode(text, what, at)) |i| : (at = i + 1) last = i;
    return last;
}

fn only(text: []const u8, what: []const u8) ?usize {
    const i = nextCode(text, what, 0) orelse return null;
    return if (nextCode(text, what, i + 1) == null) i else null;
}

fn inComment(text: []const u8, at: usize) bool {
    const line = if (std.mem.lastIndexOfScalar(u8, text[0..at], '\n')) |n| n + 1 else 0;
    return std.mem.indexOf(u8, text[line..at], "//") != null;
}

// ── tests ──

const testing = std.testing;
extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, over: c_int) c_int;

const ring_text =
    \\const uint g = threadgroup_position_in_grid.x;
    \\uint4 a = uint4(uint(x[4 * g]), uint(x[4 * g + 1]), uint(x[4 * g + 2]), uint(x[4 * g + 3]));
    \\for (int i = 0; i < SPIN; ++i) a = a * 5u + 7u;
    \\const vec<ushort, 4> v = vec<ushort, 4>(a & 0xffffu);
    \\if (thread_index_in_threadgroup != 0) return;
    \\mlxserve_ring_put(y + 4 * g, v.x, v.y);
    \\mlxserve_ring_put(y + 4 * g + 2, v.z, v.w);
    \\mlxserve_ring(y_fence_ring, y_fence_ring_value, threadgroups_per_grid.x);
;
const wait_text =
    \\if (thread_index_in_threadgroup == 0) mlxserve_wait(x_fence_wait, x_fence_wait_value);
    \\threadgroup_barrier(metal::mem_flags::mem_device);
    \\mlxserve_fence_system();
    \\const uint i = thread_position_in_grid.x;
    \\y[i] = mlxserve_wait_get(x, i) * ushort(3) + mlxserve_wait_get(x, uint(N) - 1u - i) + z[i];
;

test "fence inside: a text serves the fences it is said to serve, or is refused" {
    try check(ring_text, .{ .rings = &.{"y"} });
    try check(wait_text, .{ .waits = &.{"x"} });
    try check("y[0] = x[0];", .{});
    const bad = [_]struct { []const u8, Fences }{
        .{ "y[0] = x[0];", .{ .rings = &.{"y"} } }, // said, not in the text
        .{ ring_text, .{} }, // in the text, not said
        .{ ring_text, .{ .rings = &.{"z"} } },
        .{ ring_text ++ "\n" ++ ring_text, .{ .rings = &.{"y"} } },
        .{ "y[0] = x[0]; // y_fence_ring", .{} }, // MLX would leave its launch out
        .{ "// mlxserve_ring(y_fence_ring, y_fence_ring_value, 1);\nmlxserve_ring_put(y + 0, a, b);", .{ .rings = &.{"y"} } },
        .{ "mlxserve_ring(y_fence_ring, y_fence_ring_value, 1);\nmlxserve_ring_put(y + 0, a, b);", .{ .rings = &.{"y"} } }, // the value first
        .{ "y[0] = a;\nmlxserve_ring(y_fence_ring, y_fence_ring_value, 1);", .{ .rings = &.{"y"} } }, // not through the caches
        .{ wait_text, .{} },
        .{ "const ushort e = mlxserve_wait_get(x, 0);\n" ++ wait_text, .{ .waits = &.{"x"} } }, // read before the wait
        .{ "mlxserve_wait(x_fence_wait, x_fence_wait_value);\ny[0] = mlxserve_wait_get(x, 0);", .{ .waits = &.{"x"} } }, // no barrier
    };
    for (bad) |b| try testing.expectError(error.FenceTextMismatch, check(b[0], b[1]));
}

const Kernels = struct {
    ring: mlx.mlx_fast_metal_kernel,
    wait: mlx.mlx_fast_metal_kernel,

    fn make(name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, text: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
        const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new(name, iv, ov, text, HEADER, true, false);
        return if (k.ctx == null) error.MetalKernelCompileFailed else k;
    }

    fn run(k: mlx.mlx_fast_metal_kernel, ins: []const mlx.mlx_array, n: c_int, threads: c_int, group: c_int, spin: c_int) !mlx.mlx_array {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{n}, 1, .uint16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, threads, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, group, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SPIN", spin));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", n));
        const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, c, mlx.gpuStream()));
        var y = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(y);
        try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
        return y;
    }
};

fn made(x: u16, spin: usize) u16 {
    var a: u32 = x;
    for (0..spin) |_| a = a *% 5 +% 7;
    return @truncate(a);
}

test "fence inside: values that cross to the CPU and back are right, whoever else reads them, and only what crosses is counted" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    _ = setenv("MLX_METAL_FAST_SYNCH", "1", 1);
    const before = counts() orelse return error.MlxWithoutThePatch;
    const n = 5120;
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    const gpu = mlx.gpuStream();
    const ring = try Kernels.make("fence_inside_ring", &.{"x"}, &.{"y"}, ring_text);
    defer _ = mlx.mlx_fast_metal_kernel_free(ring);
    const wait = try Kernels.make("fence_inside_wait", &.{ "x", "z" }, &.{"y"}, wait_text);
    defer _ = mlx.mlx_fast_metal_kernel_free(wait);
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var held: std.ArrayList(mlx.mlx_array) = .empty;
    defer for (held.items) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const keep = struct {
        fn f(list: *std.ArrayList(mlx.mlx_array), a: std.mem.Allocator, x: mlx.mlx_array) !mlx.mlx_array {
            try list.append(a, x);
            return x;
        }
    }.f;
    const rounds = 40;
    var tops: [3 * rounds]mlx.mlx_array = undefined;
    var wants: [3 * rounds][n]u16 = undefined;
    var x_now: [n]u16 = undefined;
    for (&x_now, 0..) |*v, i| v.* = @truncate(i *% 40503);
    var x = try keep(&held, arena.allocator(), mlx.mlx_array_new_data(&x_now, &[_]c_int{n}, 1, .uint16));
    for (0..rounds) |r| {
        const c: u16 = @intCast(r * 251 + 1);
        const add = try keep(&held, arena.allocator(), mlx.mlx_array_new_data(&[_]u16{c}, &[_]c_int{1}, 1, .uint16));
        // Two makers without an order between them: the long one is encoded first and ends last.
        const long = try keep(&held, arena.allocator(), try Kernels.run(ring, &.{x}, n, n / 4 * 32, 32, 4000));
        const short = try keep(&held, arena.allocator(), try Kernels.run(ring, &.{x}, n, n / 4 * 32, 32, 1));
        var sum = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_add(&sum, long, add, cpu));
        _ = try keep(&held, arena.allocator(), sum);
        var other = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_add(&other, short, add, cpu));
        _ = try keep(&held, arena.allocator(), other);
        // One reader waits inside, one behind MLX's own wait; `long` is read by the GPU as well.
        const inside = try keep(&held, arena.allocator(), try Kernels.run(wait, &.{ sum, long }, n, n, 256, 0));
        var outside = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_add(&outside, sum, other, gpu));
        _ = try keep(&held, arena.allocator(), outside);
        // A maker whose output stays on the GPU.
        const home = try keep(&held, arena.allocator(), try Kernels.run(ring, &.{inside}, n, n / 4 * 32, 32, 2));
        tops[3 * r ..][0..3].* = .{ inside, outside, home };
        var l: [n]u16 = undefined;
        for (&l, x_now) |*v, xv| v.* = made(xv, 4000);
        for (0..n) |i| {
            wants[3 * r][i] = (l[i] +% c) *% 3 +% (l[n - 1 - i] +% c) +% l[i];
            wants[3 * r + 1][i] = l[i] +% c +% made(x_now[i], 1) +% c;
            wants[3 * r + 2][i] = made(wants[3 * r][i], 2);
        }
        x = home;
        x_now = wants[3 * r + 2];
    }
    const all = mlx.mlx_vector_array_new_data(&tops, tops.len);
    defer _ = mlx.mlx_vector_array_free(all);
    try mlx.check(mlx.mlx_eval(all));
    for (tops, &wants) |t, *w| try testing.expectEqualSlices(u16, w, (mlx.mlx_array_data_uint16(t) orelse return error.NoData)[0..n]);
    const now = counts().?;
    try testing.expectEqual(rounds, now[0] - before[0]);
    try testing.expectEqual(2 * rounds, now[1] - before[1]);
}
