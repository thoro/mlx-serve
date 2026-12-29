//! Kernels that ring for the CPU or wait for it inside their own launch, in place of MLX's launch before or behind them
//! (patches/mlx-metal-fence-inside.patch). MLX goes by the text: one that names `Y_fence_ring` signals its output Y itself, one
//! that names `X_fence_wait` waits itself for its input X. Where the array does not cross, the value is 0 and both do nothing.
//! A text that names a fence and does not serve it would hang the pair or read too early: build every such kernel behind `check`.
const std = @import("std");
const kernelSource = @import("../../mlx/kernels.zig").source;
const crt = @import("../util/crt.zig");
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
        S.f = fromMlx(fn (*u64, *u64) callconv(.c) void, "mlx_metal_fence_inside_counts");
    }
    var n: [2]u64 = undefined;
    (S.f orelse return null)(&n[0], &n[1]);
    return n;
}

fn fromMlx(comptime F: type, name: [*:0]const u8) ?*const F {
    const self = std.c.dlopen(null, .{ .LAZY = true }) orelse return null;
    return @ptrCast(@alignCast(std.c.dlsym(self, name)));
}

/// Whether a kernel that waits has given up, after some seconds: the link stands still. For good: from then on MLX sends nothing over the
/// link and every evaluation fails, so the process can only end. From any thread; it looks its name up, so not once a token.
pub fn gaveUp() bool {
    const f = fromMlx(fn () callconv(.c) bool, "mlx_metal_fence_inside_given_up") orelse return false;
    return f();
}

/// Why a wait was given up: by a kernel at its limit, by the host (`giveUp`), or by a kernel that saw this process stopped (`beat`).
pub const Cause = enum(u32) { none = 0, limit = 1, host = 2, stopped = 3, _ };

pub fn cause() Cause {
    const f = fromMlx(fn () callconv(.c) u32, "mlx_metal_fence_inside_cause") orelse return .none;
    return @fromBackingInt(f());
}

/// The host knows that a value will not come: every kernel that waits for the CPU ends, MLX's own (`fence_wait_late`) as well, and what is
/// behind them fails as behind a kernel's own limit.
pub fn giveUp() void {
    if (fromMlx(fn () callconv(.c) void, "mlx_metal_fence_inside_give_up")) |f| f();
}

/// This process runs. Once called it has to be called again within the limit, by a thread that does nothing else: a kernel that waits takes a
/// beat that stands still for a process that is stopped, and gives up. MLX's own waits have no other limit, so a slow drive never trips one.
pub fn beat() void {
    beatFor(Limit.looks());
}

/// `beat` with a limit in looks. 0: nobody beats, and no kernel looks for it.
fn beatFor(looks: u32) void {
    if (fromMlx(fn (u32) callconv(.c) void, "mlx_metal_fence_inside_beat")) |f| f(looks);
}

/// How many exchanges with other processes began and ended: one is under way while the two differ.
pub fn exchanges() [2]u64 {
    const f = fromMlx(fn (*u64, *u64) callconv(.c) void, "mlx_jaccl_exchanges") orelse return .{ 0, 0 };
    var n: [2]u64 = undefined;
    f(&n[0], &n[1]);
    return n;
}

/// How many looks a wait may take, for a log line with `{f}`. The patch's own number, unless the variable sets another. The first
/// 2,000 waits of a process have no limit of their own: its peer may still compile its kernels, which takes seconds. They end when the
/// peer is not heard any more (`giveUp`) or this process is stopped (`beat`).
pub const Limit = struct {
    fn looks() u32 {
        const set = std.c.getenv("MLX_METAL_FENCE_INSIDE_LOOKS");
        return if (set) |t| std.fmt.parseInt(u32, std.mem.span(t), 10) catch 6_500_000 else 6_500_000;
    }

    /// How long the host lets a silent peer hold an exchange: the looks at 0.41 us. A kernel may look faster and end sooner. 0: never.
    pub fn ms() i64 {
        return @intFromFloat((Longest{ .looks = looks(), .over = @splat(0) }).ms());
    }

    pub fn format(_: Limit, w: *std.Io.Writer) std.Io.Writer.Error!void {
        try w.print("{d} looks", .{looks()});
    }
};

/// The longest waits of kernels, see `longest`.
pub const Longest = struct {
    /// The most looks one needed. 0: none needed more than 1,024.
    looks: u32,
    /// How many took over 10, 100 and 500 ms.
    over: [3]u32,

    /// `looks` in time, at the 0.41 us one takes on an M5; the ends of what was measured are 0.25 and 0.51.
    pub fn ms(l: Longest) f64 {
        return @as(f64, @floatFromInt(l.looks)) * 0.41e-3;
    }

    /// For a log line, with `{f}`.
    pub fn format(l: Longest, w: *std.Io.Writer) std.Io.Writer.Error!void {
        if (l.looks == 0) try w.writeAll("longest wait under 1024 looks (0.4 ms)") else try w.print("longest wait {d} looks ({d:.1} ms)", .{ l.looks, l.ms() });
        try w.print(", over 10/100/500 ms: {d}/{d}/{d}", .{ l.over[0], l.over[1], l.over[2] });
    }
};

/// The longest waits since the last call, by whomever: the numbers begin anew. Null: this MLX does not keep them.
pub fn longest() ?Longest {
    const f = fromMlx(fn (*[4]u32) callconv(.c) void, "mlx_metal_fence_inside_longest") orelse return null;
    var n: [4]u32 = undefined;
    f(&n);
    return .{ .looks = n[0], .over = n[1..4].* };
}

/// For tests: kernels give up after `looks` of about 0.4 us, 0 for never, and none has yet.
pub fn limit(looks: u32) error{MlxWithoutThePatch}!void {
    const f = fromMlx(fn (u32) callconv(.c) void, "mlx_metal_fence_inside_limit") orelse return error.MlxWithoutThePatch;
    f(looks);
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
        const call = std.fmt.bufPrint(&buf, "mlxserve_wait({s}_fence_wait, {s}_fence_wait_value, {s}_fence_wait_late)", .{ x, x, x }) catch return error.FenceTextMismatch;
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

test "fence inside: the limit's words name the patch's number" {
    if (std.c.getenv("MLX_METAL_FENCE_INSIDE_LOOKS") != null) return error.SkipZigTest;
    var buf: [64]u8 = undefined;
    try testing.expectEqualStrings("6500000 looks", try std.fmt.bufPrint(&buf, "{f}", .{Limit{}}));
}

/// MLX's fences in memory both sides see, on or off for one test, whatever ran before it. The variable would come too late: MLX keeps
/// what it read at the first fence of the process, so this writes where MLX kept it (`mlx::core::config`).
const FastFences = struct {
    was: c_int,

    const name = "MLX_METAL_FAST_SYNCH";

    fn set(on: c_int) error{MlxWithoutConfig}!FastFences {
        const was = try now();
        try put(on);
        return .{ .was = was };
    }

    fn back(f: FastFences) void {
        put(f.was) catch {};
    }

    fn now() error{MlxWithoutConfig}!c_int {
        const get = fromMlx(fn ([*:0]const u8, c_int) callconv(.c) c_int, "_ZN3mlx4core6config3getEPKci") orelse return error.MlxWithoutConfig;
        return get(name, 0);
    }

    fn put(on: c_int) error{MlxWithoutConfig}!void {
        const update = fromMlx(fn ([*:0]const u8, c_int) callconv(.c) void, "_ZN3mlx4core6config6updateEPKci") orelse return error.MlxWithoutConfig;
        update(name, on);
    }
};

extern "c" fn mlx_sort(res: *mlx.mlx_array, a: mlx.mlx_array, s: mlx.mlx_stream) c_int;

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
    \\if (thread_index_in_threadgroup == 0) mlxserve_wait(x_fence_wait, x_fence_wait_value, x_fence_wait_late);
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
        .{ "mlxserve_wait(x_fence_wait, x_fence_wait_value, x_fence_wait_late);\ny[0] = mlxserve_wait_get(x, 0);", .{ .waits = &.{"x"} } }, // no barrier
    };
    for (bad) |b| try testing.expectError(error.FenceTextMismatch, check(b[0], b[1]));
}

test "fence inside: the longest wait in words" {
    var buf: [128]u8 = undefined;
    try testing.expectEqualStrings("longest wait under 1024 looks (0.4 ms), over 10/100/500 ms: 0/0/0", try std.fmt.bufPrint(&buf, "{f}", .{Longest{ .looks = 0, .over = @splat(0) }}));
    try testing.expectEqualStrings("longest wait 500000 looks (205.0 ms), over 10/100/500 ms: 7/2/0", try std.fmt.bufPrint(&buf, "{f}", .{Longest{ .looks = 500_000, .over = .{ 7, 2, 0 } }}));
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

test "fence inside: a test's switch holds behind fences made without it, and goes back" {
    const before = try FastFences.now();
    for ([_]c_int{ 0, 1, 0 }) |on| {
        const fast: FastFences = try .set(on);
        defer fast.back();
        try testing.expectEqual(on, try FastFences.now());
        if (skips()) continue;
        // One sum that crosses to the CPU and back: its kernel waits itself only where the fence is a fast one.
        const n = 1024;
        const cpu = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(cpu);
        const wait = try Kernels.make("fence_inside_switch", &.{ "x", "z" }, &.{"y"}, wait_text);
        defer _ = mlx.mlx_fast_metal_kernel_free(wait);
        const z = mlx.mlx_array_new_data(&@as([n]u16, @splat(7)), &[_]c_int{n}, 1, .uint16);
        defer _ = mlx.mlx_array_free(z);
        var sum = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sum);
        try mlx.check(mlx.mlx_add(&sum, z, z, cpu));
        const y = try Kernels.run(wait, &.{ sum, z }, n, n, 256, 0);
        defer _ = mlx.mlx_array_free(y);
        const waited = (counts() orelse return error.MlxWithoutThePatch)[0];
        try evalAll(&.{y});
        for (try words(y)) |v| try testing.expectEqual(4 * 14 + 7, v);
        try testing.expectEqual(@as(u64, @intCast(on)), counts().?[0] - waited);
    }
    try testing.expectEqual(before, try FastFences.now());
}

fn made(x: u16, spin: usize) u16 {
    var a: u32 = x;
    for (0..spin) |_| a = a *% 5 +% 7;
    return @truncate(a);
}

test "fence inside: values that cross to the CPU and back are right, whoever else reads them, and only what crosses is counted" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const fast: FastFences = try .set(1);
    defer fast.back();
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

const Held = struct {
    list: std.ArrayList(mlx.mlx_array) = .empty,

    fn keep(h: *Held, x: mlx.mlx_array) !mlx.mlx_array {
        errdefer _ = mlx.mlx_array_free(x);
        try h.list.append(testing.allocator, x);
        return x;
    }

    fn free(h: *Held) void {
        for (h.list.items) |x| _ = mlx.mlx_array_free(x);
        h.list.deinit(testing.allocator);
    }
};

fn evalAll(xs: []const mlx.mlx_array) !void {
    const v = mlx.mlx_vector_array_new_data(xs.ptr, xs.len);
    defer _ = mlx.mlx_vector_array_free(v);
    try mlx.check(mlx.mlx_eval(v));
}

fn words(x: mlx.mlx_array) ![]const u16 {
    return (mlx.mlx_array_data_uint16(x) orelse return error.NoData)[0..mlx.mlx_array_size(x)];
}

fn nanos() i64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i64, @intCast(ts.sec)) * std.time.ns_per_s + @as(i64, @intCast(ts.nsec));
}

/// The first four values are the place of the maker's own memory.
const place_ring_text =
    \\const uint g = threadgroup_position_in_grid.x;
    \\if (thread_index_in_threadgroup != 0) return;
    \\const ulong at = reinterpret_cast<ulong>(y);
    \\vec<ushort, 4> v = vec<ushort, 4>(x[4 * g], x[4 * g + 1], x[4 * g + 2], x[4 * g + 3]) + ushort(SPIN);
    \\if (g == 0) v = vec<ushort, 4>(at & 0xffff, (at >> 16) & 0xffff, (at >> 32) & 0xffff, at >> 48);
    \\mlxserve_ring_put(y + 4 * g, v.x, v.y);
    \\mlxserve_ring_put(y + 4 * g + 2, v.z, v.w);
    \\mlxserve_ring(y_fence_ring, y_fence_ring_value, threadgroups_per_grid.x);
;
/// Zeros in the first four where the sum lies in that memory.
const place_wait_text =
    \\if (thread_index_in_threadgroup == 0) mlxserve_wait(x_fence_wait, x_fence_wait_value, x_fence_wait_late);
    \\threadgroup_barrier(metal::mem_flags::mem_device);
    \\mlxserve_fence_system();
    \\const uint i = thread_position_in_grid.x;
    \\const ulong at = reinterpret_cast<ulong>(x);
    \\ushort v = mlxserve_wait_get(x, i);
    \\if (i < 4) v = ushort(v - z[0] - ushort((at >> (16 * i)) & 0xffff));
    \\y[i] = v;
;

test "fence inside: the CPU may write its sum over the maker's own values, as soon as the maker rang" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const fast: FastFences = try .set(1);
    defer fast.back();
    const before = counts() orelse return error.MlxWithoutThePatch;
    const n = 5120;
    const rounds = 40;
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    const ring = try Kernels.make("fence_inside_place_ring", &.{"x"}, &.{"y"}, place_ring_text);
    defer _ = mlx.mlx_fast_metal_kernel_free(ring);
    const wait = try Kernels.make("fence_inside_place_wait", &.{ "x", "z" }, &.{"y"}, place_wait_text);
    defer _ = mlx.mlx_fast_metal_kernel_free(wait);
    for ([_]bool{ true, false }) |handle| {
        var held: Held = .{};
        defer held.free();
        var want: [n]u16 = undefined;
        for (&want, 0..) |*v, i| v.* = @truncate(i *% 40503);
        var x = try held.keep(mlx.mlx_array_new_data(&want, &[_]c_int{n}, 1, .uint16));
        var tops: [rounds]mlx.mlx_array = undefined;
        for (&tops, 0..) |*top, r| {
            const c: u16 = @intCast(r * 251 + 1);
            const add = try held.keep(mlx.mlx_array_new_data(&[_]u16{c}, &[_]c_int{1}, 1, .uint16));
            const part = try Kernels.run(ring, &.{x}, n, n / 4 * 32, 32, 3);
            var sum = mlx.mlx_array_new();
            const rc = mlx.mlx_add(&sum, part, add, cpu);
            // Without a handle MLX adds in place, as it does for the ranks' sums.
            if (handle) _ = try held.keep(part) else _ = mlx.mlx_array_free(part);
            _ = try held.keep(sum);
            try mlx.check(rc);
            top.* = try held.keep(try Kernels.run(wait, &.{ sum, add }, n, n, 256, 0));
            x = top.*;
        }
        try evalAll(&tops);
        var in_place: usize = 0;
        for (tops, 0..) |top, r| {
            const got = try words(top);
            for (want[4..]) |*v| v.* +%= @intCast(3 + r * 251 + 1);
            try testing.expectEqualSlices(u16, want[4..], got[4..]);
            in_place += @intFromBool(std.mem.allEqual(u16, got[0..4], 0));
        }
        std.debug.print("fence inside: {d} of {d} sums over the maker's values, {s} handle held\n", .{ in_place, rounds, if (handle) "a" else "no" });
        try testing.expectEqual(if (handle) @as(usize, 0) else rounds, in_place);
    }
    const now = counts().?;
    try testing.expectEqual([2]u64{ 2 * rounds, 2 * rounds }, [2]u64{ now[0] - before[0], now[1] - before[1] });
}

test "fence inside: a long wait is counted once; a kernel whose sum does not come gives up, no value behind it is handed out, and nothing else is evaluated" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const fast: FastFences = try .set(1);
    defer fast.back();
    if (counts() == null) return error.MlxWithoutThePatch;
    const n = 5120;
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    const ring = try Kernels.make("fence_inside_late_ring", &.{"x"}, &.{"y"}, ring_text);
    defer _ = mlx.mlx_fast_metal_kernel_free(ring);
    const wait = try Kernels.make("fence_inside_late_wait", &.{ "x", "z" }, &.{"y"}, wait_text);
    defer _ = mlx.mlx_fast_metal_kernel_free(wait);
    var held: Held = .{};
    defer held.free();
    var zeros = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&zeros, &[_]c_int{1 << 22}, 1, .uint16, cpu));
    _ = try held.keep(zeros);
    try evalAll(&.{zeros});
    // Work that keeps the CPU's stream from the sum for 200 ms: sorts, as many as that takes here.
    const sorts = struct {
        fn of(h: *Held, s: mlx.mlx_stream, from: mlx.mlx_array, k: usize) !mlx.mlx_array {
            var x = from;
            for (0..k) |_| {
                var y = mlx.mlx_array_new();
                const rc = mlx_sort(&y, x, s);
                x = try h.keep(y);
                try mlx.check(rc);
            }
            return x;
        }
    }.of;
    const t0 = nanos();
    try evalAll(&.{try sorts(&held, cpu, zeros, 2)});
    const one = @divTrunc(nanos() - t0, 2);
    const slow_ns = 200 * std.time.ns_per_ms;
    const many: usize = @intCast(std.math.clamp(@divTrunc(slow_ns, @max(one, 1)) + 1, 1, 60));
    defer limit(0) catch {};
    // The kernels are compiled first, with a sum that comes at once; then the slow one without a limit and with it; the last is the good one again.
    for ([_]usize{ 0, many, many, 0 }, [_]u32{ 50_000, 0, 50_000, 50_000 }) |k, looks| {
        try limit(looks);
        const sevens: [n]u16 = @splat(7);
        const x = try held.keep(mlx.mlx_array_new_data(&sevens, &[_]c_int{n}, 1, .uint16));
        const part = try held.keep(try Kernels.run(ring, &.{x}, n, n / 4 * 32, 32, 1));
        var tail = mlx.mlx_array_new();
        const rc = mlx.mlx_slice(&tail, try sorts(&held, cpu, zeros, k), &[_]c_int{0}, 1, &[_]c_int{n}, 1, &[_]c_int{1}, 1, cpu);
        _ = try held.keep(tail);
        try mlx.check(rc);
        var sum = mlx.mlx_array_new();
        const rc_sum = mlx.mlx_add(&sum, part, tail, cpu);
        _ = try held.keep(sum);
        try mlx.check(rc_sum);
        const y = try held.keep(try Kernels.run(wait, &.{ sum, part }, n, n, 256, 0));
        _ = longest() orelse return error.MlxWithoutThePatch;
        const from = nanos();
        if (looks == 0 or k == 0) {
            try evalAll(&.{y});
            try testing.expect(!gaveUp());
            if (k != 0) {
                const l = longest().?;
                std.debug.print("fence inside: the longest wait {d} looks, {d:.0} ms, in {d} ms\n", .{ l.looks, l.ms(), @divTrunc(nanos() - from, std.time.ns_per_ms) });
                // Twenty groups wait, one launch is counted.
                try testing.expect(l.looks >= 24_400);
                try testing.expectEqual([2]u32{ 1, 0 }, [2]u32{ l.over[0], l.over[2] });
                try testing.expectEqual(Longest{ .looks = 0, .over = @splat(0) }, longest().?);
            }
            for (try words(y)) |v| try testing.expectEqual(5 * made(7, 1), v);
            continue;
        }
        const failed = evalAll(&.{y});
        const took = nanos() - from;
        std.debug.print("fence inside: gave up after {d} ms, the sum takes {d} ms\n", .{ @divTrunc(took, std.time.ns_per_ms), @divTrunc(one * @as(i64, @intCast(k)), std.time.ns_per_ms) });
        try testing.expectError(error.MlxError, failed);
        var text: [512]u8 = undefined;
        try testing.expect(std.mem.indexOf(u8, mlx.takeError(&text) orelse "", "gave up") != null);
        try testing.expect(gaveUp());
        // The wait that was given up is among them.
        const l = longest().?;
        try testing.expect(l.looks >= looks and l.looks < 2 * looks);
        try testing.expectEqual([3]u32{ 1, 0, 0 }, l.over);
        // It was the limit that ended it, not the sum.
        try testing.expect(took < slow_ns * 3 / 4);
        // Nor does anything else come through, whatever it reads.
        var other = mlx.mlx_array_new();
        const rc_other = mlx.mlx_add(&other, x, x, mlx.gpuStream());
        _ = try held.keep(other);
        try mlx.check(rc_other);
        try testing.expectError(error.MlxError, evalAll(&.{other}));
        _ = mlx.takeError(&text);
        try mlx.check(mlx.mlx_synchronize(cpu));
    }
}

/// A sum on the CPU's stream that comes late by itself: whatever a test plants, no launch that waits for it stands longer than that.
const Late = struct {
    held: Held = .{},
    cpu: mlx.mlx_stream,
    zeros: mlx.mlx_array,
    /// Of one sort.
    one_ns: i64,
    wait: mlx.mlx_fast_metal_kernel,
    fast: FastFences,

    const n = 5120;

    fn init() !Late {
        if (counts() == null) return error.MlxWithoutThePatch;
        const wait = try Kernels.make("fence_inside_late_sum", &.{ "x", "z" }, &.{"y"}, wait_text);
        var l: Late = .{ .cpu = mlx.mlx_default_cpu_stream_new(), .zeros = mlx.mlx_array_new(), .one_ns = 0, .wait = wait, .fast = try .set(1) };
        errdefer l.deinit();
        try mlx.check(mlx.mlx_zeros(&l.zeros, &[_]c_int{1 << 22}, 1, .uint16, l.cpu));
        try evalAll(&.{l.zeros});
        const t0 = nanos();
        try evalAll(&.{try l.sorted(2)});
        l.one_ns = @max(1, @divTrunc(nanos() - t0, 2));
        return l;
    }

    fn deinit(l: *Late) void {
        _ = mlx.mlx_synchronize(l.cpu);
        beatFor(0);
        limit(0) catch {};
        l.held.free();
        _ = mlx.mlx_array_free(l.zeros);
        _ = mlx.mlx_fast_metal_kernel_free(l.wait);
        _ = mlx.mlx_stream_free(l.cpu);
        l.fast.back();
    }

    fn sorted(l: *Late, k: usize) !mlx.mlx_array {
        var x = l.zeros;
        for (0..k) |_| {
            var y = mlx.mlx_array_new();
            const rc = mlx_sort(&y, x, l.cpu);
            x = try l.held.keep(y);
            try mlx.check(rc);
        }
        return x;
    }

    /// `x`, handed over by the CPU after `ms`.
    fn sum(l: *Late, x: mlx.mlx_array, ms: i64) !mlx.mlx_array {
        const k: usize = @intCast(std.math.clamp(@divTrunc(ms * std.time.ns_per_ms, l.one_ns) + 1, 1, 300));
        var tail = mlx.mlx_array_new();
        const rc = mlx.mlx_slice(&tail, try l.sorted(k), &[_]c_int{0}, 1, &[_]c_int{n}, 1, &[_]c_int{1}, 1, l.cpu);
        _ = try l.held.keep(tail);
        try mlx.check(rc);
        var y = mlx.mlx_array_new();
        const rc_sum = mlx.mlx_add(&y, x, tail, l.cpu);
        _ = try l.held.keep(y);
        try mlx.check(rc_sum);
        return y;
    }

    const Reader = enum { mlx, inside };

    /// A launch that waits for `x`: behind MLX's own wait, or itself.
    fn read(l: *Late, x: mlx.mlx_array, z: mlx.mlx_array, r: Reader) !mlx.mlx_array {
        if (r == .inside) return l.held.keep(try Kernels.run(l.wait, &.{ x, z }, n, n, 256, 0));
        var y = mlx.mlx_array_new();
        const rc = mlx.mlx_add(&y, x, z, mlx.gpuStream());
        _ = try l.held.keep(y);
        try mlx.check(rc);
        return y;
    }

    fn data(l: *Late) !mlx.mlx_array {
        var v: [n]u16 = undefined;
        for (&v, 0..) |*e, i| e.* = @truncate(i *% 40503);
        return l.held.keep(mlx.mlx_array_new_data(&v, &[_]c_int{n}, 1, .uint16));
    }

    /// The evaluation fails long before the sum comes, for `why`, and nothing of it or behind it is handed out.
    fn ends(l: *Late, y: mlx.mlx_array, x: mlx.mlx_array, why: Cause, what: []const u8) !void {
        const from = nanos();
        const failed = evalAll(&.{y});
        const took = @divTrunc(nanos() - from, std.time.ns_per_ms);
        std.debug.print("fence inside: {s}: ended after {d} ms\n", .{ what, took });
        try testing.expectError(error.MlxError, failed);
        var text: [512]u8 = undefined;
        try testing.expect(std.mem.indexOf(u8, mlx.takeError(&text) orelse "", "gave up") != null);
        try testing.expectEqual(why, cause());
        try testing.expect(took < 750);
        var there = true;
        try mlx.check(mlx._mlx_array_is_available(&there, y));
        try testing.expect(!there);
        const other = try l.read(x, x, .mlx);
        try testing.expectError(error.MlxError, evalAll(&.{other}));
        _ = mlx.takeError(&text);
        // The GPU itself is free again: all launches of the broken evaluation end, which this waits for.
        try mlx.check(mlx.mlx_synchronize(mlx.gpuStream()));
        const free = @divTrunc(nanos() - from, std.time.ns_per_ms);
        try testing.expect(free < 850);
        try mlx.check(mlx.mlx_synchronize(l.cpu));
    }
};

fn skips() bool {
    return !mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu();
}

test "fence inside: the host ends a wait that has no limit, MLX's own and a kernel's, and nothing behind it is handed out" {
    if (skips()) return error.SkipZigTest;
    var l = try Late.init();
    defer l.deinit();
    const x = try l.data();
    for ([_]Late.Reader{ .mlx, .inside }) |r| {
        try limit(0);
        const y = try l.read(try l.sum(x, 1000), x, r);
        const host = try std.Thread.spawn(.{}, struct {
            fn run() void {
                crt.sleepMs(300);
                giveUp();
            }
        }.run, .{});
        defer host.join();
        try l.ends(y, x, .host, if (r == .mlx) "MLX's wait, the host's word" else "a kernel's wait, the host's word");
    }
}

test "fence inside: a value that comes late is right behind MLX's own wait, whatever the kernels' limit, while the process beats" {
    if (skips()) return error.SkipZigTest;
    var l = try Late.init();
    defer l.deinit();
    const x = try l.data();
    try limit(50_000); // 20 ms, for kernels that wait themselves
    var stop: std.atomic.Value(bool) = .init(false);
    const beats = try std.Thread.spawn(.{}, struct {
        fn run(s: *std.atomic.Value(bool)) void {
            while (!s.load(.acquire)) {
                beatFor(500_000); // 200 ms without a beat
                crt.sleepMs(20);
            }
        }
    }.run, .{&stop});
    defer {
        stop.store(true, .release);
        beats.join();
    }
    const y = try l.read(try l.sum(x, 600), x, .mlx);
    const from = nanos();
    try evalAll(&.{y});
    const took = @divTrunc(nanos() - from, std.time.ns_per_ms);
    std.debug.print("fence inside: MLX's wait took {d} ms and the value came\n", .{took});
    try testing.expect(took > 300);
    try testing.expect(!gaveUp());
    for (try words(y), 0..) |v, i| try testing.expectEqual(@as(u16, @truncate(2 *% (i *% 40503))), v);
}

test "fence inside: a wait ends when this process beats no more, MLX's own and a kernel's without a limit" {
    if (skips()) return error.SkipZigTest;
    var l = try Late.init();
    defer l.deinit();
    const x = try l.data();
    for ([_]Late.Reader{ .mlx, .inside }) |r| {
        try limit(0);
        const y = try l.read(try l.sum(x, 1000), x, r);
        beatFor(500_000);
        try l.ends(y, x, .stopped, if (r == .mlx) "MLX's wait, no beat" else "a kernel's wait, no beat");
        beatFor(0);
    }
}

test "fence inside: the limit of one launch ends MLX's wait in another" {
    if (skips()) return error.SkipZigTest;
    var l = try Late.init();
    defer l.deinit();
    const x = try l.data();
    const first = try l.sum(x, 500);
    const inside = try l.read(first, x, .inside);
    // Its value comes behind the first one's: MLX's wait would stand for another 500 ms.
    const y = try l.read(try l.sum(first, 500), inside, .mlx);
    try limit(50_000);
    try l.ends(y, x, .limit, "MLX's wait behind another launch's limit");
}
