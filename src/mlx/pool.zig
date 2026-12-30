//! MLX's buffer-pool cap and its memory limit, moved for one scope and put back.

const std = @import("std");
const builtin = @import("builtin");
const mlx = @import("ffi.zig");
const env = @import("../env.zig");
const log = @import("../sdk/util/log.zig");
const rule = @import("../sdk/media/pool.zig");
const Shared = @import("../sdk/util/shared.zig").Shared;

/// Process-wide pool cap coordinator shared across `-Dunits` objects (e.g. `engine_unit`
/// and `unit_acemusic`) so scoped media-job lowers and persistent SSM group raises never
/// clobber each other or capture a temporary lowered cap as the permanent baseline.
const PoolCapState = struct {
    lower_depth: u32 = 0,
    base_cap: usize = 0,
    base_valid: bool = false,
    persistent_raise: usize = 0,
    /// The most a lift may set while a `Limit` scope holds another limit than MLX's own.
    limit_reach: ?usize = null,
    /// Published lock-free so loads and media jobs know when to flush parked warm pool buffers.
    reserve_bytes: std.atomic.Value(u64) = .init(0),

    fn syncReserve(self: *PoolCapState) void {
        const bytes: u64 = if (self.lower_depth > 0 or !self.base_valid) 0 else self.persistent_raise;
        self.reserve_bytes.store(bytes, .release);
    }
};

pub const poolCap_shared = Shared(PoolCapState, "mlx_pool_cap", .{}, @This());

inline fn capState() *PoolCapState {
    return poolCap_shared.get();
}

/// True while a scoped media job currently holds a lowered cache cap.
pub fn isLowered() bool {
    return capState().lower_depth > 0;
}

/// Active persistent SSM buffer-pool raise target (0 when no group holds a raise or a
/// scoped media job lowered the cap). Reclaimable cache; loads/media flush it before starting.
pub fn warmPoolReserveBytes() u64 {
    return capState().reserve_bytes.load(.acquire);
}

/// Apply or clear a persistent buffer-pool raise (e.g. for live SSM groups). While a
/// scoped `Cap.lower` is active, records the target without raising MLX's cap; the
/// media job's final `restore()` applies `@max(base_cap, persistent_raise)`.
pub fn setPersistentRaise(target: usize) bool {
    const st = capState();
    defer st.syncReserve();
    const effective = if (st.base_valid and target <= st.base_cap) 0 else target;
    if (effective == 0) {
        st.persistent_raise = 0;
        if (st.lower_depth > 0 or !st.base_valid) return false;
        var t: usize = 0;
        _ = mlx.mlx_set_cache_limit(&t, st.base_cap);
        _ = mlx.mlx_clear_cache();
        st.base_valid = false;
        st.base_cap = 0;
        return false;
    }
    if (st.lower_depth > 0) {
        st.persistent_raise = effective;
        return true;
    }
    if (!st.base_valid) {
        var prev: usize = 0;
        if (mlx.mlx_set_cache_limit(&prev, effective) != 0) return false;
        if (prev >= effective) {
            var t: usize = 0;
            _ = mlx.mlx_set_cache_limit(&t, prev);
            return false;
        }
        st.base_cap = prev;
        st.base_valid = true;
        st.persistent_raise = effective;
        return true;
    }
    st.persistent_raise = effective;
    var t: usize = 0;
    _ = mlx.mlx_set_cache_limit(&t, @max(st.base_cap, effective));
    return true;
}

/// How much larger than asked a pooled buffer may be for a tensor group, in percent (patches/mlx-metal-pool-spare.patch).
/// The width of a group's round changes all the time; by MLX's own rule, under 32 KB, a wide one makes 150 buffers anew.
const GROUP_SPARE = 12;

/// The patch's switch, null without it.
fn spare() ?*std.atomic.Value(i32) {
    if (comptime !builtin.os.tag.isDarwin()) return null;
    const self = std.c.dlopen(null, .{ .LAZY = true }) orelse return null;
    return @ptrCast(@alignCast(std.c.dlsym(self, "mlx_pool_spare") orelse return null));
}

/// Lifts the process's cap for a tensor group until this process exits: RAM/16 as by default, but up to 16 GB. A rank's
/// widest prompt chunks reuse more than 8 GB of freed buffers; what the pool gives up has to be allocated anew.
/// A wider cap stays, as does any that `MLX_SERVE_CACHE_LIMIT` sets.
pub fn raiseForTensorGroup(total_ram: u64) void {
    if (spare()) |s| s.store(GROUP_SPARE, .monotonic);
    if (env.get(.MLX_SERVE_CACHE_LIMIT) != null) return;
    const bytes: usize = @intCast(@min(16 << 30, total_ram / 16));
    const st = capState();
    if (!st.base_valid) {
        const up = Cap.raise(bytes);
        if (up.moved) log.info("[mem] MLX buffer-pool cap {d} MB for a tensor group (was {d} MB)\n", .{ bytes >> 20, up.prev >> 20 });
        return;
    }
    // A media job or a recurrent group moved the cap and puts `base_cap` back when it ends.
    if (bytes <= st.base_cap) return;
    st.base_cap = bytes;
    var t: usize = 0;
    if (st.lower_depth == 0) _ = mlx.mlx_set_cache_limit(&t, @max(bytes, st.persistent_raise));
}

/// Gives back what the pool holds over `bytes`, the longest unused buffers first (all of them when that is 9/10 of it).
/// MLX trims to its cap at an allocation, so the cap goes down for one of a few bytes.
pub fn trim(bytes: u64) void {
    var cap: usize = 0;
    if (mlx.mlx_set_cache_limit(&cap, @intCast(bytes)) != 0) return;
    _ = mlx.mlx_array_free(mlx.mlx_array_new_int(0));
    var t: usize = 0;
    _ = mlx.mlx_set_cache_limit(&t, cap);
}

/// The cap a media job runs under: lowered on a small-RAM Mac (`rule.SMALL_RAM_CAP`), else left alone.
pub fn forMediaJob(total_ram: u64) Cap {
    return if (rule.smallRam(total_ram)) Cap.lower(rule.SMALL_RAM_CAP) else .{};
}

pub const Cap = struct {
    prev: usize = 0,
    moved: bool = false,
    raised: bool = false,

    /// Lowers the cap to `bytes`; a tighter one stays, and the scope still pins `lower_depth`
    /// so concurrent persistent raises cannot lift the cap above `bytes` until `restore()`.
    pub fn lower(bytes: usize) Cap {
        var prev: usize = 0;
        if (mlx.mlx_set_cache_limit(&prev, bytes) != 0) return .{};
        if (prev <= bytes) {
            var t: usize = 0;
            _ = mlx.mlx_set_cache_limit(&t, prev);
        }
        const st = capState();
        if (st.lower_depth == 0 and !st.base_valid) {
            st.base_cap = prev;
            st.base_valid = true;
        }
        st.lower_depth += 1;
        st.syncReserve();
        return .{ .prev = prev, .moved = true, .raised = false };
    }

    /// Raises the cap to `bytes`; a looser one stays.
    pub fn raise(bytes: usize) Cap {
        return set(bytes, true);
    }

    fn set(bytes: usize, up: bool) Cap {
        var prev: usize = 0;
        if (mlx.mlx_set_cache_limit(&prev, bytes) != 0) return .{};
        if (if (up) prev >= bytes else prev <= bytes) {
            var t: usize = 0;
            _ = mlx.mlx_set_cache_limit(&t, prev);
            return .{};
        }
        return .{ .prev = prev, .moved = true, .raised = up };
    }

    /// Puts the cap back; a raised pool's buffers go back to the OS.
    pub fn restore(self: Cap) void {
        if (!self.moved) return;
        var t: usize = 0;
        if (!self.raised) {
            const st = capState();
            defer st.syncReserve();
            if (st.lower_depth > 0) st.lower_depth -= 1;
            if (st.lower_depth == 0) {
                const target = if (st.base_valid) @max(st.base_cap, st.persistent_raise) else self.prev;
                _ = mlx.mlx_set_cache_limit(&t, target);
                if (st.persistent_raise == 0) {
                    st.base_valid = false;
                    st.base_cap = 0;
                }
                return;
            }
        }
        _ = mlx.mlx_set_cache_limit(&t, self.prev);
        if (self.raised) _ = mlx.mlx_clear_cache();
    }
};

/// MLX's memory limit, moved for one scope. Past it MLX gives up its pool at every allocation and waits for in-flight
/// work, so it has to cover everything loaded.
pub const Limit = struct {
    prev: ?usize = null,
    outermost: bool = false,

    pub fn now() usize {
        var bytes: usize = 0;
        _ = mlx.mlx_get_memory_limit(&bytes);
        return bytes;
    }

    /// The most a lift may set beside other models: the job's own reach, else MLX's own limit.
    pub fn reach() usize {
        return capState().limit_reach orelse now();
    }

    pub fn set(bytes: usize) Limit {
        return setWithin(bytes, null);
    }

    /// `set` for a job whose lifts stay within `max`, null for MLX's own limit.
    pub fn setWithin(bytes: usize, max: ?usize) Limit {
        var prev: usize = 0;
        if (mlx.mlx_set_memory_limit(&prev, bytes) != 0) return .{};
        const st = capState();
        defer st.limit_reach = st.limit_reach orelse max orelse prev;
        return .{ .prev = prev, .outermost = st.limit_reach == null };
    }

    /// `set` for a job that holds more than the bill it runs under on CUDA. A higher limit stays, as does Metal's.
    pub fn raise(bytes: usize) Limit {
        return if (mlx.cudaAvailable() and now() < bytes) set(bytes) else .{};
    }

    pub fn restore(self: Limit) void {
        var t: usize = 0;
        if (self.prev) |p| _ = mlx.mlx_set_memory_limit(&t, p);
        if (self.outermost) capState().limit_reach = null;
    }
};

// ── tests ──

const testing = std.testing;
const GB: u64 = 1 << 30;

fn capNow() usize {
    var c: usize = 0;
    _ = mlx.mlx_set_cache_limit(&c, 0);
    var t: usize = 0;
    _ = mlx.mlx_set_cache_limit(&t, c);
    return c;
}

fn capSet(v: usize) void {
    var t: usize = 0;
    _ = mlx.mlx_set_cache_limit(&t, v);
}

test "pool cap: lower and raise move the cap one way only, restore puts it back" {
    const orig = capNow();
    defer capSet(orig);
    capSet(8 << 30);
    const up = Cap.raise(32 << 30);
    try testing.expectEqual(@as(usize, 32 << 30), capNow());
    up.restore();
    try testing.expectEqual(@as(usize, 8 << 30), capNow());
    const kept = Cap.raise(4 << 30);
    try testing.expectEqual(@as(usize, 8 << 30), capNow());
    kept.restore();
    const down = Cap.lower(1 << 30);
    try testing.expectEqual(@as(usize, 1 << 30), capNow());
    down.restore();
    try testing.expectEqual(@as(usize, 8 << 30), capNow());
    const tighter = Cap.lower(16 << 30);
    try testing.expectEqual(@as(usize, 8 << 30), capNow());
    tighter.restore();
    try testing.expectEqual(@as(usize, 8 << 30), capNow());
}

test "memory limit: raise moves it up only, restore puts it back, Metal keeps its own" {
    const orig = Limit.set(4 << 30);
    defer orig.restore();
    const up = Limit.raise(8 << 30);
    try testing.expectEqual(@as(usize, if (mlx.cudaAvailable()) 8 << 30 else 4 << 30), Limit.now());
    up.restore();
    const lower = Limit.raise(2 << 30);
    try testing.expectEqual(@as(usize, 4 << 30), Limit.now());
    lower.restore();
    try testing.expectEqual(@as(usize, 4 << 30), Limit.now());
}

test "pool cap: a tensor group lifts it by the machine's RAM, up to 16 GB, and a media job's or a recurrent group's end keeps that" {
    if (env.get(.MLX_SERVE_CACHE_LIMIT) != null) return error.SkipZigTest;
    const orig = capNow();
    const orig_state = capState().*;
    defer {
        capState().* = orig_state;
        capSet(orig);
    }
    for ([_][3]u64{ .{ 64, 4, 4 }, .{ 128, 8, 8 }, .{ 256, 8, 16 }, .{ 512, 8, 16 }, .{ 256, 32, 32 }, .{ 0, 8, 8 } }) |c| {
        capState().* = .{};
        capSet(c[1] * GB);
        raiseForTensorGroup(c[0] * GB);
        try testing.expectEqual(@as(usize, c[2] * GB), capNow());
    }
    capState().* = .{};
    capSet(8 << 30);
    const media = Cap.lower(2 << 30);
    raiseForTensorGroup(256 * GB);
    try testing.expectEqual(@as(usize, 2 << 30), capNow());
    media.restore();
    try testing.expectEqual(@as(usize, 16 << 30), capNow());
    capSet(8 << 30);
    try testing.expect(setPersistentRaise(12 << 30));
    raiseForTensorGroup(256 * GB);
    try testing.expectEqual(@as(usize, 16 << 30), capNow());
    _ = setPersistentRaise(0);
    try testing.expectEqual(@as(usize, 16 << 30), capNow());
}

test "pool cap: a lift inside a small-RAM media job leaves the job's cap" {
    const orig = capNow();
    defer capSet(orig);
    capSet(2 << 30);
    const job = forMediaJob(16 * GB);
    try testing.expectEqual(@as(usize, rule.SMALL_RAM_CAP), capNow());
    const lift = Cap.raise(rule.liftBytes(30 * GB, 16 * GB, 30 * GB));
    try testing.expectEqual(@as(usize, rule.SMALL_RAM_CAP), capNow());
    lift.restore();
    job.restore();
    try testing.expectEqual(@as(usize, 2 << 30), capNow());
    const roomy = forMediaJob(64 * GB);
    try testing.expectEqual(@as(usize, 2 << 30), capNow());
    roomy.restore();
}

test "pool cap: restoring a raised cap returns its buffers to the OS" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const orig = capNow();
    defer capSet(orig);
    capSet(0);
    _ = mlx.mlx_clear_cache();
    const up = Cap.raise(1 << 30);
    const s = mlx.gpuStream();
    var x = mlx.mlx_array_new();
    _ = mlx.mlx_arange(&x, 0, 16 << 20, 1, mlx.mlx_dtype.float32, s);
    _ = mlx.mlx_array_eval(x);
    _ = mlx.mlx_array_free(x);
    _ = mlx.mlx_synchronize(s);
    var cached: usize = 0;
    _ = mlx.mlx_get_cache_memory(&cached);
    try testing.expect(cached >= 64 << 20);
    up.restore();
    _ = mlx.mlx_get_cache_memory(&cached);
    try testing.expectEqual(@as(usize, 0), cached);
    try testing.expectEqual(@as(usize, 0), capNow());
}

/// Four freed buffers of 8 MiB, alone in the pool. Skips where MLX has no pool.
pub fn fillForTest() !void {
    try mlx.check(mlx.mlx_clear_cache());
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    var x: [4]mlx.mlx_array = @splat(.{});
    for (&x) |*a| {
        try mlx.check(mlx.mlx_ones(a, &[_]c_int{2 << 20}, 1, .float32, cpu));
        try mlx.check(mlx.mlx_array_eval(a.*));
    }
    for (x) |a| _ = mlx.mlx_array_free(a);
    if (heldMbForTest() == 0) return error.SkipZigTest;
    try testing.expectEqual(32, heldMbForTest());
}

/// What the pool holds, in whole MiB.
pub fn heldMbForTest() usize {
    var n: usize = 0;
    _ = mlx.mlx_get_cache_memory(&n);
    return (n + (1 << 19)) >> 20;
}

test "pool cap: a trim gives back what is over its limit and leaves the cap" {
    const orig = capNow();
    defer capSet(orig);
    capSet(1 << 30);
    try fillForTest();
    trim(40 << 20);
    try testing.expectEqual(32, heldMbForTest());
    trim(17 << 20);
    try testing.expectEqual(16, heldMbForTest());
    try testing.expectEqual(1 << 30, capNow());
}

test "pool cap: persistent SSM raise respects an active media-job lower and restores cleanly" {
    const orig = capNow();
    const orig_state = capState().*;
    defer {
        capState().* = orig_state;
        capSet(orig);
    }
    capState().* = .{};
    capSet(8 << 30);

    // Media job lowers to 2 GiB; chat starts a 16 GiB SSM group at a media boundary.
    const media = Cap.lower(2 << 30);
    try testing.expect(isLowered());
    try testing.expectEqual(@as(usize, 2 << 30), capNow());
    try testing.expect(setPersistentRaise(16 << 30));
    try testing.expectEqual(@as(u64, 0), warmPoolReserveBytes());
    // Media cap stays enforced until the media job ends.
    try testing.expectEqual(@as(usize, 2 << 30), capNow());
    media.restore();
    try testing.expect(!isLowered());
    // After media ends, the deferred SSM raise activates and is billed to admission.
    try testing.expectEqual(@as(usize, 16 << 30), capNow());
    try testing.expectEqual(@as(u64, 16 << 30), warmPoolReserveBytes());
    // After SSM model unload, the original 8 GiB process cap (not 2 GiB) is restored.
    _ = setPersistentRaise(0);
    try testing.expectEqual(@as(usize, 8 << 30), capNow());
    try testing.expectEqual(@as(u64, 0), warmPoolReserveBytes());

    // Reverse: SSM active before media job, and SSM unloads while media job still runs.
    try testing.expect(setPersistentRaise(16 << 30));
    try testing.expectEqual(@as(usize, 16 << 30), capNow());
    const media2 = Cap.lower(2 << 30);
    try testing.expectEqual(@as(usize, 2 << 30), capNow());
    _ = setPersistentRaise(0);
    try testing.expectEqual(@as(usize, 2 << 30), capNow());
    media2.restore();
    try testing.expectEqual(@as(usize, 8 << 30), capNow());

    // Equal baseline (e.g. 32 GiB Mac at 2 GiB cap): lower(2 GiB) still blocks raises until restore.
    capSet(2 << 30);
    const media_eq = Cap.lower(2 << 30);
    try testing.expect(isLowered());
    try testing.expect(setPersistentRaise(16 << 30));
    try testing.expectEqual(@as(usize, 2 << 30), capNow());
    media_eq.restore();
    try testing.expectEqual(@as(usize, 16 << 30), capNow());
    _ = setPersistentRaise(0);
    try testing.expectEqual(@as(usize, 2 << 30), capNow());

    // Overlapping owners A(16 GiB) + B(4 GiB) on 8 GiB base: releasing A during media clears
    // the deferred raise because B fits under the 8 GiB baseline.
    capSet(8 << 30);
    try testing.expect(setPersistentRaise(16 << 30));
    const media3 = Cap.lower(2 << 30);
    try testing.expectEqual(@as(usize, 2 << 30), capNow());
    _ = setPersistentRaise(4 << 30);
    media3.restore();
    try testing.expectEqual(@as(usize, 8 << 30), capNow());
}

test "pool spare: a buffer a little too large serves again, and what lies in it is written in place" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const sw = spare() orelse return error.SkipZigTest;
    const was = sw.swap(0, .monotonic);
    defer sw.store(was, .monotonic);
    const stream = mlx.gpuStream();
    const cap = capNow();
    capSet(1 << 30);
    defer capSet(cap);
    for ([_]i32{ 0, GROUP_SPARE }) |percent| {
        sw.store(percent, .monotonic);
        // A command buffer holds its arrays until it is done: the round before's would come back behind the clear.
        try mlx.check(mlx.mlx_synchronize(stream));
        try mlx.check(mlx.mlx_clear_cache());
        if (heldMbForTest() != 0) return error.PoolNotEmpty;
        var old = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_arange(&old, 0, 1100 << 10, 1, .float32, stream));
        try mlx.check(mlx.mlx_array_eval(old));
        const first = mlx.mlx_array_data_float32(old);
        try mlx.check(mlx.mlx_synchronize(stream));
        _ = mlx.mlx_array_free(old);
        if (heldMbForTest() != 4) return error.BufferNotInPool;
        var cache = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_arange(&cache, 0, 1 << 20, 1, .float32, stream));
        try mlx.check(mlx.mlx_array_eval(cache));
        const at = mlx.mlx_array_data_float32(cache);
        try mlx.check(mlx.mlx_synchronize(stream));
        if ((percent != 0) != (at == first)) return error.WrongBuffer;
        var row = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(row);
        try mlx.check(mlx.mlx_arange(&row, 0, 64, 1, .float32, stream));
        var next = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(next);
        try mlx.check(mlx.mlx_slice_update(&next, cache, row, &[_]c_int{128}, 1, &[_]c_int{192}, 1, &[_]c_int{1}, 1, stream));
        _ = mlx.mlx_array_free(cache);
        try mlx.check(mlx.mlx_array_eval(next));
        if (at != mlx.mlx_array_data_float32(next)) return error.CopiedNotInPlace;
        try testing.expectEqual(@as(f32, 5), mlx.mlx_array_data_float32(next).?[133]);
        try testing.expectEqual(@as(f32, 127), mlx.mlx_array_data_float32(next).?[127]);
    }
}
