//! Rank zero's MLX allocator pool, owned by the GLM tensor plan on the inference thread.
const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const Cap = @import("../../../mlx/pool.zig").Cap;
const system = @import("../../../sdk/util/system.zig");
const env = @import("../../../env.zig");
const log = @import("../../../sdk/util/log.zig");
const nowMs = @import("../../../sdk/util/crt.zig").monotonicMs;

const Boundary = enum { chunk, finish, cleanup, idle };
const gib = 1 << 30;
fn enabled() bool {
    return @import("../../../sdk/bases/kda_hybrid/pair_rotation.zig").setFlag(.GLM5_TP_KEEP_POOL);
}

pub const State = struct {
    deadline: ?i64 = null,
    limit: u64 = 12 * gib,

    // Metal can add one more buffer after checking its cap.
    pub fn init() State {
        return if (env.on(.GLM5_TP_POOL_17G)) .{ .limit = 17 * gib } else .{};
    }

    fn retain(p: *State, at: Boundary, bytes: u64, pressure: u32, now: i64) bool {
        if (system.underMemoryPressure(pressure) or (at == .idle and now >= (p.deadline orelse 0))) {
            p.deadline = null;
            return false;
        }
        const keep = bytes <= p.limit;
        if (!keep or bytes == 0) p.deadline = null else if (at != .idle) {
            p.deadline = now + 30_000;
        }
        return keep;
    }
};

/// Metal checks its cap before adding a freed buffer. At the ceiling, keep the prompt
/// buffers and return the slot's buffers directly so a final free cannot force a full clear.
pub fn cleanupCap(pool: ?*const State) Cap {
    const p = pool orelse return .{};
    if (p.deadline == null or !enabled()) return .{};
    return Cap.lower(@intCast(system.memoryNow().pool));
}

pub fn forModel(model: ?*const @import("../transformer.zig").Transformer) ?*State {
    const xfm = model orelse return null;
    if (!xfm.config.glm_fp8) return null;
    const plugin = xfm.plugin orelse return null;
    const peer = plugin.dist_peer orelse return null;
    if (peer.glm_pair == null or !mlx.streamIsGpu(xfm.s)) return null;
    return &peer.glm_pair.?.pool;
}

pub fn boundary(pool: ?*State, at: Boundary, rows: usize) void {
    const p = pool orelse {
        _ = mlx.mlx_clear_cache();
        return;
    };
    const active = enabled();
    const bytes = system.memoryNow().pool;
    const limit = p.limit;
    const keep = active and p.retain(at, bytes, system.pressureOverrideLevel() orelse system.memoryPressureLevel(), nowMs());
    if (!keep) _ = mlx.mlx_clear_cache();
    if (at != .idle or !keep) {
        log.info("[glm5-pool] rank=0 stage={s} rows={d} enabled={} kept={} limit_bytes={d} before_bytes={d} pool_bytes={d}\n", .{
            @tagName(at), rows, active, keep, limit, bytes, system.memoryNow().pool,
        });
    }
}

/// Keep checking for pressure even with the prefix cache disabled.
pub fn idleWake(wake_ms: ?u32) ?u32 {
    if (!enabled()) return wake_ms;
    const peer = @import("distributed.zig").peer() orelse return wake_ms;
    const state = if (peer.glm_pair) |*pair| &pair.pool else return wake_ms;
    if (state.deadline == null) return wake_ms;
    boundary(state, .idle, 0);
    return if (state.deadline != null) @min(wake_ms orelse 1000, 1000) else wake_ms;
}

test "glm5_next pair: pool bounds, pressure and idle" {
    const t = std.testing;
    var p: State = .{};
    try t.expect(p.retain(.chunk, 5 * gib, 1, 0));
    try t.expect(p.retain(.finish, 7 * gib, 1, 100));
    try t.expect(p.retain(.cleanup, gib, 1, 200));
    try t.expect(p.retain(.chunk, 7 * gib, 1, 300));
    try t.expect(p.retain(.finish, 10 * gib, 1, 400));
    try t.expect(!p.retain(.chunk, 12 * gib + 1, 1, 500));
    try t.expect(p.retain(.finish, gib, 1, 600));
    try t.expect(p.retain(.idle, gib, 1, 30_599));
    try t.expect(!p.retain(.idle, gib, 1, 30_600));
    try t.expectEqual(null, p.deadline);
    for ([_]Boundary{ .chunk, .finish, .cleanup, .idle }) |at| {
        try t.expect(p.retain(.cleanup, gib, 1, 0));
        try t.expect(!p.retain(at, gib, 2, 1));
        try t.expect(!p.retain(at, gib, 4, 1));
        try t.expectEqual(null, p.deadline);
    }
}

test "glm5_next pair: the repeated 16384-row prompt keeps its slightly larger pool" {
    const t = std.testing;
    var p: State = .{};
    try t.expectEqual(12 * gib, p.limit);
    try t.expect(p.retain(.finish, 8_484_720_131, 1, 0));
    try t.expect(p.retain(.cleanup, 568_311_808, 1, 10));
    try t.expect(p.retain(.finish, 8_486_047_349, 1, 5_000));
    try t.expect(p.retain(.cleanup, 8_486_047_349, 1, 5_010));
    try t.expect(!p.retain(.cleanup, 12 * gib + 1, 1, 5_020));
}

test "glm5_next pair: capped cleanup keeps the prompt pool and releases slot buffers" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const flag = env.override(.GLM5_TP_KEEP_POOL, "1");
    defer flag.restore();
    const cap = Cap.raise(16 << 20);
    defer cap.restore();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const ops = @import("../../../mlx/ops.zig");
    var g = ops.Graph.init(std.testing.allocator, s);
    defer g.deinit();
    const prompt = try g.arange(0, 1 << 20, 1, .float32);
    const slot = try g.arange(0, 1 << 19, 1, .float32);
    const next = try g.arange(0, 1 << 18, 1, .float32);
    try ops.evalMany(&.{ prompt, slot, next });
    try mlx.check(mlx.mlx_synchronize(s));
    _ = mlx.mlx_clear_cache();
    defer _ = mlx.mlx_clear_cache();
    g.drop(prompt);
    const bytes = system.memoryNow().pool;
    try std.testing.expect(bytes >= 4 << 20);
    {
        const held = cleanupCap(&.{ .deadline = 1 });
        defer held.restore();
        g.drop(slot);
        try std.testing.expectEqual(bytes, system.memoryNow().pool);
    }
    g.drop(next);
    try std.testing.expect(system.memoryNow().pool > bytes);
}

test "glm5_next pair: a fresh pool keeps the first long chunk through the fixed limit" {
    var p: State = .{};
    try std.testing.expect(p.retain(.chunk, 8_800_000_000, 1, 0));
    try std.testing.expect(p.retain(.finish, 12 * gib, 1, 1));
    try std.testing.expect(!p.retain(.cleanup, 12 * gib + 1, 1, 2));
}

test "glm5_next pair: 17 GiB clear diagnostic survives pressure and idle" {
    const diag = env.override(.MLX_SERVE_DIAG, "glm5-tp-pool-17g");
    defer diag.restore();
    var p = State.init();
    try std.testing.expect(p.retain(.chunk, 17 * gib, 1, 0));
    try std.testing.expect(!p.retain(.idle, gib, 1, 30_000));
    try std.testing.expect(p.retain(.finish, 17 * gib, 1, 30_001));
    try std.testing.expect(!p.retain(.cleanup, gib, 2, 30_002));
    try std.testing.expect(p.retain(.cleanup, 17 * gib, 1, 30_003));
    try std.testing.expect(!p.retain(.chunk, 17 * gib + 1, 1, 30_004));
}

test "glm5_next pair: retention follows the default set and an explicit pool zero" {
    try std.testing.expect(enabled());
    const set = env.override(.GLM5_TP_SET, "1");
    defer set.restore();
    const off = env.override(.GLM5_TP_KEEP_POOL, "0");
    defer off.restore();
    try std.testing.expect(!enabled());
}
