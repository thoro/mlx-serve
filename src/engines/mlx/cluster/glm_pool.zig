//! Rank zero's MLX allocator pool, owned by the GLM tensor plan on the inference thread.
const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const system = @import("../../../sdk/util/system.zig");
const env = @import("../../../env.zig");
const log = @import("../../../sdk/util/log.zig");
const nowMs = @import("../../../sdk/util/crt.zig").monotonicMs;

const Boundary = enum { chunk, finish, cleanup, idle };
const gib = 1 << 30;

pub const State = struct {
    deadline: ?i64 = null,
    limit: u64 = 6 * gib,

    fn retain(p: *State, at: Boundary, bytes: u64, pressure: u32, now: i64) bool {
        if (system.underMemoryPressure(pressure) or (at == .idle and now >= (p.deadline orelse 0))) {
            p.* = .{};
            return false;
        }
        const keep = bytes <= p.limit;
        // A larger prompt pays the clear once. Never raise MLX's own cache limit.
        if (at == .finish) p.limit = std.math.clamp(bytes, 6 * gib, 8 * gib);
        if (!keep or bytes == 0) p.deadline = null else if (at != .idle) {
            p.deadline = now + 30_000;
        }
        return keep;
    }
};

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
    const enabled = env.on(.GLM5_TP_KEEP_POOL);
    const bytes = system.memoryNow().pool;
    const limit = p.limit;
    const keep = enabled and p.retain(at, bytes, system.pressureOverrideLevel() orelse system.memoryPressureLevel(), nowMs());
    if (!keep) _ = mlx.mlx_clear_cache();
    if (at != .idle or !keep) {
        log.info("[glm5-pool] rank=0 stage={s} rows={d} enabled={} kept={} limit_bytes={d} before_bytes={d} pool_bytes={d}\n", .{
            @tagName(at), rows, enabled, keep, limit, bytes, system.memoryNow().pool,
        });
    }
}

/// Keep checking for pressure even with the prefix cache disabled.
pub fn idleWake(wake_ms: ?u32) ?u32 {
    if (!env.on(.GLM5_TP_KEEP_POOL)) return wake_ms;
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
    try t.expect(!p.retain(.finish, 7 * gib, 1, 100));
    try t.expect(p.retain(.cleanup, gib, 1, 200));
    try t.expect(p.retain(.chunk, 7 * gib, 1, 300));
    try t.expect(!p.retain(.finish, 10 * gib, 1, 400));
    try t.expect(!p.retain(.chunk, 8 * gib + 1, 1, 500));
    try t.expect(p.retain(.finish, gib, 1, 600));
    try t.expect(p.retain(.idle, gib, 1, 30_599));
    try t.expect(!p.retain(.idle, gib, 1, 30_600));
    try t.expectEqual(null, p.deadline);
    for ([_]Boundary{ .chunk, .finish, .cleanup, .idle }) |at| {
        try t.expect(p.retain(.cleanup, gib, 1, 0));
        try t.expect(!p.retain(at, gib, 2, 1));
        try t.expectEqual(null, p.deadline);
    }
}
