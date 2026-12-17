//! Single-stream tensor rank. The next header picks one of the KDA states saved by the open verify.
const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const slots = @import("slots.zig");
const Entry = @import("kda.zig").Entry;
const KVCache = @import("../../kv/cache.zig").KVCache;
const alloc = std.heap.c_allocator;

pub const max_rows = @import("../../spec/rounds.zig").MAX_ROWS;
pub const State = struct {
    history: ?KVCache = null,
    hidden: mlx.mlx_array = .{},
    ids: mlx.mlx_array = .{},
    ahead: mlx.mlx_array = .{},
    ahead_hidden: mlx.mlx_array = .{},
    ahead_through: u32 = 0,
    picks: [max_rows]u32 = undefined,
    copied: bool = false,
    copy_logged: bool = false,
    base: u32 = 0,
    rows: u32 = 0,
    saved: [][max_rows]Entry = &.{},

    // A masked pick can match a proposed ID even when the raw pick used by the head did not.
    pub fn rememberPicks(self: *State, ids: []const u32, raw: []const u32) void {
        @memcpy(self.picks[0..raw.len], raw);
        self.ahead_through = self.base + 1;
        for (ids[1..], raw[0 .. raw.len - 1]) |id, pick| {
            if (id != pick) break;
            self.ahead_through += 1;
        }
    }

    pub fn clearInputs(self: *State) void {
        inline for (.{ &self.hidden, &self.ids, &self.ahead, &self.ahead_hidden }) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a.*);
            a.* = .{};
        }
        self.copied = false;
    }

    pub fn deinit(self: *State) void {
        self.clearInputs();
        if (self.history) |*h| h.deinit();
        for (self.saved) |*layer| for (layer) |*row| row.deinit();
        alloc.free(self.saved);
        self.* = .{};
    }

    pub fn begin(self: *State, layers: usize, pos: u32, rows: u32) !void {
        if (self.rows != 0 or rows < 2 or rows > max_rows) return error.GlmPairRows;
        if (self.saved.len == 0) {
            self.saved = try alloc.alloc([max_rows]Entry, layers);
            @memset(self.saved, @splat(.{}));
        }
        self.base = pos;
        self.rows = rows;
    }

    pub fn settle(self: *State, sl: slots.Slots) !void {
        if (self.rows == 0) return;
        const pos = sl.positions[0];
        if (pos <= self.base or pos > self.base + self.rows) return error.GlmPairPosition;
        const keep = pos - self.base;
        for (self.saved, 0..) |*layer, li| {
            const e = layer[keep - 1];
            if (e.initialized and keep < self.rows) {
                try sl.setState(0, @intCast(li), .conv, e.conv_state);
                try sl.setState(0, @intCast(li), .ssm, e.ssm_state);
            }
            for (layer[0..self.rows]) |*row| row.deinit();
        }
        self.rows = 0;
    }
};

test "glm5_next pair: live MTP restores both recurrent arrays at every retained row" {
    const t = std.testing;
    const cache = @import("../../kv/cache_ops.zig");
    const C = cache.For(cache.Entry);
    var kv = try KVCache.init(t.allocator, 1);
    defer kv.deinit();
    var entries = [_]cache.Entry{.{}};
    var slot: C.Slot = .{ .kv = &kv, .ssm = &entries };
    defer {
        _ = mlx.mlx_array_free(entries[0].conv_state);
        _ = mlx.mlx_array_free(entries[0].ssm_state);
    }
    var pos = [_]u32{0};
    const sl = slots.Slots{ .ops = &C.ops, .positions = &pos, .caches = &.{slot.handle()} };
    var state: State = .{};
    defer state.deinit();
    for (2..max_rows + 1) |rows| for (1..rows + 1) |keep| {
        try state.begin(1, 2047, @intCast(rows));
        for (0..rows) |i| {
            const x = mlx.mlx_array_new_int(@intCast(i + 1));
            defer _ = mlx.mlx_array_free(x);
            const y = mlx.mlx_array_new_int(@intCast(i + 11));
            defer _ = mlx.mlx_array_free(y);
            try sl.setState(0, 0, .conv, x);
            try sl.setState(0, 0, .ssm, y);
            state.saved[0][i] = slots.entryOf(sl, 0, 0);
        }
        pos[0] = 2047;
        try t.expectError(error.GlmPairPosition, state.settle(sl));
        pos[0] += @intCast(keep);
        try state.settle(sl);
        for (state.saved[0]) |row| try t.expect(!row.initialized and row.conv_state.ctx == null and row.ssm_state.ctx == null);
        var value: i32 = undefined;
        try mlx.check(mlx.mlx_array_item_int32(&value, sl.state(0, 0, .conv)));
        try t.expectEqual(@as(i32, @intCast(keep)), value);
        try mlx.check(mlx.mlx_array_item_int32(&value, sl.state(0, 0, .ssm)));
        try t.expectEqual(@as(i32, @intCast(keep + 10)), value);
    };
}

test "glm5_next pair: copy rounds hold and release sixteen recurrent rows" {
    const t = std.testing;
    try t.expectEqual(16, max_rows);
    var state: State = .{};
    defer state.deinit();
    try t.expectError(error.GlmPairRows, state.begin(1, 42, 17));
    try state.begin(1, 42, 16);
    try t.expectError(error.GlmPairRows, state.begin(1, 43, 2));
}
