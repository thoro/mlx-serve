//! Host intervals around one group verify. Worker and leader measure on their own boot clocks.
const std = @import("std");

pub const Previous = struct {
    ids: [@import("dspark_group.zig").MAX_SLOTS]u64 = @splat(0),
    n: usize = 0,
    end: i64 = 0,

    pub fn interval(p: *const Previous, ids: []const u64, now: i64) i64 {
        return if (p.end != 0 and std.mem.eql(u64, p.ids[0..p.n], ids)) now - p.end else -1;
    }
};

pub const Worker = struct {
    const Sample = struct {
        rows: usize,
        staged: usize = 0,
        tail: i64 = 0,
        commit: i64 = 0,
        bell: i64 = 0,
        draft: i64 = 0,
        next: i64 = 0,
        build: i64 = 0,
    };
    phase: enum { idle, batch, commit, draft } = .idle,
    end: i64 = 0,
    sample: Sample = .{ .rows = 0 },

    pub fn batch(w: *Worker, start: i64, end: i64, rows: usize) ?Sample {
        defer w.* = .{ .phase = .batch, .end = end, .sample = .{ .rows = rows } };
        if (w.phase != .draft) return null;
        w.sample.next = start - w.end;
        w.sample.build = end - start;
        return w.sample;
    }

    pub fn commit(w: *Worker, start: i64, end: i64) void {
        if (w.phase != .batch) {
            w.phase = .idle;
            return;
        }
        // The worker never waits for verify ids. Its wait for the commit includes the GPU tail.
        w.sample.tail = start - w.end;
        w.sample.commit = end - start;
        w.phase = .commit;
        w.end = end;
    }

    pub fn draft(w: *Worker, start: i64, end: i64, staged: usize) void {
        if (w.phase != .commit) {
            w.phase = .idle;
            return;
        }
        w.sample.staged = staged;
        w.sample.bell = start - w.end;
        w.sample.draft = end - start;
        w.phase = .draft;
        w.end = end;
    }
};

test "dsv41 tick times count only consecutive groups with the same requests" {
    var prev: Previous = .{};
    var ids: [32]u64 = @splat(1);
    try std.testing.expectEqual(-1, prev.interval(&ids, 10));
    prev = .{ .ids = ids, .n = ids.len, .end = 30 };
    try std.testing.expectEqual(-1, prev.interval(ids[0..16], 47));
    try std.testing.expectEqual(17, prev.interval(&ids, 47));
    ids[31] += 1;
    try std.testing.expectEqual(-1, prev.interval(&ids, 47));
}

test "dsv41 tick times separate the worker's message waits from the two calls" {
    var worker: Worker = .{};
    try std.testing.expect(worker.batch(90, 100, 58) == null);
    worker.commit(180, 193);
    worker.draft(195, 228, 15);
    const t = worker.batch(231, 300, 61).?;
    try std.testing.expectEqual(58, t.rows);
    try std.testing.expectEqual(15, t.staged);
    try std.testing.expectEqual(80, t.tail);
    try std.testing.expectEqual(13, t.commit);
    try std.testing.expectEqual(2, t.bell);
    try std.testing.expectEqual(33, t.draft);
    try std.testing.expectEqual(3, t.next);
    try std.testing.expectEqual(69, t.build);
    try std.testing.expect(worker.batch(310, 340, 48) == null);
    worker.commit(400, 420);
    worker.draft(425, 480, 12);
    worker.draft(490, 530, 16);
    try std.testing.expect(worker.batch(531, 590, 45) == null);
}
