//! `/metrics.json`'s row of each request, from its arrival to its end. The inference thread publishes the rows of the
//! slots it reads or writes for (`publishLiveKvResidency`); a scrape reads the queued ones off the queue itself.

const std = @import("std");
const metrics_mod = @import("../../host/metrics/metrics.zig");
const finish = @import("finish.zig");
const Scheduler = @import("scheduler.zig").Scheduler;
const Slot = @import("slot.zig").Slot;
const Session = metrics_mod.Session;
const testing = std.testing;

/// Publishes `s`'s row, unless `end` has: a slot stays listed for a while after that. Inference thread, under `queue_mu`.
pub fn add(sch: *Scheduler, s: *const Slot, phase: Session.Phase, state_bytes: u64, counted_live: bool) void {
    if (s.metrics_recorded) return;
    if (sch.live_session_count < sch.live_sessions.len) {
        const row = &sch.live_sessions[sch.live_session_count];
        row.* = rowOf(s, phase, state_bytes);
        row.counted_live = counted_live;
    }
    sch.live_session_count += 1;
}

fn rowOf(s: *const Slot, phase: Session.Phase, state_bytes: u64) Session {
    const prompt: u32 = @intCast(s.full_prompt.len);
    const new = if (phase == .decode) s.prompt_tokens -| s.cached_tokens else s.prefill_tokens;
    var row: Session = .init(s.model.id, phase, prompt + s.completion_tokens, prompt -| (new orelse prompt), s.completion_tokens, state_bytes);
    if (phase == .decode) row.prefill_tokens_done = new.?;
    row.prefill_tokens = new;
    row.entry_id = s.restored_entry;
    row.request_id = s.request_id;
    row.chat = s.chat;
    row.beside = s.beside;
    row.client = s.client;
    row.arrived = s.request_start_ts;
    row.prefill_from_ns = s.prefill_from_ns;
    row.first_token_ns = s.first_token_ns;
    return row;
}

/// Moves `slot`'s row to the ended ones, before its outcome is counted: once, as that is. Inference thread.
pub fn end(sch: *Scheduler, slot: *const Slot, outcome: metrics_mod.Outcome) void {
    if (sch.metrics == null or slot.metrics_recorded) return;
    var row = rowOf(slot, if (slot.first_token_ns > 0) .decode else .prefill, 0);
    row.stamp(.now(sch.io, .boot));
    row.phase = if (finish.wasRejected(slot)) .rejected else switch (finish.toldOutcome(slot, outcome)) {
        inline else => |o| @field(Session.Phase, @tagName(o)),
    };
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    const live = sch.live_sessions[0..@min(sch.live_session_count, sch.live_sessions.len)];
    for (live) |*r| if (r.request_id == slot.request_id) {
        r.* = live[live.len - 1];
        sch.live_session_count = live.len - 1;
        break;
    };
    sch.ended_sessions[sch.ended_session_count % sch.ended_sessions.len] = row;
    sch.ended_session_count += 1;
}

fn has(rows: []const Session, s: *const Slot) bool {
    return for (rows) |r| {
        if (r.request_id == s.request_id) break true;
    } else false;
}

/// The host's `list_requests`.
pub fn list(sch: *Scheduler, rows: []Session, unlisted: *u64) usize {
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    const room: usize = @min(rows.len, metrics_mod.MAX_LIVE);
    const published: usize = @min(sch.live_session_count, room);
    @memcpy(rows[0..published], sch.live_sessions[0..published]);
    for (rows[0..published]) |*r| if (r.counted_live) {
        r.prefill_tokens_done = @intCast(@min(sch.inflight_prefill_tokens.load(.monotonic), r.prefill_tokens orelse 0));
    };
    var n = published;
    const all_ended = sch.ended_sessions[0..@min(sch.ended_session_count, sch.ended_sessions.len)];
    unlisted.* = sch.live_session_count - published + sch.offloaded.items.len + sch.submit_waiting;
    // A listed slot is alive, and what is read here is set before it is queued.
    for ([_][]const *Slot{ sch.prefilling[sch.prefilling_from..sch.n_prefilling], sch.pending.items }) |queue| for (queue) |s| {
        if (has(rows[0..published], s) or has(all_ended, s)) continue;
        if (n == room) {
            unlisted.* += 1;
            continue;
        }
        rows[n] = .init(s.model.id, .waiting, @intCast(s.full_prompt.len), 0, 0, 0);
        rows[n].request_id = s.request_id;
        rows[n].chat = s.request_id;
        rows[n].client = s.client;
        rows[n].arrived = s.request_start_ts;
        n += 1;
    };
    const ended = all_ended[0..@min(all_ended.len, rows.len - n)];
    @memcpy(rows[n..][0..ended.len], ended);
    n += ended.len;
    const now: std.Io.Timestamp = .now(sch.io, .boot);
    for (rows[0..n]) |*r| r.stamp(now);
    return n;
}

// ── tests ──

const TwoModels = @import("cache/budget.zig").TwoModels;
const step = @import("step.zig");

/// A bare scheduler starts to keep rows.
pub fn metricsOnForTest(sch: *Scheduler, m: *metrics_mod.Metrics) void {
    sch.metrics = m;
    sch.live_session_count = 0;
    sch.ended_session_count = 0;
    sch.submit_waiting = 0;
    sch.decode_tick = null;
    sch.requests_prefilling = .init(0);
    sch.inflight_prefill_tokens = .init(0);
    sch.inflight_prefill_expected = .init(0);
    sch.inflight_generated_tokens = .init(0);
}

const Fixture = struct {
    t: TwoModels = .{},
    metrics: metrics_mod.Metrics = metrics_mod.Metrics.init(),
    rows: [metrics_mod.MAX_LIVE + metrics_mod.MAX_SESSIONS]Session = undefined,
    unlisted: u64 = 0,

    fn init(f: *Fixture) !*Scheduler {
        try f.t.init(0);
        metricsOnForTest(&f.t.sch, &f.metrics);
        return &f.t.sch;
    }

    /// A request over 40 tokens that arrived a second ago.
    fn request(f: *Fixture) !*Slot {
        const slot = try f.t.request(0, &TwoModels.prompt(40, 1));
        slot.request_start_ts.nanoseconds -= std.time.ns_per_s;
        return slot;
    }

    fn all(f: *Fixture) []Session {
        return f.rows[0..list(&f.t.sch, &f.rows, &f.unlisted)];
    }

    fn only(f: *Fixture, slot_id: u64, phase: Session.Phase) !Session {
        const rows = f.all();
        try testing.expectEqual(@as(usize, 1), rows.len);
        try testing.expectEqual(slot_id, rows[0].request_id);
        try testing.expectEqual(phase, rows[0].phase);
        return rows[0];
    }

    fn row(f: *Fixture, slot: *const Slot) !Session {
        for (f.all()) |r| if (r.request_id == slot.request_id) return r;
        return error.NoRow;
    }
};

test "a request keeps one row from its arrival to its end, and tells how long it waited, was read and wrote" {
    const s = std.time.ns_per_s;
    var f: Fixture = .{};
    const sch = try f.init();
    defer f.t.deinit();
    const slot = try f.request();
    const id = slot.request_id;
    try sch.pending.append(testing.allocator, slot);
    var r = try f.only(id, .waiting);
    try testing.expect(r.waited_ns >= s and r.prefill_ns == 0 and r.decode_ns == 0);
    try testing.expectEqual(@as(u32, 40), r.context_tokens);
    try testing.expectEqual(@as(?u32, null), r.prefill_tokens);
    // Admitted, but another prompt is read first.
    _ = sch.pending.pop();
    sch.prefilling[0] = slot;
    sch.n_prefilling = 1;
    _ = try f.only(id, .waiting);

    slot.prefill_from_ns = s / 5;
    step.publishPrefilling(sch, slot);
    r = try f.only(id, .prefill);
    try testing.expectEqual(@as(?u32, null), r.prefill_tokens);
    slot.prefill_tokens = 30;
    step.publishPrefilling(sch, slot);
    sch.inflight_prefill_tokens.store(12, .monotonic);
    r = try f.only(id, .prefill);
    try testing.expectEqual([3]u32{ 10, 30, 12 }, .{ r.cached_tokens, r.prefill_tokens.?, r.prefill_tokens_done });
    try testing.expectEqual(@as(u64, s / 5), r.waited_ns);
    // Up to now, though nothing was published since.
    try testing.expect(r.prefill_ns >= s * 4 / 5 and r.decode_ns == 0);

    // Both lists hold it until its pass ends.
    slot.first_token_ns = s / 2;
    slot.prompt_tokens = 40;
    slot.cached_tokens = 10;
    slot.completion_tokens = 7;
    try sch.decoding.append(testing.allocator, slot);
    step.publishLiveKvResidency(sch, null, 0);
    r = try f.only(id, .decode);
    try testing.expectEqual([2]u64{ s / 5, s / 2 - s / 5 }, .{ r.waited_ns, r.prefill_ns });
    try testing.expect(r.decode_ns >= s / 2);
    try testing.expectEqual([5]u32{ 47, 10, 7, 30, 30 }, .{ r.context_tokens, r.cached_tokens, r.generated_tokens, r.prefill_tokens.?, r.prefill_tokens_done });

    finish.finishSlot(sch, slot, "stop");
    const ended = try f.only(id, .success);
    step.publishLiveKvResidency(sch, null, 0);
    _ = try f.only(id, .success);
    try testing.expect(ended.decode_ns >= r.decode_ns and ended.generated_tokens == 7);
    try testing.io.sleep(.fromMilliseconds(2), .awake);
    r = try f.only(id, .success);
    try testing.expectEqual(ended.decode_ns, r.decode_ns);
    try testing.expect(r.ended_ns >= ended.ended_ns + std.time.ns_per_ms);
}

test "requests read together, or one inside another's prefill, each keep their row; only the outer one counts live" {
    var f: Fixture = .{};
    const sch = try f.init();
    defer f.t.deinit();
    var slots: [4]*Slot = undefined;
    for (&slots) |*s| {
        s.* = try f.request();
        try sch.cleanup_queue.append(testing.allocator, s.*); // freed with the fixture
        s.*.prefill_tokens = 40;
    }
    const first, const second, const later, const nested = slots;
    sch.prefilling[0..3].* = .{ first, second, later };
    sch.n_prefilling = 3;
    sch.inflight_prefill_tokens.store(5, .monotonic);
    first.prefill_from_ns = 1;
    second.prefill_from_ns = 1;
    step.publishPrefilling(sch, second);
    try testing.expectEqual(@as(usize, 3), f.all().len);
    for ([_]*Slot{ first, second }, [_]u32{ 0, 5 }) |s, done| {
        const r = try f.row(s);
        try testing.expectEqual(Session.Phase.prefill, r.phase);
        try testing.expectEqual(done, r.prefill_tokens_done);
    }
    try testing.expectEqual(Session.Phase.waiting, (try f.row(later)).phase);

    second.prefill_from_ns = 0;
    nested.prefill_from_ns = 1;
    sch.boundary_outer = first;
    step.publishPrefilling(sch, nested);
    try testing.expectEqual(@as(usize, 4), f.all().len);
    for ([_]*Slot{ first, nested }, [_]u32{ 5, 0 }) |s, done| {
        const r = try f.row(s);
        try testing.expectEqual(Session.Phase.prefill, r.phase);
        try testing.expectEqual(done, r.prefill_tokens_done);
    }
}

test "past the rows there is room for, those that run come before those that wait, and the rest are counted" {
    var f: Fixture = .{};
    const sch = try f.init();
    defer f.t.deinit();
    for (0..40) |_| {
        const slot = try f.request();
        slot.prompt_tokens = 40;
        slot.first_token_ns = 1;
        try sch.decoding.append(testing.allocator, slot);
        try sch.pending.append(testing.allocator, try f.request());
    }
    sch.submit_waiting = 3;
    sch.ended_session_count = 2;
    for (sch.ended_sessions[0..2]) |*r| r.* = .init("a", .success, 1, 0, 1, 0);
    step.publishLiveKvResidency(sch, null, 0);
    const rows = f.all();
    try testing.expectEqual(@as(usize, metrics_mod.MAX_LIVE + 2), rows.len);
    for (rows, 0..) |r, i| try testing.expectEqual(if (i < 40) Session.Phase.decode else if (i < 64) Session.Phase.waiting else Session.Phase.success, r.phase);
    try testing.expectEqual(@as(u64, 16 + 3), f.unlisted);
}

test "an ended request says how, once, however it ended" {
    var f: Fixture = .{};
    const sch = try f.init();
    defer f.t.deinit();
    const End = enum { left_the_queue, failed, refused, stop_string };
    var ids: [4]u64 = undefined;
    for (std.enums.values(End), &ids) |how, *id| {
        const slot = try f.request();
        id.* = slot.request_id;
        switch (how) {
            .left_the_queue => {},
            .failed => slot.markError("MlxFailure"),
            .refused => slot.markError("PrefillDoesNotFit"),
            .stop_string => {
                slot.stop_matched.store(true, .release);
                finish.finishSlot(sch, slot, "cancelled");
            },
        }
        slot.cancelled.store(true, .release);
        try sch.cleanup_queue.append(testing.allocator, slot);
    }
    _ = @import("runtime/loop.zig").drainSideQueues(sch);
    const rows = f.all();
    try testing.expectEqual(@as(usize, 4), rows.len);
    for (ids, [_]Session.Phase{ .cancelled, .failed, .rejected, .success }) |id, how| {
        const r = for (rows) |r| {
            if (r.request_id == id) break r;
        } else return error.NoRow;
        try testing.expectEqual(how, r.phase);
        // None was read: its whole life was the wait.
        try testing.expect(r.waited_ns >= std.time.ns_per_s and r.prefill_ns == 0 and r.decode_ns == 0);
    }
}

test "monitor chat: a saved prompt names both continuations, never a shared start or an evicted turn" {
    const mlx = @import("../../mlx/ffi.zig");
    var f: Fixture = .{};
    const sch = try f.init();
    defer f.t.deinit();
    const first = try f.t.request(0, &TwoModels.prompt(512, 1));
    try sch.pending.append(testing.allocator, first);
    const chat = first.request_id;
    try testing.expectEqual(chat, (try f.only(chat, .waiting)).chat);

    const hc = first.prefix_cache.?;
    hc.saver = first.saver();
    try f.t.save(0, 1, 1, 0);
    hc.saver = .{};
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    for (0..4) |i| {
        var ids = TwoModels.prompt(520, 1);
        if (i == 2) ids[256] = 0;
        if (i == 3) hc.evictAt(0, "test");
        const s = try f.t.request(0, &ids);
        try sch.cleanup_queue.append(testing.allocator, s);
        const hit = try hc.lookupAndRestore(&s.cache, &s.moe_seq_offset, null, cpu, &ids, false, &.{}, null, null);
        try testing.expectEqual(([_]usize{ 512, 512, 256, 0 })[i], hit.matched);
        s.restored(hit.entry_id, hit.chat, false);
        const want = if (i < 2) chat else s.request_id;
        try testing.expectEqual(want, rowOf(s, .prefill, 0).chat);
        end(sch, s, .success);
        try testing.expectEqual(want, (try f.row(s)).chat);
        @import("prefill_interleave.zig").resetRestoredSlot(s, "test");
        try testing.expectEqual(s.request_id, rowOf(s, .prefill, 0).chat);
    }
}

test "monitor chat: a question beside a chat is marked on live and ended rows" {
    var f: Fixture = .{};
    const sch = try f.init();
    defer f.t.deinit();
    const s = try f.request();
    try sch.cleanup_queue.append(testing.allocator, s);
    s.restored(123, 42, true);
    add(sch, s, .prefill, 0, false);
    const live = try f.only(s.request_id, .prefill);
    end(sch, s, .success);
    const ended = try f.only(s.request_id, .success);
    for ([_]Session{ live, ended }) |row| {
        try testing.expectEqual(42, row.chat);
        try testing.expect(row.beside);
    }
    s.restored(0, 0, false);
    try testing.expect(!rowOf(s, .prefill, 0).beside);
}
