//! Host timestamps within one 16-slot DSpark round. Submission times end when async_eval returns.
const std = @import("std");

const Stamps = struct {
    start: i64 = 0,
    draft_build: i64 = 0,
    draft_early: i64 = 0,
    draft_full: i64 = 0,
    draft_read: i64 = 0,
    t1_asked: i64 = 0,
    free_start: i64 = 0,
    free_end: i64 = 0,
    verify_build: i64 = 0,
    verify_early: i64 = 0,
    verify_layer: i64 = 0,
    layer_start: i64 = 0,
    header_start: i64 = 0,
    header_end: i64 = 0,
    verdict: i64 = 0,
    end: i64 = 0,
};

pub const Timer = struct {
    every: u32 = 0,
    active: bool = false,
    at: Stamps = .{},
    count: u32 = 0,
    cleared: bool = false,
    gens: [16]u64 = undefined,
    previous: i64 = 0,
    total: struct {
        adjacent: u32 = 0,
        clears: u32 = 0,
        verify_to_draft: i64 = 0,
        commit_setup: i64 = 0,
        t1_ask: i64 = 0,
        header: i64 = 0,
        draft_first: i64 = 0,
        draft_full: i64 = 0,
        draft_to_verify: i64 = 0,
        verify_first: i64 = 0,
        verify_layer: i64 = 0,
        draft_free: i64 = 0,
        early_draft: u32 = 0,
        early_verify: u32 = 0,
        free_in_draft: u32 = 0,
    } = .{},

    pub fn begin(t: *Timer, gens: []const u64) void {
        t.active = t.every != 0 and gens.len == t.gens.len;
        if (!t.active) {
            t.previous = 0;
            return;
        }
        if (t.previous != 0 and !std.mem.eql(u64, gens, &t.gens)) t.previous = 0;
        @memcpy(&t.gens, gens);
        t.at = .{};
        t.cleared = false;
        t.mark(.start);
    }

    pub fn mark(t: *Timer, comptime point: std.meta.FieldEnum(Stamps)) void {
        if (!t.active) return;
        const io = std.Io.Threaded.global_single_threaded.io();
        @field(t.at, @tagName(point)) = @intCast(@divTrunc(std.Io.Timestamp.now(io, .awake).toNanoseconds(), 1000));
    }

    pub fn finish(t: *Timer, comptime info: anytype) void {
        const prev = t.previous;
        t.previous = 0;
        if (!t.active) return;
        t.active = false;
        const s = &t.at;
        if (s.draft_read == 0 or s.verify_layer == 0 or s.verdict == 0 or s.end == 0) return;
        t.previous = s.verdict;
        const draft = if (s.draft_early != 0) s.draft_early else s.draft_full;
        const verify = if (s.verify_early != 0) s.verify_early else s.verify_layer;
        const v = &t.total;
        if (prev != 0) {
            v.verify_to_draft += draft - prev;
            v.adjacent += 1;
        }
        v.clears += @intFromBool(t.cleared);
        v.t1_ask += s.t1_asked - s.draft_full;
        v.header += s.header_end - s.header_start;
        v.commit_setup += (s.end - s.verdict) + (s.draft_build - s.start);
        v.draft_first += draft - s.draft_build;
        v.draft_full += s.draft_full - s.draft_build;
        v.draft_to_verify += verify - s.draft_read;
        v.verify_first += verify - s.verify_build;
        v.verify_layer += s.verify_layer - s.layer_start;
        v.draft_free += s.free_end - s.free_start;
        v.early_draft += @intFromBool(s.draft_early != 0);
        v.early_verify += @intFromBool(s.verify_early != 0);
        v.free_in_draft += @intFromBool(s.free_start < s.draft_read);
        t.count += 1;
        if (t.count != t.every) return;
        info("[dsv41-host-round] rank=0 slots=16 rounds={d} clears={d} adjacent={d} verify_to_draft_ms={d:.3} commit_setup_ms={d:.3} draft_first_ms={d:.3} draft_full_ms={d:.3} draft_to_verify_ms={d:.3} verify_first_ms={d:.3} verify_layer_ms={d:.3} draft_free_ms={d:.3} t1_ask_ms={d:.3} header_ms={d:.3} early_draft={d} early_verify={d} free_in_draft={d}\n", .{
            t.count,                       v.clears,                           v.adjacent,                      meanMs(v.verify_to_draft, v.adjacent), meanMs(v.commit_setup, t.count), meanMs(v.draft_first, t.count),
            meanMs(v.draft_full, t.count), meanMs(v.draft_to_verify, t.count), meanMs(v.verify_first, t.count), meanMs(v.verify_layer, t.count),       meanMs(v.draft_free, t.count),   meanMs(v.t1_ask, t.count),
            meanMs(v.header, t.count),     v.early_draft,                      v.early_verify,                  v.free_in_draft,
        });
        t.total = .{};
        t.count = 0;
    }

    fn meanMs(us: i64, samples: u32) f64 {
        return @as(f64, @floatFromInt(us)) / (1000.0 * @as(f64, @floatFromInt(@max(1, samples))));
    }
};

test "dsv41 host round timer reports complete 16-slot rounds at its interval" {
    const Capture = struct {
        var lines: usize = 0;
        var buf: [512]u8 = undefined;
        var last: []const u8 = "";

        fn info(comptime fmt: []const u8, args: anytype) void {
            last = std.fmt.bufPrint(&buf, fmt, args) catch unreachable;
            lines += 1;
        }
    };
    Capture.lines = 0;
    var timer: Timer = .{};
    const ids: [16]u64 = @splat(1);
    timer.begin(&ids);
    try std.testing.expect(!timer.active);
    timer.every = 2;
    timer.begin(ids[0..8]);
    try std.testing.expect(!timer.active);
    timer.begin(&ids);
    timer.finish(Capture.info);
    try std.testing.expectEqual(@as(usize, 0), Capture.lines);
    for (0..4) |i| {
        timer.begin(&ids);
        timer.at = .{
            .start = 100,
            .draft_build = 300,
            .draft_full = 1100,
            .t1_asked = 1350,
            .draft_read = 9000,
            .verify_build = 9500,
            .verify_layer = 10300,
            .layer_start = 9650,
            .header_start = 9550,
            .header_end = 9630,
            .verdict = 95000,
            .end = 95500,
            .free_start = 9100,
            .free_end = 9250,
        };
        if (i % 2 == 1) {
            timer.cleared = true;
            timer.at.draft_early = 500;
            timer.at.verify_early = 9700;
            timer.at.free_start = 1300;
            timer.at.free_end = 1450;
        }
        inline for (@typeInfo(Stamps).@"struct".field_names) |name| {
            const stamp = &@field(timer.at, name);
            if (stamp.* != 0) stamp.* += @intCast(i * 96000);
        }
        timer.finish(Capture.info);
        try std.testing.expectEqual((i + 1) / 2, Capture.lines);
    }
    const others: [16]u64 = @splat(2);
    timer.begin(&others);
    try std.testing.expectEqual(@as(i64, 0), timer.previous);
    try std.testing.expectEqualStrings("[dsv41-host-round] rank=0 slots=16 rounds=2 clears=1 adjacent=2 verify_to_draft_ms=1.800 commit_setup_ms=0.700 draft_first_ms=0.500 draft_full_ms=0.800 draft_to_verify_ms=1.000 verify_first_ms=0.500 verify_layer_ms=0.650 draft_free_ms=0.150 t1_ask_ms=0.250 header_ms=0.080 early_draft=1 early_verify=1 free_in_draft=1\n", Capture.last);
}
