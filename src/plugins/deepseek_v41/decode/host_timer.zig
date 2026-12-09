//! Host timestamps within one 16-slot DSpark round. Submission times end when async_eval returns.
const std = @import("std");

const Stamps = struct {
    start: i64 = 0,
    draft_build: i64 = 0,
    draft_early: i64 = 0,
    draft_full: i64 = 0,
    draft_read: i64 = 0,
    free_start: i64 = 0,
    free_end: i64 = 0,
    verify_build: i64 = 0,
    verify_early: i64 = 0,
    verify_layer: i64 = 0,
    verdict: i64 = 0,
    end: i64 = 0,
};

pub const Timer = struct {
    every: u32 = 0,
    active: bool = false,
    at: Stamps = .{},
    count: u32 = 0,
    total: struct {
        commit_setup: i64 = 0,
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

    pub fn begin(t: *Timer, slots: usize) void {
        t.active = t.every != 0 and slots == 16;
        if (t.active) {
            t.at = .{};
            t.mark(.start);
        }
    }

    pub fn mark(t: *Timer, comptime point: std.meta.FieldEnum(Stamps)) void {
        if (!t.active) return;
        const io = std.Io.Threaded.global_single_threaded.io();
        @field(t.at, @tagName(point)) = @intCast(@divTrunc(std.Io.Timestamp.now(io, .awake).toNanoseconds(), 1000));
    }

    pub fn finish(t: *Timer, comptime info: anytype) void {
        if (!t.active) return;
        t.active = false;
        const s = &t.at;
        if (s.draft_read == 0 or s.verify_layer == 0 or s.verdict == 0 or s.end == 0) return;
        const draft = if (s.draft_early != 0) s.draft_early else s.draft_full;
        const verify = if (s.verify_early != 0) s.verify_early else s.verify_layer;
        const v = &t.total;
        v.commit_setup += (s.end - s.verdict) + (s.draft_build - s.start);
        v.draft_first += draft - s.draft_build;
        v.draft_full += s.draft_full - s.draft_build;
        v.draft_to_verify += verify - s.draft_read;
        v.verify_first += verify - s.verify_build;
        v.verify_layer += s.verify_layer - s.verify_build;
        v.draft_free += s.free_end - s.free_start;
        v.early_draft += @intFromBool(s.draft_early != 0);
        v.early_verify += @intFromBool(s.verify_early != 0);
        v.free_in_draft += @intFromBool(s.free_start < s.draft_read);
        t.count += 1;
        if (t.count != t.every) return;
        const scale = 1.0 / (1000.0 * @as(f64, @floatFromInt(t.count)));
        info("[dsv41-host-round] rank=0 slots=16 rounds={d} commit_setup_ms={d:.3} draft_first_ms={d:.3} draft_full_ms={d:.3} draft_to_verify_ms={d:.3} verify_first_ms={d:.3} verify_layer_ms={d:.3} draft_free_ms={d:.3} early_draft={d} early_verify={d} free_in_draft={d}\n", .{
            t.count,                   ms(v.commit_setup, scale), ms(v.draft_first, scale), ms(v.draft_full, scale), ms(v.draft_to_verify, scale),
            ms(v.verify_first, scale), ms(v.verify_layer, scale), ms(v.draft_free, scale),  v.early_draft,           v.early_verify,
            v.free_in_draft,
        });
        t.total = .{};
        t.count = 0;
    }

    fn ms(us: i64, scale: f64) f64 {
        return @as(f64, @floatFromInt(us)) * scale;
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
    timer.begin(16);
    try std.testing.expect(!timer.active);
    timer.every = 2;
    timer.begin(8);
    try std.testing.expect(!timer.active);
    timer.begin(16);
    timer.finish(Capture.info);
    try std.testing.expectEqual(@as(usize, 0), Capture.lines);
    for (0..4) |i| {
        timer.begin(16);
        timer.at = .{
            .start = 100,
            .draft_build = 300,
            .draft_full = 1100,
            .draft_read = 9000,
            .verify_build = 9500,
            .verify_layer = 10300,
            .verdict = 95000,
            .end = 95500,
            .free_start = 9100,
            .free_end = 9250,
        };
        if (i % 2 == 1) {
            timer.at.draft_early = 500;
            timer.at.verify_early = 9700;
            timer.at.free_start = 1300;
            timer.at.free_end = 1450;
        }
        timer.finish(Capture.info);
        try std.testing.expectEqual((i + 1) / 2, Capture.lines);
    }
    try std.testing.expectEqualStrings("[dsv41-host-round] rank=0 slots=16 rounds=2 commit_setup_ms=0.700 draft_first_ms=0.500 draft_full_ms=0.800 draft_to_verify_ms=1.000 verify_first_ms=0.500 verify_layer_ms=0.800 draft_free_ms=0.150 early_draft=1 early_verify=1 free_in_draft=1\n", Capture.last);
}
