//! `dsv41-host-gaps=N`: where a decode round's host leaves the GPU without work, from host timestamps at the round's
//! own commits and read-backs. A pass is the commits between two read-backs, named by the read-back that ends it:
//! `gap` runs from the read-back before it to its first commit (nothing is queued on the GPU, but see `Kind.plain`),
//! `build` from its first commit to its last, `wait` from its last commit to its read-back (how far ahead of the GPU
//! the host was). `entry` splits the gap where the plugin starts the pass, `mark` where its prologue ends (a batched
//! call: its layers start), and `step` 0 / 1 at two points of that prologue (a batched call: before and after rank 0's batch message). One info line a kind every N passes. No kernel, input or commit point changes.

const std = @import("std");
const log = @import("../../../sdk/util/log.zig");

pub const Kind = enum {
    /// A lone DSpark round's draft and its verify.
    draft,
    verify,
    /// A lone plain step from the read-back of the token before it (`hostToken`): its first layer is committed before
    /// that read-back, so the GPU holds one layer of work during the gap.
    plain,
    /// A group round's draft, its verify, and a group's plain step.
    group_draft,
    group_verify,
    group_plain,
};
const kinds = std.enums.values(Kind).len;

/// A gap longer than this is a pause between requests or a prompt, not a round's.
const max_gap_us = 50_000;

const Acc = struct {
    n: u32 = 0,
    gaps: [256]u32 = undefined,
    entry_us: u64 = 0,
    mark_us: u64 = 0,
    step_us: [2]u64 = @splat(0),
    build_us: u64 = 0,
    wait_us: u64 = 0,
    commits: u64 = 0,
};

pub const Gaps = struct {
    /// Passes a line (0: off).
    every: u32 = 0,
    rank: usize = 0,
    /// The last read-back, the pass's entry (the plugin's first call after it), its first and last commit.
    read_us: i64 = 0,
    entry_at: i64 = 0,
    mark_at: i64 = 0,
    step_at: [2]i64 = @splat(0),
    first_us: i64 = 0,
    last_us: i64 = 0,
    commits: u32 = 0,
    passes: u32 = 0,
    skipped: u32 = 0,
    acc: [kinds]Acc = @splat(.{}),

    /// The plugin starts building a pass (the engine's own time since the read-back ends here).
    pub fn entry(g: *Gaps, now_us: i64) void {
        if (g.every == 0 or g.commits != 0 or g.entry_at != 0) return;
        g.entry_at = now_us;
    }

    /// The pass's prologue ended (before its first commit).
    pub fn mark(g: *Gaps, now_us: i64) void {
        if (g.every == 0 or g.commits != 0 or g.entry_at == 0 or g.mark_at != 0) return;
        g.mark_at = now_us;
    }

    /// Step `i` of the pass's prologue ended (before its first commit).
    pub fn step(g: *Gaps, i: u1, now_us: i64) void {
        if (g.every == 0 or g.commits != 0 or g.entry_at == 0 or g.step_at[i] != 0) return;
        g.step_at[i] = now_us;
    }

    /// Work was handed to the GPU.
    pub fn commit(g: *Gaps, now_us: i64) void {
        if (g.every == 0) return;
        if (g.commits == 0) g.first_us = now_us;
        g.last_us = now_us;
        g.commits += 1;
    }

    /// The host has `kind`'s result: the pass ends; the line when one is due (null otherwise).
    pub fn read(g: *Gaps, kind: Kind, now_us: i64, buf: []u8) ?[]const u8 {
        if (g.every == 0) return null;
        defer {
            g.read_us = now_us;
            g.commits = 0;
            g.entry_at = 0;
            g.mark_at = 0;
            g.step_at = @splat(0);
        }
        if (g.commits == 0) return null;
        const gap = g.first_us - g.read_us;
        if (g.read_us == 0 or gap < 0 or gap > max_gap_us) {
            g.skipped += 1;
            return null;
        }
        const a = &g.acc[@intFromEnum(kind)];
        a.gaps[a.n % a.gaps.len] = @intCast(gap);
        a.n += 1;
        a.entry_us += @intCast(std.math.clamp((if (g.entry_at != 0) g.entry_at else g.first_us) - g.read_us, 0, gap));
        if (g.mark_at != 0) a.mark_us += @intCast(std.math.clamp(g.mark_at - g.entry_at, 0, gap));
        for (&a.step_us, g.step_at) |*o, at| if (at != 0) {
            o.* += @intCast(std.math.clamp(at - g.entry_at, 0, gap));
        };
        a.build_us += @intCast(g.last_us - g.first_us);
        a.wait_us += @intCast(@max(now_us - g.last_us, 0));
        a.commits += g.commits;
        g.passes += 1;
        if (g.passes < g.every) return null;
        return g.take(buf);
    }

    /// The passes since the last line, a line a kind that had any, and the counts reset.
    pub fn take(g: *Gaps, buf: []u8) ?[]const u8 {
        var w: std.Io.Writer = .fixed(buf);
        for (&g.acc, std.enums.values(Kind)) |*a, kind| {
            if (a.n == 0) continue;
            const held = a.gaps[0..@min(a.n, a.gaps.len)];
            std.mem.sort(u32, held, {}, std.sort.asc(u32));
            var sum: u64 = 0;
            for (held) |v| sum += v;
            const n: f64 = @floatFromInt(a.n);
            w.print("[dsv41-host-gaps] rank={d} kind={s} n={d} gap_us mean={d:.0} p50={d} p90={d} max={d} entry_us={d:.0} mark_us={d:.0} steps_us={d:.0}/{d:.0} build_us={d:.0} wait_us={d:.0} commits={d:.1}\n", .{
                g.rank,                                   @tagName(kind),                         a.n,
                @as(f64, @floatFromInt(sum)) / @as(f64, @floatFromInt(held.len)), held[held.len / 2],                     held[(held.len * 9) / 10],
                held[held.len - 1],                       @as(f64, @floatFromInt(a.entry_us)) / n, @as(f64, @floatFromInt(a.mark_us)) / n,
                @as(f64, @floatFromInt(a.step_us[0])) / n, @as(f64, @floatFromInt(a.step_us[1])) / n, @as(f64, @floatFromInt(a.build_us)) / n,
                @as(f64, @floatFromInt(a.wait_us)) / n,   @as(f64, @floatFromInt(a.commits)) / n,
            }) catch break;
            a.* = .{};
        }
        if (g.skipped != 0) w.print("[dsv41-host-gaps] rank={d} skipped={d} (a pass after a pause or a prompt)\n", .{ g.rank, g.skipped }) catch {};
        g.skipped = 0;
        g.passes = 0;
        const out = w.buffered();
        return if (out.len == 0) null else out;
    }
};

test "dsv41 host gaps: a pass's gap, build and wait come from its read-backs and commits, a line every N passes" {
    var g: Gaps = .{ .every = 2 };
    var buf: [2048]u8 = undefined;
    // The first pass has no read-back before it: skipped.
    g.commit(1000);
    try std.testing.expect(g.read(.verify, 2000, &buf) == null);
    // draft: read-back at 2000, entry 2100, its prologue ends at 2350, commits at 2400 and 2500, read-back 5000.
    g.entry(2100);
    g.entry(2200);
    g.step(0, 2150);
    g.step(1, 2300);
    g.step(1, 2320);
    g.mark(2350);
    g.mark(2380);
    g.commit(2400);
    g.commit(2500);
    try std.testing.expect(g.read(.draft, 5000, &buf) == null);
    g.commit(5600);
    const line = g.read(.verify, 9000, &buf).?;
    try std.testing.expectEqualStrings(
        "[dsv41-host-gaps] rank=0 kind=draft n=1 gap_us mean=400 p50=400 p90=400 max=400 entry_us=100 mark_us=250 steps_us=50/200 build_us=100 wait_us=2500 commits=2.0\n" ++
            "[dsv41-host-gaps] rank=0 kind=verify n=1 gap_us mean=600 p50=600 p90=600 max=600 entry_us=600 mark_us=0 steps_us=0/0 build_us=0 wait_us=3400 commits=1.0\n" ++
            "[dsv41-host-gaps] rank=0 skipped=1 (a pass after a pause or a prompt)\n",
        line,
    );
    // Reset; a read-back with no commit since the last is no pass; a pause is skipped.
    try std.testing.expect(g.read(.verify, 9500, &buf) == null);
    g.commit(9500 + max_gap_us + 1);
    try std.testing.expect(g.read(.plain, 100_000, &buf) == null);
    try std.testing.expectEqual(@as(u32, 1), g.skipped);
    // Off: nothing is kept.
    var off: Gaps = .{};
    off.commit(5);
    try std.testing.expect(off.read(.draft, 9, &buf) == null);
    try std.testing.expectEqual(@as(u32, 0), off.commits);
}
