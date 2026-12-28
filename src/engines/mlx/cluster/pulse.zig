//! Tells a peer that stands still from one that is only slow. Between two Macs of a group a thread that does nothing else
//! writes one byte every 100 ms on a connection of its own, so a peer that compiles kernels, reads a slow drive or runs a long
//! prompt is heard, and one that is stopped, or whose cable is dead, is not. The same thread raises this process's own
//! beat for the kernels that wait (`fence_inside.beat`): when the process itself is stopped, nothing else could end them.
const std = @import("std");
const builtin = @import("builtin");
const crt = @import("../../../sdk/util/crt.zig");
const fence_inside = @import("../../../sdk/blocks/fence_inside.zig");

pub const every_ms = 100;

pub const Pulse = struct {
    peers: [8]Peer = undefined,
    n: usize = 0,
    /// Exchanges that had ended when one was first seen under way, and when that was.
    ended: u64 = 0,
    since: ?i64 = null,
    /// When `tick` last ran.
    last: ?i64 = null,
    /// By the clock, as of the last `tick`: how long the exchange under way then or at the tick before has lasted, null for none; and
    /// how long the thread itself had not run.
    hung: ?i64 = null,
    slept: i64 = 0,

    const Peer = struct {
        fd: std.c.fd_t,
        rank: u32,
        /// When it was last heard. Null: never yet, so its silence says nothing.
        heard: ?i64 = null,
        gone: bool = false,
    };

    pub const Stands = struct { rank: u32, ms: i64 };

    pub fn add(p: *Pulse, fd: std.c.fd_t, rank: u32) void {
        if (comptime builtin.os.tag == .macos) {
            const one: c_int = 1;
            _ = std.c.setsockopt(fd, std.posix.SOL.SOCKET, std.posix.SO.NOSIGPIPE, &one, @sizeOf(c_int));
        }
        p.peers[p.n] = .{ .fd = fd, .rank = rank };
        p.n += 1;
    }

    /// Beats, listens, and names a peer that stands still: one exchange has been under way for `limit_ms` and as long nothing was
    /// heard of the peer. `exchanges`: how many began and ended (`fence_inside.exchanges`); `now` was read before the call, so a
    /// stop of this process between the two makes nobody look silent. A peer that closed is the bells' affair.
    pub fn tick(p: *Pulse, now: i64, exchanges: [2]u64, limit_ms: i64) ?Stands {
        for (p.peers[0..p.n]) |*peer| if (!peer.gone) swap(peer, now);
        p.slept = now - (p.last orelse now);
        p.last = now;
        // A wait that is given up ends its exchange, maybe before this look.
        const before = p.since;
        defer p.hung = if (before orelse p.since) |s| now - s else null;
        const begun, const ended = exchanges;
        if (begun == ended) {
            p.since = null;
            return null;
        }
        if (p.since == null or ended != p.ended) {
            p.since = now;
            p.ended = ended;
        }
        if (limit_ms <= 0 or now - p.since.? < limit_ms) return null;
        for (p.peers[0..p.n]) |peer| {
            const silent = now - (peer.heard orelse continue);
            if (!peer.gone and silent >= limit_ms) return .{ .rank = peer.rank, .ms = silent };
        }
        return null;
    }
};

const quiet: u32 = std.c.MSG.DONTWAIT | if (builtin.os.tag == .linux) std.c.MSG.NOSIGNAL else 0;

fn swap(peer: *Pulse.Peer, now: i64) void {
    _ = std.c.send(peer.fd, "b", 1, quiet); // a full buffer: the peer has not read for long, and has beats enough
    var buf: [256]u8 = undefined;
    while (true) {
        const n = std.c.recv(peer.fd, &buf, buf.len, std.c.MSG.DONTWAIT);
        if (n > 0) {
            peer.heard = now;
            continue;
        }
        if (n < 0) switch (std.c._errno().*) {
            @backingInt(std.c.E.INTR) => continue,
            @backingInt(std.c.E.AGAIN) => return,
            else => {},
        };
        peer.gone = true;
        return;
    }
}

/// Until a wait is given up, by a kernel or here because a peer stands. Returns that peer, null if it was a kernel.
pub fn watch(p: *Pulse) ?Pulse.Stands {
    while (true) {
        fence_inside.beat();
        const stands = p.tick(crt.monotonicMs(), fence_inside.exchanges(), fence_inside.Limit.ms());
        if (stands != null) fence_inside.giveUp();
        if (fence_inside.gaveUp()) return if (fence_inside.cause() == .host) stands else null;
        crt.sleepMs(every_ms);
    }
}

// ── tests ──

const t = std.testing;

const Two = struct {
    fds: [2]std.c.fd_t,

    fn init() !Two {
        var fds: [2]std.c.fd_t = undefined;
        try t.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &fds));
        return .{ .fds = fds };
    }

    fn deinit(s: Two) void {
        for (s.fds) |fd| _ = std.c.close(fd);
    }
};

const lim = 2700;

test "pulse: a peer that is silent while one exchange hangs is named, one that beats may take any time" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const two = try Two.init();
    defer two.deinit();
    var host: Pulse = .{};
    host.add(two.fds[0], 1);
    var peer: Pulse = .{};
    peer.add(two.fds[1], 0);
    // The peer compiles for 20 s: it beats, and the exchange hangs.
    var now: i64 = 1000;
    while (now < 21_000) : (now += every_ms) {
        _ = peer.tick(now, .{ 0, 0 }, lim);
        try t.expectEqual(null, host.tick(now, .{ 1, 0 }, lim));
    }
    // It stops. Its last beat was at 20,900.
    while (now < 20_900 + lim) : (now += every_ms) try t.expectEqual(null, host.tick(now, .{ 1, 0 }, lim));
    try t.expectEqual(Pulse.Stands{ .rank = 1, .ms = lim }, host.tick(now, .{ 1, 0 }, lim).?);
}

test "pulse: silence alone is nothing: no exchange, one after the other, no limit, never heard, or gone" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const two = try Two.init();
    var open = true;
    defer if (open) two.deinit();
    var host: Pulse = .{};
    host.add(two.fds[0], 1);
    // Never heard: a connection that carries nothing must not end a server.
    for (0..100) |i| try t.expectEqual(null, host.tick(@intCast(i * every_ms), .{ 1, 0 }, lim));
    try t.expectEqual(1, std.c.send(two.fds[1], "b", 1, quiet));
    const from = 10_000;
    try t.expectEqual(null, host.tick(from, .{ 1, 1 }, lim));
    for (1..100) |i| {
        const now: i64 = @intCast(from + i * every_ms);
        try t.expectEqual(null, host.tick(now, .{ 1, 1 }, lim)); // an idle pair
        try t.expectEqual(null, host.tick(now, .{ i + 2, i + 1 }, lim)); // each exchange ends, the next is under way
        try t.expectEqual(null, host.tick(now, .{ i + 2, i + 1 }, 0)); // the limit is off
    }
    for (100..140) |i| _ = host.tick(@intCast(from + i * every_ms), .{ 200, 199 }, 0);
    try t.expect(host.tick(from + 14_000, .{ 200, 199 }, lim) != null);
    two.deinit();
    open = false;
    host.peers[0].gone = true;
    try t.expectEqual(null, host.tick(from + 15_000, .{ 200, 199 }, lim));
}

test "pulse: this process was stopped itself: what came meanwhile is heard before anyone is judged" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const two = try Two.init();
    defer two.deinit();
    var worker: Pulse = .{};
    worker.add(two.fds[0], 0);
    var host: Pulse = .{};
    host.add(two.fds[1], 1);
    _ = host.tick(1000, .{ 0, 0 }, lim);
    try t.expectEqual(null, worker.tick(1000, .{ 1, 0 }, lim));
    var now: i64 = 1100;
    while (now < 26_000) : (now += every_ms) _ = host.tick(now, .{ 0, 0 }, lim); // the worker stands for 25 s
    try t.expectEqual(null, worker.tick(now, .{ 1, 0 }, lim));
    try t.expectEqual(now, worker.peers[0].heard.?);
}

test "pulse: the times for the log are the clock's: of the exchange, also just after its end, and of a stop of this process" {
    var p: Pulse = .{};
    _ = p.tick(1000, .{ 4, 4 }, lim);
    try t.expectEqual(null, p.hung);
    for ([_]i64{ 1100, 1200, 2900 }) |now| _ = p.tick(now, .{ 5, 4 }, lim);
    try t.expectEqual(1800, p.hung.?);
    try t.expectEqual(1700, p.slept);
    _ = p.tick(3000, .{ 5, 5 }, lim);
    try t.expectEqual(1900, p.hung.?);
    try t.expectEqual(100, p.slept);
    _ = p.tick(3100, .{ 5, 5 }, lim);
    try t.expectEqual(null, p.hung);
}

test "pulse: a peer that closed is left to the bells" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const two = try Two.init();
    defer _ = std.c.close(two.fds[0]);
    var host: Pulse = .{};
    host.add(two.fds[0], 1);
    try t.expectEqual(1, std.c.send(two.fds[1], "b", 1, quiet));
    try t.expectEqual(null, host.tick(0, .{ 1, 0 }, lim));
    _ = std.c.close(two.fds[1]);
    for (1..100) |i| try t.expectEqual(null, host.tick(@intCast(i * every_ms), .{ 1, 0 }, lim));
    try t.expect(host.peers[0].gone);
}
