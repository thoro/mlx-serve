//! Whether requests that share their rounds draft. A round of several is one forward: whoever drafts makes it longer for
//! all, so they weigh it together, on what it really took against a plain step of the same requests. The prices are
//! measured as the rounds run: a load times one request alone, and who shares a round changes from tick to tick anyway.
const std = @import("std");

/// The most requests one round is priced for.
pub const MAX: usize = 64;

/// What a plain step of so many requests takes on this machine, in ms.
pub const Prices = struct {
    /// Steps before a price counts: the first ones compile.
    const SEEN: u8 = 4;
    /// How far one step moves the price, and the most of the price it counts as off: a neighbour's prompt stalls a step.
    const SHARE: f32 = 1.0 / 16.0;
    const OFF: f32 = 0.2;

    ms: [MAX + 1]f32 = @splat(0),
    seen: [MAX + 1]u8 = @splat(0),

    pub fn plain(p: *const Prices, n: usize) ?f32 {
        return if (n <= MAX and p.seen[n] >= SEEN) p.ms[n] else null;
    }

    pub fn took(p: *Prices, n: usize, ms: f32) void {
        if (n > MAX or !(ms > 0) or !std.math.isFinite(ms)) return;
        const old = p.ms[n];
        if (p.seen[n] < SEEN) {
            p.seen[n] += 1;
            p.ms[n] = if (old == 0) ms else @min(old, ms);
        } else p.ms[n] = old + SHARE * std.math.clamp(ms - old, -OFF * old, OFF * old);
    }
};

/// Time won and lost against plain steps, in plain steps. In debt it rests, until the plain steps have paid.
pub const Tab = struct {
    /// What a good stretch may lose again before the rounds stop, and what the first rounds may lose.
    const CREDIT: f32 = 4;
    const FIRST: f32 = 3;
    /// The share of a plain step that pays: at first, and at least, after looks that all lost.
    const PAY: f32 = 1.0 / 8.0;
    const LEAST: f32 = 1.0 / 48.0;
    /// The most that is paid off, so every rest ends.
    const DEBT: f32 = 2;
    /// What must be won for the next rest to be a short one again.
    const GOOD: f32 = 2;

    won: f32 = 0,
    pay: f32 = PAY,
    resting: bool = false,
    tried: bool = false,

    fn book(t: *Tab, steps: f32) void {
        t.won = @min(t.won + steps, CREDIT);
        if (t.won > GOOD) t.pay = PAY;
        if (t.won < if (t.tried) 0 else -FIRST) t.resting = true;
    }

    fn idle(t: *Tab) void {
        if (!t.resting) return;
        t.won = @max(t.won, -DEBT) + t.pay;
        if (t.won >= 0) t.* = .{ .tried = true, .pay = @max(LEAST, t.pay / 2) };
    }

    /// Whether the next plain step ends the rest.
    fn ends(t: *const Tab) bool {
        return !t.resting or @max(t.won, -DEBT) + t.pay >= 0;
    }
};

/// The requests of one model that share rounds.
pub const Company = struct {
    prices: Prices = .{},
    tab: Tab = .{},
    /// A drafted round ran last: the plain step behind it was not begun early.
    drafted: bool = false,
    /// The model did not take these requests' plain step: they draft, as without prices.
    refused: bool = false,

    /// Whether the next round of `n` asks the drafter; false = a plain step pays more, or its price is not known yet.
    pub fn drafts(c: *const Company, n: usize) bool {
        return c.refused or (c.prices.plain(n) != null and !c.tab.resting);
    }

    /// Whether the round behind the next plain step of `n` asks the drafter: nothing is worth beginning early for it.
    pub fn draftsNext(c: *const Company, n: usize) bool {
        return n <= MAX and c.prices.seen[n] + 1 >= Prices.SEEN and c.tab.ends();
    }

    /// A request that has not shared a round yet joined: its text may suit drafts.
    pub fn joined(c: *Company) void {
        c.tab = .{};
        c.refused = false;
    }

    /// A plain step of `n` requests took `ms`.
    pub fn stepped(c: *Company, n: usize, ms: f32) void {
        if (c.drafted) {
            if (c.prices.plain(n)) |step| c.tab.book(-std.math.clamp(ms / step - 1, 0, 1));
        } else c.prices.took(n, ms);
        c.drafted = false;
        c.tab.idle();
    }

    /// A round of `n` requests took `ms` and kept `kept` drafts of them all.
    pub fn ran(c: *Company, n: usize, kept: u32, ms: f32) void {
        c.drafted = true;
        const step = c.prices.plain(n) orelse return;
        // Every kept draft is `1/n` of a plain step saved. A round something else stalled is no news about drafts.
        c.tab.book(@as(f32, @floatFromInt(kept)) / @as(f32, @floatFromInt(n)) - std.math.clamp(ms / step - 1, 0, 4));
    }
};

const testing = std.testing;

/// A company of `n` whose plain step of 20 ms is known.
fn priced(n: usize) Company {
    var c: Company = .{};
    for (0..Prices.SEEN) |_| c.prices.took(n, 20);
    return c;
}

/// Plain steps of 20 ms until it drafts again; fails unless the last one, and no other, was named as the last.
fn rest(c: *Company, n: usize) !u32 {
    var steps: u32 = 0;
    while (!c.drafts(n)) : (steps += 1) {
        const last = c.draftsNext(n);
        c.stepped(n, 20);
        try testing.expectEqual(last, c.drafts(n));
        if (steps > 1000) return error.NeverDrafts;
    }
    return steps;
}

test "Prices: the least of the first steps, then a slow follower that no stall throws off" {
    var p: Prices = .{};
    for ([_]f32{ 900, 21, 20, 24 }) |ms| {
        try testing.expectEqual(null, p.plain(4));
        p.took(4, ms);
    }
    try testing.expectEqual(20, p.plain(4).?);
    try testing.expectEqual(null, p.plain(2));
    p.took(4, 5000);
    try testing.expect(p.plain(4).? < 20.3);
    for (0..100) |_| p.took(4, 17);
    try testing.expectApproxEqAbs(17, p.plain(4).?, 0.1);
    for ([_]f32{ 0, -1, std.math.nan(f32), std.math.inf(f32) }) |ms| p.took(4, ms);
    p.took(MAX + 1, 5);
    try testing.expectApproxEqAbs(17, p.plain(4).?, 0.1);
    try testing.expectEqual(null, p.plain(MAX + 1));
}

test "Company: plain steps until their price is known, then drafts, and drafts that pay never stop" {
    var c: Company = .{};
    try testing.expectEqual(Prices.SEEN, try rest(&c, 4));
    // 4 requests keep 9 drafts in 42 ms: 13 tokens, where plain steps bring 8.4.
    for (0..200) |_| {
        c.ran(4, 9, 42);
        try testing.expect(c.drafts(4));
    }
}

test "Company: rounds that lose rest, longer each time, and a request that joins is looked at" {
    var c = priced(4);
    // 7 tokens in 40 ms, where plain steps bring 8: a quarter of a step lost each round.
    var rounds: u32 = 0;
    while (c.drafts(4)) : (rounds += 1) c.ran(4, 3, 40);
    try testing.expect(rounds > 8 and rounds < 20);
    var rests: [6]u32 = undefined;
    for (&rests) |*r| {
        r.* = try rest(&c, 4);
        c.ran(4, 0, 40);
        try testing.expect(!c.drafts(4));
    }
    try testing.expect(rests[0] == 16 and rests[1] >= rests[0] and rests[2] > rests[1] and rests[5] > rests[2] and rests[5] <= 96);
    c.joined();
    try testing.expect(c.drafts(4));
}

test "Company: a good stretch ends the long rests, and a bad one behind it costs no more than its credit" {
    var c = priced(2);
    for (0..5) |_| {
        while (c.drafts(2)) c.ran(2, 0, 40);
        _ = try rest(&c, 2);
    }
    for (0..20) |_| c.ran(2, 6, 45);
    // A neighbour's prompt stalled one round for seconds.
    c.ran(2, 6, 5000);
    try testing.expect(c.drafts(2));
    c.ran(2, 6, 45);
    var lost: u32 = 0;
    while (c.drafts(2)) : (lost += 1) c.ran(2, 0, 40);
    try testing.expect(lost >= 4 and lost <= 6);
    try testing.expect(try rest(&c, 2) <= 16);
}

test "Company: the step behind a drafted round pays for the turn and does not move the price" {
    var c = priced(2);
    c.ran(2, 2, 40);
    const won = c.tab.won;
    c.stepped(2, 22);
    try testing.expectApproxEqAbs(won - 0.1, c.tab.won, 1e-4);
    try testing.expectEqual(20, c.prices.plain(2).?);
    c.stepped(2, 22);
    try testing.expect(c.prices.plain(2).? > 20);
}

test "Company: requests whose plain step the model refuses draft until another joins" {
    var c: Company = .{};
    c.refused = true;
    for (0..50) |_| {
        try testing.expect(c.drafts(3));
        c.ran(3, 0, 40);
    }
    c.joined();
    try testing.expect(!c.drafts(3));
}
