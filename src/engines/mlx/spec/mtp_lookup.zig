//! Prompt-lookup drafts for the MTP round. When the last committed tokens plus
//! the round's first token occurred earlier in the prompt or output, the tokens
//! that followed make a draft with no head forward; `gate` decides when that
//! beats the MTP chain. Only committed tokens are indexed.

const std = @import("std");

pub const NGRAM: usize = 4;
/// Shorter context matches land too few drafts to pay for their verify.
pub const MIN_SUFFIX: u32 = 8;
/// Keeps an ordinary lookup's verify at S <= 8, inside the fused paths.
pub const MAX_DRAFT: u32 = 7;
/// S=16 verifies disproportionately slower than S=15.
pub const MAX_DRAFT_STRONG: u32 = 14;
/// A 16-token agreement already marks a quoted span; waiting for 32 spent the
/// quote's first rounds at the short cap.
pub const STRONG_SUFFIX: u32 = 16;
const SUFFIX_CAP: u32 = 64;
/// Earlier occurrences `matchBest` compares.
const CANDIDATES: u32 = 8;
/// Per-draft MTP head cost, in `verifyCost` units; lookup drafts are free.
const MTP_DRAFT_COST: f32 = 0.75;

/// Relative verify cost over `rows` positions: linear, with a step where verify
/// leaves the fused MoE rows and GDN recurSeq paths. Fitted on an M5 Ultra; the
/// gate uses it only where `Costs` has no measurement yet.
fn verifyCost(rows: u32) f32 {
    const r: f32 = @floatFromInt(rows);
    if (rows <= 8) return 11.4 + 2.6 * (r - 1);
    return 37.0 + 1.8 * (r - 9);
}

/// Fitted MTP round cost at `width` drafts, in `verifyCost` units.
fn mtpFitCost(width: u32) f32 {
    return verifyCost(width + 1) + MTP_DRAFT_COST * @as(f32, @floatFromInt(width));
}

/// Round ms measured on this machine and model (`round_cost.Table`), null until measured.
pub const Costs = struct {
    /// An MTP round at the chain's width.
    mtp_ms: ?f32 = null,
    /// A lookup round, by draft count.
    lookup_ms: [MAX_DRAFT_STRONG + 1]?f32 = @splat(null),
};

/// Accepted drafts per round, smoothed.
pub fn emaStep(ema: f32, accepted: u32) f32 {
    return 0.7 * ema + 0.3 * @as(f32, @floatFromInt(accepted));
}

/// Pulls the lookup EMA back toward its prior on MTP rounds, so lookups get retried.
pub fn driftStep(ema: f32) f32 {
    return 0.98 * ema + 0.02 * @as(f32, @floatFromInt(MAX_DRAFT));
}

pub const Match = struct {
    /// Borrowed from the index.
    draft: []const u32,
    start: usize = 0,
    /// Tokens the two sites agree on going back, n-gram included, capped.
    suffix: u32,
};

/// A copied span can continue across a substitution. Two correct tokens after
/// the break distinguish it from an insertion or deletion.
pub const Replacements = struct {
    const Change = struct { old: u32, new: u32, right: usize = 0 };
    at: ?usize = null,
    pending: ?Change = null,
    map: std.AutoHashMapUnmanaged(u32, u32) = .empty,

    fn read(self: *const Replacements, id: u32) u32 {
        return self.map.get(id) orelse id;
    }

    pub fn rewrite(self: *Replacements, start: usize, draft: []const u32, buf: []u32) []const u32 {
        self.at = start;
        const out = buf[0..draft.len];
        for (out, draft) |*id, raw| id.* = self.read(raw);
        return out;
    }

    pub fn afterCopy(self: *Replacements, src: []const u32, accepted: usize, next: u32) void {
        const pos = self.at.? + accepted;
        self.pending = null;
        self.at = if (pos < src.len) pos + 1 else null;
        if (pos < src.len and self.read(src[pos]) != next) {
            _ = self.map.remove(src[pos]);
            self.pending = .{ .old = src[pos], .new = next };
        }
    }

    pub fn afterDraft(self: *Replacements, allocator: std.mem.Allocator, src: []const u32, kept: []const u32, next: u32) !?Change {
        const pos = self.at orelse return null;
        const end = pos + kept.len;
        for (pos..end + 1) |i| {
            const id = if (i == end) next else kept[i - pos];
            if (i >= src.len or self.read(src[i]) != id) {
                self.at = null;
                self.pending = null;
                return null;
            }
        }
        self.at = end + 1;
        if (self.pending) |*p| {
            p.right += kept.len + 1;
            if (p.right >= 2) {
                const change = p.*;
                try self.map.put(allocator, p.old, p.new);
                self.pending = null;
                return change;
            }
        }
        return null;
    }
};

pub const Index = struct {
    allocator: std.mem.Allocator,
    replacements: ?Replacements = null,
    toks: std.ArrayList(u32) = .empty,
    /// n-gram -> position of the token after its latest occurrence.
    next: std.AutoHashMapUnmanaged(u128, u32) = .empty,
    /// Position of the token after an earlier occurrence of the same n-gram, by position of the later one.
    prev: std.ArrayList(u32) = .empty,

    pub fn init(allocator: std.mem.Allocator) Index {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *Index) void {
        if (self.replacements) |*m| m.map.deinit(self.allocator);
        self.toks.deinit(self.allocator);
        self.next.deinit(self.allocator);
        self.prev.deinit(self.allocator);
    }

    pub fn extend(self: *Index, ids: []const u32) !void {
        try self.toks.ensureUnusedCapacity(self.allocator, ids.len);
        for (ids) |id| {
            self.toks.appendAssumeCapacity(id);
            const n = self.toks.items.len;
            if (n <= NGRAM) continue;
            const g = self.toks.items[n - 1 - NGRAM .. n - 1];
            const gop = try self.next.getOrPut(self.allocator, key(g[0], g[1], g[2], g[3]));
            try self.prev.resize(self.allocator, n);
            self.prev.items[n - 1] = if (gop.found_existing) gop.value_ptr.* else none;
            gop.value_ptr.* = @intCast(n - 1);
        }
    }

    const none: u32 = std.math.maxInt(u32);

    /// Continuation after the latest earlier occurrence of the last NGRAM-1
    /// committed tokens plus `t1` (not yet committed).
    pub fn match(self: *const Index, t1: u32, max_draft: u32) ?Match {
        const toks = self.toks.items;
        if (toks.len < NGRAM - 1 or max_draft == 0) return null;
        const t = toks[toks.len - (NGRAM - 1) ..];
        const p: usize = self.next.get(key(t[0], t[1], t[2], t1)) orelse return null;
        var suffix: u32 = 0;
        var a: usize = p;
        var b: usize = toks.len + 1;
        while (suffix < SUFFIX_CAP and a > 0) : (suffix += 1) {
            a -= 1;
            b -= 1;
            if (toks[a] != (if (b == toks.len) t1 else toks[b])) break;
        }
        return .{ .start = p, .draft = toks[p..@min(p + max_draft, toks.len)], .suffix = suffix };
    }

    pub fn copyMatch(self: *const Index, t1: u32, max_draft: u32) ?Match {
        if (self.replacements) |*m| if (m.at) |p| {
            const toks = self.toks.items;
            if (m.pending == null and p < toks.len and max_draft > 0)
                return .{ .start = p, .draft = toks[p..@min(p + max_draft, toks.len)], .suffix = STRONG_SUFFIX };
        };
        return self.matchBest(t1, max_draft);
    }

    /// `match` over the last `CANDIDATES` occurrences of the n-gram: the one that agrees furthest back wins,
    /// the latest among equals. An edit that left the latest occurrence on the wrong copy still finds the right one.
    pub fn matchBest(self: *const Index, t1: u32, max_draft: u32) ?Match {
        return self.matchIn(self.toks.items, t1, max_draft);
    }

    /// How far back the newest committed tokens agree with their best earlier occurrence (`matchBest` with the
    /// newest as `t1`): a copy is likely at the next round. 0 when there is none.
    pub fn tailAgreement(self: *const Index) u32 {
        const toks = self.toks.items;
        if (toks.len < NGRAM) return 0;
        const m = self.matchIn(toks[0 .. toks.len - 1], toks[toks.len - 1], 1) orelse return 0;
        return if (m.draft.len > 0) m.suffix else 0;
    }

    fn matchIn(self: *const Index, toks: []const u32, t1: u32, max_draft: u32) ?Match {
        if (toks.len < NGRAM - 1 or max_draft == 0) return null;
        const t = toks[toks.len - (NGRAM - 1) ..];
        var p: usize = self.next.get(key(t[0], t[1], t[2], t1)) orelse return null;
        var best: ?Match = null;
        var seen: u32 = 0;
        while (seen < CANDIDATES) : (seen += 1) {
            const suffix = agreement(toks, p, t1);
            if (best == null or suffix > best.?.suffix) best = .{ .start = p, .draft = toks[p..@min(p + max_draft, toks.len)], .suffix = suffix };
            if (suffix >= SUFFIX_CAP or p >= self.prev.items.len or self.prev.items[p] == none) break;
            p = self.prev.items[p];
        }
        return best;
    }

    /// Tokens before `p` that agree with the committed tail (plus `t1`), capped.
    fn agreement(toks: []const u32, p: usize, t1: u32) u32 {
        var suffix: u32 = 0;
        var a: usize = p;
        var b: usize = toks.len + 1;
        while (suffix < SUFFIX_CAP and a > 0) : (suffix += 1) {
            a -= 1;
            b -= 1;
            if (toks[a] != (if (b == toks.len) t1 else toks[b])) break;
        }
        return suffix;
    }

    fn key(a: u32, b: u32, c: u32, d: u32) u128 {
        return (@as(u128, a) << 96) | (@as(u128, b) << 64) | (@as(u128, c) << 32) | d;
    }
};

/// Draft length for a match, or 0 to run MTP: sized to what lookups have been
/// landing, or to the cap right after one landed every draft (`streak`), and
/// taken only when it promises more tokens per cost than an MTP chain of
/// `mtp_width` drafts. Never past `remaining` or the draft itself.
pub fn gate(m: ?Match, remaining: u32, lookup_ema: f32, mtp_ema: f32, mtp_width: u32, streak: bool, costs: Costs) u32 {
    const got = m orelse return 0;
    if (got.suffix < MIN_SUFFIX) return 0;
    const cap = if (got.suffix >= STRONG_SUFFIX) MAX_DRAFT_STRONG else MAX_DRAFT;
    const sized: u32 = if (streak) cap else @as(u32, @intFromFloat(@ceil(@max(lookup_ema, 0)))) + 2;
    const k = @min(@min(cap, sized), @min(@as(u32, @intCast(got.draft.len)), remaining));
    if (k == 0) return 0;
    const kf: f32 = @floatFromInt(k);
    const lookup_fit = verifyCost(k + 1);
    const mtp_fit = mtpFitCost(mtp_width);
    // A measured side gives this machine's ms per fit unit; a side not yet measured is its fit in that unit.
    const unit: f32 = if (costs.mtp_ms) |ms| ms / mtp_fit else if (costs.lookup_ms[k]) |ms| ms / lookup_fit else 1;
    const lookup_cost = costs.lookup_ms[k] orelse lookup_fit * unit;
    const mtp_cost = costs.mtp_ms orelse mtp_fit * unit;
    const lookup_rate = ((if (streak) kf else @min(lookup_ema, kf)) + 1) / lookup_cost;
    return if (lookup_rate > (mtp_ema + 1) / mtp_cost) k else 0;
}

const testing = std.testing;

test "lookup: latest earlier continuation, keyed on the tail plus t1, with how far back it agrees" {
    var idx = Index.init(testing.allocator);
    defer idx.deinit();
    // Two earlier "1 2 3 4" sites; the later one agrees back through "0 11 12 13".
    try idx.extend(&.{ 1, 2, 3, 4, 10, 50, 0, 11, 12, 13, 1, 2, 3, 4, 77, 5 });
    try idx.extend(&.{ 60, 0, 11, 12, 13, 1, 2, 3 });
    const m = idx.match(4, 3) orelse return error.NoMatch;
    try testing.expectEqualSlices(u32, &.{ 77, 5, 60 }, m.draft);
    try testing.expectEqual(@as(u32, 8), m.suffix);
    try testing.expect(idx.match(9, 3) == null);
}

test "lookup gate: a 16-token agreement takes the strong cap" {
    var d: [20]u32 = undefined;
    for (&d, 0..) |*x, i| x.* = @intCast(i);
    try testing.expectEqual(MAX_DRAFT_STRONG, gate(.{ .draft = &d, .suffix = 16 }, 100, 8.4, 4.6, 6, true, .{}));
    try testing.expectEqual(MAX_DRAFT, gate(.{ .draft = &d, .suffix = 15 }, 100, 8.4, 4.6, 6, true, .{}));
}

test "lookup gate: short matches, weak lookups and exhausted budgets run MTP" {
    var d: [20]u32 = undefined;
    for (&d, 0..) |*x, i| x.* = @intCast(i);
    const strong = Match{ .draft = &d, .suffix = STRONG_SUFFIX };
    const ordinary = Match{ .draft = &d, .suffix = MIN_SUFFIX };
    try testing.expectEqual(@as(u32, 0), gate(.{ .draft = &d, .suffix = MIN_SUFFIX - 1 }, 100, 14, 0, 6, true, .{}));
    try testing.expectEqual(@as(u32, 0), gate(strong, 100, 3.5, 4.6, 6, false, .{}));
    try testing.expectEqual(@as(u32, 0), gate(ordinary, 100, 4.0, 5.3, 6, false, .{}));
    try testing.expectEqual(@as(u32, 0), gate(strong, 0, 14, 0, 6, true, .{}));
}

test "lookup gate: a landing streak drafts to the cap; otherwise the draft tracks the EMA" {
    var d: [20]u32 = undefined;
    for (&d, 0..) |*x, i| x.* = @intCast(i);
    const strong = Match{ .draft = &d, .suffix = STRONG_SUFFIX };
    try testing.expectEqual(MAX_DRAFT_STRONG, gate(strong, 100, 8.4, 4.6, 6, true, .{}));
    try testing.expectEqual(MAX_DRAFT, gate(.{ .draft = &d, .suffix = MIN_SUFFIX }, 100, 8.4, 4.6, 6, true, .{}));
    try testing.expectEqual(@as(u32, 11), gate(strong, 100, 9.0, 1.0, 3, false, .{}));
    try testing.expectEqual(@as(u32, 5), gate(strong, 5, 9.0, 1.0, 3, true, .{}));
}

test "lookup gate: one measured side only sets the unit, so the answers match the cold gate" {
    var d: [20]u32 = undefined;
    for (&d, 0..) |*x, i| x.* = @intCast(i);
    const strong = Match{ .draft = &d, .suffix = STRONG_SUFFIX };
    const ordinary = Match{ .draft = &d, .suffix = MIN_SUFFIX };
    const cases = [_]struct { m: Match, le: f32, me: f32, w: u32, s: bool }{
        .{ .m = strong, .le = 3.5, .me = 4.6, .w = 6, .s = false },
        .{ .m = ordinary, .le = 4.0, .me = 5.3, .w = 6, .s = false },
        .{ .m = strong, .le = 9.0, .me = 1.0, .w = 3, .s = false },
        .{ .m = strong, .le = 8.4, .me = 4.6, .w = 6, .s = true },
    };
    for (cases) |c| {
        const cold = gate(c.m, 100, c.le, c.me, c.w, c.s, .{});
        try testing.expectEqual(cold, gate(c.m, 100, c.le, c.me, c.w, c.s, .{ .mtp_ms = 3.7 * mtpFitCost(c.w) }));
        var only_lookup = Costs{};
        for (&only_lookup.lookup_ms, 0..) |*ms, k| ms.* = 0.8 * verifyCost(@intCast(k + 1));
        try testing.expectEqual(cold, gate(c.m, 100, c.le, c.me, c.w, c.s, only_lookup));
    }
}

test "lookup gate: measured prices on both sides decide" {
    var d: [20]u32 = undefined;
    for (&d, 0..) |*x, i| x.* = @intCast(i);
    const strong = Match{ .draft = &d, .suffix = STRONG_SUFFIX };
    const ordinary = Match{ .draft = &d, .suffix = MIN_SUFFIX };
    // Cold, MTP wins (5 / 27.0 against 6.3 / 31.5); a lookup measured cheap on this chip wins.
    var cheap = Costs{ .mtp_ms = 31.5 };
    cheap.lookup_ms[6] = 20.0;
    try testing.expectEqual(@as(u32, 6), gate(ordinary, 100, 4.0, 5.3, 6, false, cheap));
    // Cold, lookup wins at 11 drafts; measured dear, MTP runs.
    var dear = Costs{ .mtp_ms = 21.45 };
    dear.lookup_ms[11] = 200.0;
    try testing.expectEqual(@as(u32, 0), gate(strong, 100, 9.0, 1.0, 3, false, dear));
}

test "lookup: matchBest takes the earlier occurrence that agrees further back over the latest one" {
    var ix = Index.init(testing.allocator);
    defer ix.deinit();
    try ix.extend(&.{ 9, 9, 9, 1, 2, 3, 4, 50, 51, 52, 53, 54, 7, 1, 2, 3, 4, 60, 61, 70, 9, 9, 9, 1, 2, 3 });
    const latest = ix.match(4, 4).?;
    try testing.expectEqual(@as(u32, 60), latest.draft[0]);
    try testing.expectEqual(@as(u32, 4), latest.suffix);
    const best = ix.matchBest(4, 4).?;
    try testing.expectEqual(@as(u32, 50), best.draft[0]);
    try testing.expectEqual(@as(u32, 7), best.suffix);
    // Alone, or with the latest already best, it is the latest.
    var one = Index.init(testing.allocator);
    defer one.deinit();
    try one.extend(&.{ 1, 2, 3, 4, 5, 6, 1, 2, 3 });
    try testing.expectEqual(one.match(4, 3).?.draft[0], one.matchBest(4, 3).?.draft[0]);
}

test "lookup: the committed tail's agreement with an earlier occurrence that goes on, 0 for a tail seen once" {
    var idx = Index.init(std.testing.allocator);
    defer idx.deinit();
    try idx.extend(&.{ 1, 2, 3, 4, 5, 6, 7, 8, 9 });
    try std.testing.expectEqual(@as(u32, 0), idx.tailAgreement());
    try idx.extend(&.{ 0, 3, 4, 5, 6 });
    try std.testing.expectEqual(@as(u32, 4), idx.tailAgreement());
    try idx.extend(&.{7});
    try std.testing.expectEqual(@as(u32, 5), idx.tailAgreement());
}

test "glm5_next pair: copy rounds learn two renames, reuse both and revoke a kept original" {
    var idx = Index.init(testing.allocator);
    defer idx.deinit();
    try idx.extend(&.{ 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 20, 21, 22, 10, 20, 10, 20, 23, 24, 1, 2, 3, 4, 5, 6, 7 });
    idx.replacements = .{};
    const m = &idx.replacements.?;
    var buf: [15]u32 = undefined;
    const match = idx.copyMatch(8, 15).?;
    const src = idx.toks.items;
    try testing.expectEqual(10, m.rewrite(match.start, match.draft, &buf)[0]);
    m.afterCopy(src, 0, 110);
    try testing.expect(idx.copyMatch(110, 15) == null);
    try testing.expectEqual(match.start, idx.copyMatch(8, 15).?.start);
    _ = try m.afterDraft(idx.allocator, src, &.{}, 11);
    try testing.expectEqual(0, m.map.count());
    _ = try m.afterDraft(idx.allocator, src, &.{}, 12);
    const second = idx.copyMatch(12, 15).?;
    try testing.expect(second.suffix >= STRONG_SUFFIX);
    try testing.expectEqual(20, m.rewrite(second.start, second.draft, &buf)[0]);
    m.afterCopy(src, 0, 120);
    _ = try m.afterDraft(idx.allocator, src, &.{21}, 22);
    const both = idx.copyMatch(22, 4).?;
    try testing.expectEqualSlices(u32, &.{ 110, 120, 110, 120 }, m.rewrite(both.start, both.draft, &buf));
    try testing.expectEqualSlices(u32, &.{ 10, 20, 10, 20 }, both.draft);
    m.afterCopy(src, 2, 10);
    try testing.expect(!m.map.contains(10));
    try testing.expectEqual(120, m.map.get(20).?);
    const fresh = idx.copyMatch(8, 4).?;
    try testing.expectEqualSlices(u32, &.{ 10, 11, 12, 120 }, m.rewrite(fresh.start, fresh.draft, &buf));
}

test "glm5_next pair: copy rounds reject an insertion and a deletion before learning" {
    const src = [_]u32{ 10, 11, 12, 13, 14 };
    for ([_][3]u32{ .{ 99, 10, 11 }, .{ 11, 12, 13 }, .{ 99, 11, 13 } }) |out| {
        var m: Replacements = .{ .at = 0 };
        defer m.map.deinit(testing.allocator);
        m.afterCopy(&src, 0, out[0]);
        try testing.expectEqual(0, m.map.count());
        _ = try m.afterDraft(testing.allocator, &src, out[1..2], out[2]);
        try testing.expect(m.at == null and m.pending == null and m.map.count() == 0);
    }
}

test "glm5_next pair: copy rounds stop at the newest committed token even on a full match" {
    var idx = Index.init(testing.allocator);
    defer idx.deinit();
    try idx.extend(&.{ 1, 2, 3, 4 });
    idx.replacements = .{ .at = 1 };
    const m = &idx.replacements.?;
    const last = idx.copyMatch(5, 15).?;
    try testing.expectEqualSlices(u32, &.{ 2, 3, 4 }, last.draft);
    m.afterCopy(idx.toks.items, 3, 5);
    try testing.expect(m.at == null and m.pending == null);
    m.at = 1;
    m.afterCopy(idx.toks.items, 1, 99);
    _ = try m.afterDraft(idx.allocator, idx.toks.items, &.{4}, 5);
    try testing.expect(m.at == null and m.pending == null and m.map.count() == 0);
}

test "glm5_next pair: copy rounds take the bonus through the map and abandon adjacent changes" {
    const src = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17 };
    var m: Replacements = .{ .at = 0 };
    defer m.map.deinit(testing.allocator);
    try m.map.put(testing.allocator, 11, 111);
    try m.map.put(testing.allocator, 13, 113);
    m.afterCopy(&src, 1, 111);
    try testing.expect(m.pending == null and m.at == 2);
    _ = try m.afterDraft(testing.allocator, &src, &.{12}, 113);
    try testing.expectEqual(4, m.at.?);
    m.afterCopy(&src, 0, 114);
    _ = try m.afterDraft(testing.allocator, &src, &.{ 115, 16 }, 17);
    try testing.expect(m.at == null and m.pending == null and m.map.count() == 2);
}
