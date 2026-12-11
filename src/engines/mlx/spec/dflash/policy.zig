//! DFlash round policy for a sparse target, where a verify row is NOT free (GLM-5.3-Flash: every
//! extra row routes to more distinct experts). Pure data, no MLX: the generator feeds it each
//! round and reads the next decision back.
//!
//! A round drafts once, then verifies the first R rows (t1 and R - 1 drafts). R maximizes
//! emitted tokens per ms under (a) a per-position acceptance probability calibrated online
//! from the drafter's confidence and (b) the cost of an R-row verify. R = 1 is a plain round.
//! When drafts keep failing to pay for their own forward, drafting is skipped with a probe backoff.
const std = @import("std");

const spec_rounds = @import("../../../../sdk/spec/rounds.zig");

pub const MAX_ROWS = spec_rounds.MAX_ROWS;
pub const MAX_DRAFTS = spec_rounds.MAX_DRAFTS;
pub const Costs = spec_rounds.Costs;
pub const Choice = spec_rounds.Choice;
pub const chooseRows = spec_rounds.chooseRows;
pub const Calibration = spec_rounds.Calibration;
pub const CopyStats = spec_rounds.CopyStats;

/// GLM-5.3-Flash verify ladder on an M5 Ultra at 1k context (ms by rows, linear between).
const LADDER = [_][2]f32{ .{ 1, 17.7 }, .{ 2, 25.5 }, .{ 3, 29.6 }, .{ 4, 33.6 }, .{ 5, 36.8 }, .{ 6, 42.4 }, .{ 7, 44.8 }, .{ 8, 47.9 }, .{ 9, 51.1 }, .{ 12, 60.5 }, .{ 16, 69.1 } };

/// The ladder scaled so one row costs `plain_ms`: a faster or slower machine moves it whole.
pub fn priorCosts(plain_ms: f32) Costs {
    var out: Costs = undefined;
    out[0] = 0;
    const scale = plain_ms / LADDER[0][1];
    for (1..MAX_ROWS + 1) |r| {
        const rows: f32 = @floatFromInt(r);
        var ms: f32 = LADDER[LADDER.len - 1][1];
        for (LADDER[0 .. LADDER.len - 1], LADDER[1..]) |lo, hi| {
            if (rows <= hi[0]) {
                ms = lo[1] + (hi[1] - lo[1]) * (rows - lo[0]) / (hi[0] - lo[0]);
                break;
            }
        }
        out[r] = ms * scale;
    }
    return out;
}

/// A plain round's ms when nothing has been measured yet.
pub const PRIOR_PLAIN_MS: f32 = LADDER[0][1];

/// What a plain round costs, learned from the plain rounds themselves and nothing else: slowly, and by at
/// most a quarter per sample, so a stall or a foreign GPU job cannot pose as the machine's speed. With
/// `seed > 0` the first samples are taken whole, keeping the fastest, since a stall only reads slower.
pub const PlainCost = struct {
    ms: f32 = PRIOR_PLAIN_MS,
    /// Samples still taken whole, the least of them kept: a model the prior was not measured on (`seeded`).
    seed: u8 = 0,
    /// Next seed sample replaces `ms` instead of `@min(ms, sample)`: `seeded` starts at a finite prior for
    /// round-0 sizing, then replaces it on the first measured plain step even on a slower machine.
    replace_prior: bool = false,

    /// DSpark's: finite prior until measured, then learned from the first three plain rounds on this machine.
    pub const seeded: PlainCost = .{ .ms = PRIOR_PLAIN_MS, .seed = 3, .replace_prior = true };

    pub fn sample(self: *PlainCost, ms: f32) void {
        if (!std.math.isFinite(ms) or ms <= 0) return;
        if (self.seed > 0) {
            self.seed -= 1;
            self.ms = if (self.replace_prior) ms else @min(self.ms, ms);
            self.replace_prior = false;
            return;
        }
        const bounded = std.math.clamp(ms, self.ms * 0.8, self.ms * 1.25);
        self.ms += 0.1 * (bounded - self.ms);
    }
};

/// Verify rows (t1 included) for a copy of up to `avail` drafts: each priced at this match's survival
/// against the verify ladder scaled to `plain_ms`.
pub fn copyRowsFor(copy: *const CopyStats, suffix: u32, avail: usize, plain_ms: f32) u32 {
    const costs = priorCosts(plain_ms);
    return spec_rounds.copyChoice(copy, suffix, avail, &costs).rows;
}
/// Whether this round drafts at all. Drafting costs a forward whether or not its rows are kept, so
/// a stretch where it does not pay is skipped with a probe backoff: each probe that loses doubles
/// the plain rounds before the next, a probe that wins clears the debt.
pub const Drafting = struct {
    /// Longest stretch of plain rounds between two probes.
    const MAX_PERIOD: u32 = 32;
    const ALPHA: f32 = 0.3;

    /// Averages over drafted rounds of the plain-round ms their tokens replaced and of the ms they took:
    /// the ratio weighs a round by its time, where a mean of per-round ratios swings on every short miss.
    gain: f32 = 0,
    wall: f32 = 0,
    /// Plain rounds still owed before the next draft.
    owed: u32 = 0,
    /// Plain rounds the next losing round will owe.
    period: u32 = 1,
    /// Rounds skipped, for stats.
    skipped: u64 = 0,
    /// Drafted rounds that followed a skip stretch.
    probes: u64 = 0,
    after_skip: bool = false,

    /// Whether a DSpark group slot that copies nothing drafts this round. A forced depth (`dspark-force-depth`) decides
    /// over everything; under buckets the plan stages slots from their counts and this backoff is not asked, since its
    /// per-slot ledger cannot see what a shared bucket's rows cost; else the backoff decides.
    pub fn groupStages(self: *Drafting, force: ?u32, buckets: bool) bool {
        if (force) |f| return f > 0;
        return buckets or self.shouldDraft();
    }

    pub fn shouldDraft(self: *Drafting) bool {
        if (self.owed > 0) {
            self.owed -= 1;
            self.skipped += 1;
            self.after_skip = true;
            return false;
        }
        if (self.after_skip) self.probes += 1;
        self.after_skip = false;
        return true;
    }

    /// A round counts for at most this many times the rounds before it (the first: its own gain).
    const STALL: f32 = 2;

    /// A drafted round: `gain` = the ms of plain rounds its tokens would have cost, `took` = what it took. A stall (a
    /// kernel's first compile, a foreign GPU job) is not what a round costs, as for `PlainCost`.
    pub fn record(self: *Drafting, gain: f32, took: f32) void {
        self.charge(gain, @min(took, STALL * if (self.wall > 0) self.wall else gain));
    }

    /// A drafted round priced from a cost table (`dsv41-group-costs`): `gain` and `cost` in ms, no stall to cap.
    pub fn charge(self: *Drafting, gain: f32, cost: f32) void {
        if (self.wall <= 0) {
            self.gain = gain;
            self.wall = cost;
        } else {
            self.gain += ALPHA * (gain - self.gain);
            self.wall += ALPHA * (cost - self.wall);
        }
        if (self.gain >= self.wall) {
            self.owed = 0;
            self.period = @max(1, self.period / 2);
        } else {
            self.owed = self.period;
            self.period = @min(self.period * 2, MAX_PERIOD);
        }
    }

    /// At most `n` plain rounds owed, now and after the next losing round (0: none ever).
    pub fn cap(self: *Drafting, n: u32) void {
        self.owed = @min(self.owed, n);
        self.period = @max(1, @min(self.period, n));
    }
};

/// A lone request's draft block under `dsv41-solo-block=short`: `ROUNDS` rounds in a row at the model's block that verify
/// fewer than `short` drafts draft `short` tokens from then on; a round that verifies all of them goes back to the model's.
pub const LoneBlock = struct {
    pub const ROUNDS = 4;
    /// The next draft's block; 0: the model's.
    block: u32 = 0,
    run: u32 = 0,

    pub fn next(self: *LoneBlock, short: u32, verified: u32) void {
        if (self.block != 0) {
            if (verified >= self.block) self.block = 0;
            return;
        }
        self.run = if (verified < short) self.run + 1 else 0;
        if (self.run >= ROUNDS) {
            self.block = short;
            self.run = 0;
        }
    }
};

/// Rows one DSpark group round verifies in all: every slot's whole block (the module's `batch_rows`).
pub const MAX_GROUP_ROWS: u32 = 256;

pub const GroupCosts = [MAX_GROUP_ROWS + 1]f32;

/// The likeliest drafts across slots, one at a time (a slot's own in order): `picks[i]` is the slot of the i-th, and
/// `tokens[i + 1]` the expected tokens over the slots' `t1` rows and the first i + 1 picks (`tokens[0]` = the slots).
/// Returns the picks made. `p[k]` is slot k's per-draft acceptance as `chooseRows` reads it.
fn groupPicks(p: []const []const f32, picks: []u8, tokens: []f32) usize {
    var alive: [MAX_GROUP_ROWS]f32 = @splat(1);
    var next: [MAX_GROUP_ROWS]u32 = @splat(0);
    tokens[0] = @floatFromInt(p.len);
    var m: usize = 0;
    while (m < picks.len) {
        var pick: ?usize = null;
        var gain: f32 = 0;
        for (p, 0..) |pk, k| {
            if (next[k] >= pk.len) continue;
            const g = alive[k] * acceptance(pk[next[k]]);
            if (g > gain) {
                pick = k;
                gain = g;
            }
        }
        const k = pick orelse break;
        alive[k] = gain;
        next[k] += 1;
        picks[m] = @intCast(k);
        m += 1;
        tokens[m] = tokens[m - 1] + gain;
    }
    return m;
}

/// An acceptance in [0, 1]; a NaN is none.
fn acceptance(p: f32) f32 {
    return if (p >= 0) @min(p, 1) else 0;
}

/// The tokens drafts verified in order are expected to add: `p[k]` = P(draft k kept | the drafts before it were).
pub fn expectedTokens(p: []const f32) f32 {
    var alive: f32 = 1;
    var sum: f32 = 0;
    for (p) |x| {
        alive *= acceptance(x);
        sum += alive;
    }
    return sum;
}

/// Verify rows for slots sharing one batched verify. `p[k]` is slot k's per-draft acceptance as `chooseRows` reads it,
/// `costs[r]` the verify's ms at `r` rows in all, the slots' `t1` rows included. The most tokens any `r` rows buy are the
/// `r` likeliest drafts (a slot's in order), so the choice is the `r` with the best expected tokens per ms, the fewer
/// rows on a near tie. Writes slot k's drafts to verify to `drafts[k]`; returns the expected tokens.
pub fn chooseGroupRows(p: []const []const f32, costs: *const GroupCosts, drafts: []u32) f32 {
    const n = p.len;
    std.debug.assert(n >= 1 and n <= MAX_GROUP_ROWS);
    var picks: [MAX_GROUP_ROWS]u8 = undefined;
    var tokens: [MAX_GROUP_ROWS + 1]f32 = undefined;
    const m = groupPicks(p, picks[0 .. MAX_GROUP_ROWS - n], &tokens);
    var best: f32 = 0;
    for (0..m + 1) |x| best = @max(best, tokens[x] / costs[n + x]);
    var chosen: usize = 0;
    for (0..m + 1) |x| if (tokens[x] / costs[n + x] >= best * (1 - spec_rounds.ROW_TIE)) {
        chosen = x;
        break;
    };
    @memset(drafts[0..n], 0);
    for (picks[0..chosen]) |k| drafts[k] += 1;
    return tokens[chosen];
}

/// Verify rows for slots sharing one batched verify, priced at the group's own `rate` (tokens a ms): the drafts that earn
/// the most expected tokens less `rate` x what they add to the verify, `extra[x]` the ms that x drafts in all add (the
/// draft is spent before this choice). The likeliest drafts first, as `chooseGroupRows`; the fewer on a tie. Writes
/// slot k's drafts to verify to `drafts[k]`; returns the expected tokens.
pub fn chooseGroupRowsAt(p: []const []const f32, extra: []const f32, rate: f32, drafts: []u32) f32 {
    const n = p.len;
    std.debug.assert(n >= 1 and n <= MAX_GROUP_ROWS and extra.len >= 1);
    var picks: [MAX_GROUP_ROWS]u8 = undefined;
    var tokens: [MAX_GROUP_ROWS + 1]f32 = undefined;
    const m = groupPicks(p, picks[0..@min(MAX_GROUP_ROWS - n, extra.len - 1)], &tokens);
    var chosen: usize = 0;
    for (1..m + 1) |x| {
        if (tokens[x] - rate * extra[x] > tokens[chosen] - rate * extra[chosen]) chosen = x;
    }
    @memset(drafts[0..n], 0);
    for (picks[0..chosen]) |k| drafts[k] += 1;
    return tokens[chosen];
}

/// A forced draft depth's verify plan (the `dspark-force-depth` diag, in place of `chooseGroupRows`): slot k verifies
/// min(`depth`, its `p[k].len` drafts) drafts. Returns the rows in all, the slots' `t1` rows included.
pub fn forcedGroupRows(p: []const []const f32, depth: u32, drafts: []u32) usize {
    var rows: usize = 0;
    for (p, drafts) |pk, *d| {
        d.* = @min(depth, @as(u32, @intCast(pk.len)));
        rows += d.* + 1;
    }
    return rows;
}

/// What a DSpark group round's verify costs: `base + per_state * states + per_row * (rows - states)` ms, one row a slot
/// being the group's plain step. Fitted on an M5 Ultra (`DSV41_GROUP`), scaled by what this machine's rounds took: slowly,
/// and by at most a quarter per sample (`PlainCost`'s rule).
pub const GroupCost = struct {
    const BASE: f32 = 12;
    const PER_STATE: f32 = 4.6;
    const PER_ROW: f32 = 4.4;

    scale: f32 = 1,

    fn prior(states: usize, rows: usize) f32 {
        return BASE + PER_STATE * @as(f32, @floatFromInt(states)) + PER_ROW * @as(f32, @floatFromInt(rows -| states));
    }

    pub fn ms(self: *const GroupCost, states: usize, rows: usize) f32 {
        return self.scale * prior(states, rows);
    }

    /// What one more verify row costs.
    pub fn rowMs(self: *const GroupCost) f32 {
        return self.scale * PER_ROW;
    }

    /// The verify's ms by rows for a group of `states` slots (index = rows, below `states` unused).
    pub fn costs(self: *const GroupCost, states: usize) GroupCosts {
        var out: GroupCosts = @splat(0);
        for (states..MAX_GROUP_ROWS + 1) |r| out[r] = self.ms(states, r);
        return out;
    }

    /// A verify of `rows` rows over `states` slots took `took` ms.
    pub fn sample(self: *GroupCost, states: usize, rows: usize, took: f32) void {
        if (!std.math.isFinite(took) or took <= 0) return;
        const want = took / prior(states, rows);
        self.scale += 0.1 * (std.math.clamp(want, self.scale * 0.8, self.scale * 1.25) - self.scale);
    }
};

/// What a DSpark group round costs on a DeepSeek-V4.1 tensor pair (`MLX_SERVE_DSV41_GROUP_BUCKETS`): the verify by its
/// rows in all and slots, on a table of knots at 16 slots with lines between them, and the batched draft by the slots
/// it stages. The seeds are the pair's; each knot and the draft then run on the rounds this process measures.
/// It also holds what the model's staged drafts were kept at, the prior a slot's own counts are weighed against.
pub const BucketCost = struct {
    /// The table's rows in all and their verify ms at 16 slots (24 and 32 on the 16-48 line).
    pub const ROWS = [_]u32{ 16, 24, 32, 48, 64 };
    pub const SEED = [_]f32{ 52.8, 65.4, 78.0, 103.2, 130.8 };
    /// Up to 16 rows: what a slot and what a draft row add.
    const PER_STATE: f32 = 2.24;
    const PER_ROW: f32 = 1.8;
    /// The batched draft: its pass and each slot it stages.
    const DRAFT_BASE: f32 = 3.75;
    const DRAFT_SLOT: f32 = 0.425;

    /// A cold model's acceptance at every place: optimistic, so a new group's first rounds draft and measure it.
    const ACCEPT_SEED: f32 = 0.8;
    /// Rounds the seed is worth against the model's counts, and the model's rate against a slot's own counts.
    const MODEL_WEIGHT: f32 = 8;
    const SLOT_WEIGHT: f32 = 4;
    /// The model's counts kept a round in which no slot drafts: they drift back to the seed, so a group that stopped
    /// drafting probes again, rarely.
    const QUIET_KEEP: f32 = 0.99;

    /// Each knot's and the draft's ratio to their seed, and the rounds that taught it (`fit`).
    scale: [ROWS.len]f32 = @splat(1),
    rounds: [ROWS.len]u8 = @splat(0),
    draft_scale: f32 = 1,
    draft_rounds: u8 = 0,
    /// Every staged slot's verified rounds, by place.
    accept: spec_rounds.Acceptance = .{ .prior = ACCEPT_SEED },

    /// `p[j]`: P(a slot's draft j is kept | the drafts before it were), from its own counts by place (`DflashPol.acc`),
    /// each weighed against the model's rate at that place while the slot's record there is thin or faded.
    pub fn rates(self: *const BucketCost, slot: *const spec_rounds.Acceptance, p: []f32) void {
        const m = &self.accept;
        for (p, 0..) |*o, j| {
            const model = (m.hit[j] + MODEL_WEIGHT * m.prior) / (m.tries[j] + MODEL_WEIGHT);
            o.* = (slot.hit[j] + SLOT_WEIGHT * model) / (slot.tries[j] + SLOT_WEIGHT);
        }
    }

    /// A staged slot's verify kept the first `accepted` of its `drafts` drafts.
    pub fn learn(self: *BucketCost, slot: *spec_rounds.Acceptance, drafts: u32, accepted: u32) void {
        slot.observe(drafts, accepted);
        self.accept.observe(drafts, accepted);
    }

    /// A round in which no slot drafted.
    pub fn quiet(self: *BucketCost) void {
        for (&self.accept.hit, &self.accept.tries) |*h, *t| {
            h.* *= QUIET_KEEP;
            t.* *= QUIET_KEEP;
        }
    }

    fn knot(self: *const BucketCost, i: usize) f32 {
        return SEED[i] * self.scaleOf(i);
    }

    fn scaleOf(self: *const BucketCost, i: usize) f32 {
        return knotScale(&self.scale, &self.rounds, &ROWS, i, 1);
    }

    /// The knot whose stretch of rows holds `rows`: up to 16, then each knot the rows above the one before.
    fn knotOf(rows: usize) usize {
        for (ROWS, 0..) |r, i| if (rows <= r) return i;
        return ROWS.len - 1;
    }

    /// The verify's ms over `slots` slots (at most 16) and `rows` rows in all.
    pub fn verifyMs(self: *const BucketCost, slots: usize, rows: usize) f32 {
        const r: f32 = @floatFromInt(rows);
        const at16 = if (rows <= ROWS[0]) self.knot(0) - PER_ROW * (@as(f32, @floatFromInt(ROWS[0])) - r) else blk: {
            // Past 16 rows: the line through the knots around `rows` (past 64, the last stretch's).
            const hi = knotOf(rows);
            const lo = hi - 1;
            const slope = (self.knot(hi) - self.knot(lo)) / @as(f32, @floatFromInt(ROWS[hi] - ROWS[lo]));
            break :blk self.knot(hi) + slope * (r - @as(f32, @floatFromInt(ROWS[hi])));
        };
        return at16 - (PER_STATE - PER_ROW) * @as(f32, @floatFromInt(16 -| slots));
    }

    /// The draft's ms for `staged` slots (none: no draft).
    pub fn draftMs(self: *const BucketCost, staged: usize) f32 {
        if (staged == 0) return 0;
        return self.draft_scale * (DRAFT_BASE + DRAFT_SLOT * @as(f32, @floatFromInt(staged)));
    }

    /// What one more staged slot adds to the draft.
    pub fn slotDraftMs(self: *const BucketCost) f32 {
        return self.draft_scale * DRAFT_SLOT;
    }

    /// A verify of `rows` rows over `slots` slots took `took` ms: the knot that holds it learns it.
    pub fn sample(self: *BucketCost, slots: usize, rows: usize, took: f32) void {
        if (!std.math.isFinite(took) or took <= 0) return;
        const i = knotOf(rows);
        fit(&self.scale[i], &self.rounds[i], self.scaleOf(i), took / self.verifyMs(slots, rows));
    }

    /// A draft of `staged` slots took `took` ms.
    pub fn sampleDraft(self: *BucketCost, staged: usize, took: f32) void {
        if (staged == 0 or !std.math.isFinite(took) or took <= 0) return;
        fit(&self.draft_scale, &self.draft_rounds, self.draft_scale, took / self.draftMs(staged));
    }
};

/// Whether a cost's rounds have taught it (`fit`): its first round is not taken.
fn taught(rounds: u8) bool {
    return rounds >= 2;
}

/// One more round at `ratio` to a cost's estimate, its scale now `from`: bounded to [0.8, 1.25] so a stall moves it
/// little. Its first round is not taken (it may carry a kernel's first compile at that row count); then a running
/// mean with the seed worth one round, and past ten rounds a tenth a round.
fn fit(scale: *f32, rounds: *u8, from: f32, ratio: f32) void {
    rounds.* +|= 1;
    if (!taught(rounds.*)) return;
    const rate = @max(1 / @as(f32, @floatFromInt(rounds.*)), 0.1);
    scale.* = from * (1 + rate * (std.math.clamp(ratio, 0.8, 1.25) - 1));
}

/// Knot `i`'s ratio to its seed, among knots at `rows`: its own once its rounds taught it, else the nearest taught
/// knot's (a new build or MoE deal moves neighbouring row counts alike), else `untaught`.
fn knotScale(scale: []const f32, rounds: []const u8, rows: []const u32, i: usize, untaught: f32) f32 {
    var near: ?usize = null;
    for (rounds, 0..) |n, j| if (taught(n)) {
        if (near == null or rowGap(rows, j, i) < rowGap(rows, near.?, i)) near = j;
    };
    return if (near) |j| scale[j] else untaught;
}

fn rowGap(rows: []const u32, a: usize, b: usize) u32 {
    return @max(rows[a], rows[b]) - @min(rows[a], rows[b]);
}

/// What a lone request's DeepSeek-V4.1 DSpark round costs on a tensor pair (`MLX_SERVE_DSV41_SOLO_COSTS`): the verify by
/// its rows, the draft apart, in ms. Seeded from the pair's single-user rounds (verify 13.0 ms at one row and 2.45 ms a
/// row more, draft 3.4 ms). A row count is priced at its own rounds' mean, shrunk toward a line through every row
/// count's mean, so a row count with few rounds (a deep one, a long copy) is priced from the ones measured.
pub const SoloCost = struct {
    const SEED_DRAFT: f32 = 3.4;

    /// The verify by rows (index = rows - 1), the seed held at rows 1 and 6.
    verify: MeasuredLine(MAX_ROWS) = .{ .a = 13.0, .b = 2.45, .seed_at = .{ 0, 5 } },
    /// The draft's mean ms and its rounds (the first one not taken).
    draft: f32 = SEED_DRAFT,
    draft_rounds: u8 = 0,

    /// A verify of `rows` rows (1..`MAX_ROWS`), its accept included.
    pub fn verifyMs(self: *const SoloCost, rows: usize) f32 {
        return self.verify.at(rows - 1);
    }

    /// The round's draft.
    pub fn draftMs(self: *const SoloCost) f32 {
        return self.draft;
    }

    /// The verify by rows, for the row choice (the draft is spent before it chooses).
    pub fn costs(self: *const SoloCost) Costs {
        var out: Costs = undefined;
        out[0] = 0;
        self.verify.all(out[1..]);
        return out;
    }

    /// A verify of `rows` rows took `took` ms.
    pub fn sample(self: *SoloCost, rows: usize, took: f32) void {
        if (rows < 1) return;
        self.verify.sample(rows - 1, took);
    }

    /// The round's draft took `took` ms.
    pub fn sampleDraft(self: *SoloCost, took: f32) void {
        if (!std.math.isFinite(took) or took <= 0) return;
        self.draft_rounds +|= 1;
        const was = self.draft;
        takeMean(&self.draft, self.draft_rounds, was, took);
    }
};

/// Rounds a mean averages before it moves a tenth a round.
const MEAN_ROUNDS: u8 = 10;

/// One more round of a mean priced `now`: the first round is not taken (it may carry a kernel's first compile at that
/// shape); then each round bounded to [0.8, 1.25] of `now`, a running mean, past `MEAN_ROUNDS` a tenth.
fn takeMean(mean: *f32, rounds: u8, now: f32, took: f32) void {
    if (rounds < 2) return;
    const x = std.math.clamp(took, 0.8 * now, 1.25 * now);
    const n: f32 = @floatFromInt(@min(rounds - 1, MEAN_ROUNDS));
    mean.* = if (rounds == 2) x else mean.* + (x - mean.*) / n;
}

/// A cost in ms by an index (rows, slots): each index's own rounds' mean (`takeMean`), shrunk toward a line through
/// every index's mean by its rounds and the seed line `a + b i` held at the two indices `seed_at`, so an index with
/// few rounds is priced from the measured ones. The line never falls with the index.
pub fn MeasuredLine(comptime N: usize) type {
    return struct {
        const Self = @This();
        /// Rounds the seed line is worth at each of its two indices, and the line is worth to an index's own mean.
        const SEED_WEIGHT: f32 = 2;
        const LINE_WEIGHT: f32 = 8;

        a: f32,
        b: f32,
        seed_at: [2]f32,
        mean: [N]f32 = @splat(0),
        rounds: [N]u8 = @splat(0),

        /// A mean's weight: its taken rounds, up to `MEAN_ROUNDS`.
        fn weight(rounds: u8) f32 {
            return @floatFromInt(@min(rounds -| 1, MEAN_ROUNDS));
        }

        fn line(self: *const Self) struct { a: f32, b: f32 } {
            var sw: f32 = 0;
            var sx: f32 = 0;
            var sy: f32 = 0;
            var sxx: f32 = 0;
            var sxy: f32 = 0;
            for (self.seed_at) |x| {
                const y = self.a + self.b * x;
                sw += SEED_WEIGHT;
                sx += SEED_WEIGHT * x;
                sy += SEED_WEIGHT * y;
                sxx += SEED_WEIGHT * x * x;
                sxy += SEED_WEIGHT * x * y;
            }
            for (self.mean, self.rounds, 0..) |m, n, i| {
                const w = weight(n);
                const x: f32 = @floatFromInt(i);
                sw += w;
                sx += w * x;
                sy += w * m;
                sxx += w * x * x;
                sxy += w * x * m;
            }
            const b = @max((sw * sxy - sx * sy) / (sw * sxx - sx * sx), 0);
            return .{ .a = (sy - b * sx) / sw, .b = b };
        }

        fn priced(self: *const Self, l: anytype, i: usize) f32 {
            const w = weight(self.rounds[i]);
            const at_line = l.a + l.b * @as(f32, @floatFromInt(i));
            return (w * self.mean[i] + LINE_WEIGHT * at_line) / (w + LINE_WEIGHT);
        }

        /// The cost at index `i` (< N).
        pub fn at(self: *const Self, i: usize) f32 {
            return self.priced(self.line(), i);
        }

        /// The costs at indices 0..`out.len`, one line fit for all.
        pub fn all(self: *const Self, out: []f32) void {
            const l = self.line();
            for (out, 0..) |*o, i| o.* = self.priced(l, i);
        }

        /// A round at index `i` took `took` ms; an index past the table or a bad time is not taken.
        pub fn sample(self: *Self, i: usize, took: f32) void {
            if (i >= N or !std.math.isFinite(took) or took <= 0) return;
            const now = self.at(i);
            self.rounds[i] +|= 1;
            takeMean(&self.mean[i], self.rounds[i], now, took);
        }
    };
}

/// What a request's drafted rounds have earned: tokens a ms, draft and verify included, over its last ~20 rounds;
/// the plain step's rate before any.
pub const RoundRate = struct {
    const KEEP: f32 = 0.95;
    tokens: f32 = 0,
    ms: f32 = 0,

    pub fn add(self: *RoundRate, tokens: f32, ms: f32) void {
        if (!std.math.isFinite(ms) or ms <= 0) return;
        self.tokens = self.tokens * KEEP + tokens;
        self.ms = self.ms * KEEP + ms;
    }

    pub fn rate(self: *const RoundRate, plain_ms: f32) f32 {
        return if (self.ms > 0) self.tokens / self.ms else 1 / plain_ms;
    }
};

/// Slots one measured group table prices (a DeepSeek-V4.1 group round's states).
pub const GROUP_SLOTS = 16;

/// What a DeepSeek-V4.1 DSpark group round costs on a tensor pair (`dsv41-group-costs`), in ms: its plain step by the
/// slots it holds, what the draft rows it verifies past one a slot add, and the draft by the slots it stages and its
/// block. Seeded from the pair's 16-user rounds, then run on this process's rounds (`MeasuredLine`). It also holds
/// the group's rate (its rows are priced at it) and the group's own backoff: whether the group drafts at all.
pub const GroupMeasured = struct {
    /// Draft rows a round can add past one a slot.
    pub const EXTRA = MAX_GROUP_ROWS - GROUP_SLOTS;
    /// Rounds between two info lines.
    pub const LOG_ROUNDS: u32 = 64;

    /// The plain step by slots (index = slots - 1): 12.0 ms and 2.35 ms a slot, held at 2 and 16 slots.
    plain: MeasuredLine(GROUP_SLOTS) = .{ .a = 12.0 + 2.35, .b = 2.35, .seed_at = .{ 1, 15 } },
    /// What x draft rows add (index = x - 1): 3.6 ms for the first, 1.35 ms each after, held at 1 and 32 rows.
    extra: MeasuredLine(EXTRA) = .{ .a = 3.6, .b = 1.35, .seed_at = .{ 0, 31 } },
    /// The draft by staged slots (index = staged - 1), for the block it was seeded for (`draftSeed`).
    draft: MeasuredLine(GROUP_SLOTS) = draftSeed(5),
    draft_block: usize = 5,
    rate: RoundRate = .{},
    /// Whether the group drafts at all: charged what its drafted rounds kept against their whole draft and rows.
    gate: Drafting = .{},
    window: Window = .{},
    /// The most rows a verify takes (`dsv41-group-cliff`: `dsv41.dec_rows`, the widest batched decode call; 0: no
    /// limit): past them it leaves the decode kernels, which costs a step the row line does not price.
    cliff: usize = 0,
    /// The most rows a slot verifies (`dsv41-group-slot-rows`: `dsv41.dec_state_rows`; 0: no limit), its t1 included.
    slot_rows: usize = 0,

    /// The rounds since the last info line: their count, those the group's backoff kept plain, and sums.
    pub const Window = struct {
        rounds: u32 = 0,
        held: u32 = 0,
        slots: f32 = 0,
        rows: f32 = 0,
        kept: f32 = 0,
        staged: f32 = 0,
    };

    /// A group round: its slots, the slots it staged and their block, its rows in all and those of the staged slots'
    /// drafts, the tokens it kept and those of the staged slots' drafts, whether the group's backoff held it plain,
    /// and its times (`round_ms` the whole round's).
    pub const Round = struct {
        slots: usize,
        staged: usize = 0,
        block: usize,
        rows: usize,
        drafted: usize = 0,
        kept: usize,
        gained: usize = 0,
        held: bool = false,
        /// `dsv41-group-gate-plain`: the group's backoff weighs the kept drafts at the plain step's ms a token at
        /// `slots`, in place of the group's rate.
        gate_plain: bool = false,
        verify_ms: f32,
        draft_ms: f32 = 0,
        round_ms: f32,
    };

    /// A block's draft seed: 3.3 ms and (0.06 x block + 0.2) ms a staged slot, held at 1 and 16 slots.
    fn draftSeed(block: usize) MeasuredLine(GROUP_SLOTS) {
        const b = 0.06 * @as(f32, @floatFromInt(block)) + 0.2;
        return .{ .a = 3.3 + b, .b = b, .seed_at = .{ 0, 15 } };
    }

    pub fn plainMs(self: *const GroupMeasured, slots: usize) f32 {
        return self.plain.at(@min(@max(slots, 1), GROUP_SLOTS) - 1);
    }

    /// `out[x]`: what x draft rows add to the verify (`out[0]` = 0).
    pub fn extraCosts(self: *const GroupMeasured, out: []f32) void {
        out[0] = 0;
        self.extra.all(out[1..@min(out.len, EXTRA + 1)]);
    }

    /// `extra` cut to the draft rows a group of `slots` slots may verify under `cliff`.
    pub fn underCliff(self: *const GroupMeasured, extra: []const f32, slots: usize) []const f32 {
        if (self.cliff == 0) return extra;
        return extra[0 .. @min(extra.len - 1, self.cliff -| slots) + 1];
    }

    /// A slot's drafts cut to the ones it may verify under `slot_rows`.
    pub fn slotDrafts(self: *const GroupMeasured, p: []const f32) []const f32 {
        return if (self.slot_rows == 0) p else p[0..@min(p.len, self.slot_rows -| 1)];
    }

    pub fn extraMs(self: *const GroupMeasured, x: usize) f32 {
        return if (x == 0) 0 else self.extra.at(@min(x, EXTRA) - 1);
    }

    /// A draft row's cost past the first's, over `x` rows.
    pub fn rowSlope(self: *const GroupMeasured, x: usize) f32 {
        const top = @max(x, 2);
        return (self.extraMs(top) - self.extraMs(1)) / @as(f32, @floatFromInt(top - 1));
    }

    /// The draft of `staged` slots at `block` drafts a slot (none: 0).
    pub fn draftMs(self: *const GroupMeasured, staged: usize, block: usize) f32 {
        if (staged == 0) return 0;
        const line = if (block == self.draft_block) self.draft else draftSeed(block);
        return line.at(@min(staged, GROUP_SLOTS) - 1);
    }

    /// A staged slot's cost to the draft past the first's, over `staged` slots.
    fn draftSlope(self: *const GroupMeasured, staged: usize, block: usize) f32 {
        const top = @max(staged, 2);
        return (self.draftMs(top, block) - self.draftMs(1, block)) / @as(f32, @floatFromInt(top - 1));
    }

    /// The group's tokens a ms, its plain step's at `slots` before any round.
    pub fn rateAt(self: *const GroupMeasured, slots: usize) f32 {
        return self.rate.rate(self.plainMs(slots) / @as(f32, @floatFromInt(@max(slots, 1))));
    }

    /// Whether this round's slots may draft: the group's backoff, asked once a round.
    pub fn mayDraft(self: *GroupMeasured) bool {
        return self.gate.shouldDraft();
    }

    /// A verify of `slots` slots and `rows` rows in all took `took` ms.
    pub fn sample(self: *GroupMeasured, slots: usize, rows: usize, took: f32) void {
        if (slots == 0 or slots > GROUP_SLOTS or rows < slots or !std.math.isFinite(took) or took <= 0) return;
        if (rows == slots) return self.plain.sample(slots - 1, took);
        self.extra.sample(rows - slots - 1, took - self.plainMs(slots));
    }

    /// A draft of `staged` slots at `block` drafts a slot took `took` ms: another block starts the line over.
    pub fn sampleDraft(self: *GroupMeasured, staged: usize, block: usize, took: f32) void {
        if (staged == 0 or staged > GROUP_SLOTS) return;
        if (block != self.draft_block) {
            self.draft = draftSeed(block);
            self.draft_block = block;
        }
        self.draft.sample(staged - 1, took);
    }

    /// A round ended: its verify and draft teach the table, its tokens over the whole round the rate, and a drafted
    /// round the group's backoff (the staged slots' kept drafts at the rate against the draft and the rows they added).
    /// With `Round.gate_plain` the kept drafts are worth the plain step's ms a token at the round's slots: the backoff
    /// then asks whether the drafted round beat the plain step, whatever rate the group's other rounds ran at (after a
    /// change of slots the rate is another group's, and a round at the group's average rate reads as a loss half the time).
    /// Each `LOG_ROUNDS`-th round returns the window's sums and starts another.
    pub fn learn(self: *GroupMeasured, r: Round) ?Window {
        self.sample(r.slots, r.rows, r.verify_ms);
        self.sampleDraft(r.staged, r.block, r.draft_ms);
        self.rate.add(@floatFromInt(r.kept), r.round_ms);
        if (r.staged > 0 and r.rows >= r.slots + r.drafted) {
            const x = r.rows - r.slots;
            const cost = self.draftMs(r.staged, r.block) + self.extraMs(x) - self.extraMs(x - r.drafted);
            const gained: f32 = @floatFromInt(r.gained);
            const token_ms = if (r.gate_plain) self.plainMs(r.slots) / @as(f32, @floatFromInt(r.slots)) else 1 / self.rateAt(r.slots);
            self.gate.charge(gained * token_ms, cost);
        }
        const w = &self.window;
        w.rounds += 1;
        w.held += @intFromBool(r.held);
        w.slots += @floatFromInt(r.slots);
        w.rows += @floatFromInt(r.rows);
        w.kept += @floatFromInt(r.kept);
        w.staged += @floatFromInt(r.staged);
        if (w.rounds < LOG_ROUNDS) return null;
        defer w.* = .{};
        return w.*;
    }

    /// After `learn`, a slot round `r` staged, with `chosen` its verified drafts' acceptances: its backoff is charged
    /// what it adds to a drafting group, its expected tokens at the group's rate against a staged slot's cost to the
    /// draft and its rows' to the verify, each past the first (the group's backoff pays those).
    pub fn chargeSlot(self: *const GroupMeasured, backoff: *Drafting, chosen: []const f32, r: Round) void {
        if (r.slots == 0 or r.rows < r.slots) return;
        const cost = self.draftSlope(r.staged, r.block) + @as(f32, @floatFromInt(chosen.len)) * self.rowSlope(r.rows - r.slots);
        backoff.charge(expectedTokens(chosen) / self.rateAt(r.slots), cost);
    }
};

/// `out[j]`: draft j's acceptance as its confidence head reads it, the sigmoid of its logit (a NaN reads 0).
pub fn headRates(logits: []const f32, out: []f32) void {
    for (logits, out) |c, *o| o.* = if (std.math.isNan(c)) 0 else 1 / (1 + @exp(-c));
}

/// `chooseRowsAt` on the drafts' confidence head readings (`headRates`): the rows that earn the most at `rate`.
pub fn headChoice(logits: []const f32, costs: *const Costs, rate: f32) Choice {
    var p: [MAX_DRAFTS]f32 = undefined;
    const n = @min(logits.len, MAX_DRAFTS);
    headRates(logits[0..n], p[0..n]);
    return chooseRowsAt(p[0..n], costs, rate);
}

/// Places a request must have tested before its measured acceptance there floors its drafts' confidence.
pub const MEASURED_TRIES: f32 = 4;

/// `out[j]`: the request's own measured acceptance at place j (`acc`'s kept over tested, without a prior), where it has
/// tested that place `MEASURED_TRIES` times; else 0. A lone request's drafts are priced at the higher of this and their
/// calibrated confidence: the confidence's bins learn only from the drafts verified, so a bin the head under-rates is
/// rarely verified and stays low.
pub fn measuredPlaces(acc: *const spec_rounds.Acceptance, out: []f32) void {
    for (out, acc.hit[0..out.len], acc.tries[0..out.len]) |*o, h, t| o.* = if (t >= MEASURED_TRIES) h / t else 0;
}

/// Each draft's acceptance `p[k]` floored at the request's measured acceptance at its place (`measuredPlaces`).
pub fn floorMeasured(acc: *const spec_rounds.Acceptance, p: []f32) void {
    var m: [MAX_DRAFTS]f32 = undefined;
    const n = @min(p.len, MAX_DRAFTS);
    measuredPlaces(acc, m[0..n]);
    for (p[0..n], m[0..n]) |*x, f| x.* = @max(x.*, f);
}

/// `p[k]`: draft k's acceptance from its confidence `conf[k]` through `calib`, the request's measured acceptance at its
/// place (`measuredPlaces`) the floor of its bin's prior (`Calibration.probabilityAbove`), not of the estimate.
pub fn priorFloored(calib: *const Calibration, acc: *const spec_rounds.Acceptance, conf: []const f32, p: []f32) void {
    var m: [MAX_DRAFTS]f32 = undefined;
    const n = @min(p.len, MAX_DRAFTS);
    measuredPlaces(acc, m[0..n]);
    for (conf[0..n], p[0..n], m[0..n]) |c, *o, f| o.* = calib.probabilityAbove(c, f);
}

/// The rows that earn the most over a round: expected tokens less what their verify time earns at the request's own
/// `rate` (tokens a ms). The draft is spent before this choice, so a round's own tokens a ms (`chooseRows`) undervalues
/// the rows its good rounds add. `p[k]`: P(draft k kept | drafts 0..k - 1 were); the fewer rows on a tie.
pub fn chooseRowsAt(p: []const f32, costs: *const Costs, rate: f32) Choice {
    const n: usize = @min(p.len, MAX_DRAFTS);
    var best: Choice = .{ .rows = 1, .tokens = 1, .ms = costs[1] };
    var tokens: f32 = 1;
    var alive: f32 = 1;
    for (p[0..n], 0..) |pk, k| {
        alive *= acceptance(pk);
        tokens += alive;
        const r = k + 2;
        if (tokens - rate * costs[r] > best.tokens - rate * best.ms) best = .{ .rows = @intCast(r), .tokens = tokens, .ms = costs[r] };
    }
    return best;
}

/// Rows in all past one compiled stretch a bucketed group round may verify, each priced whole.
pub const WIDE_BUCKETS = [_]u32{ 24, 32, 48, 64 };

/// Slots one bucket plan takes.
pub const PLAN_SLOTS = 32;

/// A group round's verify (`planBuckets`): its rows in all and the bucket that holds them, the slots it stages, its
/// expected tokens and ms (draft included).
pub const BucketPlan = struct { rows: u32, bucket: u32, staged: u32, tokens: f32, ms: f32 };

/// The most drafts a bucketed stage slot verifies: deeper places are rarely tested, so their rates are mostly the prior.
pub const BUCKET_DEPTH = 3;

/// What a round that drafts must beat the group's plain step by, as a share of its rate: its tokens are an estimate
/// from counts, the plain step's are not.
pub const WIDE_MARGIN: f32 = 0.05;

/// The group's verify under `cost` (`MLX_SERVE_DSV41_GROUP_BUCKETS`). Slot k's drafts survive verify with `s[k][j]` =
/// P(its drafts 0..j are all kept); `stages[k]`: its drafts take the draft pass, at most `BUCKET_DEPTH` of them (a
/// copy's take none). Each row count up to 16 and each wide bucket takes the best survivals it holds and is priced
/// (slots + their sum) / (verify + the draft of the slots it stages); a staged slot whose rows are worth less than its
/// own draft drops out. The best rate wins if it beats the plain step's by `WIDE_MARGIN`, the fewer rows on a near tie;
/// else the plain step. Writes `depth[k]`.
pub fn planBuckets(s: []const []const f32, stages: []const bool, cost: *const BucketCost, depth: []u32) BucketPlan {
    const n = s.len;
    std.debug.assert(n >= 1 and n <= PLAN_SLOTS and stages.len == n and depth.len == n);
    // Every (slot, draft) by survival, best first; a slot's own stay in order (its survival never grows).
    const Pick = struct { k: u8, s: f32 };
    var order: [PLAN_SLOTS * MAX_DRAFTS]Pick = undefined;
    var m: usize = 0;
    for (s, 0..) |sk, k| {
        var prev: f32 = 1;
        for (sk[0..@min(sk.len, if (stages[k]) BUCKET_DEPTH else MAX_DRAFTS)]) |v| {
            prev = @min(prev, if (v >= 0) v else 0); // a NaN is no survival
            order[m] = .{ .k = @intCast(k), .s = prev };
            m += 1;
        }
    }
    std.sort.insertion(Pick, order[0..m], {}, struct {
        fn gt(_: void, a: Pick, b: Pick) bool {
            return a.s > b.s;
        }
    }.gt);
    const Fill = struct {
        picks: usize = 0,
        tokens: f32,
        staged: u32 = 0,
        sum: [PLAN_SLOTS]f32 = @splat(0),
        count: [PLAN_SLOTS]u32 = @splat(0),
    };
    const fill = struct {
        fn of(picks: []const Pick, want: usize, dropped: u32, slots: usize, st: []const bool) Fill {
            var f: Fill = .{ .tokens = @floatFromInt(slots) };
            for (picks) |p| {
                if (f.picks == want) break;
                if (dropped & (@as(u32, 1) << @intCast(p.k)) != 0) continue;
                if (f.count[p.k] == 0 and st[p.k]) f.staged += 1;
                f.count[p.k] += 1;
                f.sum[p.k] += p.s;
                f.tokens += p.s;
                f.picks += 1;
            }
            return f;
        }
    }.of;
    const Cand = struct { bucket: u32, dropped: u32, rate: f32 };
    var cands: [16 + WIDE_BUCKETS.len]Cand = undefined;
    var nc: usize = 0;
    cands[0] = .{ .bucket = @intCast(n), .dropped = 0, .rate = @as(f32, @floatFromInt(n)) / cost.verifyMs(n, n) };
    nc = 1;
    var covered: usize = n;
    var r = n + 1;
    while (r <= WIDE_BUCKETS[WIDE_BUCKETS.len - 1]) : (r += 1) {
        if (r > 16 and std.mem.indexOfScalar(u32, &WIDE_BUCKETS, @intCast(r)) == null) continue;
        var dropped: u32 = 0;
        const f = while (true) {
            const f = fill(order[0..m], r - n, dropped, n, stages);
            const ms = cost.verifyMs(n, r) + cost.draftMs(f.staged);
            const ms_token = ms / f.tokens;
            var more = dropped;
            for (0..n) |k| if (stages[k] and f.count[k] > 0 and f.sum[k] * ms_token < cost.slotDraftMs()) {
                more |= @as(u32, 1) << @intCast(k);
            };
            if (more == dropped) break f;
            dropped = more;
        };
        // Rows a smaller candidate already holds are priced there.
        if (n + f.picks <= covered) continue;
        covered = n + f.picks;
        cands[nc] = .{ .bucket = @intCast(r), .dropped = dropped, .rate = f.tokens / (cost.verifyMs(n, r) + cost.draftMs(f.staged)) };
        nc += 1;
    }
    const bar = cands[0].rate * (1 + WIDE_MARGIN);
    var best: f32 = 0;
    for (cands[1..nc]) |c| best = @max(best, c.rate);
    const chosen = if (best < bar) cands[0] else for (cands[1..nc]) |c| {
        if (c.rate >= @max(bar, best * (1 - spec_rounds.ROW_TIE))) break c;
    } else cands[0];
    const f = fill(order[0..m], chosen.bucket - n, chosen.dropped, n, stages);
    for (depth, f.count[0..n]) |*d, c| d.* = c;
    return .{ .rows = @intCast(n + f.picks), .bucket = chosen.bucket, .staged = f.staged, .tokens = f.tokens, .ms = cost.verifyMs(n, chosen.bucket) + cost.draftMs(f.staged) };
}

/// Per-draft-position acceptance and the verify widths a request ran, for `[spec-stats]`.
pub const PositionStats = struct {
    reached: [MAX_DRAFTS]u64 = @splat(0),
    accepted: [MAX_DRAFTS]u64 = @splat(0),
    /// Rounds by verify rows; index = rows.
    rows: [MAX_ROWS + 1]u64 = @splat(0),

    /// A round that verified `drafts` drafts and kept `accepted` of them: it reached every position
    /// up to the first rejection and no further.
    pub fn record(self: *PositionStats, drafts: u32, accepted: u32) void {
        const m: usize = @min(drafts, MAX_DRAFTS);
        self.rows[m + 1] += 1;
        for (0..m) |k| {
            if (k > accepted) break;
            self.reached[k] += 1;
            if (k < accepted) self.accepted[k] += 1;
        }
    }

    /// `1.00/0.95/...`: conditional acceptance by draft position, down to the deepest one any round reached.
    pub fn formatAcc(self: *const PositionStats, buf: []u8) []const u8 {
        var w = std.Io.Writer.fixed(buf);
        for (self.reached, self.accepted, 0..) |reached, kept, k| {
            if (reached == 0) break;
            if (k > 0) w.writeAll("/") catch break;
            w.print("{d:.2}", .{@as(f32, @floatFromInt(kept)) / @as(f32, @floatFromInt(reached))}) catch break;
        }
        return w.buffered();
    }

    /// `1:12,2:3,8:100`: rounds by verify rows.
    pub fn formatRows(self: *const PositionStats, buf: []u8) []const u8 {
        var w = std.Io.Writer.fixed(buf);
        var first = true;
        for (self.rows, 0..) |n, rows| {
            if (n == 0) continue;
            if (!first) w.writeAll(",") catch break;
            first = false;
            w.print("{d}:{d}", .{ rows, n }) catch break;
        }
        return w.buffered();
    }
};

const testing = std.testing;

fn approx(a: f32, b: f32) !void {
    try testing.expectApproxEqAbs(b, a, 0.02);
}

test "priorCosts: scaled to the measured plain step, never cheaper for more rows" {
    const c = priorCosts(17.7);
    try testing.expectApproxEqAbs(@as(f32, 17.7), c[1], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 25.5), c[2], 1e-3);
    try testing.expectApproxEqAbs(@as(f32, 47.9), c[8], 1e-3);
    var r: u32 = 2;
    while (r <= MAX_ROWS) : (r += 1) try testing.expect(c[r] >= c[r - 1]);
    // A faster machine's plain step moves the whole ladder with it.
    const half = priorCosts(8.85);
    try testing.expectApproxEqAbs(c[8] / 2, half[8], 1e-3);
}

test "chooseRows: a plain round when nothing pays, the whole chain when everything does" {
    const costs = priorCosts(17.7);
    const weak = [_]f32{ 0.3, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1 };
    try testing.expectEqual(@as(u32, 1), chooseRows(&weak, &costs).rows);
    const sure: [7]f32 = @splat(0.96);
    const c = chooseRows(&sure, &costs);
    try testing.expectEqual(@as(u32, 8), c.rows);
    try approx(c.tokens, 6.96);
    try approx(c.ms, 47.9);
}

test "chooseRows: a fifteen-draft chain is priced through its last row, and a poisoned input still answers" {
    const costs = priorCosts(17.7);
    const sure: [15]f32 = @splat(0.98);
    const c = chooseRows(&sure, &costs);
    try testing.expect(c.rows >= 8 and c.rows <= 16);
    // A NaN probability must not leave the function without a choice.
    const bad: [3]f32 = .{ std.math.nan(f32), 0.9, 0.9 };
    try testing.expect(chooseRows(&bad, &costs).rows >= 1);
}

test "chooseRows: the second row pays for its own +8 ms jump only past 48% acceptance" {
    const costs = priorCosts(17.7);
    try testing.expectEqual(@as(u32, 1), chooseRows(&[_]f32{0.40}, &costs).rows);
    try testing.expectEqual(@as(u32, 2), chooseRows(&[_]f32{0.60}, &costs).rows);
}

test "chooseRows: rows past a poor draft are not bought for the confident draft behind it" {
    const costs = priorCosts(17.7);
    // Draft 1 almost never lands, so draft 2 is only reached 5% of the time.
    const c = chooseRows(&[_]f32{ 0.95, 0.05, 0.99, 0.99 }, &costs);
    try testing.expectEqual(@as(u32, 2), c.rows);
}

test "chooseRows: within 2% of the best rate the cheaper verify wins" {
    var costs: Costs = @splat(20.0);
    costs[1] = 10.0;
    costs[2] = 12.0;
    costs[3] = 12.2;
    // The third row buys 1.5% over two rows: not worth verifying.
    try testing.expectEqual(@as(u32, 2), chooseRows(&[_]f32{ 0.5, 0.0958 }, &costs).rows);
    // At 15% it is.
    try testing.expectEqual(@as(u32, 3), chooseRows(&[_]f32{ 0.5, 0.5 }, &costs).rows);
}

// A drafted round is judged by `record(gain, wall)`: the plain-round ms its tokens would have cost, against
// the ms it took. Ten against ten is break-even.

test "PlainCost: a stall moves it little, a steady new speed is reached" {
    var c = PlainCost{};
    c.sample(400); // a compile stall, a foreign GPU job
    try testing.expect(c.ms > PRIOR_PLAIN_MS and c.ms < 18.5);
    var faster = PlainCost{};
    for (0..80) |_| faster.sample(14.0);
    try testing.expect(faster.ms < 14.5 and faster.ms >= 14.0);
    var slower = PlainCost{};
    for (0..80) |_| slower.sample(22.0);
    try testing.expect(slower.ms > 21.0 and slower.ms <= 22.0);
}

test "PlainCost: unseeded (DFlash) keeps the prior and walks from it, whatever the first samples read" {
    var c = PlainCost{};
    for (0..3) |_| c.sample(13.0);
    try testing.expect(c.ms > 16.5 and c.ms < PRIOR_PLAIN_MS);
    var slow = PlainCost{};
    for (0..3) |_| slow.sample(120.0);
    try testing.expect(slow.ms < 20.0);
    var ref = PlainCost{};
    var walked: f32 = PRIOR_PLAIN_MS;
    for ([_]f32{ 400, 13.0, 13.5, 14.0 }) |ms| {
        ref.sample(ms);
        walked += 0.1 * (std.math.clamp(ms, walked * 0.8, walked * 1.25) - walked);
        try approx(ref.ms, walked);
    }
}

test "PlainCost.seeded (DSpark): the first samples replace the prior, the fastest of them kept" {
    var c = PlainCost.seeded;
    c.sample(13.0);
    try approx(c.ms, 13.0);
    c.sample(19.0); // a slow tick among the seeds
    c.sample(12.2);
    try approx(c.ms, 12.2);
    c.sample(30.0); // seeded: back to the slow, bounded walk
    try testing.expect(c.ms > 12.2 and c.ms < 12.6);
    var stalled = PlainCost.seeded;
    for ([_]f32{ 400, 13.0, 13.5 }) |ms| stalled.sample(ms);
    try approx(stalled.ms, 13.0);
}

test "PlainCost.seeded (DSpark): a machine far slower than the prior is learned" {
    var c = PlainCost.seeded;
    for (0..80) |_| c.sample(120.0);
    try approx(c.ms, 120.0);
}

test "copyRowsFor: the rows chooseRows picks for a flat survival, t1 alone when the match has failed" {
    const c = CopyStats{};
    const costs = priorCosts(17.7);
    const p: [8]f32 = @splat(c.probability(20));
    try testing.expectEqual(chooseRows(&p, &costs).rows, copyRowsFor(&c, 20, 8, 17.7));
    try testing.expect(copyRowsFor(&c, 20, 8, 17.7) > 1);
    try testing.expectEqual(@as(u32, 1), copyRowsFor(&c, 20, 0, 17.7));
    var failing = CopyStats{};
    for (0..40) |_| failing.observe(20, 8, 0);
    try testing.expectEqual(@as(u32, 1), copyRowsFor(&failing, 20, 8, 17.7));
    try testing.expectEqual(copyRowsFor(&c, 20, MAX_DRAFTS, 17.7), copyRowsFor(&c, 20, 100, 17.7));
}

test "CopyStats: a strong match starts trusted, and misses teach it otherwise" {
    var c = CopyStats{};
    try testing.expect(c.probability(20) > c.probability(8));
    for (0..12) |_| c.observe(20, 14, 0);
    try testing.expect(c.probability(20) < 0.3);
    try approx(c.probability(8), 0.7); // the other class is untouched
    var d = CopyStats{};
    for (0..12) |_| d.observe(20, 14, 14);
    try testing.expect(d.probability(20) > 0.9);
}

test "Drafting: a losing draft owes plain rounds, doubling to a cap; a winning probe resets" {
    var d = Drafting{};
    try testing.expect(d.shouldDraft());
    d.record(7, 10); // loses: one plain round owed
    try testing.expect(!d.shouldDraft());
    try testing.expect(d.shouldDraft());
    d.record(7, 10); // loses again: two owed
    try testing.expect(!d.shouldDraft());
    try testing.expect(!d.shouldDraft());
    try testing.expect(d.shouldDraft());
    var guard: u32 = 0;
    // However long it loses, the wait stops growing at 32 plain rounds.
    while (guard < 12) : (guard += 1) {
        d.record(5, 10);
        var owed: u32 = 0;
        while (!d.shouldDraft()) owed += 1;
        try testing.expect(owed <= 32);
    }
    d.record(5, 10);
    var owed: u32 = 0;
    while (!d.shouldDraft()) owed += 1;
    try testing.expectEqual(@as(u32, 32), owed);
    // A probe that pays clears the debt.
    d.record(60, 10);
    try testing.expect(d.shouldDraft());
    try testing.expect(d.probes > 0 and d.skipped > 0);
}

test "Drafting.cap: however long the losses run, a capped backoff owes at most n plain rounds, and none at 0" {
    for ([_]u32{ 0, 1, 2, 32 }) |n| {
        var d = Drafting{};
        var longest: u32 = 0;
        for (0..12) |_| {
            d.record(5, 10);
            d.cap(n);
            var owed: u32 = 0;
            while (!d.shouldDraft()) owed += 1;
            longest = @max(longest, owed);
        }
        try testing.expectEqual(n, longest);
    }
    // A capped debt is still cleared by a probe that pays.
    var d = Drafting{};
    for (0..4) |_| d.record(5, 10);
    d.cap(2);
    d.record(300, 10);
    try testing.expect(d.shouldDraft());
}

test "LoneBlock: four short rounds in a row shorten the block, a round that verifies the whole short block restores it" {
    var b = LoneBlock{};
    // Prose-like: one or two drafts verified a round.
    for ([_]u32{ 1, 2, 0 }) |v| {
        b.next(3, v);
        try testing.expectEqual(@as(u32, 0), b.block);
    }
    // A deep round breaks the run.
    b.next(3, 4);
    for (0..3) |_| b.next(3, 2);
    try testing.expectEqual(@as(u32, 0), b.block);
    b.next(3, 1);
    try testing.expectEqual(@as(u32, 3), b.block);
    // Short rounds keep it short; a round that verifies all 3 goes back to the model's.
    b.next(3, 2);
    try testing.expectEqual(@as(u32, 3), b.block);
    b.next(3, 3);
    try testing.expectEqual(@as(u32, 0), b.block);
    // Code-like: deep rounds never shorten it.
    for (0..20) |k| b.next(3, @intCast(3 + k % 3));
    try testing.expectEqual(@as(u32, 0), b.block);
}

test "Drafting: a thin win with scattered misses keeps drafting, because the rounds are weighed by their time" {
    var d = Drafting{};
    // 1.6x on average, a quarter of the rounds below break-even: the mean of the ratios would dip under 1.
    const rounds = [_][2]f32{ .{ 70, 40 }, .{ 18, 40 }, .{ 70, 40 }, .{ 70, 40 }, .{ 18, 40 }, .{ 120, 45 }, .{ 18, 40 }, .{ 120, 45 }, .{ 70, 40 }, .{ 18, 40 }, .{ 70, 40 }, .{ 120, 45 } };
    for (rounds) |r| {
        try testing.expect(d.shouldDraft());
        d.record(r[0], r[1]);
    }
}

test "Drafting: one failed round among winners does not stop drafting" {
    var d = Drafting{};
    for (0..6) |_| {
        try testing.expect(d.shouldDraft());
        d.record(25, 10);
    }
    try testing.expect(d.shouldDraft());
    d.record(6, 10);
    try testing.expect(d.shouldDraft());
}

test "PositionStats: conditional acceptance counts only the positions a round reached" {
    var st = PositionStats{};
    st.record(7, 7); // every position reached and kept
    st.record(7, 2); // 0 and 1 kept, 2 rejected, 3.. never reached
    st.record(0, 0); // a plain round
    var buf: [128]u8 = undefined;
    try testing.expectEqualStrings("1.00/1.00/0.50/1.00/1.00/1.00/1.00", st.formatAcc(&buf));
    try testing.expectEqualStrings("1:1,8:2", st.formatRows(&buf));
}

test "PositionStats: the widest copied chain records without overflow" {
    var st = PositionStats{};
    st.record(15, 15);
    var buf: [128]u8 = undefined;
    try testing.expectEqualStrings("16:1", st.formatRows(&buf));
}

test "PositionStats: a position no round reached is not listed" {
    var st = PositionStats{};
    st.record(3, 0);
    var buf: [128]u8 = undefined;
    try testing.expectEqualStrings("0.00", st.formatAcc(&buf));
    st.record(5, 5);
    try testing.expectEqualStrings("0.50/1.00/1.00/1.00/1.00", st.formatAcc(&buf));
}

test "chooseGroupRows: rows go to the likeliest drafts across slots, none when the group's rows do not pay" {
    var cost: GroupCost = .{};
    const c2 = cost.costs(2);
    var drafts: [2]u32 = undefined;
    // A sure copy and an unsure stage draft: the sure slot takes the rows.
    const sure: [8]f32 = @splat(0.97);
    const weak = [_]f32{ 0.2, 0.2, 0.2, 0.2, 0.2 };
    _ = chooseGroupRows(&.{ &sure, &weak }, &c2, &drafts);
    try testing.expect(drafts[0] >= 6);
    try testing.expectEqual(@as(u32, 0), drafts[1]);
    // Neither pays: the group's plain step.
    const tokens = chooseGroupRows(&.{ &weak, &weak }, &c2, &drafts);
    try testing.expectEqual([2]u32{ 0, 0 }, drafts);
    try approx(tokens, 2);
    // Two sure slots share the row budget, the total never past it.
    const c4 = cost.costs(4);
    var d4: [4]u32 = undefined;
    _ = chooseGroupRows(&.{ &sure, &sure, &sure, &sure }, &c4, &d4);
    var total: u32 = 4;
    for (d4) |d| total += d;
    try testing.expect(total <= MAX_GROUP_ROWS);
    try testing.expect(@max(d4[0], d4[3]) - @min(d4[0], d4[3]) <= 1);
}

test "chooseGroupRows: a crowd of sure slots verifies drafts past one compiled stretch's 16 rows" {
    var cost: GroupCost = .{};
    const c16 = cost.costs(16);
    var drafts: [16]u32 = undefined;
    const sure: [5]f32 = @splat(0.97);
    var p: [16][]const f32 = undefined;
    for (&p) |*x| x.* = &sure;
    _ = chooseGroupRows(&p, &c16, &drafts);
    var total: u32 = 16;
    for (drafts) |d| total += d;
    try testing.expect(total > 16);
    try testing.expect(total <= MAX_GROUP_ROWS);
}

test "forcedGroupRows: 16 slots at depth K verify 16 (1 + K) rows, and a slot with fewer drafts verifies them all" {
    const five: [5]f32 = @splat(0.5);
    var p: [16][]const f32 = undefined;
    for (&p) |*x| x.* = &five;
    var drafts: [16]u32 = undefined;
    for ([_]u32{ 0, 1, 2, 3 }) |k| {
        try testing.expectEqual(@as(usize, 16 * (1 + k)), forcedGroupRows(&p, k, &drafts));
        for (drafts) |d| try testing.expectEqual(k, d);
    }
    try testing.expect(forcedGroupRows(&p, 3, &drafts) <= MAX_GROUP_ROWS);
    // A short draft (or none: a plain slot, a spent token budget) clamps the depth.
    p[0] = five[0..2];
    p[1] = &.{};
    try testing.expectEqual(@as(usize, 14 * 4 + 3 + 1), forcedGroupRows(&p, 3, &drafts));
    try testing.expectEqual(@as(u32, 2), drafts[0]);
    try testing.expectEqual(@as(u32, 0), drafts[1]);
    try testing.expectEqual(@as(usize, 16 + 5 * 14 + 2), forcedGroupRows(&p, 7, &drafts));
}

test "chooseGroupRows: a poisoned probability is no acceptance, and the cut stays a prefix of each slot's drafts" {
    var cost: GroupCost = .{};
    const c = cost.costs(1);
    var drafts: [1]u32 = undefined;
    _ = chooseGroupRows(&.{&[_]f32{ 0.99, std.math.nan(f32), 0.99, 0.99 }}, &c, &drafts);
    try testing.expect(drafts[0] <= 1);
}

test "Drafting: a stalled round is not what a round costs" {
    // A round that emits four tokens in the time of two plain steps.
    const gain: f32 = 4 * 17.7;
    var d: Drafting = .{};
    for (0..20) |_| {
        try testing.expect(d.shouldDraft());
        d.record(gain, 35);
    }
    // A kernel's first compile, a foreign GPU job: one round takes five seconds. Nothing is owed for it.
    d.record(gain, 5000);
    for (0..20) |_| {
        try testing.expect(d.shouldDraft());
        d.record(gain, 35);
    }
    // The first round of all stalls: a few plain rounds, then drafting again.
    var cold: Drafting = .{};
    cold.record(gain, 5000);
    var rounds: usize = 0;
    while (cold.skipped < 100 and rounds < 8) {
        if (cold.shouldDraft()) {
            cold.record(gain, 35);
            rounds += 1;
        }
    }
    try testing.expect(cold.skipped < 20);
    try testing.expect(cold.shouldDraft());
}

test "GroupCost: rows and states cost more, and a slower machine's rounds scale the prior within bounds" {
    var cost: GroupCost = .{};
    try testing.expect(cost.ms(2, 4) > cost.ms(2, 2) and cost.ms(3, 3) > cost.ms(2, 2));
    for (0..200) |_| cost.sample(2, 4, 2 * GroupCost.prior(2, 4));
    try testing.expectApproxEqAbs(@as(f32, 2), cost.scale, 0.05);
    cost.sample(2, 4, std.math.nan(f32));
    cost.sample(2, 4, 1e9);
    try testing.expect(cost.scale <= 2.5);
}

test "BucketCost: the pair's table, lines between knots, fewer slots cheaper, the draft by its slots" {
    const c: BucketCost = .{};
    for (BucketCost.ROWS, BucketCost.SEED) |r, ms| try testing.expectApproxEqAbs(ms, c.verifyMs(16, r), 1e-3);
    try testing.expectApproxEqAbs((BucketCost.SEED[2] + BucketCost.SEED[3]) / 2, c.verifyMs(16, 40), 1e-3);
    try testing.expect(c.verifyMs(16, 72) > c.verifyMs(16, 64));
    try testing.expect(c.verifyMs(8, 16) < c.verifyMs(16, 16));
    try testing.expectApproxEqAbs(BucketCost.SEED[0] - 1.8, c.verifyMs(16, 15), 1e-3);
    try testing.expectEqual(@as(f32, 0), c.draftMs(0));
    try testing.expectApproxEqAbs(@as(f32, 3.75 + 0.425 * 16), c.draftMs(16), 1e-3);
}

test "BucketCost: a knot runs on its measured rounds, its first one not taken, a stall bounded; untaught knots follow the nearest taught one" {
    var c: BucketCost = .{};
    const seed48 = BucketCost.SEED[3];
    // A new speed 30% below the seed is most of the way in within six rounds.
    var fresh: BucketCost = .{};
    for (0..6) |_| fresh.sample(16, 64, 0.7 * BucketCost.SEED[4]);
    try testing.expect(fresh.verifyMs(16, 64) < 0.8 * BucketCost.SEED[4]);
    // A knot's first round may carry a compile: not taken.
    c.sample(16, 48, 1e6);
    try testing.expectApproxEqAbs(seed48, c.verifyMs(16, 48), 1e-3);
    // A stall moves it an eighth at most, then a steady new speed is its running mean.
    c.sample(16, 48, 1e6);
    try testing.expect(c.verifyMs(16, 48) <= seed48 * 1.125 + 1e-3);
    for (0..60) |_| c.sample(16, 48, 80);
    try testing.expectApproxEqAbs(@as(f32, 80), c.verifyMs(16, 48), 0.5);
    // 64 and 32 have no rounds of their own: they move with 48, the nearest taught knot.
    try testing.expectApproxEqAbs(BucketCost.SEED[4] * 80 / seed48, c.verifyMs(16, 64), 0.5);
    try testing.expectApproxEqAbs(BucketCost.SEED[2] * 80 / seed48, c.verifyMs(16, 32), 0.5);
    // Once 16 has its own rounds, 24 follows it, the nearer.
    for (0..60) |_| c.sample(16, 16, 40);
    try testing.expectApproxEqAbs(@as(f32, 40), c.verifyMs(16, 16), 0.5);
    try testing.expectApproxEqAbs(BucketCost.SEED[1] * 40 / BucketCost.SEED[0], c.verifyMs(16, 24), 0.5);
    // 64's own rounds take over from 48's.
    for (0..60) |_| c.sample(16, 64, 150);
    try testing.expectApproxEqAbs(@as(f32, 150), c.verifyMs(16, 64), 0.5);
    try testing.expectApproxEqAbs(@as(f32, 80), c.verifyMs(16, 48), 0.5);
    c.sample(16, 64, std.math.nan(f32));
    try testing.expectApproxEqAbs(@as(f32, 150), c.verifyMs(16, 64), 0.5);
    // The draft runs on its rounds the same way.
    c.sampleDraft(16, 1e6);
    try testing.expectApproxEqAbs(@as(f32, 3.75 + 0.425 * 16), c.draftMs(16), 1e-3);
    for (0..60) |_| c.sampleDraft(16, 6.68);
    try testing.expectApproxEqAbs(@as(f32, 6.68), c.draftMs(16), 0.1);
}

/// Survivals `s[j]` = the product of `a[0..j + 1]`.
fn survivals(a: []const f32, out: []f32) []const f32 {
    var alive: f32 = 1;
    for (a, out[0..a.len]) |x, *o| {
        alive *= x;
        o.* = alive;
    }
    return out[0..a.len];
}

// Acceptance a place (P(draft j kept | the drafts before it were)), as deep as a bucketed slot verifies.
const CODE_LIKE = [BUCKET_DEPTH]f32{ 0.90, 0.87, 0.86 };
// Measured prose at 16 users: 1.59 / 1.88 / 2.02 tokens a user a round at forced depth 1 / 2 / 3.
const PROSE = [BUCKET_DEPTH]f32{ 0.59, 0.49, 0.48 };
const BORDERLINE = [BUCKET_DEPTH]f32{ 0.76, 0.65, 0.40 };
const ALL_STAGE: [16]bool = @splat(true);
// A slot's counts before its first round (`BucketCost.rates` never reads their prior).
const FRESH: spec_rounds.Acceptance = .{ .prior = 0 };

/// Slots 0..7 at `a`'s acceptance and 8..15 at `b`'s, planned on the seeded table.
fn planHalves(a: *const [BUCKET_DEPTH]f32, b: *const [BUCKET_DEPTH]f32, depth: *[16]u32) BucketPlan {
    const c: BucketCost = .{};
    var buf: [2][BUCKET_DEPTH]f32 = undefined;
    var s: [16][]const f32 = undefined;
    @memset(s[0..8], survivals(a, &buf[0]));
    @memset(s[8..], survivals(b, &buf[1]));
    return planBuckets(&s, &ALL_STAGE, &c, depth);
}

test "planBuckets: code-like acceptance (0.90 / 0.87 / 0.86) goes wide on the pair's table" {
    var depth: [16]u32 = undefined;
    const p = planHalves(&CODE_LIKE, &CODE_LIKE, &depth);
    // 64 rows at depth 3 pay within 2% of 48 at depth 2: the fewer rows.
    try testing.expectEqual(@as(u32, 48), p.rows);
    try testing.expectEqual(@as(u32, 16), p.staged);
    for (depth) |d| try testing.expectEqual(@as(u32, 2), d);
    const c: BucketCost = .{};
    try testing.expect(p.tokens / p.ms > (1 + WIDE_MARGIN) * 16 / c.verifyMs(16, 16));
}

test "planBuckets: measured prose acceptance stays at the plain step, no slot staged" {
    var depth: [16]u32 = undefined;
    const p = planHalves(&PROSE, &PROSE, &depth);
    try testing.expectEqual(@as(u32, 16), p.rows);
    try testing.expectEqual(@as(u32, 0), p.staged);
    try approx(p.tokens, 16);
    for (depth) |d| try testing.expectEqual(@as(u32, 0), d);
}

test "planBuckets: a mixed batch splits, prose slots plain and borderline ones shallow beside code-like slots" {
    var depth: [16]u32 = undefined;
    const p = planHalves(&CODE_LIKE, &PROSE, &depth);
    try testing.expectEqual(@as(u32, 32), p.rows);
    for (depth[0..8]) |d| try testing.expectEqual(@as(u32, 2), d);
    for (depth[8..]) |d| try testing.expectEqual(@as(u32, 0), d);
    const q = planHalves(&CODE_LIKE, &BORDERLINE, &depth);
    try testing.expectEqual(@as(u32, 48), q.rows);
    for (depth[0..8]) |d| try testing.expectEqual(@as(u32, 3), d);
    for (depth[8..]) |d| try testing.expectEqual(@as(u32, 1), d);
}

test "planBuckets: a round that drafts must beat the plain step by the margin" {
    const c: BucketCost = .{};
    const plain = 16 / c.verifyMs(16, 16);
    var depth: [16]u32 = undefined;
    // Two places at s and s^2, the best at 48 rows: 4% and 6.8% over the plain step.
    for ([_]f32{ 0.72, 0.745 }, [_]u32{ 16, 48 }) |a, want| {
        var buf: [2]f32 = undefined;
        var s: [16][]const f32 = @splat(survivals(&.{ a, a }, &buf));
        const wide = 16 * (1 + a + a * a) / (c.verifyMs(16, 48) + c.draftMs(16));
        try testing.expectEqual(want == 48, wide > (1 + WIDE_MARGIN) * plain);
        try testing.expect(wide > plain);
        try testing.expectEqual(want, planBuckets(&s, &ALL_STAGE, &c, &depth).rows);
    }
}

test "BucketCost.rates: a slot's own rounds teach it its acceptance a place, and unstaged it fades to the model's" {
    var c: BucketCost = .{};
    var slot = FRESH;
    var p: [3]f32 = undefined;
    // A cold model prices a fresh slot at the seed.
    c.rates(&slot, &p);
    for (p) |x| try approx(x, BucketCost.ACCEPT_SEED);
    // It always keeps its first draft and never its second; its third is never tested.
    for (0..60) |_| c.learn(&slot, 3, 1);
    c.rates(&slot, &p);
    try testing.expect(p[0] > 0.97 and p[1] < 0.05);
    try approx(p[2], BucketCost.ACCEPT_SEED);
    // Unstaged, its record fades and the model's rate (here its own rounds) takes over.
    var model = FRESH;
    var m: [3]f32 = undefined;
    c.rates(&model, &m);
    for (0..80) |_| slot.idle();
    c.rates(&slot, &p);
    for (p, m) |x, y| try testing.expectApproxEqAbs(y, x, 1e-3);
    // Rounds in which no slot drafts walk the model's back to the seed.
    for (0..2000) |_| c.quiet();
    c.rates(&model, &m);
    for (m) |x| try testing.expectApproxEqAbs(BucketCost.ACCEPT_SEED, x, 1e-3);
}

/// What `groupRounds` saw: the rounds that drafted, and each slot's staged rounds and verified drafts.
const Tally = struct { drafted: u32 = 0, staged: [16]u32 = @splat(0), verified: [16]u32 = @splat(0) };

/// `rounds` group rounds of 16 slots on the seeded table, slot k keeping each draft at `keep[k]` a place (a seeded
/// draw), its counts learning from its verified drafts and fading while unstaged.
fn groupRounds(keep: *const [16][BUCKET_DEPTH]f32, rounds: usize) Tally {
    var c: BucketCost = .{};
    var acc: [16]spec_rounds.Acceptance = @splat(FRESH);
    var prng = std.Random.DefaultPrng.init(7);
    const rnd = prng.random();
    var t: Tally = .{};
    for (0..rounds) |_| {
        var rate: [16][BUCKET_DEPTH]f32 = undefined;
        var buf: [16][BUCKET_DEPTH]f32 = undefined;
        var s: [16][]const f32 = undefined;
        for (&rate, &buf, &s, &acc) |*r, *b, *x, *a| {
            c.rates(a, r);
            x.* = survivals(r, b);
        }
        var depth: [16]u32 = undefined;
        const p = planBuckets(&s, &ALL_STAGE, &c, &depth);
        if (p.staged == 0) c.quiet() else t.drafted += 1;
        for (depth, &acc, keep, &t.staged, &t.verified) |d, *a, k, *st, *v| {
            if (d == 0) {
                a.idle();
                continue;
            }
            var kept: u32 = 0;
            while (kept < d and rnd.float(f32) < k[kept]) kept += 1;
            c.learn(a, d, kept);
            st.* += 1;
            v.* += d;
        }
    }
    return t;
}

test "BucketCost: over a group's rounds a prose crowd stays plain after its first rounds, a code crowd drafts every round, a mixed one splits" {
    const prose = groupRounds(&@as([16][BUCKET_DEPTH]f32, @splat(PROSE)), 400);
    // The cold model's first rounds measure the crowd; then it probes again only rarely.
    try testing.expect(prose.drafted >= 1 and prose.drafted <= 16);
    const code = groupRounds(&@as([16][BUCKET_DEPTH]f32, @splat(CODE_LIKE)), 150);
    try testing.expectEqual(@as(u32, 150), code.drafted);
    for (code.staged) |st| try testing.expectEqual(@as(u32, 150), st);
    var total: u32 = 0;
    for (code.verified) |v| total += v;
    // Every round at 48 rows, two drafts a slot.
    try testing.expectEqual(@as(u32, 32 * 150), total);
    var keep: [16][BUCKET_DEPTH]f32 = @splat(CODE_LIKE);
    for (keep[8..]) |*x| x.* = PROSE;
    const mixed = groupRounds(&keep, 200);
    try testing.expectEqual(@as(u32, 200), mixed.drafted);
    const least_code = std.mem.min(u32, mixed.verified[0..8]);
    const most_prose = std.mem.max(u32, mixed.verified[8..]);
    try testing.expect(most_prose > 0 and least_code > 2 * most_prose);
}

test "SoloCost: the pair's single-user line, in ms whatever the plain step reads" {
    const c: SoloCost = .{};
    try approx(c.verifyMs(1), 13.0);
    try approx(c.verifyMs(6), 13.0 + 5 * 2.45);
    try approx(c.verifyMs(16), 13.0 + 15 * 2.45);
    try approx(c.draftMs(), 3.4);
    const k = c.costs();
    for (1..MAX_ROWS) |r| try testing.expect(k[r + 1] > k[r]);
}

test "SoloCost: a row count's first round is not taken, then its mean; one with few rounds is priced from the line through the others" {
    var c: SoloCost = .{};
    // A first round at 3 rows may carry a compile.
    c.sample(3, 1e6);
    try approx(c.verifyMs(3), 13.0 + 2 * 2.45);
    // Rows 2-4 run at 16 + 3 ms a row: steeper and dearer than the seed.
    for (0..40) |_| for ([_]usize{ 2, 3, 4 }) |r| c.sample(r, 16 + 3 * @as(f32, @floatFromInt(r - 1)));
    // Measured row counts sit at their means, a little toward the line.
    for ([_]usize{ 2, 3, 4 }) |r| try testing.expectApproxEqAbs(16 + 3 * @as(f32, @floatFromInt(r - 1)), c.verifyMs(r), 0.6);
    // Rows 6 and 12 never ran: priced from the line, between the seed's 25.25 and the measured rows' 31 at row 6.
    try testing.expect(c.verifyMs(6) > 13.0 + 5 * 2.45 + 2 and c.verifyMs(6) < 31.5);
    try testing.expect(c.verifyMs(12) > c.verifyMs(6) + 14);
    // A stall moves a measured row count a quarter at most; a nan and a row count past the table are not taken.
    const before = c.verifyMs(3);
    c.sample(3, 1e6);
    try testing.expect(c.verifyMs(3) < 1.25 * before);
    c.sample(3, std.math.nan(f32));
    c.sample(MAX_ROWS + 1, 5);
    c.sampleDraft(1e6);
    try approx(c.draftMs(), 3.4);
    for (0..60) |_| c.sampleDraft(5.0);
    try testing.expectApproxEqAbs(@as(f32, 5.0), c.draftMs(), 0.05);
}

test "SoloCost: noisy rounds that run cheaper deeper never price a long copy below the rows measured" {
    var c: SoloCost = .{};
    for (0..60) |_| {
        c.sample(2, 30);
        c.sample(5, 10);
    }
    try testing.expect(c.verifyMs(16) >= c.verifyMs(5));
    try testing.expect(c.verifyMs(16) > 0);
}

test "RoundRate: the plain step's rate before any round, then the drafted rounds' tokens a ms, weighed by their time" {
    var r: RoundRate = .{};
    try approx(r.rate(13.0), 1.0 / 13.0);
    for (0..100) |_| {
        r.add(4, 25);
        r.add(1, 15);
    }
    try testing.expectApproxEqAbs(@as(f32, 5.0 / 40.0), r.rate(13.0), 3e-3);
    r.add(3, std.math.nan(f32));
    r.add(3, 0);
    try testing.expectApproxEqAbs(@as(f32, 5.0 / 40.0), r.rate(13.0), 3e-3);
}

test "chooseRows on the pair's solo costs verifies a first draft kept above ~19%, where the GLM ladder asks 44%" {
    const c: SoloCost = .{};
    const solo = c.costs();
    const glm = priorCosts(13.0);
    try testing.expectEqual(@as(u32, 2), chooseRows(&.{0.3}, &solo).rows);
    try testing.expectEqual(@as(u32, 1), chooseRows(&.{0.3}, &glm).rows);
    try testing.expectEqual(@as(u32, 1), chooseRows(&.{0.15}, &solo).rows);
    try testing.expectEqual(@as(u32, 2), chooseRows(&.{0.5}, &glm).rows);
}

test "chooseRowsAt: a row is bought when its expected tokens beat its verify time at the request's rate; a round's own rate stops short" {
    const c: SoloCost = .{};
    const k = c.costs();
    // Five drafts each kept at 0.8: the fifth survives at 0.33, over 2.45 ms x 0.12 tokens a ms = 0.29.
    const p: [5]f32 = @splat(0.8);
    try testing.expectEqual(@as(u32, 6), chooseRowsAt(&p, &k, 0.12).rows);
    // At its own tokens a ms, with the 2% tie to the fewer rows, the round stops at 4.
    try testing.expectEqual(@as(u32, 4), chooseRows(&p, &k).rows);
    // A request that earns more asks more of a row.
    try testing.expectEqual(@as(u32, 5), chooseRowsAt(&p, &k, 0.15).rows);
    try testing.expectEqual(@as(u32, 1), chooseRowsAt(&.{ 0.1, 0.9 }, &k, 0.077).rows);
    const nan = [_]f32{ 0.9, std.math.nan(f32), 0.9 };
    try testing.expectEqual(@as(u32, 2), chooseRowsAt(&nan, &k, 0.1).rows);
}

/// A lone request on a tensor pair (xi's measured single-user costs: verify 13.0 / 15.3 / 17.8 / 19.9 / 23.3 / 25.1 ms
/// at 1-6 rows, draft 3.4 ms, plain step 13.0 ms): draft j is kept at `q`, drawn each round from Beta(mean[j] conc,
/// (1 - mean[j]) conc). The chooser sees `q * bias` (a head the calibration has not caught up with when below 1), and
/// with `floor` the request's measured acceptance by place. `solo`: rows on the solo table at the request's rate, else on
/// the GLM ladder at the round's own rate.
/// `bins`: the chooser reads `q * bias` through the request's confidence bins (`Calibration`), which learn from the
/// drafts it verifies; `prior_floor`: the measured acceptance then floors a bin's prior (`dsv41-solo-prior-floor`).
const Lone = struct { mean: [5]f32, conc: f32 = 4, solo: bool = true, bias: f32 = 1, floor: bool = true, bins: bool = false, prior_floor: bool = false };

/// `lone`'s ticks until it emits `want` tokens: tokens a ms, and the rows' histogram.
fn loneTicks(lone: Lone, want: u32, seed: u64, hist: *[7]u32) f32 {
    const plain: f32 = 13.0;
    const verify = [_]f32{ 0, 13.0, 15.3, 17.8, 19.9, 23.3, 25.1 };
    var cost: SoloCost = .{};
    var rate: RoundRate = .{};
    var acc: spec_rounds.Acceptance = .{ .prior = 0 };
    var back: Drafting = .{};
    var calib: Calibration = .{ .head = true };
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    var ms: f32 = 0;
    var tokens: u32 = 0;
    hist.* = @splat(0);
    while (tokens < want) {
        if (!back.shouldDraft()) {
            ms += plain;
            tokens += 1;
            continue;
        }
        var q: [5]f32 = undefined;
        var p: [5]f32 = undefined;
        var measured: [5]f32 = undefined;
        measuredPlaces(&acc, &measured);
        for (&q, &p, lone.mean, measured) |*x, *y, m, a| {
            x.* = betaDraw(rnd, m * lone.conc, (1 - m) * lone.conc);
            const read = @min(x.* * lone.bias, 1);
            const est = if (!lone.bins) read else if (lone.prior_floor) calib.probabilityAbove(read, a) else calib.probability(read);
            y.* = if (lone.floor and !lone.prior_floor) @max(est, a) else est;
        }
        const choice = if (lone.solo) chooseRowsAt(&p, &cost.costs(), rate.rate(plain)) else chooseRows(&p, &priorCosts(plain));
        const rows = choice.rows;
        hist[rows] += 1;
        var kept: u32 = 0;
        while (kept + 1 < rows and rnd.float(f32) < q[kept]) kept += 1;
        const took = 3.4 + verify[rows];
        ms += took;
        tokens += kept + 1;
        acc.observe(rows - 1, kept);
        for (q[0 .. rows - 1], 0..) |x, k| {
            if (k > kept) break;
            calib.observe(@min(x * lone.bias, 1), k < kept);
        }
        if (lone.solo) {
            cost.sample(rows, verify[rows]);
            cost.sampleDraft(3.4);
            rate.add(@floatFromInt(kept + 1), took);
            back.record(choice.tokens * @min(plain, cost.verifyMs(1)), cost.draftMs() + cost.verifyMs(rows));
        } else back.record(@as(f32, @floatFromInt(kept + 1)) * plain, took);
    }
    return @as(f32, @floatFromInt(tokens)) / ms;
}

/// Mean tokens a ms of `lone` over four seeds, and the share of its rounds at `rows` rows or more.
fn loneMean(lone: Lone, rows: usize) struct { rate: f32, deep: f32 } {
    var sum: f32 = 0;
    var deep: u32 = 0;
    var all: u32 = 0;
    for (0..4) |seed| {
        var h: [7]u32 = undefined;
        sum += loneTicks(lone, 2048, seed, &h);
        for (h, 0..) |n, r| {
            all += n;
            if (r >= rows) deep += n;
        }
    }
    return .{ .rate = sum / 4, .deep = @as(f32, @floatFromInt(deep)) / @as(f32, @floatFromInt(all)) };
}

/// A Beta(a, b) draw, as the ratio of two Gamma draws (Marsaglia-Tsang, boosted below a shape of 1).
fn betaDraw(rnd: std.Random, a: f32, b: f32) f32 {
    const x = gammaDraw(rnd, a);
    return x / (x + gammaDraw(rnd, b));
}

fn gammaDraw(rnd: std.Random, shape: f32) f32 {
    if (shape < 1) return gammaDraw(rnd, shape + 1) * std.math.pow(f32, rnd.float(f32), 1 / shape);
    const d = shape - 1.0 / 3.0;
    const c = 1 / @sqrt(9 * d);
    while (true) {
        const z = rnd.floatNorm(f32);
        const v = std.math.pow(f32, 1 + c * z, 3);
        if (v <= 0) continue;
        if (@log(rnd.float(f32)) < 0.5 * z * z + d - d * v + d * @log(v)) return d * v;
    }
}

// Each place's mean acceptance, as the forced-depth single-user rounds kept them on the pair (window xi, K5 code).
const CODE_PLACES = [5]f32{ 0.84, 0.84, 0.84, 0.84, 0.84 };
const PROSE_PLACES = [5]f32{ 0.61, 0.41, 0.38, 0.29, 0.15 };

test "SoloCost: a lone request at the pair's measured costs: code verifies deep, prose one or two drafts, and both beat the GLM ladder" {
    const plain: f32 = 1.0 / 13.0;
    const code = loneMean(.{ .mean = CODE_PLACES }, 5);
    const code_glm = loneMean(.{ .mean = CODE_PLACES, .solo = false, .floor = false }, 5);
    try testing.expect(code.rate >= code_glm.rate and code.rate > 1.8 * plain);
    try testing.expect(code.deep > 0.9);
    const prose = loneMean(.{ .mean = PROSE_PLACES }, 5);
    const prose_glm = loneMean(.{ .mean = PROSE_PLACES, .solo = false, .floor = false }, 5);
    try testing.expect(prose.rate > prose_glm.rate and prose.rate > 1.08 * plain);
    try testing.expect(prose.deep < 0.05);
    // Drafts that are mostly wrong go plain: the rounds cost more than they earn.
    var h: [7]u32 = undefined;
    try testing.expect(loneTicks(.{ .mean = @splat(0.1) }, 2048, 9, &h) > 0.95 * plain);
}

test "measuredPlaces: a head the calibration under-rates still verifies code deep on the request's measured places, at a small cost when it is right" {
    var acc: spec_rounds.Acceptance = .{ .prior = 0 };
    var m: [3]f32 = undefined;
    measuredPlaces(&acc, &m);
    try testing.expectEqual([3]f32{ 0, 0, 0 }, m);
    // Two rounds are no measure yet.
    acc.observe(3, 3);
    acc.observe(3, 3);
    measuredPlaces(&acc, &m);
    try testing.expectEqual([3]f32{ 0, 0, 0 }, m);
    acc = .{ .prior = 0 };
    for (0..10) |_| acc.observe(2, 1);
    measuredPlaces(&acc, &m);
    try approx(m[0], 1);
    try approx(m[1], 0);
    try testing.expectEqual(@as(f32, 0), m[2]);
    // The head reads code drafts at 80% of their acceptance.
    const under = loneMean(.{ .mean = CODE_PLACES, .bias = 0.8, .floor = false }, 5);
    const floored = loneMean(.{ .mean = CODE_PLACES, .bias = 0.8 }, 5);
    try testing.expect(floored.rate > 1.02 * under.rate and floored.deep > under.deep);
    // A head that is right loses little to the floor.
    const right = loneMean(.{ .mean = CODE_PLACES, .floor = false }, 5);
    const right_floored = loneMean(.{ .mean = CODE_PLACES }, 5);
    try testing.expect(right_floored.rate > 0.97 * right.rate);
}

test "probabilityAbove in a lone request: where rounds differ the head's ranking picks the rows, past the floored estimate and the GLM ladder; prose keeps its gain" {
    // Code whose rounds differ (acceptance spread wide around each place's mean), read through the confidence bins.
    const spread: Lone = .{ .mean = .{ 0.84, 0.73, 0.66, 0.82, 0.66 }, .conc = 1, .bins = true };
    var prior = spread;
    prior.prior_floor = true;
    var glm = spread;
    glm.solo = false;
    glm.floor = false;
    const p = loneMean(prior, 6);
    const floored = loneMean(spread, 6);
    // The floored estimate verifies the whole block nearly every round; the floored prior only where it pays.
    try testing.expect(floored.deep > 0.9 and p.deep < 0.6);
    try testing.expect(p.rate > 1.05 * floored.rate and p.rate > 1.02 * loneMean(glm, 6).rate);
    // Prose: as the floored estimate within 2%, and past the GLM ladder.
    const prose: Lone = .{ .mean = PROSE_PLACES, .bins = true };
    var prose_prior = prose;
    prose_prior.prior_floor = true;
    var prose_glm = prose;
    prose_glm.solo = false;
    prose_glm.floor = false;
    const pp = loneMean(prose_prior, 5).rate;
    try testing.expect(pp > 0.98 * loneMean(prose, 5).rate and pp > 1.04 * loneMean(prose_glm, 5).rate);
}

test "Drafting.groupStages: a forced depth decides over the buckets and the backoff, and buckets never ask the backoff" {
    var owing: Drafting = .{};
    owing.record(1, 10);
    try testing.expect(owing.owed > 0);
    try testing.expect(owing.groupStages(3, false));
    try testing.expect(!owing.groupStages(0, true));
    const owed = owing.owed;
    try testing.expect(owing.groupStages(null, true));
    try testing.expectEqual(owed, owing.owed);
    try testing.expect(!owing.groupStages(null, false));
    try testing.expectEqual(owed - 1, owing.owed);
}

test "planBuckets: a slot whose rows in the bucket are worth less than its own draft is not staged" {
    const c: BucketCost = .{};
    const sure = [_]f32{ 0.97, 0.95, 0.93 };
    const weak = [_]f32{0.1};
    var s: [16][]const f32 = undefined;
    for (s[0..10]) |*x| x.* = &sure;
    for (s[10..]) |*x| x.* = &weak;
    const stages: [16]bool = @splat(true);
    var depth: [16]u32 = undefined;
    const p = planBuckets(&s, &stages, &c, &depth);
    try testing.expectEqual(@as(u32, 48), p.bucket);
    try testing.expectEqual(@as(u32, 10), p.staged);
    for (depth[0..10]) |d| try testing.expectEqual(@as(u32, 3), d);
    for (depth[10..]) |d| try testing.expectEqual(@as(u32, 0), d);
    // A copy's rows take no draft: the same weak survival rides the bucket's two spare rows.
    var copies: [16]bool = @splat(true);
    for (copies[10..]) |*x| x.* = false;
    _ = planBuckets(&s, &copies, &c, &depth);
    for (depth[10..12]) |d| try testing.expectEqual(@as(u32, 1), d);
    for (depth[12..]) |d| try testing.expectEqual(@as(u32, 0), d);
}

test "planBuckets: a stage slot verifies at most BUCKET_DEPTH drafts, a copy deeper" {
    const c: BucketCost = .{};
    const sure = [_]f32{ 0.97, 0.94, 0.91, 0.88, 0.85 };
    var s: [8][]const f32 = @splat(&sure);
    var depth: [8]u32 = undefined;
    _ = planBuckets(&s, &@as([8]bool, @splat(true)), &c, &depth);
    for (depth) |d| try testing.expectEqual(@as(u32, BUCKET_DEPTH), d);
    _ = planBuckets(&s, &@as([8]bool, @splat(false)), &c, &depth);
    for (depth) |d| try testing.expectEqual(@as(u32, 5), d);
}

test "planBuckets: few slots take rows one at a time within 16, a poisoned survival is none, and no drafts is the plain step" {
    const c: BucketCost = .{};
    const a = [_]f32{ 0.9, 0.8, 0.1 };
    const b = [_]f32{ std.math.nan(f32), 0.9 };
    const s = [_][]const f32{ &a, &b };
    var depth: [2]u32 = undefined;
    const p = planBuckets(&s, &.{ true, true }, &c, &depth);
    try testing.expect(p.rows <= 16);
    try testing.expectEqual(@as(u32, 2), depth[0]);
    try testing.expectEqual(@as(u32, 0), depth[1]);
    const none = [_][]const f32{ &.{}, &.{} };
    const q = planBuckets(&none, &.{ true, true }, &c, &depth);
    try testing.expectEqual(@as(u32, 2), q.rows);
    try testing.expectEqual(@as(u32, 0), q.staged);
}

test "MeasuredLine: an index's own mean leads once measured, the rest priced from the line through the measured ones" {
    var l: MeasuredLine(8) = .{ .a = 10, .b = 1, .seed_at = .{ 0, 7 } };
    try approx(l.at(0), 10);
    try approx(l.at(7), 17);
    // A first round is not taken: it may carry a kernel's first compile.
    l.sample(3, 500);
    try approx(l.at(3), 13);
    for (0..40) |_| {
        l.sample(3, 20);
        l.sample(6, 26);
    }
    // Each near its own mean (from 13 and 16 seeded), the line through both and the seeds pulling it under 1 ms.
    try testing.expect(@abs(l.at(3) - 20) < 1 and @abs(l.at(6) - 26) < 1);
    // Unmeasured indices follow the line through the measured ones, never falling.
    try testing.expect(l.at(4) > l.at(3) and l.at(5) < l.at(6));
    var out: [8]f32 = undefined;
    l.all(&out);
    for (out[1..], out[0..7]) |hi, lo| try testing.expect(hi >= lo);
    try approx(out[3], l.at(3));
    // Past the table or a bad time is not taken.
    l.sample(8, 1);
    l.sample(2, std.math.nan(f32));
    l.sample(2, -1);
    try approx(out[2], l.at(2));
}

test "GroupMeasured: seeded at the pair's 16-user rounds" {
    const gm: GroupMeasured = .{};
    try testing.expect(@abs(gm.plainMs(16) - 49.5) < 0.5);
    try approx(gm.extraMs(0), 0);
    try testing.expect(@abs(gm.extraMs(1) - 3.6) < 0.05);
    try testing.expect(@abs(gm.extraMs(32) - 45.4) < 0.3);
    try testing.expect(@abs(gm.rowSlope(32) - 1.35) < 0.02);
    try testing.expect(@abs(gm.draftMs(16, 3) - 9.2) < 0.3);
    try testing.expect(@abs(gm.draftMs(16, 5) - 11.2) < 0.3);
    try testing.expect(@abs(gm.draftMs(1, 5) - 3.6) < 0.3);
    try approx(gm.draftMs(0, 3), 0);
    try testing.expect(@abs(gm.rateAt(16) - 16 / gm.plainMs(16)) < 1e-4);
}

test "GroupMeasured: the table converges on another machine's round times, a stall and a first round not taken" {
    // Truth: a plain step 20 + 2 ms a slot, draft rows 6 ms for the first and 0.9 ms each after, a block-3 draft 2 + 0.6
    // ms a staged slot; each time within 5%.
    var gm: GroupMeasured = .{};
    var prng = std.Random.DefaultPrng.init(7);
    const rnd = prng.random();
    const Shape = struct { slots: usize, x: usize };
    const shapes = [_]Shape{ .{ .slots = 16, .x = 0 }, .{ .slots = 16, .x = 32 }, .{ .slots = 16, .x = 8 }, .{ .slots = 12, .x = 0 }, .{ .slots = 16, .x = 32 } };
    // A kernel's first compile at 48 rows.
    _ = gm.learn(.{ .slots = 16, .staged = 16, .block = 3, .rows = 48, .drafted = 32, .kept = 40, .gained = 24, .verify_ms = 500, .draft_ms = 80, .round_ms = 600 });
    for (0..400) |i| {
        const s = shapes[i % shapes.len];
        const noise = 1 + 0.1 * (rnd.float(f32) - 0.5);
        const plain = 20 + 2 * @as(f32, @floatFromInt(s.slots));
        const extra: f32 = if (s.x == 0) 0 else 6 + 0.9 * @as(f32, @floatFromInt(s.x - 1));
        const staged: usize = if (s.x == 0) 0 else 16;
        const draft: f32 = if (staged == 0) 0 else (2 + 0.6 * 16) * noise;
        const verify = (plain + extra) * noise;
        _ = gm.learn(.{ .slots = s.slots, .staged = staged, .block = 3, .rows = s.slots + s.x, .drafted = s.x, .kept = s.slots + s.x / 2, .gained = s.x / 2, .verify_ms = verify, .draft_ms = draft, .round_ms = verify + draft });
    }
    const near = struct {
        fn f(got: f32, want: f32, tol: f32) !void {
            try testing.expect(@abs(got - want) <= tol * want);
        }
    }.f;
    try near(gm.plainMs(16), 52, 0.03);
    try near(gm.plainMs(12), 44, 0.04);
    try near(gm.extraMs(32), 33.9, 0.04);
    try near(gm.extraMs(8), 12.3, 0.06);
    try near(gm.draftMs(16, 3), 11.6, 0.04);
    // An unmeasured count of rows is priced from the line through the measured ones.
    try near(gm.extraMs(20), 23.1, 0.1);
    try testing.expect(gm.rowSlope(32) < 1.2);
    // Another block starts its draft line over from its seed.
    gm.sampleDraft(16, 5, 11.2);
    try testing.expect(@abs(gm.draftMs(16, 5) - 11.2) < 0.3);
}

test "GroupMeasured.learn: the window's sums every LOG_ROUNDS rounds, then another" {
    var gm: GroupMeasured = .{};
    const r: GroupMeasured.Round = .{ .slots = 16, .staged = 0, .block = 3, .rows = 16, .kept = 16, .held = true, .verify_ms = 49.5, .round_ms = 50 };
    for (0..GroupMeasured.LOG_ROUNDS - 1) |_| try testing.expect(gm.learn(r) == null);
    const w = gm.learn(r).?;
    try testing.expectEqual(GroupMeasured.LOG_ROUNDS, w.rounds);
    try testing.expectEqual(GroupMeasured.LOG_ROUNDS, w.held);
    try approx(w.rows / @as(f32, @floatFromInt(w.rounds)), 16);
    try testing.expect(gm.learn(r) == null);
}

/// 16 slots whose drafts all read `p` at place 0 and `then` past it.
fn crowd(p: f32, then: f32) [16][3]f32 {
    return @splat(.{ p, then, then });
}

fn slices(c: *const [16][3]f32) [16][]const f32 {
    var out: [16][]const f32 = undefined;
    for (&out, c) |*o, *x| o.* = x;
    return out;
}

fn draftsOf(d: []const u32) u32 {
    var sum: u32 = 0;
    for (d) |x| sum += x;
    return sum;
}

test "GroupCost: fitted on the pair's plain 16-user rounds a row costs ~2.5 ms, drafts at 78% are never verified and at 86% one, the 2% tie taking the rest; the measured table verifies all 16 at 78%" {
    var cost: GroupCost = .{};
    for (0..100) |_| cost.sample(16, 16, 49.5);
    try testing.expect(@abs(cost.rowMs() - 2.54) < 0.05);
    var drafts: [16]u32 = undefined;
    const costs = cost.costs(16);
    const weak = crowd(0.78, 0.5);
    _ = chooseGroupRows(&slices(&weak), &costs, &drafts);
    try testing.expectEqual(@as(u32, 0), draftsOf(&drafts));
    // Each row at 86% lifts the round's tokens a ms by a fraction of a percent: the tie to fewer rows stops at one.
    const sure = crowd(0.86, 0.5);
    _ = chooseGroupRows(&slices(&sure), &costs, &drafts);
    try testing.expectEqual(@as(u32, 1), draftsOf(&drafts));
    const surer = crowd(0.95, 0.5);
    _ = chooseGroupRows(&slices(&surer), &costs, &drafts);
    try testing.expect(draftsOf(&drafts) < 16);
    // The measured table: 3.6 ms for the first row, 1.35 ms each after, at the plain step's rate.
    const gm: GroupMeasured = .{};
    var extra: [GroupMeasured.EXTRA + 1]f32 = undefined;
    gm.extraCosts(&extra);
    _ = chooseGroupRowsAt(&slices(&weak), &extra, gm.rateAt(16), &drafts);
    try testing.expectEqual(@as(u32, 16), draftsOf(&drafts));
}

test "chooseGroupRowsAt: code drafts go wide, prose stays plain, a mixed crowd drafts its code slots, a lone draft never pays the first row" {
    const gm: GroupMeasured = .{};
    var extra: [GroupMeasured.EXTRA + 1]f32 = undefined;
    gm.extraCosts(&extra);
    const rate = gm.rateAt(16);
    var drafts: [16]u32 = undefined;
    const code: [16][3]f32 = @splat(.{ CODE_PLACES[0], CODE_PLACES[1], CODE_PLACES[2] });
    _ = chooseGroupRowsAt(&slices(&code), &extra, rate, &drafts);
    try testing.expect(draftsOf(&drafts) >= 40);
    const prose: [16][3]f32 = @splat(.{ 0.4, 0.3, 0.2 });
    const tokens = chooseGroupRowsAt(&slices(&prose), &extra, rate, &drafts);
    try testing.expectEqual(@as(u32, 0), draftsOf(&drafts));
    try approx(tokens, 16);
    var mixed = code;
    for (mixed[8..]) |*m| m.* = .{ 0.4, 0.3, 0.2 };
    _ = chooseGroupRowsAt(&slices(&mixed), &extra, rate, &drafts);
    try testing.expect(draftsOf(drafts[0..8]) >= 16);
    try testing.expectEqual(@as(u32, 0), draftsOf(drafts[8..]));
    // One sure slot among plain ones: its first row's 3.6 ms is more than a token at the group's rate.
    var lone = prose;
    lone[0] = .{ 0.97, 0.3, 0.2 };
    _ = chooseGroupRowsAt(&slices(&lone), &extra, rate, &drafts);
    try testing.expectEqual(@as(u32, 0), draftsOf(&drafts));
    // A poisoned acceptance is none, and a group that earns more asks more of a row.
    const nan: [16][3]f32 = @splat(.{ std.math.nan(f32), 0.9, 0.9 });
    _ = chooseGroupRowsAt(&slices(&nan), &extra, rate, &drafts);
    try testing.expectEqual(@as(u32, 0), draftsOf(&drafts));
    _ = chooseGroupRowsAt(&slices(&code), &extra, 2 * rate, &drafts);
    try testing.expect(draftsOf(&drafts) < 40);
}

test "expectedTokens: each draft counts as far as the ones before it survive; a poisoned acceptance is none, one past certainty one" {
    try approx(expectedTokens(&.{ 0.5, 0.5 }), 0.75);
    try approx(expectedTokens(&.{}), 0);
    try approx(expectedTokens(&.{ std.math.nan(f32), 0.9 }), 0);
    try approx(expectedTokens(&.{ 3, 3 }), 2);
    try approx(expectedTokens(&.{ -1, 0.9 }), 0);
}

test "Drafting.charge: a first drafted round that earned nothing is a loss, where record's stall cap counts it a win" {
    var charged: Drafting = .{};
    charged.charge(0, 0.6);
    try testing.expect(!charged.shouldDraft());
    var recorded: Drafting = .{};
    recorded.record(0, 0.6);
    try testing.expect(recorded.shouldDraft());
}

test "GroupMeasured: a slot is charged what it adds to a drafting group, the group what drafting at all cost" {
    var gm: GroupMeasured = .{};
    const r: GroupMeasured.Round = .{ .slots = 16, .staged = 16, .block = 3, .rows = 48, .drafted = 32, .kept = 40, .gained = 24, .verify_ms = 95, .draft_ms = 9.2, .round_ms = 106 };
    _ = gm.learn(r);
    // 24 tokens at the plain rate pay the draft and 32 rows: the group drafts on.
    try testing.expect(gm.mayDraft());
    // A slot's two drafts at 85% / 75% pay its share past the first slot and two rows past the first.
    var slot: Drafting = .{};
    gm.chargeSlot(&slot, &.{ 0.85, 0.75 }, r);
    try testing.expect(slot.shouldDraft());
    // A draft at 35% earns less at the group's rate than its slot and row cost: a loss.
    var weak: Drafting = .{};
    gm.chargeSlot(&weak, &.{0.35}, r);
    try testing.expect(!weak.shouldDraft());
    // A staged slot given no rows is a loss.
    var idle: Drafting = .{};
    gm.chargeSlot(&idle, &.{}, r);
    try testing.expect(!idle.shouldDraft());
    // A drafted round that kept nothing: the group holds its next round plain.
    var lost: GroupMeasured = .{};
    _ = lost.learn(.{ .slots = 16, .staged = 16, .block = 3, .rows = 32, .drafted = 16, .kept = 16, .verify_ms = 72, .draft_ms = 9.2, .round_ms = 82 });
    try testing.expect(!lost.mayDraft());
    try testing.expect(lost.mayDraft());
}

test "GroupMeasured gate at the plain step: a wave's tail and the next wave's start draft on, a prose round still loses" {
    // 40 rounds of 16 code slots (46 tokens in 109 ms), then the tail: 3 slots that keep 6 of their 8 drafts.
    const wide: GroupMeasured.Round = .{ .slots = 16, .staged = 16, .block = 3, .rows = 62, .drafted = 46, .kept = 46, .gained = 30, .verify_ms = 99, .draft_ms = 8.2, .round_ms = 108.2 };
    const tail: GroupMeasured.Round = .{ .slots = 3, .staged = 3, .block = 3, .rows = 11, .drafted = 8, .kept = 9, .gained = 6, .verify_ms = 34.3, .draft_ms = 5.7, .round_ms = 41 };
    for ([_]bool{ false, true }) |plain| {
        var gm: GroupMeasured = .{};
        var w = wide;
        w.gate_plain = plain;
        var t = tail;
        t.gate_plain = plain;
        // The wave's first rounds teach the plain step (43.9 ms), which prices the first draft row.
        for (0..12) |_| _ = gm.learn(.{ .slots = 16, .block = 3, .rows = 16, .kept = 16, .verify_ms = 43.9, .round_ms = 44.9 });
        for (0..40) |_| _ = gm.learn(w);
        // 9 tokens in 41 ms against the plain step's 3 in ~19 ms: the tail's drafted rounds win by 40%.
        var held: usize = 0;
        for (0..40) |_| {
            if (gm.mayDraft()) _ = gm.learn(t) else {
                held += 1;
                _ = gm.learn(.{ .slots = 3, .block = 3, .rows = 3, .kept = 3, .held = true, .verify_ms = 19.3, .round_ms = 20 });
            }
        }
        // At the group's rate (left by the 16-slot rounds) the tail's rounds read as losses and most are held plain,
        // and the debt meets the next wave; at the plain step none is.
        if (plain) try testing.expectEqual(0, held) else try testing.expect(held > 10);
        if (plain) try testing.expect(gm.mayDraft());
    }
    // 16 prose slots verifying one draft each (0.6 kept): 25.6 tokens in ~74 ms against 16 in 44.9: a loss either way.
    for ([_]bool{ false, true }) |plain| {
        var gm: GroupMeasured = .{};
        for (0..12) |_| _ = gm.learn(.{ .slots = 16, .block = 3, .rows = 16, .kept = 16, .verify_ms = 43.9, .round_ms = 44.9 });
        for (0..3) |i| _ = gm.learn(.{ .slots = 16, .staged = 16, .block = 3, .rows = 32, .drafted = 16, .kept = 25 + i % 2, .gained = 9 + i % 2, .gate_plain = plain, .verify_ms = 64.4, .draft_ms = 8.2, .round_ms = 73.6 });
        try testing.expect(!gm.mayDraft());
    }
}

/// A 16-slot group on the pair's 16-user costs (window xv: plain verify 49.5 ms, draft rows 3.6 ms for the first and
/// 1.35 ms each after, the block-3 draft 3.68 + 0.38 ms a staged slot, 1 ms of host a round): slot k's draft j is kept at
/// q, drawn each round from Beta(mean conc, (1 - mean) conc); the chooser reads q * bias, with `floor` at least the slot's
/// measured acceptance by place. `depth`: every slot drafts and verifies that many (`dspark-force-depth`). Else
/// `measured`: the measured policy as `dsv41-group-costs` runs it; else the served one (`GroupCost`, `chooseGroupRows`,
/// the slot backoff on kept tokens at the plain step a token, no floor).
/// `bins`: the chooser reads `q * bias` through each slot's confidence bins, which learn from the drafts it verifies;
/// `prior_floor`: the measured acceptance then floors a bin's prior (`dsv41-group-prior-floor`).
const Group = struct { means: [16][3]f32, conc: f32 = 4, bias: f32 = 1, measured: bool = true, floor: bool = true, depth: ?u32 = null, gate_plain: bool = false, bins: bool = false, prior_floor: bool = false };

/// What a group policy keeps across rounds.
const GroupRun = struct {
    gm: GroupMeasured = .{},
    cost: GroupCost = .{},
    back: [16]Drafting = @splat(.{}),
    acc: [16]spec_rounds.Acceptance = @splat(.{ .prior = 0 }),
    calib: [16]Calibration = @splat(.{ .head = true }),
};

/// `rounds` rounds of `g` on `run`: tokens a ms, and the mean drafts verified a round.
fn groupTicks(g: Group, run: *GroupRun, rounds: usize, rnd: std.Random) struct { rate: f32, drafts: f32 } {
    var ms: f32 = 0;
    var tokens: f32 = 0;
    var verified: f32 = 0;
    for (0..rounds) |_| {
        const measured = g.measured and g.depth == null;
        const group_drafts = !measured or run.gm.mayDraft();
        var q: [16][3]f32 = undefined;
        var p: [16][3]f32 = @splat(@splat(0));
        var ps: [16][]const f32 = undefined;
        var stage: [16]bool = undefined;
        var staged: usize = 0;
        for (0..16) |k| {
            stage[k] = if (g.depth) |d| d > 0 else run.back[k].shouldDraft() and group_drafts;
            for (&q[k], g.means[k]) |*x, m| x.* = betaDraw(rnd, m * g.conc, (1 - m) * g.conc);
            ps[k] = p[k][0..0];
            if (!stage[k]) continue;
            staged += 1;
            var read: [3]f32 = undefined;
            for (&read, q[k]) |*y, x| y.* = @min(x * g.bias, 1);
            for (&p[k], read) |*y, x| y.* = if (g.bins) run.calib[k].probability(x) else x;
            if (measured and g.prior_floor) priorFloored(&run.calib[k], &run.acc[k], &read, &p[k]) else if (measured and g.floor) floorMeasured(&run.acc[k], &p[k]);
            ps[k] = &p[k];
        }
        var b: [16]u32 = undefined;
        if (g.depth) |d| {
            _ = forcedGroupRows(&ps, d, &b);
        } else if (measured) {
            var extra: [GroupMeasured.EXTRA + 1]f32 = undefined;
            run.gm.extraCosts(&extra);
            _ = chooseGroupRowsAt(&ps, &extra, run.gm.rateAt(16), &b);
        } else _ = chooseGroupRows(&ps, &run.cost.costs(16), &b);
        var a: [16]u32 = @splat(0);
        var x: usize = 0;
        var gained: usize = 0;
        for (0..16) |k| {
            while (a[k] < b[k] and rnd.float(f32) < q[k][a[k]]) a[k] += 1;
            x += b[k];
            gained += a[k];
            if (stage[k]) run.acc[k].observe(b[k], a[k]);
            for (q[k][0..b[k]], 0..) |v, j| {
                if (j > a[k]) break;
                run.calib[k].observe(@min(v * g.bias, 1), j < a[k]);
            }
        }
        const extra_ms: f32 = if (x == 0) 0 else 3.6 + 1.35 * @as(f32, @floatFromInt(x - 1));
        const verify = 49.5 + extra_ms;
        const draft: f32 = if (staged == 0) 0 else 3.3 + 0.38 * @as(f32, @floatFromInt(staged));
        const round_ms = verify + draft + 1;
        ms += round_ms;
        tokens += @floatFromInt(16 + gained);
        verified += @floatFromInt(x);
        if (g.depth != null) continue;
        if (measured) {
            const r: GroupMeasured.Round = .{ .slots = 16, .staged = staged, .block = 3, .rows = 16 + x, .drafted = x, .kept = 16 + gained, .gained = gained, .held = !group_drafts, .gate_plain = g.gate_plain, .verify_ms = verify, .draft_ms = draft, .round_ms = round_ms };
            _ = run.gm.learn(r);
            for (0..16) |k| if (stage[k]) run.gm.chargeSlot(&run.back[k], p[k][0..b[k]], r);
        } else {
            run.cost.sample(16, 16 + x, verify);
            const token_ms = run.cost.ms(16, 16) / 16;
            for (0..16) |k| if (stage[k]) run.back[k].record(@as(f32, @floatFromInt(a[k])) * token_ms, draft / @as(f32, @floatFromInt(staged)) + @as(f32, @floatFromInt(b[k])) * run.cost.rowMs());
        }
    }
    const n: f32 = @floatFromInt(rounds);
    return .{ .rate = tokens / ms, .drafts = verified / n };
}

/// `g`'s tokens a ms over its last 300 of 400 rounds, the mean of four seeds; `before` runs first on the same slots.
fn groupMean(g: Group, before: ?Group) f32 {
    var sum: f32 = 0;
    for (0..4) |seed| {
        var prng = std.Random.DefaultPrng.init(seed);
        var run: GroupRun = .{};
        if (before) |b| _ = groupTicks(b, &run, 300, prng.random());
        _ = groupTicks(g, &run, 100, prng.random());
        sum += groupTicks(g, &run, 300, prng.random()).rate;
    }
    return sum / 4;
}

const GROUP_PLAIN: f32 = 16.0 / 50.5;
const CODE3 = [3]f32{ CODE_PLACES[0], CODE_PLACES[1], CODE_PLACES[2] };
const PROSE3 = [3]f32{ PROSE_PLACES[0], PROSE_PLACES[1], PROSE_PLACES[2] };

test "GroupMeasured: 16 users at the pair's costs: code drafts wide, prose stays near the plain step, mixed drafts its code, all past the served policy" {
    const code: Group = .{ .means = @splat(CODE3) };
    const prose: Group = .{ .means = @splat(PROSE3) };
    var mixed: Group = code;
    for (mixed.means[8..]) |*m| m.* = PROSE3;
    const c = groupMean(code, null);
    const served_code = groupMean(.{ .means = code.means, .measured = false }, null);
    try testing.expect(c > 1.15 * GROUP_PLAIN and c > 1.1 * served_code);
    const pr = groupMean(prose, null);
    try testing.expect(pr > 0.97 * GROUP_PLAIN);
    try testing.expect(pr > groupMean(.{ .means = prose.means, .measured = false }, null));
    const m = groupMean(mixed, null);
    try testing.expect(m > 1.05 * GROUP_PLAIN);
    try testing.expect(m > groupMean(.{ .means = mixed.means, .measured = false }, null));
}

test "GroupMeasured: code after a prose stretch drafts again, and a head reading code at 80% or 65% drafts it on the slots' measured acceptance" {
    const code: Group = .{ .means = @splat(CODE3) };
    const prose: Group = .{ .means = @splat(PROSE3) };
    try testing.expect(groupMean(code, prose) > 1.15 * GROUP_PLAIN);
    const under = groupMean(.{ .means = code.means, .bias = 0.8 }, null);
    try testing.expect(under > 1.15 * GROUP_PLAIN);
    try testing.expect(under > 1.05 * groupMean(.{ .means = code.means, .bias = 0.8, .floor = false }, null));
    try testing.expect(groupMean(.{ .means = code.means, .bias = 0.65 }, null) > 1.15 * GROUP_PLAIN);
}

test "GroupMeasured gate at the plain step, 16 users by text kind: code and mixed no slower, prose still at the plain step" {
    const code: [16][3]f32 = @splat(CODE3);
    const prose: [16][3]f32 = @splat(PROSE3);
    var mixed: [16][3]f32 = code;
    for (mixed[8..]) |*m| m.* = PROSE3;
    try testing.expect(groupMean(.{ .means = code, .gate_plain = true }, null) >= 0.995 * groupMean(.{ .means = code }, null));
    try testing.expect(groupMean(.{ .means = mixed, .gate_plain = true }, null) >= 0.995 * groupMean(.{ .means = mixed }, null));
    try testing.expect(groupMean(.{ .means = prose, .gate_plain = true }, null) > 0.97 * GROUP_PLAIN);
    try testing.expect(groupMean(.{ .means = prose, .bias = 1.2, .gate_plain = true }, null) > 0.97 * GROUP_PLAIN);
    const low: [16][3]f32 = @splat(.{ 0.45, 0.30, 0.20 });
    try testing.expect(groupMean(.{ .means = low, .bias = 1.3, .gate_plain = true }, null) > 0.97 * GROUP_PLAIN);
    // Code after a prose stretch drafts again.
    try testing.expect(groupMean(.{ .means = code, .gate_plain = true }, .{ .means = prose, .gate_plain = true }) > 1.15 * GROUP_PLAIN);
}

test "priorFloored at 16 users: where rounds differ the group buys rows by the head's ranking, past the floored estimate; a head reading low or high, and prose, lose nothing" {
    const ab: [16][3]f32 = @splat(.{ 0.83, 0.79, 0.76 });
    const prose: [16][3]f32 = @splat(PROSE3);
    for ([_]f32{ 1, 0.8, 1.2 }) |bias| {
        // Acceptance spread wide around each place's mean: +8% and more over the floored estimate (= every row bought).
        const floored = groupMean(.{ .means = ab, .conc = 1, .bias = bias, .bins = true }, null);
        const prior = groupMean(.{ .means = ab, .conc = 1, .bias = bias, .bins = true, .prior_floor = true }, null);
        try testing.expect(prior > 1.08 * floored);
        // Rounds more alike: still ahead.
        try testing.expect(groupMean(.{ .means = ab, .bias = bias, .bins = true, .prior_floor = true }, null) > 1.02 * groupMean(.{ .means = ab, .bias = bias, .bins = true }, null));
        try testing.expect(groupMean(.{ .means = prose, .bias = bias, .bins = true, .prior_floor = true }, null) > 0.99 * groupMean(.{ .means = prose, .bias = bias, .bins = true }, null));
    }
}

test "floorMeasured: a draft is priced at no less than its slot's measured acceptance at its place, once measured" {
    var acc: spec_rounds.Acceptance = .{ .prior = 0 };
    var p = [3]f32{ 0.3, 0.3, 0.3 };
    floorMeasured(&acc, &p);
    try testing.expectEqual([3]f32{ 0.3, 0.3, 0.3 }, p);
    // Place 0 always kept, place 1 always refused, place 2 never reached.
    for (0..10) |_| acc.observe(3, 1);
    floorMeasured(&acc, &p);
    try approx(p[0], 1);
    try approx(p[1], 0.3);
    try approx(p[2], 0.3);
}

test "GroupMeasured: by text kind at 16 users: code at forced depth 2's rate, prose at the plain step where depth 2 loses, mixed above both" {
    const forced2 = struct {
        fn of(means: [16][3]f32) f32 {
            return groupMean(.{ .means = means, .depth = 2 }, null);
        }
    }.of;
    const code: [16][3]f32 = @splat(CODE3);
    try testing.expect(groupMean(.{ .means = code }, null) > 0.98 * forced2(code));
    const prose: [16][3]f32 = @splat(PROSE3);
    try testing.expect(forced2(prose) < 0.92 * GROUP_PLAIN);
    try testing.expect(groupMean(.{ .means = prose }, null) > 0.97 * GROUP_PLAIN);
    // A head that over-reads prose drafts by 20%, and prose kept less (chat-like, 45 / 30 / 20%) read 30% high: the
    // group's backoff, charged the tokens its drafts kept, holds it plain.
    try testing.expect(groupMean(.{ .means = prose, .bias = 1.2 }, null) > 0.97 * GROUP_PLAIN);
    const low: [16][3]f32 = @splat(.{ 0.45, 0.30, 0.20 });
    try testing.expect(groupMean(.{ .means = low, .bias = 1.3 }, null) > 0.97 * GROUP_PLAIN);
    var mixed: [16][3]f32 = code;
    for (mixed[8..]) |*m| m.* = PROSE3;
    const m = groupMean(.{ .means = mixed }, null);
    try testing.expect(m > forced2(mixed) and m > 1.05 * GROUP_PLAIN);
}

test "GroupMeasured cliff: a group's draft rows stop at the cliff, all of them without one" {
    var gm: GroupMeasured = .{ .cliff = 64 };
    var extra: [GroupMeasured.EXTRA + 1]f32 = undefined;
    gm.extraCosts(&extra);
    try testing.expectEqual(@as(usize, 49), gm.underCliff(&extra, 16).len);
    try testing.expectEqual(@as(usize, 51), gm.underCliff(&extra, 14).len);
    try testing.expectEqual(@as(usize, 1), gm.underCliff(&extra, 64).len);
    // Four slots copying 15 drafts at 97% beside twelve staging three: under the cliff 64 rows, without it past.
    var p: [16][]const f32 = undefined;
    const copy: [15]f32 = @splat(0.97);
    const stage = [3]f32{ 0.9, 0.85, 0.8 };
    for (&p, 0..) |*x, k| x.* = if (k < 4) &copy else &stage;
    var b: [16]u32 = undefined;
    _ = chooseGroupRowsAt(&p, gm.underCliff(&extra, 16), 0.45, &b);
    var rows: usize = 16;
    for (b) |x| rows += x;
    try testing.expectEqual(@as(usize, 64), rows);
    gm.cliff = 0;
    _ = chooseGroupRowsAt(&p, gm.underCliff(&extra, 16), 0.45, &b);
    rows = 16;
    for (b) |x| rows += x;
    try testing.expect(rows > 64);
}

test "GroupMeasured slot rows: a slot's copy is cut to the drafts a slot may verify, every draft without a limit" {
    var gm: GroupMeasured = .{ .slot_rows = 4 };
    const copy: [15]f32 = @splat(0.97);
    try testing.expectEqual(@as(usize, 3), gm.slotDrafts(&copy).len);
    try testing.expectEqual(@as(usize, 2), gm.slotDrafts(copy[0..2]).len);
    // Four copies beside twelve stages, under both caps: every slot at most 1 + 3 rows, 64 rows in all.
    gm.cliff = 64;
    var extra: [GroupMeasured.EXTRA + 1]f32 = undefined;
    gm.extraCosts(&extra);
    var p: [16][]const f32 = undefined;
    const stage = [3]f32{ 0.9, 0.85, 0.8 };
    for (&p, 0..) |*x, k| x.* = gm.slotDrafts(if (k < 4) &copy else &stage);
    var b: [16]u32 = undefined;
    _ = chooseGroupRowsAt(&p, gm.underCliff(&extra, 16), 0.45, &b);
    for (b) |x| try testing.expect(x <= 3);
    gm.slot_rows = 0;
    try testing.expectEqual(@as(usize, 15), gm.slotDrafts(&copy).len);
}

/// A 16-slot group on today's pair costs (window za: verify 44 + 1.21 ms a row past 16, +30 ms past 64 rows; block-3
/// draft 3.3 + 0.38 ms a staged slot): slots `0..copies` hold a copy of 4 to 15 drafts kept at 93% each, the others
/// stage CODE3 drafts drawn as in `groupTicks`. Tokens a ms over `rounds` rounds of the measured policy under `cliff`.
fn cliffTicks(cliff: usize, copies: usize, rounds: usize, seed: u64) f32 {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    var gm: GroupMeasured = .{ .cliff = cliff };
    var ms: f32 = 0;
    var tokens: f32 = 0;
    for (0..rounds) |_| {
        var q: [16][MAX_DRAFTS]f32 = undefined;
        var ps: [16][]const f32 = undefined;
        for (0..16) |k| {
            if (k < copies) {
                @memset(&q[k], 0.93);
                ps[k] = q[k][0 .. 4 + rnd.uintLessThan(usize, 12)];
            } else {
                for (q[k][0..3], CODE3) |*x, m| x.* = betaDraw(rnd, m * 4, (1 - m) * 4);
                ps[k] = q[k][0..3];
            }
        }
        var extra: [GroupMeasured.EXTRA + 1]f32 = undefined;
        gm.extraCosts(&extra);
        var b: [16]u32 = undefined;
        _ = chooseGroupRowsAt(&ps, gm.underCliff(&extra, 16), gm.rateAt(16), &b);
        var x: usize = 0;
        var gained: usize = 0;
        for (0..16) |k| {
            var a: u32 = 0;
            while (a < b[k] and rnd.float(f32) < ps[k][a]) a += 1;
            x += b[k];
            gained += a;
        }
        const rows = 16 + x;
        const verify = 44 + 1.21 * @as(f32, @floatFromInt(x)) + @as(f32, if (rows > 64) 30 else 0);
        const draft = 3.3 + 0.38 * @as(f32, @floatFromInt(16 - copies));
        _ = gm.learn(.{ .slots = 16, .staged = 16 - copies, .block = 3, .rows = rows, .drafted = x, .kept = 16 + gained, .gained = gained, .verify_ms = verify, .draft_ms = draft, .round_ms = verify + draft });
        ms += verify + draft;
        tokens += @floatFromInt(16 + gained);
    }
    return tokens / ms;
}

test "GroupMeasured cliff: a group with long copies stays under the cliff and runs faster at today's costs; a group that cannot reach it runs as before" {
    var on: f32 = 0;
    var off: f32 = 0;
    for (0..4) |seed| {
        on += cliffTicks(64, 4, 300, seed);
        off += cliffTicks(0, 4, 300, seed);
        // Stage drafts alone fill 64 rows at most: the same choices, the same rounds.
        try testing.expectEqual(cliffTicks(0, 0, 200, seed), cliffTicks(64, 0, 200, seed));
    }
    try testing.expect(on > 1.005 * off);
}

test "headRates: the head's sigmoid per draft, a NaN none" {
    var out: [4]f32 = undefined;
    headRates(&.{ 0, 2.1972246, -2.1972246, std.math.nan(f32) }, &out);
    try approx(out[0], 0.5);
    try testing.expect(@abs(out[1] - 0.9) < 1e-5);
    try testing.expect(@abs(out[2] - 0.1) < 1e-5);
    try approx(out[3], 0);
}

test "headChoice: the rows the head's own readings buy at the request's rate" {
    // Today's lone verify by rows (zb O1): two sure drafts and a weak one verify the sure two.
    const costs: Costs = .{ 0, 13.1, 15.4, 17.7, 19.7, 21.9, 23.1, 25, 27, 29, 31, 33, 35, 37, 39, 41, 43 };
    const c = headChoice(&.{ 3, 3, -3, 2, 2 }, &costs, 0.14);
    try testing.expectEqual(@as(u32, 3), c.rows);
    var p: [5]f32 = undefined;
    headRates(&.{ 3, 3, -3, 2, 2 }, &p);
    try testing.expectEqual(chooseRowsAt(&p, &costs, 0.14).rows, c.rows);
    // Five sure drafts at a code request's rate: all six rows.
    try testing.expectEqual(@as(u32, 6), headChoice(&.{ 4, 4, 4, 4, 4 }, &costs, 0.14).rows);
}
