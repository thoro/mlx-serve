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
        const wall = @min(took, STALL * if (self.wall > 0) self.wall else gain);
        if (self.wall <= 0) {
            self.gain = gain;
            self.wall = wall;
        } else {
            self.gain += ALPHA * (gain - self.gain);
            self.wall += ALPHA * (wall - self.wall);
        }
        if (self.gain >= self.wall) {
            self.owed = 0;
            self.period = @max(1, self.period / 2);
        } else {
            self.owed = self.period;
            self.period = @min(self.period * 2, MAX_PERIOD);
        }
    }
};

/// Rows one DSpark group round verifies in all: every slot's whole block (the module's `batch_rows`).
pub const MAX_GROUP_ROWS: u32 = 256;

pub const GroupCosts = [MAX_GROUP_ROWS + 1]f32;

/// Verify rows for slots sharing one batched verify. `p[k]` is slot k's per-draft acceptance as `chooseRows` reads it,
/// `costs[r]` the verify's ms at `r` rows in all, the slots' `t1` rows included. The most tokens any `r` rows buy are the
/// `r` likeliest drafts (a slot's in order), so the choice is the `r` with the best expected tokens per ms, the fewer
/// rows on a near tie. Writes slot k's drafts to verify to `drafts[k]`; returns the expected tokens.
pub fn chooseGroupRows(p: []const []const f32, costs: *const GroupCosts, drafts: []u32) f32 {
    const n = p.len;
    std.debug.assert(n >= 1 and n <= MAX_GROUP_ROWS);
    var alive: [MAX_GROUP_ROWS]f32 = @splat(1);
    var next: [MAX_GROUP_ROWS]u32 = @splat(0);
    var picks: [MAX_GROUP_ROWS]u8 = undefined;
    var tokens: [MAX_GROUP_ROWS + 1]f32 = undefined;
    tokens[n] = @floatFromInt(n);
    var r = n;
    while (r < MAX_GROUP_ROWS) {
        var pick: ?usize = null;
        var gain: f32 = 0;
        for (p, 0..) |pk, k| {
            if (next[k] >= pk.len) continue;
            const g = alive[k] * (if (pk[next[k]] >= 0) @min(pk[next[k]], 1) else 0); // a NaN is no acceptance
            if (g > gain) {
                pick = k;
                gain = g;
            }
        }
        const k = pick orelse break;
        alive[k] = gain;
        next[k] += 1;
        picks[r - n] = @intCast(k);
        r += 1;
        tokens[r] = tokens[r - 1] + gain;
    }
    var best: f32 = 0;
    for (n..r + 1) |rr| best = @max(best, tokens[rr] / costs[rr]);
    var chosen = n;
    for (n..r + 1) |rr| if (tokens[rr] / costs[rr] >= best * (1 - spec_rounds.ROW_TIE)) {
        chosen = rr;
        break;
    };
    @memset(drafts[0..n], 0);
    for (picks[0 .. chosen - n]) |k| drafts[k] += 1;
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
    const SEED_ONE: f32 = 13.0;
    const SEED_ROW: f32 = 2.45;
    const SEED_DRAFT: f32 = 3.4;
    /// Rounds the seed line is worth at rows 1 and 6, and the line is worth to a row count's own mean.
    const SEED_WEIGHT: f32 = 2;
    const LINE_WEIGHT: f32 = 8;
    /// Rounds a mean averages before it moves a tenth a round.
    const MEAN_ROUNDS: u8 = 10;

    /// Each row count's (index = rows - 1) mean verify ms and its rounds (the first one not taken), and the draft's.
    mean: [MAX_ROWS]f32 = @splat(0),
    rounds: [MAX_ROWS]u8 = @splat(0),
    draft: f32 = SEED_DRAFT,
    draft_rounds: u8 = 0,

    /// A mean's weight: its taken rounds, up to `MEAN_ROUNDS`.
    fn weight(rounds: u8) f32 {
        return @floatFromInt(@min(rounds -| 1, MEAN_ROUNDS));
    }

    /// The line `a + b (rows - 1)` through each row count's mean by its weight and the seed line at rows 1 and 6;
    /// never falling with rows.
    fn line(self: *const SoloCost) struct { a: f32, b: f32 } {
        var sw: f32 = 2 * SEED_WEIGHT;
        var sx: f32 = SEED_WEIGHT * 5;
        var sy: f32 = SEED_WEIGHT * (2 * SEED_ONE + 5 * SEED_ROW);
        var sxx: f32 = SEED_WEIGHT * 25;
        var sxy: f32 = SEED_WEIGHT * 5 * (SEED_ONE + 5 * SEED_ROW);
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

    /// A verify of `rows` rows (1..`MAX_ROWS`), its accept included.
    pub fn verifyMs(self: *const SoloCost, rows: usize) f32 {
        return self.priced(self.line(), rows);
    }

    fn priced(self: *const SoloCost, l: anytype, rows: usize) f32 {
        const i = rows - 1;
        const w = weight(self.rounds[i]);
        const at = l.a + l.b * @as(f32, @floatFromInt(i));
        return (w * self.mean[i] + LINE_WEIGHT * at) / (w + LINE_WEIGHT);
    }

    /// The round's draft.
    pub fn draftMs(self: *const SoloCost) f32 {
        return self.draft;
    }

    /// The verify by rows, for the row choice (the draft is spent before it chooses).
    pub fn costs(self: *const SoloCost) Costs {
        const l = self.line();
        var out: Costs = undefined;
        out[0] = 0;
        for (1..MAX_ROWS + 1) |r| out[r] = self.priced(l, r);
        return out;
    }

    /// A verify of `rows` rows took `took` ms.
    pub fn sample(self: *SoloCost, rows: usize, took: f32) void {
        if (rows < 1 or rows > MAX_ROWS or !std.math.isFinite(took) or took <= 0) return;
        const i = rows - 1;
        const now = self.verifyMs(rows);
        self.rounds[i] +|= 1;
        takeMean(&self.mean[i], self.rounds[i], now, took);
    }

    /// The round's draft took `took` ms.
    pub fn sampleDraft(self: *SoloCost, took: f32) void {
        if (!std.math.isFinite(took) or took <= 0) return;
        self.draft_rounds +|= 1;
        const was = self.draft;
        takeMean(&self.draft, self.draft_rounds, was, took);
    }

    /// One more round of a mean priced `now`: the first round is not taken (it may carry a kernel's first compile at
    /// that row count); then each round bounded to [0.8, 1.25] of `now`, a running mean, past `MEAN_ROUNDS` a tenth.
    fn takeMean(mean: *f32, rounds: u8, now: f32, took: f32) void {
        if (rounds < 2) return;
        const x = std.math.clamp(took, 0.8 * now, 1.25 * now);
        const n: f32 = @floatFromInt(@min(rounds - 1, MEAN_ROUNDS));
        mean.* = if (rounds == 2) x else mean.* + (x - mean.*) / n;
    }
};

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

/// Places a request must have tested before its measured acceptance there floors its drafts' confidence.
pub const MEASURED_TRIES: f32 = 4;

/// `out[j]`: the request's own measured acceptance at place j (`acc`'s kept over tested, without a prior), where it has
/// tested that place `MEASURED_TRIES` times; else 0. A lone request's drafts are priced at the higher of this and their
/// calibrated confidence: the confidence's bins learn only from the drafts verified, so a bin the head under-rates is
/// rarely verified and stays low.
pub fn measuredPlaces(acc: *const spec_rounds.Acceptance, out: []f32) void {
    for (out, acc.hit[0..out.len], acc.tries[0..out.len]) |*o, h, t| o.* = if (t >= MEASURED_TRIES) h / t else 0;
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
        alive *= if (pk >= 0) @min(pk, 1) else 0; // a NaN is no acceptance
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
const Lone = struct { mean: [5]f32, conc: f32 = 4, solo: bool = true, bias: f32 = 1, floor: bool = true };

/// `lone`'s ticks until it emits `want` tokens: tokens a ms, and the rows' histogram.
fn loneTicks(lone: Lone, want: u32, seed: u64, hist: *[7]u32) f32 {
    const plain: f32 = 13.0;
    const verify = [_]f32{ 0, 13.0, 15.3, 17.8, 19.9, 23.3, 25.1 };
    var cost: SoloCost = .{};
    var rate: RoundRate = .{};
    var acc: spec_rounds.Acceptance = .{ .prior = 0 };
    var back: Drafting = .{};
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
            y.* = if (lone.floor) @max(x.* * lone.bias, a) else x.* * lone.bias;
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
