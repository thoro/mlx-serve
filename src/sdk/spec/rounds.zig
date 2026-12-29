//! How wide a speculative round runs. Pure data, no MLX and no clock: a model's round costs are a `Ladder` timed once
//! at load, a request's acceptance is counted from its own tokens, and a round verifies the rows that buy the most
//! expected tokens per ms. Nothing here reads time inside a request, so a seeded request makes the same choices again.
const std = @import("std");

/// t1 plus up to 15 drafts.
pub const MAX_ROWS: u32 = 16;
pub const MAX_DRAFTS: u32 = MAX_ROWS - 1;

/// Round ms by verify rows; index = rows, 0 unused.
pub const Costs = [MAX_ROWS + 1]f32;

pub const Choice = struct {
    /// Rows to verify, t1 included (1 = a plain round).
    rows: u32,
    /// Expected tokens the round emits.
    tokens: f32,
    /// Cost of `rows`.
    ms: f32,

    pub fn rate(c: Choice) f32 {
        return c.tokens / c.ms;
    }
};

/// A row count within this fraction of the best rate loses to the cheaper one: the model is not
/// that exact, and a verify's cost is certain where its tokens are not.
pub const ROW_TIE: f32 = 0.02;

/// The row count with the best expected tokens per ms. `p[k]` is the probability that draft k is
/// accepted given drafts 0..k-1 were; `costs` are the round's ms by rows.
pub fn chooseRows(p: []const f32, costs: *const Costs) Choice {
    const n: usize = @min(p.len, MAX_DRAFTS); // typed: a bare @min narrows to u4 and n + 2 overflows at 15
    var tokens: [MAX_ROWS + 1]f32 = undefined;
    tokens[1] = 1;
    var alive: f32 = 1;
    for (p[0..n], 0..) |pk, k| {
        alive *= if (pk >= 0) @min(pk, 1) else 0; // a NaN is no acceptance
        tokens[k + 2] = tokens[k + 1] + alive;
    }
    var best: f32 = 0;
    for (1..n + 2) |r| best = @max(best, tokens[r] / costs[r]);
    for (1..n + 2) |r| {
        if (tokens[r] / costs[r] >= best * (1 - ROW_TIE)) return .{ .rows = @intCast(r), .tokens = tokens[r], .ms = costs[r] };
    }
    return .{ .rows = 1, .tokens = 1, .ms = costs[1] };
}

/// Probability that a draft is accepted given its predecessors were, by the drafter's confidence in
/// it: online bins over `-log10(1 - conf)` (the selector's shares crowd 0.9..1, where a linear axis has one
/// bin), each pulled toward a logistic prior fitted on recorded rounds by a few pseudo-counts and forgetting
/// its old rounds, so a change of content class re-calibrates in a few rounds.
pub const Calibration = struct {
    const BINS = 12;
    const PER_UNIT: f32 = 4;
    /// Pseudo-observations the prior is worth.
    const PRIOR_WEIGHT: f32 = 3;
    /// A bin forgets this share of its history per observation it takes.
    const KEEP: f32 = 0.97;

    hit: [BINS]f32 = @splat(0),
    seen: [BINS]f32 = @splat(0),
    /// The drafter's confidence is its own acceptance estimate (DSpark's confidence head, a draft's probability),
    /// the prior the bins start from; else the logistic fit.
    head: bool = false,

    /// 0 at a coin flip's confidence, 1 at 0.9, 2 at 0.99, capped at 3.
    fn axis(conf: f32) f32 {
        if (!std.math.isFinite(conf)) return 0;
        return -std.math.log10(@max(1 - std.math.clamp(conf, 0, 1), 1e-3));
    }

    fn bin(conf: f32) usize {
        return @min(BINS - 1, @as(usize, @intFromFloat(axis(conf) * PER_UNIT)));
    }

    fn prior(self: *const Calibration, conf: f32) f32 {
        if (self.head) return if (std.math.isFinite(conf)) std.math.clamp(conf, 0, 1) else 0;
        return 1 / (1 + @exp(-(-1.15 + 1.58 * axis(conf))));
    }

    pub fn probability(self: *const Calibration, conf: f32) f32 {
        const b = bin(conf);
        return (self.hit[b] + PRIOR_WEIGHT * self.prior(conf)) / (self.seen[b] + PRIOR_WEIGHT);
    }

    pub fn observe(self: *Calibration, conf: f32, accepted: bool) void {
        const b = bin(conf);
        self.hit[b] = self.hit[b] * KEEP + @as(f32, if (accepted) 1 else 0);
        self.seen[b] = self.seen[b] * KEEP + 1;
    }
};

/// How often a copied continuation survives verify, by how far back it agreed with the context (under or
/// over `STRONG`): the share of positions reached that were kept, forgetting old rounds.
pub const CopyStats = struct {
    pub const STRONG: u32 = 16;
    const PRIOR = [2]f32{ 0.7, 0.9 };
    const PRIOR_WEIGHT: f32 = 3;
    const KEEP: f32 = 0.95;

    hit: [2]f32 = .{ PRIOR[0] * PRIOR_WEIGHT, PRIOR[1] * PRIOR_WEIGHT },
    tries: [2]f32 = .{ PRIOR_WEIGHT, PRIOR_WEIGHT },

    fn class(suffix: u32) usize {
        return @intFromBool(suffix >= STRONG);
    }

    pub fn probability(self: *const CopyStats, suffix: u32) f32 {
        const c = class(suffix);
        return self.hit[c] / self.tries[c];
    }

    /// A round that verified `drafts` copied tokens and kept `accepted` of them.
    pub fn observe(self: *CopyStats, suffix: u32, drafts: u32, accepted: u32) void {
        const c = class(suffix);
        self.hit[c] = self.hit[c] * KEEP + @as(f32, @floatFromInt(accepted));
        self.tries[c] = self.tries[c] * KEEP + @as(f32, @floatFromInt(@min(accepted + 1, drafts)));
    }
};

/// The copy round that pays most, of a copy `len` tokens long that agreed `suffix` tokens back, under `costs`.
pub fn copyChoice(copy: *const CopyStats, suffix: u32, len: usize, costs: *const Costs) Choice {
    var p: [MAX_DRAFTS]f32 = undefined;
    const n = @min(len, MAX_DRAFTS);
    @memset(p[0..n], copy.probability(suffix));
    return chooseRows(p[0..n], costs);
}

/// How often a drafter's draft is kept, by its place in the block and given the drafts before it were: counts of this
/// request's own rounds, forgetting old ones. A place few rounds reached leans on the rate over all places, and that on
/// `prior`. Plain steps fade the counts, so a request that stopped drafting returns to the prior and drafts again.
pub const Acceptance = struct {
    /// What a drawn draft lands on prose, and what an argmax draft does under a greedy request.
    pub const SAMPLED: f32 = 0.7;
    pub const GREEDY: f32 = 0.9;
    /// Pseudo-observations the prior is worth to the overall rate, and the overall rate to a place.
    const PRIOR_WEIGHT: f32 = 6;
    const PLACE_WEIGHT: f32 = 4;
    /// The share of its history a place keeps per observation, the overall rate per round, every count per plain step.
    const KEEP: f32 = 0.95;
    const ROUND_KEEP: f32 = 0.9;
    const IDLE_KEEP: f32 = 0.9;

    prior: f32,
    /// Counts conditioned on the last block having refused a draft.
    hit: [MAX_DRAFTS]f32 = @splat(0),
    tries: [MAX_DRAFTS]f32 = @splat(0),
    all_hit: f32 = 0,
    all_tries: f32 = 0,
    /// The same counts when the preceding block was kept whole.
    hit_full: [MAX_DRAFTS]f32 = @splat(0),
    tries_full: [MAX_DRAFTS]f32 = @splat(0),
    all_hit_full: f32 = 0,
    all_tries_full: f32 = 0,
    /// The last round's outcome: the chain fill and overall read. Cold
    /// start and plain steps read the refused-block chain, as before.
    last_full: ?bool = null,

    /// The rate over every place on the chain matching the last outcome.
    pub fn overall(self: *const Acceptance) f32 {
        const full = self.last_full orelse false;
        const ah = if (full) self.all_hit_full else self.all_hit;
        const at = if (full) self.all_tries_full else self.all_tries;
        return (ah + PRIOR_WEIGHT * self.prior) / (at + PRIOR_WEIGHT);
    }

    /// `p[k]`: the probability draft k is kept given the drafts before it were.
    pub fn fill(self: *const Acceptance, p: []f32) void {
        const full = self.last_full orelse false;
        const hit = if (full) &self.hit_full else &self.hit;
        const tries = if (full) &self.tries_full else &self.tries;
        const base = self.overall();
        for (p, hit[0..p.len], tries[0..p.len]) |*o, h, t| o.* = (h + PLACE_WEIGHT * base) / (t + PLACE_WEIGHT);
    }

    /// A round that verified `drafts` drafts and kept the first `accepted`: it tested them and the first one refused.
    /// It teaches the chain that sized it, the one `fill` read; `kept_all`, its own outcome, picks the next round's.
    pub fn observe(self: *Acceptance, drafts: u32, accepted: u32, kept_all: bool) void {
        const full = self.last_full orelse false;
        const hit = if (full) &self.hit_full else &self.hit;
        const tries = if (full) &self.tries_full else &self.tries;
        const all_hit = if (full) &self.all_hit_full else &self.all_hit;
        const all_tries = if (full) &self.all_tries_full else &self.all_tries;
        const tested = @min(drafts, accepted + 1, MAX_DRAFTS);
        const kept = @min(accepted, tested);
        for (hit[0..tested], tries[0..tested], 0..) |*h, *t, k| {
            h.* = h.* * KEEP + @as(f32, if (k < kept) 1 else 0);
            t.* = t.* * KEEP + 1;
        }
        all_hit.* = all_hit.* * ROUND_KEEP + @as(f32, @floatFromInt(kept));
        all_tries.* = all_tries.* * ROUND_KEEP + @as(f32, @floatFromInt(tested));
        self.last_full = kept_all;
    }

    /// A plain step.
    pub fn idle(self: *Acceptance) void {
        for (&self.hit, &self.tries, &self.hit_full, &self.tries_full) |*h, *t, *hf, *tf| {
            h.* *= IDLE_KEEP;
            t.* *= IDLE_KEEP;
            hf.* *= IDLE_KEEP;
            tf.* *= IDLE_KEEP;
        }
        self.all_hit *= IDLE_KEEP;
        self.all_tries *= IDLE_KEEP;
        self.all_hit_full *= IDLE_KEEP;
        self.all_tries_full *= IDLE_KEEP;
        self.last_full = null;
    }
};

/// What a model's rounds cost on this machine, in ms: timed once at load (`Timing`), never inside a request.
pub const Ladder = struct {
    /// A plain step of the serial pipeline, as a sampled request runs it.
    plain: f32,
    /// A greedy request's, which the model may have a step of its own for. Null: as `plain`.
    plain_greedy: ?f32 = null,
    /// Per token for the first two plain tokens between drafted rounds.
    after_greedy: f32 = 0,
    after_sampled: f32 = 0,
    /// A round that verifies drafts it was handed, by their count (0 = none: a plain step run as a round).
    copies: [MAX_ROWS]f32,
    /// A round whose drafter drafts, by the drafts it verifies (0 = it drafted and verified none).
    drafts: [MAX_ROWS]f32,
    /// The most drafts the drafter makes.
    block: u32,

    /// Fixed costs (`MLX_SERVE_DIAG=spec-ladder=`): plain[/greedy[/sampled]]:copied:drafted.
    /// A single plain price fixes every plain step's, so a replay never depends on measured transition costs.
    pub fn priced(l: *const Ladder, text: []const u8) ?Ladder {
        var out = l.*;
        var parts = std.mem.splitScalar(u8, text, ':');
        var plain = std.mem.splitScalar(u8, parts.first(), '/');
        out.plain = ms(plain.first()) orelse return null;
        out.plain_greedy = null;
        out.after_greedy = if (plain.next()) |x| ms(x) orelse return null else out.plain;
        out.after_sampled = if (plain.next()) |x| ms(x) orelse return null else out.after_greedy;
        if (plain.next() != null) return null;
        for ([_]*[MAX_ROWS]f32{ &out.copies, &out.drafts }) |to| {
            var each = std.mem.splitScalar(u8, parts.next() orelse return null, '/');
            var last: ?f32 = null;
            for (to) |*x| {
                if (each.next()) |t| last = ms(t) orelse return null;
                x.* = last.?;
            }
            if (each.next() != null) return null;
        }
        return if (parts.next() == null) out else null;
    }

    fn ms(text: []const u8) ?f32 {
        const x = std.fmt.parseFloat(f32, text) catch return null;
        return if (x > 0 and std.math.isFinite(x)) x else null;
    }

    /// The costs a copy round is chosen on: a plain step, then the round by its rows.
    pub fn copyCosts(l: *const Ladder) Costs {
        return l.costs(&l.copies, MAX_DRAFTS);
    }

    /// The costs a drafted round is chosen on.
    pub fn draftCosts(l: *const Ladder) Costs {
        return l.costs(&l.drafts, l.block);
    }

    /// A plain step among plain steps.
    pub fn steady(l: *const Ladder, sampled: bool) f32 {
        return if (sampled) l.plain else l.plain_greedy orelse l.plain;
    }

    /// The ms a pass of one row saves against the line of the wider ones: a round that others share never runs as one row.
    pub fn loneRow(l: *const Ladder) f32 {
        return @max(0, l.copies[1] - (l.copies[4] - l.copies[1]) / 3 - l.copies[0]);
    }

    fn costs(l: *const Ladder, by_drafts: *const [MAX_ROWS]f32, most: u32) Costs {
        var out: Costs = @splat(std.math.inf(f32));
        out[1] = l.plain;
        for (1..most + 1) |k| out[k + 1] = by_drafts[k];
        return out;
    }
};

/// The rounds a load runs to time a `Ladder`, and what they took. Each cell runs `REPS` rounds after one that settles
/// what the cell before it left queued, and keeps the least: a first launch compiles, a neighbour's work stalls one.
/// A plain step rides a pipeline whose ticks trade time with each other, so it is timed as the mean of a cell's
/// ticks, the least of `RUN_CELLS` cells. The first ones run as a sampled request does, the last as a greedy one (`greedyPart`).
pub const Timing = struct {
    pub const REPS: u32 = 4;
    const RUN_CELLS: u32 = 2;
    pub const PLAIN_CELLS: u32 = 4 * RUN_CELLS; // steady, between sampled rounds, between greedy rounds, steady greedy
    pub const Kind = enum { plain, copy, draft };
    pub const Round = struct { kind: Kind, drafts: u32, drain: bool = false };

    // Two consecutive one-draft rounds (settle, reference), two plain tokens, then the same round again.
    // Include the restart: work queued by one tick can finish in another.
    const Gap = struct {
        reference: f32 = std.math.inf(f32),
        total: f32 = std.math.inf(f32),

        fn price(g: Gap, plain: f32, one: f32) f32 {
            if (!std.math.isFinite(g.total) or !std.math.isFinite(g.reference)) return plain;
            // Bound a noisy transition by the premium of one drafted round over a plain token.
            return @max(plain, @min((g.total - g.reference) / 2, (plain + one) / 2));
        }
    };

    block: u32,
    cell: u32 = 0,
    rep: u32 = 0,
    /// The plain cell's ticks so far.
    ticks: f32 = 0,
    plain: f32 = std.math.inf(f32),
    plain_greedy: f32 = std.math.inf(f32),
    greedy: Gap = .{},
    sampled: Gap = .{},
    copies: [MAX_ROWS]f32 = @splat(std.math.inf(f32)),
    drafts: [MAX_ROWS]f32 = @splat(std.math.inf(f32)),

    pub fn cells(t: *const Timing) u32 {
        return (if (t.block == 0) RUN_CELLS else PLAIN_CELLS) + MAX_ROWS + t.block;
    }

    /// The cells of the end, which a greedy request runs.
    pub fn greedyPart(t: *const Timing) bool {
        return t.block != 0 and t.cell >= t.cells() - 2 * RUN_CELLS;
    }

    fn greedyRun(t: *const Timing) bool {
        return t.block != 0 and t.cell >= t.cells() - RUN_CELLS;
    }

    pub fn inGap(t: *const Timing) bool {
        return t.cell >= RUN_CELLS + MAX_ROWS + t.block and !t.greedyRun();
    }

    fn at(t: *const Timing) Round {
        if (t.cell < RUN_CELLS or t.greedyRun()) return .{ .kind = .plain, .drafts = 0 };
        if (t.cell < RUN_CELLS + MAX_ROWS) return .{ .kind = .copy, .drafts = t.cell - RUN_CELLS };
        if (!t.inGap()) return .{ .kind = .draft, .drafts = t.cell + 1 - RUN_CELLS - MAX_ROWS };
        if (t.rep == 2 or t.rep == 3) return .{ .kind = .plain, .drafts = 0, .drain = t.rep == 3 };
        return .{ .kind = .draft, .drafts = 1 };
    }

    /// The round to run now; null once every cell is timed.
    pub fn next(t: *const Timing) ?Round {
        return if (t.cell < t.cells()) t.at() else null;
    }

    /// The round `next` named ended `ms` after the round before it did.
    pub fn took(t: *Timing, ms: f32) void {
        const r = t.next() orelse return;
        if (t.inGap()) {
            const gap = if (t.greedyPart()) &t.greedy else &t.sampled;
            if (t.rep == 1 and ms > 0) gap.reference = @min(gap.reference, ms);
            if (t.rep >= 2) t.ticks += if (ms > 0) ms else std.math.inf(f32);
            if (t.rep == REPS) gap.total = @min(gap.total, t.ticks);
        } else if (t.rep > 0) switch (r.kind) {
            .plain => t.ticks += ms,
            .copy => if (std.math.isFinite(ms) and ms > 0) {
                t.copies[r.drafts] = @min(t.copies[r.drafts], ms);
            },
            .draft => if (std.math.isFinite(ms) and ms > 0) {
                t.drafts[r.drafts] = @min(t.drafts[r.drafts], ms);
            },
        };
        t.rep += 1;
        if (t.rep > REPS) {
            const steady = if (t.greedyRun()) &t.plain_greedy else &t.plain;
            if (r.kind == .plain and std.math.isFinite(t.ticks) and t.ticks > 0) steady.* = @min(steady.*, t.ticks / REPS);
            t.ticks = 0;
            t.rep = 0;
            t.cell += 1;
        }
    }

    /// The ladder, once every cell is timed. A draft that verifies nothing costs what the drafter adds to a round
    /// (the least a drafted round took over the same round handed its drafts) over the round with none.
    pub fn ladder(t: *const Timing) ?Ladder {
        if (t.next() != null) return null;
        var l: Ladder = .{ .plain = t.plain, .copies = t.copies, .drafts = t.drafts, .block = t.block };
        var drafter: f32 = if (t.block == 0) 0 else std.math.inf(f32);
        for (1..t.block + 1) |k| drafter = @min(drafter, t.drafts[k] - t.copies[k]);
        l.drafts[0] = t.copies[0] + @max(drafter, 0);
        for ([_]f32{ l.plain, l.drafts[0] } ++ l.copies) |ms| if (!std.math.isFinite(ms)) return null;
        for (l.drafts[1 .. t.block + 1]) |ms| if (!std.math.isFinite(ms)) return null;
        if (std.math.isFinite(t.plain_greedy)) l.plain_greedy = t.plain_greedy;
        l.after_greedy = t.greedy.price(l.steady(false), l.drafts[1]);
        l.after_sampled = t.sampled.price(l.plain, l.drafts[1]);
        return l;
    }
};

/// What a lone request's drafted rounds have won against plain steps, by the ladder's prices. While it rests the request
/// runs plain steps, until they have paid for what the rounds lost; then the drafter looks at the text again. A drafter
/// that knows a bad text reads no draft, so a look costs its own pass and not a round of refused rows.
const Tab = struct {
    /// Plain steps' worth of time won that later losses may use up, so a bad stretch does not end a good text's rounds.
    const CREDIT: f32 = 6;
    /// The most a request's first rounds may lose, in plain steps: a new text gets more than one look.
    const FIRST: f32 = 4;
    /// The share of its time a plain step pays off: at first, and at least, after looks that all lost.
    const PAY: f32 = 1.0 / 8.0;
    const LEAST: f32 = 1.0 / 96.0;
    /// The most that is paid off, in plain steps, so every rest ends.
    const DEBT: f32 = 4;
    /// Plain steps' worth of time won that make the next rest a short one again.
    const GOOD: f32 = 3;

    won: f32 = 0,
    pay: f32 = PAY,
    resting: bool = false,
    /// Rounds have been given up once: from then on the first loss ends them.
    tried: bool = false,

    fn round(t: *Tab, gain: f32, step: f32) void {
        t.won = @min(t.won + gain, CREDIT * step);
        if (t.won > GOOD * step) t.pay = PAY;
        if (t.won < if (t.tried) 0 else -FIRST * step) t.resting = true;
    }

    /// A plain step of `step` ms; `turn` is what leaving the rounds for it and coming back costs, null among plain steps.
    fn idle(t: *Tab, step: f32, turn: ?f32) void {
        if (turn) |ms| {
            t.won -= ms;
            if (t.won < 0) {
                t.resting = true;
                t.tried = true;
            }
        }
        if (!t.resting) return;
        t.won = @max(t.won, -DEBT * step) + t.pay * step;
        if (t.won >= 0) t.* = .{ .tried = true, .pay = @max(LEAST, t.pay / 2) };
    }
};

/// A request's round chooser: the model's ladder, and what this request's rounds have kept.
pub const Controller = struct {
    ladder: Ladder,
    acc: Acceptance,
    copy: CopyStats = .{},
    sampled: bool = false,
    tab: Tab = .{},
    /// The last drafted round read no draft: the drafter did not believe in its own.
    declined: bool = false,
    /// Other requests share its rounds: their price is not the ladder's, and a slot that rests would keep out of them.
    shared: bool = false,

    pub const Round = struct { kind: Timing.Kind, drafts: u32 = 0 };

    /// A drafted round verified `drafts` drafts and kept `accepted`.
    pub fn observe(c: *Controller, drafts: u32, accepted: u32) void {
        c.acc.observe(@max(drafts, 1), accepted, accepted == @max(drafts, 1));
        c.declined = drafts == 0;
        if (c.shared) return;
        const step = c.ladder.steady(c.sampled);
        const tokens: f32 = @floatFromInt(1 + accepted);
        c.tab.round(tokens * step - c.ladder.drafts[@min(drafts, c.ladder.block)], step);
    }

    /// A plain step ran.
    pub fn idle(c: *Controller) void {
        const step = c.ladder.steady(c.sampled);
        // The ladder spreads a turn over the two plain tokens it was timed with. A round that read no draft was a plain
        // step already, and no drafter is under way behind it.
        const turn = 2 * (c.plainCost() - step);
        if (!c.shared) c.tab.idle(step, if (c.acc.last_full == null) null else if (c.declined) 0 else turn);
        c.acc.idle();
    }

    fn plainCost(c: *const Controller) f32 {
        const beside = if (c.shared) c.ladder.loneRow() else 0;
        const steady = c.ladder.steady(c.sampled) + beside;
        if (c.acc.last_full == null) return steady;
        return @max(steady, beside + if (c.sampled) c.ladder.after_sampled else c.ladder.after_greedy);
    }

    /// The drafted round that pays most, of at most `cap` drafts; one row = a plain step pays more.
    pub fn drafted(c: *const Controller, cap: u32) Choice {
        var p: [MAX_DRAFTS]f32 = undefined;
        const n = if (c.tab.resting and !c.shared) 0 else @min(cap, c.ladder.block, MAX_DRAFTS);
        c.acc.fill(p[0..n]);
        var costs = c.ladder.draftCosts();
        costs[1] = c.plainCost();
        return chooseRows(p[0..n], &costs);
    }

    /// The copy round that pays most, of a copy `len` tokens long that agreed `suffix` tokens back.
    pub fn copied(c: *const Controller, suffix: u32, len: u32) Choice {
        var costs = c.ladder.copyCosts();
        costs[1] = c.plainCost();
        return copyChoice(&c.copy, suffix, len, &costs);
    }

    /// Whether the drafter is asked for the next round: a lone request's asks it unless the rounds rest, one that shares its
    /// round where the counts buy a row. The drafter knows its block, so it and not the counts decides what the round reads.
    pub fn asks(c: *const Controller, cap: u32) bool {
        if (c.shared) return c.drafted(cap).rows > 1;
        return !c.tab.resting and @min(cap, c.ladder.block) > 0;
    }

    /// The round to run: a copy (`copy_len` > 0 tokens that agreed `suffix` back), the drafter's block of at most
    /// `cap`, or a plain step, by expected tokens per ms: the copy on a tie with the block (it drafts nothing), a
    /// plain step when neither buys a row.
    pub fn choose(c: *const Controller, cap: u32, suffix: u32, copy_len: u32) Round {
        const d = c.drafted(cap);
        const k = c.copied(suffix, copy_len);
        if (k.rows > 1 and (d.rows == 1 or k.rate() >= d.rate())) return .{ .kind = .copy, .drafts = k.rows - 1 };
        if (!c.asks(cap)) return .{ .kind = .plain };
        return .{ .kind = .draft, .drafts = @min(cap, c.ladder.block) };
    }
};

const testing = std.testing;

/// A ladder shaped like a native drafter's: a 10 ms plain step, a round's fixed cost over it, then a cost per row.
fn testLadder(fixed: f32, per_row: f32, drafter: f32) Ladder {
    var l: Ladder = .{ .plain = 10, .copies = undefined, .drafts = @splat(std.math.inf(f32)), .block = 7 };
    for (&l.copies, 0..) |*c, k| c.* = 10 + (if (k > 0) fixed else 1) + per_row * @as(f32, @floatFromInt(k));
    for (0..8) |k| l.drafts[k] = l.copies[k] + drafter;
    return l;
}

test "chooseRows: the rows with the most expected tokens per ms, the cheaper within 2%" {
    var costs: Costs = @splat(20.0);
    costs[1] = 10.0;
    costs[2] = 12.0;
    costs[3] = 12.2;
    try testing.expectEqual(@as(u32, 2), chooseRows(&[_]f32{ 0.5, 0.0958 }, &costs).rows);
    try testing.expectEqual(@as(u32, 3), chooseRows(&[_]f32{ 0.5, 0.5 }, &costs).rows);
    try testing.expectEqual(@as(u32, 1), chooseRows(&[_]f32{ 0.1, 0.9 }, &costs).rows);
}

test "Acceptance: the prior, then the request's own rounds, a place of its own once it has them" {
    var a: Acceptance = .{ .prior = 0.7 };
    var p: [7]f32 = undefined;
    a.fill(&p);
    for (p) |x| try testing.expectApproxEqAbs(@as(f32, 0.7), x, 1e-6);
    // The first draft always lands, the second never: the third is never tested.
    for (0..40) |_| a.observe(7, 1, false);
    a.fill(&p);
    try testing.expect(p[0] > 0.9 and p[1] < 0.15);
    try testing.expectApproxEqAbs(a.overall(), p[2], 1e-6);
    try testing.expect(a.overall() > 0.4 and a.overall() < 0.6);
}

test "Acceptance: plain steps fade a losing stretch back to the prior" {
    var a: Acceptance = .{ .prior = 0.7 };
    for (0..30) |_| a.observe(4, 0, false);
    var p: [4]f32 = undefined;
    a.fill(&p);
    try testing.expect(p[0] < 0.2);
    var steps: u32 = 0;
    while (p[0] < 0.65) : (steps += 1) {
        a.idle();
        a.fill(&p);
    }
    // Not at once, and not never.
    try testing.expect(steps > 8 and steps < 64);
}

test "Timing: a cell keeps the least of its timed rounds, the round after a change of cell untimed" {
    var t: Timing = .{ .block = 7 };
    var rounds: u32 = 0;
    while (t.next()) |r| : (rounds += 1) {
        const base: f32 = switch (r.kind) {
            .plain => 10,
            .copy => 14 + @as(f32, @floatFromInt(r.drafts)),
            .draft => 17 + @as(f32, @floatFromInt(r.drafts)),
        };
        // The first round of a cell carries the cell before; one timed round of each stalls on a compile. A plain
        // cell's ticks trade time (a short one, then a long one): its mean is the step, and one of the two cells stalls.
        t.took(if (t.rep == 0)
            900
        else if (r.kind == .plain)
            (if (t.cell == 0 and t.rep == 2) 4000 else if (t.rep % 2 == 1) base - 3 else base + 3)
        else if (t.rep == 2) base + 4000 else base + @as(f32, @floatFromInt(t.rep)));
    }
    try testing.expectEqual(t.cells() * (Timing.REPS + 1), rounds);
    const l = t.ladder().?;
    try testing.expectEqual(@as(f32, 10), l.plain);
    try testing.expectEqual(@as(f32, 15), l.copies[0]);
    try testing.expectEqual(@as(f32, 30), l.copies[15]);
    try testing.expectEqual(@as(f32, 25), l.drafts[7]);
    // A draft that verifies nothing: the drafter's 3 ms over a round with no drafts.
    try testing.expectEqual(@as(f32, 18), l.drafts[0]);
}

test "Timing: no ladder until every cell is timed, none from a cell that never was" {
    var t: Timing = .{ .block = 7 };
    try testing.expect(t.ladder() == null);
    while (t.next()) |_| t.took(std.math.nan(f32));
    try testing.expect(t.ladder() == null);
}

test "Controller: plain when no round pays, the drafter's block while it lands, a copy when it pays more" {
    // A round costs 4.5 ms over a plain step and 1.3 ms a row; the drafter adds 3 ms. Beside others the counts choose.
    var c: Controller = .{ .ladder = testLadder(4.5, 1.3, 3), .acc = .{ .prior = 0.7 }, .shared = true };
    const first = c.choose(7, 0, 0);
    try testing.expectEqual(Timing.Kind.draft, first.kind);
    try testing.expect(first.drafts >= 3);
    // Drafts that keep missing: a plain step.
    for (0..20) |_| c.acc.observe(first.drafts, 0, false);
    try testing.expectEqual(Timing.Kind.plain, c.choose(7, 0, 0).kind);
    // A strong copy is verified whatever the drafter does, and whole once copies have been landing.
    const copy = c.choose(7, 40, 15);
    try testing.expectEqual(Timing.Kind.copy, copy.kind);
    try testing.expect(copy.drafts >= 8);
    for (0..20) |_| c.copy.observe(40, 15, 15);
    try testing.expectEqual(@as(u32, 15), c.choose(7, 40, 15).drafts);
    // Plain steps bring drafting back.
    var steps: u32 = 0;
    while (c.choose(7, 0, 0).kind == .plain and steps < 200) : (steps += 1) c.acc.idle();
    try testing.expect(steps > 4 and steps < 200);
}

test "Controller: a row that costs as much as a step is not bought, a wide copy is cut where its rows get dear" {
    // Rows past 8 cost four times the ones before them.
    var l = testLadder(4.5, 1.3, 3);
    for (9..16) |k| l.copies[k] = l.copies[8] + 5.2 * @as(f32, @floatFromInt(k - 8));
    var c: Controller = .{ .ladder = l, .acc = .{ .prior = 0.7 } };
    for (0..20) |_| c.copy.observe(40, 15, 15);
    try testing.expectEqual(@as(u32, 8), c.choose(7, 40, 15).drafts);
    // A slow machine: a verified row costs most of a plain step, so only a sure draft is worth one.
    const slow: Controller = .{ .ladder = testLadder(9, 8, 3), .acc = .{ .prior = 0.7 } };
    try testing.expectEqual(@as(u32, 1), slow.drafted(7).rows);
}

fn approx(a: f32, b: f32) !void {
    try testing.expectApproxEqAbs(b, a, 0.02);
}

test "Calibration: no data answers the prior, then the data takes over, bin by bin" {
    var c = Calibration{};
    try approx(c.probability(0.9), 0.606);
    try approx(c.probability(0.2), 0.269);
    for (0..40) |_| c.observe(0.9, false);
    try testing.expect(c.probability(0.9) < 0.3);
    try approx(c.probability(0.2), 0.269);
    // The bin is a confidence range: 0.88 shares 0.9's evidence.
    try testing.expect(c.probability(0.88) < 0.3);
}

test "Calibration: an old regime fades" {
    var c = Calibration{};
    for (0..80) |_| c.observe(0.7, true);
    try testing.expect(c.probability(0.7) > 0.9);
    for (0..80) |_| c.observe(0.7, false);
    try testing.expect(c.probability(0.7) < 0.2);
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

test "Calibration: a head prior reads the drafter's confidence as its acceptance until verifies say otherwise" {
    var head: Calibration = .{ .head = true };
    const fitted: Calibration = .{};
    try testing.expectApproxEqAbs(@as(f32, 0.93), head.probability(0.93), 1e-4);
    try testing.expect(fitted.probability(0.93) < 0.7);
    for (0..60) |_| head.observe(0.93, false);
    try testing.expect(head.probability(0.93) < 0.2);
}

test "Calibration: non-finite confidence gives head prior 0 instead of 1" {
    const nan32 = std.math.nan(f32);
    const inf32 = std.math.inf(f32);
    var head: Calibration = .{ .head = true };
    var fitted: Calibration = .{};
    for ([_]f32{ nan32, inf32, -inf32 }) |bad| {
        try testing.expectEqual(@as(f32, 0), head.probability(bad));
        try testing.expect(std.math.isFinite(fitted.probability(bad)));
        head.observe(bad, false);
        fitted.observe(bad, true);
    }
    try testing.expect(head.seen[0] > 0);
    try testing.expect(fitted.seen[0] > 0);
}

test "Timing: block == 0 yields a finite ladder with drafts[0] == copies[0]" {
    var t: Timing = .{ .block = 0 };
    while (t.next()) |r| {
        t.took(switch (r.kind) {
            .plain => 10,
            .copy => 15 + @as(f32, @floatFromInt(r.drafts)),
            .draft => unreachable,
        });
    }
    const l = t.ladder().?;
    try testing.expectEqual(@as(u32, 0), l.block);
    try testing.expectEqual(@as(f32, 10), l.plain);
    try testing.expectEqual(@as(f32, 15), l.copies[0]);
    try testing.expectEqual(@as(f32, 15), l.drafts[0]);
}

test "Acceptance: a round teaches the chain of the outcome before it" {
    var a: Acceptance = .{ .prior = 0.7 };
    // A cold start reads the refused chain, so the first round teaches it, kept whole or not.
    a.observe(2, 2, true);
    try testing.expectEqual(@as(f32, 2), a.all_hit);
    try testing.expectEqual(@as(f32, 0), a.all_tries_full);
    // The refusal after a full block is the full chain's.
    a.observe(2, 0, false);
    try testing.expectEqual(@as(f32, 2), a.all_tries);
    try testing.expectEqual(@as(f32, 1), a.all_tries_full);
    try testing.expectEqual(@as(f32, 0), a.all_hit_full);
    // A plain step ends the history: the round after it is the refused chain's again.
    a.observe(2, 2, true);
    a.idle();
    const before = a.all_tries_full;
    a.observe(2, 2, true);
    try testing.expectEqual(before, a.all_tries_full);
}

test "Controller: the width follows what came after the last outcome, not the outcome itself" {
    // Full blocks and misses in turn: after a miss the next block lands whole, after a full one it misses.
    var c: Controller = .{ .ladder = testLadder(4.5, 1.3, 3), .acc = .{ .prior = 0.7 } };
    for (0..40) |_| {
        c.acc.observe(7, 7, true);
        c.acc.observe(7, 0, false);
    }
    try testing.expectEqual(@as(u32, 8), c.drafted(7).rows);
    c.acc.observe(7, 7, true);
    try testing.expectEqual(@as(u32, 1), c.drafted(7).rows);
}

test "Ladder: priced takes the costs of a text, the last one for all after it, and no other text" {
    const l: Ladder = .{ .plain = 1, .copies = @splat(2), .drafts = @splat(3), .block = 5 };
    const got = l.priced("12.8:13.2/15:15.9/18.2/20.6").?;
    try std.testing.expectEqual(12.8, got.plain);
    try std.testing.expectEqual(5, got.block);
    try std.testing.expectEqualSlices(f32, &.{ 13.2, 15, 15, 15 }, got.copies[0..4]);
    try std.testing.expectEqualSlices(f32, &.{ 15.9, 18.2, 20.6, 20.6 }, got.drafts[0..4]);
    for ([_][]const u8{ "", "1", "1:2", "1:2:3:4", "1::3", "0:2:3", "1:2:x", "1:2:3/" }) |t| try std.testing.expectEqual(null, l.priced(t));
    // Dear drafts leave the plain step.
    try std.testing.expectEqual(1, chooseRows(&@as([5]f32, @splat(0.99)), &l.priced("12.8:99:99").?.draftCosts()).rows);
    const pinned = l.priced("10/12/11:14:17").?;
    try testing.expectEqual(@as(f32, 12), pinned.after_greedy);
    try testing.expectEqual(@as(f32, 11), pinned.after_sampled);
    try testing.expectEqual(@as(f32, 10), pinned.priced("10:14:17").?.after_greedy);
    try testing.expect(l.priced("10/12/11/11:14:17") == null);
}

test "Controller: entering a short plain run costs more than continuing it" {
    var t: Timing = .{ .block = 1 };
    var previous: Timing.Kind = .plain;
    while (t.next()) |r| {
        t.took(switch (r.kind) {
            .draft => 17,
            .copy => 14,
            .plain => if (previous == .draft) 17 else 10,
        });
        previous = r.kind;
    }
    var c: Controller = .{ .ladder = t.ladder().?, .acc = .{ .prior = 0.5 }, .shared = true };
    try testing.expectEqual(Timing.Kind.plain, c.choose(1, 0, 0).kind);
    c.acc.observe(1, 0, false);
    try testing.expectEqual(Timing.Kind.draft, c.choose(1, 0, 0).kind);
    c.acc.idle();
    try testing.expectEqual(Timing.Kind.plain, c.choose(1, 0, 0).kind);
}

test "Timing: two plain tokens include the drain and the cost of restarting each mode" {
    var t: Timing = .{ .block = 1 };
    while (t.next()) |r| {
        if (!t.inGap()) {
            t.took(if (r.kind == .plain) 10 else 18);
            continue;
        }
        try testing.expectEqual(t.rep == 3, r.drain);
        try testing.expectEqual(t.rep == 2 or t.rep == 3, r.kind == .plain);
        const reference: f32 = if (t.greedyPart()) 16 else 18;
        t.took(switch (t.rep) {
            0 => 900,
            1 => reference,
            2 => 3,
            3 => if (t.cell % 2 == 0) 900 else 17,
            else => reference + (if (t.greedyPart()) @as(f32, 4) else 2),
        });
    }
    var c: Controller = .{ .ladder = t.ladder().?, .acc = .{ .prior = 0.7, .last_full = true } };
    try testing.expectEqual(@as(f32, 12), c.drafted(0).ms);
    c.sampled = true;
    try testing.expectEqual(@as(f32, 11), c.drafted(0).ms);
    t.sampled.reference = std.math.inf(f32);
    t.greedy.total = 900;
    try testing.expectEqual(@as(f32, 10), t.ladder().?.after_sampled);
    try testing.expectEqual(@as(f32, 14), t.ladder().?.after_greedy);
}

test "Controller: a greedy request's plain step costs what the model's own took, also where the serial pipeline is slower" {
    var t: Timing = .{ .block = 1 };
    while (t.next()) |r| t.took(switch (r.kind) {
        .draft => 17,
        .copy => 14,
        // The serial pipeline takes 10 ms, the model's own plain step 6.
        .plain => if (t.greedyPart()) 6 else 10,
    });
    var c: Controller = .{ .ladder = t.ladder().?, .acc = .{ .prior = 0.5 } };
    // A draft that lands every second time: 17 / 1.5 = 11.3 ms a token. Plain steps at 6 ms are nearly twice as fast.
    for (0..2) |_| {
        try testing.expectEqual(@as(f32, 6), c.drafted(1).ms);
        try testing.expectEqual(@as(u32, 1), c.drafted(1).rows);
        c.acc.observe(1, 0, false);
    }
    c.sampled = true;
    try testing.expectEqual(@as(f32, 10), c.drafted(0).ms);
    // One fixed price is every plain step's.
    try testing.expectEqual(@as(f32, 9), c.ladder.priced("9:14:17").?.steady(false));
}

/// Plays a text to a lone request: `text(place)` is how many drafts the trunk keeps there, a round reads 4 of them.
/// Returns the ms by the ladder, a turn to plain steps and back included.
fn played(c: *Controller, places: u32, text: *const fn (u32) u32) f32 {
    var ms: f32 = 0;
    var at: u32 = 0;
    while (at < places) {
        if (c.choose(7, 0, 0).kind == .plain) {
            ms += c.ladder.steady(false);
            if (c.acc.last_full != null) ms += 2 * (c.ladder.after_greedy - c.ladder.steady(false));
            c.idle();
            at += 1;
        } else {
            const kept = @min(text(at), 4);
            ms += c.ladder.drafts[4];
            c.observe(4, kept);
            at += 1 + kept;
        }
    }
    return ms;
}

fn proseThenCode(at: u32) u32 {
    return if (at < 1200) @intFromBool(at % 2 == 0) else 4;
}

fn lone() Controller {
    var l = testLadder(5, 1.5, 2); // four drafts take 23 ms, a plain step 10
    l.after_greedy = 12;
    return .{ .ladder = l, .acc = .{ .prior = Acceptance.GREEDY } };
}

test "Controller: a text that does not suit drafts costs a lone request about 2% over plain steps" {
    var c = lone();
    const plain = 1200 * c.ladder.plain;
    const ms = played(&c, 1200, proseThenCode);
    try testing.expect(ms > plain); // it went on trying
    try testing.expect(ms < 1.025 * plain);
}

test "Controller: drafts that start to land after a long plain stretch are found again" {
    var c = lone();
    const before = played(&c, 1200, proseThenCode);
    c = lone();
    const code = played(&c, 1800, proseThenCode) - before;
    // 600 tokens at 23 ms per five are 2760 ms, by plain steps 6000.
    try testing.expect(code < 4300);
}

test "Controller: time won pays for a few bad rounds, so a text that suits drafts keeps its rounds" {
    var c = lone();
    for (0..10) |_| c.observe(4, 4);
    for (0..3) |_| c.observe(4, 0);
    var steps: u32 = 0;
    while (c.choose(7, 0, 0).kind == .plain) : (steps += 1) c.idle();
    try testing.expect(steps < 16);
}

/// Plain steps until the drafter is asked again.
fn rest(c: *Controller) u32 {
    var steps: u32 = 0;
    while (c.choose(7, 0, 0).kind == .plain and steps < 1000) : (steps += 1) c.idle();
    return steps;
}

test "Controller: the longest rest ends, however much the rounds before it lost" {
    var c = lone();
    for (0..12) |_| {
        for (0..60) |_| c.observe(7, 0);
        const steps = rest(&c);
        try testing.expect(steps > 0 and steps <= 385);
    }
    try testing.expect(!c.tab.resting);
}

test "Controller: looks that read no draft come at growing distances, and near again once rounds have paid" {
    var c = lone();
    while (!c.tab.resting) c.observe(0, 0);
    const first = rest(&c);
    try testing.expect(first < 64);
    var last: u32 = 0;
    for (0..8) |_| {
        c.observe(0, 0);
        const steps = rest(&c);
        try testing.expect(steps >= last);
        last = steps;
    }
    try testing.expect(last > 24);
    for (0..6) |_| c.observe(4, 4);
    while (!c.tab.resting) c.observe(0, 0);
    try testing.expect(rest(&c) < 16);
}

test "Controller: a lone request leaves the choice of a block's rows to its drafter, also after refused ones" {
    var c = lone();
    c.acc.observe(4, 0, false);
    c.acc.observe(4, 0, false);
    const r = c.choose(5, 0, 0);
    try testing.expectEqual(Timing.Kind.draft, r.kind);
    try testing.expectEqual(@as(u32, 5), r.drafts);
    try testing.expectEqual(Timing.Kind.plain, c.choose(0, 0, 0).kind);
}

test "Controller: a request that shares its rounds leaves a block's rows to its drafter once the counts buy one" {
    var c: Controller = .{ .ladder = testLadder(4.5, 1.3, 3), .acc = .{ .prior = 0.7 }, .shared = true };
    for (0..6) |_| c.observe(5, 2);
    const rows = c.drafted(5).rows;
    try testing.expect(rows > 1 and rows < 6);
    const r = c.choose(5, 0, 0);
    try testing.expectEqual(Timing.Kind.draft, r.kind);
    try testing.expectEqual(@as(u32, 5), r.drafts);
}

test "Controller: beside others a plain step is not as cheap as a lone row, so drafts pay from the same odds as before" {
    const l = testLadder(4.5, 1.3, 3);
    const cheap = l.priced("8.4:9.1/12.5/13.8/15/16.4/16.7:12.2/15.6/16.8/18.3/19.7/20.6").?;
    try testing.expectApproxEqAbs(@as(f32, 2.1), cheap.loneRow(), 0.01);
    try testing.expectApproxEqAbs(@as(f32, 0), l.priced("10:10/11/12/13/14:13/14").?.loneRow(), 0.01);
    var c: Controller = .{ .ladder = cheap, .acc = .{ .prior = 0.5 } };
    try testing.expectEqual(@as(u32, 1), c.drafted(5).rows);
    c.shared = true;
    try testing.expect(c.drafted(5).rows > 1);
    c.acc.prior = 0.35;
    try testing.expectEqual(@as(u32, 1), c.drafted(5).rows);
}

test "Controller: a request that shares its rounds chooses by its counts alone" {
    var c = lone();
    _ = played(&c, 600, proseThenCode);
    while (!c.tab.resting) c.observe(4, 0);
    c.tab.pay = Tab.LEAST;
    var steps: u32 = 0;
    while (c.choose(7, 0, 0).kind == .plain and steps < 200) : (steps += 1) c.idle();
    const rested = steps;
    c.shared = true;
    for (0..4) |_| c.observe(4, 0);
    steps = 0;
    while (c.choose(7, 0, 0).kind == .plain) : (steps += 1) c.idle();
    try testing.expect(steps < 20 and rested > 20);
}
