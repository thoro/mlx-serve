//! DeepSeek-V4.1 DSpark rounds for several slots of one model at once: each slot drafts (its context's continuation,
//! or the stages, every slot's block in one pass), the group's verify rows are priced together
//! (`dflash_policy.chooseGroupRows`), one batched verify runs them, and each slot accepts under its own sampling and
//! keeps its accepted prefix. A slot alone ticks its solo round (`nextDspark`).

const std = @import("std");
const env = @import("../../../env.zig");
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../../sdk/util/log.zig");
const io_util = @import("../../../sdk/util/io_util.zig");
const dsv41_mod = @import("../../../plugins/deepseek_v41/deepseek_v41.zig");
const dflash_policy = @import("dflash/policy.zig");
const intree = @import("../plugin/intree.zig");
const modules = @import("../modules/call.zig");
const dspark = @import("dspark.zig");
const Generator = @import("../generate/generator.zig").Generator;
const DrafterStepResult = @import("drafter.zig").DrafterStepResult;
const Transformer = @import("../transformer.zig").Transformer;
const ForwardCtx = @import("../forward_ctx.zig").ForwardCtx;
const Scheduler = @import("../scheduler.zig").Scheduler;
const Slot = @import("../slot.zig").Slot;
const finishSlot = @import("../finish.zig").finishSlot;
const runSingleDecodeTick = @import("../decode.zig").runSingleDecodeTick;
const loopGuardTick = @import("../loop_stop.zig").loopGuardTick;
const publishSpeculativeBlock = @import("wiring.zig").publishSpeculativeBlock;
const slotSpecMode = @import("wiring.zig").slotSpecMode;
const capAcceptedForTokenBudget = @import("verify.zig").capAcceptedForTokenBudget;
const dsparkCopyLen = @import("verify.zig").dsparkCopyLen;
const shareAllocatorClear = @import("../generate/prefill_chunk.zig").shareAllocatorClear;
const specDecodeUnsupported = @import("verify.zig").specDecodeUnsupported;
const SamplingParams = @import("../sampling/params.zig").SamplingParams;
const sampleRows = @import("../sampling/lazy.zig").sampleRows;

/// Slots one group round carries: the states one batched call takes.
pub const MAX_SLOTS: usize = dsv41_mod.group_slots;
pub const default_slots = dsv41_mod.default_group_slots;

pub fn slotLimit(slot: *const Slot) ?usize {
    const mdl = intree.dsv41(slot.model.transformer orelse return null) orelse return null;
    return mdl.group_limit;
}

pub const groupSize = dsv41_mod.groupSize;

comptime {
    std.debug.assert(dflash_policy.MAX_GROUP_ROWS == dsv41_mod.batch_rows);
    std.debug.assert(dflash_policy.WIDE_GROUP_ROWS == dsv41_mod.dec_rows);
    std.debug.assert(dflash_policy.GROUP_SLOTS == MAX_SLOTS);
}

/// Whether `xfm` runs DSpark group rounds: a DeepSeek-V4.1 module with its stages that batches its states (resident,
/// unpaired). Its DSpark slots keep drafting beside company instead of yielding to the plain batch.
pub fn groupable(xfm: *const Transformer) bool {
    const m = intree.dsv41(xfm) orelse return false;
    // An exact model's DSpark slots join no group round, whose verify and accept run the batched kernels. With company
    // they yield to the plain batch after `COMPANY_YIELD_TICKS` (prefill_interleave), as any slot that does not group:
    // exact covers one request at a time.
    return m.dspark != null and m.pair == null and m.streamed == null and !dsv41_mod.exactServes(m);
}

/// Whether `xfm` keeps every request solo under exact (`MLX_SERVE_DSV41_EXACT=solo`, `dsv41.exactSolo`): the scheduler
/// batches none of its decode and its DSpark slots keep drafting beside company.
pub fn exactSolo(xfm: *const Transformer) bool {
    const m = intree.dsv41(xfm) orelse return false;
    return dsv41_mod.exactSolo(m);
}

/// Whether `slot` ticks DSpark rounds on a groupable model.
pub fn slotGroupable(slot: *const Slot) bool {
    const gen = if (slot.legacy_gen) |*g| g else return false;
    if (gen.spec_disabled_runtime or slotSpecMode(slot, gen) != .dspark) return false;
    return groupable(slot.model.transformer orelse return false);
}

/// The decode tick's DSpark slots on groupable models: one group round per model, `MAX_SLOTS` slots at a time; a slot
/// alone ticks solo.
pub fn runDsparkGroups(sch: *Scheduler, slots: []*Slot) !void {
    std.sort.pdq(*Slot, slots, {}, struct {
        fn lt(_: void, a: *Slot, b: *Slot) bool {
            return @intFromPtr(a.model) < @intFromPtr(b.model);
        }
    }.lt);
    var start: usize = 0;
    while (start < slots.len) {
        var end = start + 1;
        while (end < slots.len and slots[end].model == slots[start].model) end += 1;
        const limit = slotLimit(slots[start]).?;
        var g0 = start;
        while (g0 < end) {
            const sub = slots[g0..][0..groupSize(end - g0, limit)];
            if (sub.len == 1) try runSingleDecodeTick(sch, sub[0]) else try runGroupTick(sch, sub);
            g0 += sub.len;
        }
        start = end;
    }
}

fn runGroupTick(sch: *Scheduler, group: []*Slot) !void {
    var inner_err: ?anyerror = null;
    runGroupTickInner(sch, group) catch |e| {
        inner_err = e;
    };
    mlx.checkErrorDecode() catch |mlx_err| {
        log.err("[scheduler] DSpark group round aborted: MLX failure mid-generation ({s}) — failing these requests, the server keeps serving\n", .{@errorName(mlx_err)});
        for (group) |slot| slot.markError(@errorName(mlx_err));
        return;
    };
    if (inner_err) |e| return e;
}

const Previous = @import("group_tick.zig").Previous;

const Tick = struct {
    io: std.Io,
    last: i64,
    stage: i64 = 0,
    draft: i64 = 0,
    pick: i64 = 0,
    build: i64 = 0,
    wait: i64 = 0,
    accept: i64 = 0,
    commit: i64 = 0,
    slots: i64 = 0,
    policy: i64 = 0,
    launch: i64 = 0,
    taken: bool = false,
    alone: u64 = 0,
    widest: usize = 0,

    fn lap(t: *Tick) i64 {
        const now = io_util.nowUsMonotonic(t.io);
        defer t.last = now;
        return now - t.last;
    }
};

fn runGroupTickInner(sch: *Scheduler, group: []*Slot) !void {
    const Trace = struct {
        var previous: Previous = .{};
    };
    const trace = env.on(.DSV41_TICK);
    const start = if (trace) io_util.nowUsMonotonic(sch.io) else 0;
    var tick = Tick{ .io = sch.io, .last = start };
    const prev = if (trace) Trace.previous else undefined;
    if (trace) Trace.previous.end = 0;
    var live: [MAX_SLOTS]*Slot = undefined;
    var gens: [MAX_SLOTS]*Generator = undefined;
    var allocs: [MAX_SLOTS]std.mem.Allocator = undefined;
    var n: usize = 0;
    for (group) |slot| {
        const gen = &slot.legacy_gen.?;
        if (try loopGuardTick(sch, slot, gen)) continue;
        const entry = enter(gen, slot.allocator) catch |e| {
            slot.markError(@errorName(e));
            continue;
        };
        switch (entry) {
            .ready => {
                live[n] = slot;
                gens[n] = gen;
                allocs[n] = slot.allocator;
                n += 1;
            },
            .emitted => |tok| publishSpeculativeBlock(sch, slot, gen, &.{tok}),
            .done => finishSlot(sch, slot, gen.finish_reason),
        }
    }
    if (n == 0) return;
    if (n == 1) return runSingleDecodeTick(sch, live[0]);
    var results: [MAX_SLOTS]DrafterStepResult = undefined;
    const timed = trace and n >= default_slots;
    const guards = if (timed) tick.lap() else 0;
    try modules.call("dspark_group_round", .{ gens[0..n], allocs[0..n], results[0..n], if (timed) &tick else null });
    const cleanup = if (timed) tick.lap() else 0;
    for (live[0..n], gens[0..n], results[0..n]) |slot, gen, r| {
        defer slot.allocator.free(r.tokens);
        publishSpeculativeBlock(sch, slot, gen, r.tokens);
    }
    if (timed) {
        const publish = tick.lap();
        var ids: [MAX_SLOTS]u64 = @splat(0);
        for (live[0..n], ids[0..n]) |slot, *id| id.* = slot.request_id;
        log.info("[dspark-group] tick_us sched={d} guards={d} stage={d} draft={d} taken={d} pick={d} build={d} wait={d} accept={d} commit={d} slots={d} policy={d} launch={d} cleanup={d} publish={d} alone={d} widest={d}\n", .{
            prev.interval(ids[0..n], start), guards, tick.stage, tick.draft, @intFromBool(tick.taken), tick.pick, tick.build, tick.wait, tick.accept, tick.commit, tick.slots, tick.policy, tick.launch, cleanup, publish, tick.alone, tick.widest,
        });
        Trace.previous = .{ .ids = ids, .n = n, .end = io_util.nowUsMonotonic(sch.io) };
    }
}

const Entry = union(enum) { ready, emitted: u32, done };

/// `nextDspark`'s way in: a pipelined token still in flight is published first (the slot joins the next round), a
/// stopped request ends; else the slot stands at the spec invariant.
fn enter(gen: *Generator, allocator: std.mem.Allocator) !Entry {
    if (gen.done) return .done;
    if (specDecodeUnsupported(gen.sampling, gen.logprobs_n)) return error.SpecDecodeUnsupported;
    if (gen.has_pending_logits or gen.has_pending_token) switch (try gen.drainPipelineForSpec(allocator)) {
        .drained => |tok| return .{ .emitted = tok },
        .stopped => return .done,
        .already_clean, .stay_disabled => return error.PipelineHalfState,
    };
    if (try gen.checkStop()) return .done;
    return .ready;
}

const Kind = enum { plain, copy, stage };

const Pricing = enum {
    fitted,
    measured,
    raw_head,

    fn forRound(force: ?u32, bucketed: bool) Pricing {
        if (force != null or bucketed or !env.on(.DSV41_GROUP_COSTS)) return .fitted;
        return if (env.on(.DSV41_GROUP_RAW_HEAD)) .raw_head else .measured;
    }

    fn stageRates(self: Pricing, gen: *const Generator, logits: []const f32, out: []f32) void {
        if (self == .raw_head) {
            if (!raw_logged and logits.len != 0) {
                raw_logged = true;
                log.info("[dspark-group] raw head engaged: a staged slot's drafts are priced at the head's sigmoid\n", .{});
            }
            return dflash_policy.headRates(logits, out);
        }
        const pol = if (gen.dspark_pol) |*p| p else return @memset(out, 1);
        for (logits, out) |c, *o| o.* = pol.calib.probability(dspark.sigmoid(c));
        if (self == .measured) dflash_policy.floorMeasured(&pol.acc, out);
    }
};

fn greedyHeadPicks(gens: []const *Generator, depths: []const u32, vocab: usize) ?dsv41_mod.HeadPicks {
    var picks: dsv41_mod.HeadPicks = .{};
    for (gens, depths, 0..) |gen, depth, k| {
        if (gen.dspark_stochastic or gen.logprobs_n != 0) return null;
        if (depth == 0) {
            // A plain slot draws with sampleRows. Positive-temperature top-k=1 still runs its sampler.
            if (!(gen.sampling.temperature < 0.01)) return null;
            if (gen.sampling.suppress_mask) |mask| {
                const shape = mlx.getShape(mask);
                if (shape.len != 1 or shape[0] != vocab or mlx.mlx_array_dtype(mask) != .bool_ or !picks.maskSlot(k, mask)) return null;
            }
        }
    }
    return picks;
}

/// One DSpark round for each of `gens` (slots of one DeepSeek-V4.1 model, each at the spec invariant): its drafts, the
/// verify rows the group's pricing buys, one batched verify, its accept under its own sampling, its kept prefix.
/// `out[k]` is `gens[k]`'s committed block, its tokens owned through `allocs[k]`.
pub fn moduleGroupRound(gens: []const *Generator, allocs: []const std.mem.Allocator, out: []DrafterStepResult) !void {
    return moduleGroupRoundTimed(gens, allocs, out, null);
}

/// The timer crosses the engine/module boundary with the call, including in a split build.
pub fn moduleGroupRoundTimed(gens: []const *Generator, allocs: []const std.mem.Allocator, out: []DrafterStepResult, tick: ?*Tick) !void {
    if (gens.len == 0) return error.Dsv41BatchUnsupported;
    const round_watch = io_util.Stopwatch.init(gens[0].timer.io);
    const n = gens.len;
    const xfm = gens[0].xfm;
    const mdl = intree.dsv41(xfm).?;
    if (n > mdl.group_limit) return error.Dsv41BatchUnsupported;
    const gpa = allocs[0];
    var ctxs: [MAX_SLOTS]*ForwardCtx = undefined;
    for (gens, ctxs[0..n]) |g, *c| c.* = &g.ctx;
    var states: [MAX_SLOTS]*dsv41_mod.State = undefined;
    var ids: [MAX_SLOTS]u64 = undefined;
    if (!intree.dsv41States(xfm, ctxs[0..n], states[0..n], ids[0..n])) return error.Dsv41BatchUnsupported;

    // Drafts: the context's continuation where it holds one, else the stages for every slot that drafts, in one pass.
    var kinds: [MAX_SLOTS]Kind = undefined;
    var drafts: [MAX_SLOTS]dsv41_mod.DsparkDraft = undefined;
    var caps: [MAX_SLOTS]u32 = undefined;
    var suffix: [MAX_SLOTS]u32 = @splat(0);
    var made: usize = 0;
    defer for (drafts[0..made]) |*d| d.deinit(gpa);
    var staged: [MAX_SLOTS]usize = undefined;
    var n_stage: usize = 0;
    // `dspark-force-depth`: every slot drafts and verifies min(K, drafted) drafts; K = 0 is the group's plain step.
    const force = dspark.forcedDepth();
    // `MLX_SERVE_DSV41_GROUP_BUCKETS`: the verify's rows in all and the slots that draft, from each slot's own counts.
    const bucketed = force == null and env.on(.MLX_SERVE_DSV41_GROUP_BUCKETS);
    // `dsv41-group-costs`: the rows priced on the round costs this process measures, at the group's own rate.
    const pricing = Pricing.forRound(force, bucketed);
    const measured = pricing != .fitted;
    const conf_trace = env.on(.DSPARK_CONF_TRACE);
    const gm = &xfm.dspark_group_measured;
    const block = dsv41_mod.groupBlock(mdl);
    // Measured: a slot's own backoff decides whether it would draft, the group's whether any slot does this round.
    const group_drafts = !measured or gm.mayDraft();
    for (gens, 0..) |gen, k| {
        const t1 = gen.next_token_id;
        caps[k] = capAcceptedForTokenBudget(std.math.maxInt(u32), gen.completion_tokens, gen.max_tokens);
        const idx = try gen.mtpLookupIndex(allocs[k]);
        const found = idx.matchBest(t1, @intCast(dsv41_mod.maxVerifyDrafts(mdl)));
        const copy = if (force == 0) 0 else dsparkCopyLen(found, gen.max_tokens -| gen.completion_tokens -| 1, mdl.ds_block);
        const stage = copy == 0 and (if (gen.dspark_pol) |*pol| pol.drafting.groupStages(force, bucketed) else force != 0) and group_drafts;
        kinds[k] = if (copy > 0) .copy else if (stage) .stage else .plain;
        const ids_k = try gpa.alloc(u32, copy + 1);
        ids_k[0] = t1;
        if (copy > 0) {
            @memcpy(ids_k[1..], found.?.draft[0..copy]);
            suffix[k] = found.?.suffix;
        }
        drafts[k] = .{ .ids = ids_k, .len = copy, .logits = &.{}, .confidence = &.{} };
        made += 1;
    }
    const bcost = &xfm.dspark_bucket_cost;
    var depth: [MAX_SLOTS]u32 = @splat(0);
    // The round's expected tokens, by the plan that chose its rows (none for a forced depth).
    var expect: f32 = 0;
    if (bucketed) {
        if (!buckets_logged) {
            const t = dflash_policy.BucketCost.SEED;
            log.info("[dspark-group] bucketed verify engaged: rows 16/24/32/48/64 at 16 slots seeded {d:.1}/{d:.1}/{d:.1}/{d:.1}/{d:.1} ms and draft {d:.1} ms for 16 slots, then measured; up to {d} drafts a slot; a round drafts only to beat the plain step by {d:.0}%\n", .{ t[0], t[1], t[2], t[3], t[4], bcost.draftMs(16), dflash_policy.BUCKET_DEPTH, 100 * dflash_policy.WIDE_MARGIN });
            buckets_logged = true;
        }
        expect = planGroupBuckets(gens, kinds[0..n], drafts[0..n], caps[0..n], suffix[0..n], block, bcost, depth[0..n]);
        // A slot the plan gives no draft runs its one row.
        for (kinds[0..n], depth[0..n]) |*kind, d| if (kind.* == .stage and d == 0) {
            kind.* = .plain;
        };
    }
    for (kinds[0..n], 0..) |kind, k| if (kind == .stage) {
        staged[n_stage] = k;
        n_stage += 1;
    };
    if (tick) |t| t.stage = t.lap();
    var draft_ms: f32 = 0;
    if (n_stage < 2) dsv41_mod.dropGroupAhead(mdl);
    if (n_stage > 0) {
        const draft_watch = io_util.Stopwatch.init(gens[0].timer.io);
        defer draft_ms = msOf(draft_watch.read());
        var sts: [MAX_SLOTS]*dsv41_mod.State = undefined;
        var t1s: [MAX_SLOTS]u32 = undefined;
        var sids: [MAX_SLOTS]u64 = undefined;
        for (staged[0..n_stage], 0..) |k, i| {
            sts[i] = states[k];
            sids[i] = ids[k];
            t1s[i] = gens[k].next_token_id;
        }
        var blocks: [MAX_SLOTS]dsv41_mod.DsparkDraft = undefined;
        const taken = try dsv41_mod.takeGroupAhead(mdl, gpa, sts[0..n_stage], sids[0..n_stage], t1s[0..n_stage], blocks[0..n_stage]);
        if (tick) |t| t.taken = taken;
        if (!taken)
            try dsv41_mod.dsparkDraftBatched(mdl, gpa, sts[0..n_stage], sids[0..n_stage], t1s[0..n_stage], false, blocks[0..n_stage]);
        for (staged[0..n_stage], blocks[0..n_stage]) |k, b| {
            drafts[k].deinit(gpa);
            drafts[k] = b;
        }
    }
    // From the drafts on the host to the verify's call: the GPU waits.
    if (tick) |t| t.draft = t.lap();
    const pick_watch = io_util.Stopwatch.init(gens[0].timer.io);

    // Price each slot's drafts only up to its token budget.
    var probs: [MAX_SLOTS][dflash_policy.MAX_DRAFTS]f32 = undefined;
    var p: [MAX_SLOTS][]const f32 = undefined;
    for (gens, drafts[0..n], kinds[0..n], 0..) |gen, d, kind, k| {
        const avail = @min(d.len, caps[k], dflash_policy.MAX_DRAFTS);
        const rates = probs[k][0..avail];
        switch (kind) {
            .stage => pricing.stageRates(gen, d.confidence[0..avail], rates),
            .copy => @memset(rates, if (gen.dspark_pol) |*pol| pol.copy.probability(suffix[k]) else 1),
            .plain => {},
        }
        p[k] = rates;
    }
    const cost = &xfm.dspark_group_cost;
    var rows_k: [MAX_SLOTS]u32 = undefined;
    if (force) |f| {
        _ = dflash_policy.forcedGroupRows(p[0..n], f, rows_k[0..n]);
    } else if (bucketed) {
        for (rows_k[0..n], depth[0..n], p[0..n]) |*r, d, pk| r.* = @min(d, @as(u32, @intCast(pk.len)));
    } else if (measured) {
        var extra: [dflash_policy.GroupMeasured.EXTRA + 1]f32 = undefined;
        gm.extraCosts(&extra);
        expect = dflash_policy.chooseGroupRowsAt(p[0..n], &extra, gm.rateAt(n), rows_k[0..n]);
    } else {
        const costs = cost.costs(n);
        expect = dflash_policy.chooseGroupRows(p[0..n], &costs, rows_k[0..n]);
    }
    var chunks: [MAX_SLOTS][]const u32 = undefined;
    var rows: usize = 0;
    for (drafts[0..n], rows_k[0..n], chunks[0..n]) |*d, b, *ch| {
        d.len = b;
        ch.* = d.ids[0 .. b + 1];
        rows += b + 1;
    }

    // One verify: a round that verifies no draft is the group's plain step, with nothing to roll back.
    const pick_ms = msOf(pick_watch.read());
    const verify_watch = io_util.Stopwatch.init(gens[0].timer.io);
    const drafted = rows > n;
    const picks = if (mdl.head_argmax_gather) greedyHeadPicks(gens, rows_k[0..n], mdl.vocab) else null;
    if (tick) |t| t.pick = t.lap();
    const head = try dsv41_mod.extendBatchedOutput(mdl, gpa, states[0..n], ids[0..n], chunks[0..n], drafted, picks);
    defer _ = mlx.mlx_array_free(head);
    if (tick) |t| t.build = t.lap();
    // Each slot's accept on its own rows. A slot's `t1` alone draws its next token with the others' in one batch, as the
    // plain batched tick does.
    var greedy = false;
    for (gens, rows_k[0..n]) |g, b| greedy = greedy or (b > 0 and !g.dspark_stochastic);
    const best: []const i32 = if (picks != null) try readIds(gpa, head) else if (greedy) try argmaxRows(gpa, head, mdl.s) else &.{};
    defer gpa.free(best);
    if (tick) |t| t.wait = t.lap();
    var accepted: [MAX_SLOTS]u32 = @splat(0);
    var next: [MAX_SLOTS]u32 = undefined;
    var draw_rows: [MAX_SLOTS]mlx.mlx_array = undefined;
    var draw_params: [MAX_SLOTS]SamplingParams = undefined;
    var draw_slot: [MAX_SLOTS]usize = undefined;
    var n_draw: usize = 0;
    defer for (draw_rows[0..n_draw]) |r| {
        _ = mlx.mlx_array_free(r);
    };
    var off: usize = 0;
    for (gens, chunks[0..n], 0..) |gen, ch, k| {
        defer off += ch.len;
        if (ch.len == 1 and picks != null) {
            next[k] = @intCast(best[off]);
            gen.sampling.draw +%= 1;
        } else if (ch.len == 1) {
            const row = try rowsOf(head, off, 1, mdl.vocab, mdl.s);
            defer _ = mlx.mlx_array_free(row);
            var r = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(r);
            try mlx.check(mlx.mlx_reshape(&r, row, &[_]c_int{ 1, 1, @intCast(mdl.vocab) }, 3, mdl.s));
            draw_rows[n_draw] = r;
            draw_params[n_draw] = gen.sampling;
            draw_slot[n_draw] = k;
            n_draw += 1;
        } else if (gen.dspark_stochastic) {
            const rows_l = try rowsOf(head, off, ch.len, mdl.vocab, mdl.s);
            defer _ = mlx.mlx_array_free(rows_l);
            const v = try dspark.stochasticVerdict(gen, rows_l, ch, mdl.vocab, caps[k], null, dspark.draftRule(gen.dspark_typical, kinds[k] == .copy));
            accepted[k] = v.accepted;
            next[k] = v.next_token;
        } else {
            const v = dsv41_mod.greedyVerdict(best[off..][0..ch.len], ch[1..], caps[k]);
            accepted[k] = v.accepted;
            next[k] = v.next;
        }
    }
    if (n_draw > 0) {
        var drawn: [MAX_SLOTS]i32 = undefined;
        try sampleRows(drawn[0..n_draw], draw_rows[0..n_draw], draw_params[0..n_draw], mdl.s);
        for (draw_slot[0..n_draw], drawn[0..n_draw], draw_params[0..n_draw]) |k, t, sp| {
            next[k] = @intCast(t);
            gens[k].sampling.draw = sp.draw;
        }
    }
    if (tick) |t| t.accept = t.lap();
    dsv41_mod.hostRead(mdl, if (drafted) .group_verify else .group_plain);
    const verify_ms = msOf(verify_watch.read());
    cost.sample(n, rows, verify_ms);
    if (bucketed) {
        bcost.sample(n, rows, verify_ms);
        bcost.sampleDraft(n_stage, draft_ms);
    }
    var kept: usize = n;
    for (accepted[0..n]) |a| kept += a;
    log.debug("[dspark-group] slots={d} rows={d} kept={d} verify={d:.1}ms draft={d:.1}ms staged={d} pick={d:.2}ms expect={d:.1}\n", .{ n, rows, kept, verify_ms, draft_ms, n_stage, pick_ms, expect });

    // Each slot keeps its prefix and teaches its counts. Outside buckets it also teaches its drafting backoff what
    // drafting cost the round (its share of the draft, its rows) against what its accepted drafts saved (the group's
    // plain step a token).
    var done: usize = 0;
    errdefer for (out[0..done], allocs[0..done]) |r, a| a.free(r.tokens);
    // Every slot's kept prefix at once: their DSpark windows' rows in one batch.
    if (drafted) {
        var keeps: [MAX_SLOTS]usize = undefined;
        for (keeps[0..n], accepted[0..n]) |*kp, a| kp.* = a + 1;
        const before = if (tick != null) mdl.group_wait.commits_alone else 0;
        try dsv41_mod.finishVerifyGroup(mdl, gpa, states[0..n], ids[0..n], keeps[0..n]);
        if (tick) |t| {
            t.alone = mdl.group_wait.commits_alone - before;
            t.widest = std.mem.max(usize, keeps[0..n]);
        }
    }
    if (tick) |t| t.commit = t.lap();
    for (gens, states[0..n], drafts[0..n], kinds[0..n], 0..) |gen, st, d, kind, k| {
        const tokens = try allocs[k].dupe(u32, d.ids[0 .. accepted[k] + 1]);
        out[k] = (try gen.commitDsparkRound(allocs[k], .{ .tokens = tokens, .accepted = accepted[k], .next_token = next[k] }, st.n)).?;
        done += 1;
        // Its clear, if it made one, returned the process's pool for every slot: they all restart their clocks.
        shareAllocatorClear(gens, k);
        switch (kind) {
            .stage => {
                if (conf_trace) dspark.logConf(k, d.confidence, d.len, accepted[k]);
                if (gen.dspark_pol) |*pol| for (d.confidence[0..d.len], 0..) |c, j| {
                    if (j > accepted[k]) break;
                    pol.calib.observe(dspark.sigmoid(c), j < accepted[k]);
                };
                gen.dspark_stats.record(@intCast(d.len), accepted[k]);
                if (bucketed) if (gen.dspark_pol) |*pol| bcost.learn(&pol.acc, @intCast(d.len), accepted[k]);
                if (measured) if (gen.dspark_pol) |*pol| pol.acc.observe(@intCast(d.len), accepted[k]);
            },
            .copy => {
                gen.dspark_copies += 1;
                gen.dspark_copy_drafted += d.len;
                gen.dspark_copy_accepted += accepted[k];
                if (gen.dspark_pol) |*pol| pol.copy.observe(suffix[k], @intCast(d.len), accepted[k]);
            },
            .plain => gen.dspark_plain += 1,
        }
        // A slot that drafted nothing this round fades its counts toward the model's rate, so it is staged again when
        // the model's staged slots say its drafts would pay.
        if (bucketed and kind != .stage) if (gen.dspark_pol) |*pol| pol.acc.idle();
        gen.dspark_group_rounds += 1;
    }
    if (tick) |t| t.slots = t.lap();
    if (bucketed) {
        if (n_stage == 0) bcost.quiet();
        return;
    }
    if (measured) {
        // The table, the rate and the group's backoff learn the round; each staged slot's backoff is charged its drafts.
        var r: dflash_policy.GroupMeasured.Round = .{ .slots = n, .staged = n_stage, .block = block, .rows = rows, .kept = kept, .held = !group_drafts, .verify_ms = verify_ms, .draft_ms = draft_ms, .round_ms = msOf(round_watch.read()) };
        for (kinds[0..n], rows_k[0..n], accepted[0..n]) |kind, b, a| if (kind == .stage) {
            r.drafted += b;
            r.gained += a;
        };
        if (gm.learn(r)) |w| {
            const per: f32 = @floatFromInt(w.rounds);
            log.info("[dspark-group] measured costs: plain {d:.1} ms at 16 slots, draft rows add {d:.1} ms for the first and {d:.2} ms a row after, draft {d:.1} ms at 16 staged (block {d}); last {d} rounds a round: {d:.1} slots, {d:.1} rows, {d:.1} kept, {d:.1} staged, {d} held plain by the group; {d:.0} tok/s\n", .{ gm.plainMs(16), gm.extraMs(1), gm.rowSlope(32), gm.draftMs(16, block), block, w.rounds, w.slots / per, w.rows / per, w.kept / per, w.staged / per, w.held, 1000 * gm.rateAt(n) });
        }
        for (gens, kinds[0..n], p[0..n], rows_k[0..n]) |gen, kind, pk, b| if (kind == .stage) if (gen.dspark_pol) |*pol| gm.chargeSlot(&pol.drafting, pk[0..b], r);
        if (tick) |t| t.policy = t.lap();
        if (env.on(.DSV41_DRAFT_AHEAD)) launchNextGroupDraft(gens, allocs, states[0..n], ids[0..n], mdl, gm);
        if (tick) |t| t.launch = t.lap();
        return;
    }
    const token_ms = cost.ms(n, n) / @as(f32, @floatFromInt(n));
    for (gens, kinds[0..n], accepted[0..n], rows_k[0..n]) |gen, kind, a, b| if (kind == .stage) if (gen.dspark_pol) |*pol| {
        const spent = draft_ms / @as(f32, @floatFromInt(n_stage)) + @as(f32, @floatFromInt(b)) * cost.rowMs();
        pol.drafting.record(@as(f32, @floatFromInt(a)) * token_ms, spent);
    };
}

var buckets_logged = false;
var raw_logged = false;

/// `dsv41-draft-ahead`: the slots the next group round will draft from the stages, as that round decides (its gate and
/// each slot's backoff owe no plain round, no copy is due, the slot goes on), drafted now, before the engine's tick.
fn launchNextGroupDraft(gens: []const *Generator, allocs: []const std.mem.Allocator, states: []const *dsv41_mod.State, ids: []const u64, mdl: *dsv41_mod.Dsv41Model, gm: *dflash_policy.GroupMeasured) void {
    if (gm.gate.owed != 0) return;
    var sts: [MAX_SLOTS]*dsv41_mod.State = undefined;
    var sids: [MAX_SLOTS]u64 = undefined;
    var t1s: [MAX_SLOTS]u32 = undefined;
    var n: usize = 0;
    for (gens, allocs, states, ids) |gen, alloc, st, id| {
        // A slot that ends before the next round leaves its group: the take matches the rest.
        if (gen.done) continue;
        const pol = if (gen.dspark_pol) |*pol| pol else continue;
        if (pol.drafting.owed != 0) continue;
        const t1 = gen.next_token_id;
        if (std.mem.indexOfScalar(u32, gen.eos_token_ids, t1) != null) continue;
        const idx = gen.mtpLookupIndex(alloc) catch return;
        if (dsparkCopyLen(idx.matchBest(t1, @intCast(dsv41_mod.maxVerifyDrafts(mdl))), gen.max_tokens -| gen.completion_tokens -| 1, mdl.ds_block) > 0) continue;
        sts[n] = st;
        sids[n] = id;
        t1s[n] = t1;
        n += 1;
    }
    if (n < 2) return;
    dsv41_mod.launchGroupAhead(mdl, allocs[0], sts[0..n], sids[0..n], t1s[0..n]) catch |e| log.warn("[dsv41-draft-ahead] group draft not launched: {s}\n", .{@errorName(e)});
}

/// `dflash_policy.planBuckets` over the group's slots: a copy's survival from its match (`CopyStats`), a stage slot's
/// from its own acceptance counts (`DflashPol.acc`) weighed against the model's (`BucketCost.rates`) over the stages'
/// block, a plain slot none; never past a slot's token budget. Writes each slot's drafts to verify to `depth`; returns
/// the plan's expected tokens.
fn planGroupBuckets(gens: []const *Generator, kinds: []const Kind, drafts: []const dsv41_mod.DsparkDraft, caps: []const u32, suffix: []const u32, block: usize, cost: *const dflash_policy.BucketCost, depth: []u32) f32 {
    var surv: [MAX_SLOTS][dflash_policy.MAX_DRAFTS]f32 = undefined;
    var s: [MAX_SLOTS][]const f32 = undefined;
    var stages: [MAX_SLOTS]bool = undefined;
    for (gens, kinds, drafts, caps, suffix, 0..) |gen, kind, d, cap, sfx, k| {
        const len: usize = switch (kind) {
            .plain => 0,
            .copy => d.len,
            .stage => block,
        };
        const ps = surv[k][0..@min(len, cap, dflash_policy.MAX_DRAFTS)];
        if (gen.dspark_pol) |*pol| switch (kind) {
            .copy => @memset(ps, pol.copy.probability(sfx)),
            .stage => cost.rates(&pol.acc, ps),
            .plain => {},
        } else @memset(ps, 1);
        var alive: f32 = 1;
        for (ps) |*x| {
            alive *= x.*;
            x.* = alive;
        }
        s[k] = ps;
        stages[k] = kind == .stage;
    }
    return dflash_policy.planBuckets(s[0..gens.len], stages[0..gens.len], cost, depth).tokens;
}

/// Rows [lo, lo + n) of `logits` `[R, V]` (caller frees).
fn rowsOf(logits: mlx.mlx_array, lo: usize, n: usize, vocab: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_slice(&o, logits, &[_]c_int{ @intCast(lo), 0 }, 2, &[_]c_int{ @intCast(lo + n), @intCast(vocab) }, 2, &[_]c_int{ 1, 1 }, 2, s));
    return o;
}

/// Every row's argmax of `logits` `[R, V]` on the host (caller frees).
fn argmaxRows(gpa: std.mem.Allocator, logits: mlx.mlx_array, s: mlx.mlx_stream) ![]i32 {
    var am = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(am);
    try mlx.check(mlx.mlx_argmax_axis(&am, logits, -1, false, s));
    var am32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(am32);
    try mlx.check(mlx.mlx_astype(&am32, am, .int32, s));
    return readIds(gpa, am32);
}

fn readIds(gpa: std.mem.Allocator, ids: mlx.mlx_array) ![]i32 {
    try mlx.check(mlx.mlx_array_eval(ids));
    const data = mlx.mlx_array_data_int32(ids) orelse return error.NoData;
    return gpa.dupe(i32, data[0..mlx.mlx_array_size(ids)]);
}

fn msOf(ns: u64) f32 {
    return @as(f32, @floatFromInt(ns)) / std.time.ns_per_ms;
}

test "dsv41 head argmax gather uses rows for mixed sampling and logprobs" {
    var a: Generator = undefined;
    var b: Generator = undefined;
    a.dspark_stochastic = false;
    a.logprobs_n = 0;
    a.sampling = .{ .temperature = 0 };
    b.dspark_stochastic = false;
    b.logprobs_n = 0;
    b.sampling = .{ .temperature = 0 };
    const gens = [_]*Generator{ &a, &b };
    try std.testing.expect(greedyHeadPicks(&gens, &.{ 2, 0 }, 5) != null);
    b.dspark_stochastic = true;
    try std.testing.expect(greedyHeadPicks(&gens, &.{ 2, 2 }, 5) == null);
    b.dspark_stochastic = false;
    b.logprobs_n = 1;
    try std.testing.expect(greedyHeadPicks(&gens, &.{ 2, 0 }, 5) == null);
    b.logprobs_n = 0;
    b.sampling = .{ .temperature = 0.6, .top_k = 1 };
    try std.testing.expect(greedyHeadPicks(&gens, &.{ 2, 0 }, 5) == null);
    try std.testing.expect(greedyHeadPicks(&gens, &.{ 2, 1 }, 5) != null);
}

test {
    _ = @import("group_tick.zig");
}

test "dsv41 tick draft ubench: 16 slots check loops and look up a continuation twice around a draft" {
    if (env.get(.DSV41_DEC_UBENCH) == null) return error.SkipZigTest;
    const guard = @import("../../../sdk/request/loop_guard.zig");
    const Index = @import("mtp_lookup.zig").Index;
    const count = 96;
    for ([_]usize{ 1024, 113 }) |period| {
        var ids: [16][count * 4 + 33]u32 = undefined;
        var indices: [16]Index = @splat(Index.init(std.heap.c_allocator));
        defer for (&indices) |*idx| idx.deinit();
        for (&ids, &indices, 0..) |*row, *idx, k| {
            for (row, 0..) |*x, j| x.* = @intCast(k * 1024 + j % period);
            try idx.extend(row[0..32]);
        }
        var guard_ns: [count]u64 = undefined;
        var lookup_ns: [count]u64 = undefined;
        var hits: usize = 0;
        for (0..count) |r| {
            const n = 32 + 4 * (r + 1);
            const watch = io_util.Stopwatch.init(std.testing.io);
            for (&ids) |*row| try std.testing.expect(guard.degenerateTail(row[32..n], 4) == null);
            guard_ns[r] = watch.read();
            for (&indices, &ids) |*idx, *row| {
                try idx.extend(row[n - 4 .. n]);
                hits += @intFromBool(idx.matchBest(row[n], 15) != null);
            }
            for (&indices, &ids) |*idx, *row| hits += @intFromBool(idx.matchBest(row[n], 15) != null);
            lookup_ns[r] = watch.read() - guard_ns[r];
        }
        try std.testing.expectEqual(period == 113, hits > 0);
        std.mem.sort(u64, &guard_ns, {}, std.sort.asc(u64));
        std.mem.sort(u64, &lookup_ns, {}, std.sort.asc(u64));
        std.debug.print("\n[tick-prelude] hits={d} guard_ns={d}/{d} extend_lookup_twice_ns={d}/{d}\n", .{ hits, guard_ns[count / 2], guard_ns[count * 9 / 10], lookup_ns[count / 2], lookup_ns[count * 9 / 10] });
    }
}

test "dsv41 group slots: the pair's raw head gives 32 extra rows to the 16 strongest slots" {
    const diag = env.override(.MLX_SERVE_DIAG, env.dsv41_pair_diag);
    defer diag.restore();
    try std.testing.expectEqual(32, try dsv41_mod.groupLimit());
    try std.testing.expect(!env.on(.DSPARK_CONF_TRACE));
    const pricing = Pricing.forRound(null, false);
    try std.testing.expectEqual(Pricing.raw_head, pricing);
    try std.testing.expectEqual(Pricing.fitted, Pricing.forRound(3, false));
    try std.testing.expectEqual(Pricing.fitted, Pricing.forRound(null, true));

    // Both the calibration bin and the measured floor favor the weak drafts.
    var gen: Generator = undefined;
    gen.dspark_pol = dspark.dsparkPolicy(.{}, 0);
    for (0..12) |_| {
        gen.dspark_pol.?.acc.observe(3, 3);
        gen.dspark_pol.?.calib.observe(dspark.sigmoid(-4), true);
    }
    var probs: [32][3]f32 = undefined;
    var p: [32][]const f32 = undefined;
    for (&probs, &p, 0..) |*row, *slot, k| {
        const logits: [3]f32 = @splat(if (k < 16) -4 else 1.5);
        pricing.stageRates(&gen, &logits, row);
        slot.* = row;
    }
    const gm: dflash_policy.GroupMeasured = .{};
    var extra: [dflash_policy.GroupMeasured.EXTRA + 1]f32 = undefined;
    gm.extraCosts(&extra);
    var drafts: [32]u32 = undefined;
    _ = dflash_policy.chooseGroupRowsAt(&p, &extra, gm.rateAt(32), &drafts);
    for (drafts, 0..) |count, k| try std.testing.expectEqual(@as(u32, if (k < 16) 0 else 2), count);

    env.set(.MLX_SERVE_DIAG, "dsv41-group-raw-head");
    try std.testing.expectEqual(Pricing.fitted, Pricing.forRound(null, false));
    env.set(.MLX_SERVE_DIAG, "dsv41-group-costs");
    const measured = Pricing.forRound(null, false);
    try std.testing.expectEqual(Pricing.measured, measured);
    measured.stageRates(&gen, &.{-4}, probs[0][0..1]);
    try std.testing.expectEqual(1, probs[0][0]);
}
