//! The served model's own block drafter (`SpecHooks.native_drafter`) on the generator's DSpark rounds, against a
//! test drafter over the llama plugin that never drafts: each round forwards `t1` through the served trunk and hands
//! its argmax back, so the rounds decode the plain served stream. A forced commit (the reasoning budget's closer)
//! leaves its last token in the model's state: the next round publishes it and never feeds it to the drafter again.
//! A second test drafter verifies several rows on the slot's own cache (`Forward.caches`) and leaves the rejected ones
//! there: the engine's settle drops them (`NativeDrafter`'s rows rule), so every layer holds the committed positions
//! after each round, on every tick, and in what the request leaves for the prefix cache; a group round of two slots
//! settles each the same way. A third breaks the rule.

const std = @import("std");
const abi = @import("../../../abi/plugin.zig");
const ablation_req = @import("../../../sdk/request/ablation.zig");
const env = @import("../../../env.zig");
const driver = @import("driver.zig");
const distributed = @import("../cluster/distributed.zig");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const fixture = @import("../../../sdk/bases/proof/fixture.zig");
const llama = @import("../../../plugins/llama/plugin.zig");
const proof = @import("proof.zig");
const rounds = @import("../../../sdk/spec/rounds.zig");
const ForwardCtx = @import("../forward_ctx.zig").ForwardCtx;
const CaptureLayers = @import("../forward_ctx.zig").CaptureLayers;
const plain_step = @import("../generate/plain_step.zig");
const Generator = @import("../generate/generator.zig").Generator;
const Tokenizer = @import("../../../sdk/tokenizer/tokenizer.zig").Tokenizer;
const Transformer = @import("../transformer.zig").Transformer;
const Scheduler = @import("../scheduler.zig").Scheduler;
const Slot = @import("../slot.zig").Slot;
const LoadedModel = @import("../../../host/registry/registry.zig").LoadedModel;
const MeteredReader = @import("../../../testing/metered_reader.zig").MeteredReader;
const runDecodeTick = @import("../decode.zig").runDecodeTick;
const specYieldTick = @import("../prefill_interleave.zig").specYieldTick;
const interleaveDecodeTick = @import("../prefill_interleave.zig").interleaveDecodeTick;
const releasePluginSlot = @import("../finish.zig").releasePluginSlot;
const settle = @import("settle.zig");
const dspark = @import("../spec/dspark.zig");
const SamplingParams = @import("../sampling/params.zig").SamplingParams;
const lazy = @import("../sampling/lazy.zig");
const gumbel = @import("../sampling/gumbel_reject.zig");
const probsAllPositions = @import("../sampling/spec_sampling.zig").probsAllPositions;
const mtpBatchedAcceptGraph = @import("../spec/mtp/batched_graph.zig").mtpBatchedAcceptGraph;

const testing = std.testing;

/// The served trunk the test drafter forwards on, and the request's context.
var trunk: struct { x: *Transformer = undefined, ctx: *ForwardCtx = undefined } = .{};

/// The stop ids the test drafter's last round was handed, and the rounds it has run.
var seen_stops: [8]u32 = undefined;
var seen_stop_count: usize = 0;
var rounds_run: usize = 0;

/// A ladder on which a block that lands pays: a round costs little over a plain step.
fn cheapLadder() rounds.Ladder {
    var l: rounds.Ladder = .{ .plain = 10, .copies = undefined, .drafts = undefined, .block = 7 };
    for (&l.copies, &l.drafts, 0..) |*c, *d, k| {
        c.* = 11 + @as(f32, @floatFromInt(k));
        d.* = 12 + @as(f32, @floatFromInt(k));
    }
    return l;
}

fn nStep(_: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const stops = f.stop_ids.slice();
    seen_stop_count = @min(stops.len, seen_stops.len);
    @memcpy(seen_stops[0..seen_stop_count], stops[0..seen_stop_count]);
    rounds_run += 1;
    plainRound(f, out) catch return abi.Verdict.refuse(.failed, "test native round");
    return .ok;
}

/// `t1` alone, verified by the trunk: no drafts, and the trunk's argmax after it is the next round's `t1`.
fn plainRound(f: *const abi.Forward, out: *abi.ForwardOut) !void {
    const t1 = f.tokens.slice()[0];
    var g = ops.Graph.init(testing.allocator, trunk.x.s);
    defer g.deinit();
    const ids = [_]i32{@intCast(t1)};
    const logits = try g.adopt(try trunk.x.forwardWith(trunk.ctx, try fixture.tokens(&g, &ids)));
    const id = try g.argmax(logits, -1, false);
    try mlx.check(mlx.mlx_array_eval(id));
    var next: i32 = 0;
    try mlx.check(mlx.mlx_array_item_int32(&next, id));
    out.round = .{ .n = 1, .next_token = @intCast(next), .rows = 1, .position = f.positions.slice()[0] + 1 };
    out.round.tokens[0] = t1;
}

const drafter: abi.NativeDrafter = .{ .step = &nStep };
const spec_hooks: abi.SpecHooks = .{ .native_drafter = &drafter, .trunk_weight = llama.table.spec.?.trunk_weight };
const test_table: abi.ModelTable = blk: {
    var t = llama.table;
    t.spec = &spec_hooks;
    break :blk t;
};

/// A greedy request of `out.len` tokens on the model's own cache, `forced` committed after the first `at` the way the
/// reasoning budget commits its closer: plain steps, or the test drafter's rounds (every tick one, or under the
/// draft backoff `paced`, whose plain ticks ride the serial pipeline a token ahead).
fn decode(x: *Transformer, native: bool, paced: bool, at: usize, forced: []const u32, out: []u32) !void {
    const a = testing.allocator;
    try x.resetCache();
    var tok: Tokenizer = undefined; // never read by the Generator
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };
    var gen = try Generator.initWithOptions(std.Io.Threaded.global_single_threaded.io(), a, x, &tok, &prompt, @intCast(out.len), .{ .temperature = 0.0 }, &.{}, .{ .mtp_enabled = native });
    defer gen.deinit(a);
    try testing.expectEqual(native, gen.dspark_enabled);
    try testing.expectEqual(native, gen.dspark_pol != null);
    if (!paced) gen.dspark_pol = null;
    trunk = .{ .x = x, .ctx = &gen.ctx };
    var n: usize = 0;
    while (n < out.len) {
        if (n == at) {
            const r = try gen.commitForcedTokens(a, forced);
            defer a.free(r.emitted);
            try testing.expect(!r.stopped);
            @memcpy(out[n..][0..r.emitted.len], r.emitted);
            n += r.emitted.len;
        } else if (native) {
            const res = (try gen.nextDspark(a)) orelse break;
            defer a.free(res.tokens);
            @memcpy(out[n..][0..res.tokens.len], res.tokens);
            n += res.tokens.len;
            // The state holds the prompt and each published token once; `t1` waits outside it.
            if (!paced) try testing.expectEqual(prompt.len + gen.generated_ids.items.len, gen.ctx.cache.step);
            // Every layer holds exactly the committed positions (`NativeDrafter`'s rows rule).
            try expectSettled(&gen.ctx);
        } else {
            out[n] = (try gen.next(a)) orelse break;
            n += 1;
        }
    }
    try testing.expectEqual(out.len, n);
}

/// Every written layer holds `cache.step` rows, and a recurrent model's forward position is the same.
fn expectSettled(ctx: *const ForwardCtx) !void {
    for (ctx.cache.entries) |e| if (e.initialized) try testing.expectEqual(ctx.cache.step, e.offset);
    try testing.expectEqual(ctx.cache.step, ctx.moe_seq_offset.*);
}

/// The plain stream the drafting test drafters copy their drafts from, after the prompt.
var oracle: struct { want: []const u32 = &.{}, prompt_len: u32 = 0 } = .{};

/// Up to three drafts after `t1` at `pos`, copied from the plain stream, the second one wrong on every other position.
fn oracleDrafts(t1: u32, pos: u64, ids: *[4]u32) u32 {
    const idx = pos - oracle.prompt_len;
    const k: u32 = @intCast(@min(3, oracle.want.len -| (idx + 1)));
    ids[0] = t1;
    for (0..k) |i| ids[1 + i] = oracle.want[idx + 1 + i];
    if (k > 1 and idx % 2 == 0) ids[2] = (ids[2] + 1) % 64;
    return k;
}

/// `ids` verified as one forward of the served llama plugin on the slot's own cache (`f.caches`): every row appended,
/// the logits `[rows, vocab]`.
fn verifyRows(m: *anyopaque, f: *const abi.Forward, ids: []const u32) !abi.Array {
    if (f.caches.len != 1 or f.cache_ops == null) return error.NoEngineCache;
    const f2: abi.Forward = .{ .mode = .verify, .logits = .all_rows, .rows = @intCast(ids.len), .tokens = .of(ids), .slots = f.slots, .positions = f.positions, .caches = f.caches, .cache_ops = f.cache_ops };
    var o2: abi.ForwardOut = .{};
    if (!llama.table.forward(m, &f2, &o2).isOk()) return error.VerifyRefused;
    return o2.logits;
}

fn dStep(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    draftingRound(m, f, out) catch return abi.Verdict.refuse(.failed, "test drafting round");
    return .ok;
}

/// A greedy round that keeps the drafts the verify rows' argmax agrees with and leaves every verified row in the cache.
/// Whether a round that may keep nothing drafts all the same.
var uncapped_drafts = true;

fn draftingRound(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) !void {
    const pos = f.positions.slice()[0];
    var ids: [4]u32 = undefined;
    // A copy of the context is verified in place of its drafts.
    const copy = f.draft_ids.slice();
    var k: u32 = oracleDrafts(f.tokens.slice()[0], pos, &ids);
    if (copy.len > 0 or (f.accept_cap == 0 and !uncapped_drafts)) k = @intCast(@min(copy.len, ids.len - 1));
    if (copy.len > 0) @memcpy(ids[1..][0..k], copy[0..k]);
    // A whole round verifies no stop id (`Forward.stop_ids`).
    k = @intCast(std.mem.indexOfAny(u32, ids[1 .. 1 + k], f.stop_ids.slice()) orelse k);
    var g = ops.Graph.init(testing.allocator, trunk.x.s);
    defer g.deinit();
    const logits = try g.adopt(.{ .ctx = (try verifyRows(m, f, ids[0 .. k + 1])).ctx });
    var rows = try g.reshape(logits, &.{ @intCast(k + 1), -1 });
    if (f.suppress_mask.ctx != null) rows = try g.where(.{ .ctx = f.suppress_mask.ctx }, try g.scalar(-std.math.inf(f32), .float32), rows);
    const arg = try g.astype(try g.argmax(rows, -1, false), .int32);
    try mlx.check(mlx.mlx_array_eval(arg));
    const best = mlx.mlx_array_data_int32(arg) orelse return error.NoData;
    var a: u32 = 0;
    while (a < k and a < f.accept_cap and ids[1 + a] == @as(u32, @intCast(best[a]))) a += 1;
    out.round = .{ .n = 1 + a, .accepted = a, .next_token = @intCast(best[a]), .rows = k + 1, .position = pos + 1 + a };
    @memcpy(out.round.tokens[0 .. 1 + a], ids[0 .. 1 + a]);
}

const drafting: abi.NativeDrafter = .{ .step = &dStep };
const drafting_hooks: abi.SpecHooks = .{ .native_drafter = &drafting, .trunk_weight = llama.table.spec.?.trunk_weight };
const drafting_table: abi.ModelTable = blk: {
    var t = llama.table;
    t.spec = &drafting_hooks;
    break :blk t;
};

const every_round: abi.NativeDrafter = .{ .step = &dStep, .every_round = true };
const every_round_hooks: abi.SpecHooks = .{ .native_drafter = &every_round, .trunk_weight = llama.table.spec.?.trunk_weight };
const every_round_table: abi.ModelTable = blk: {
    var t = llama.table;
    t.spec = &every_round_hooks;
    break :blk t;
};

/// The rounds without drafts `plainStep` ran.
var plain_rounds_run: u64 = 0;

/// `dStep`, which runs the engine's plain steps too.
fn plainStep(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    if (f.accept_cap > 0 or f.draft_ids.len > 0) return dStep(m, f, out);
    if (f.samplerOf()) |_| {
        sampledStep(m, f, out, null) catch |e| return .named(.failed, @errorName(e));
        return .ok;
    }
    const drafts = oracle;
    defer oracle = drafts;
    oracle.want = &.{};
    plain_rounds_run += 1;
    return dStep(m, f, out);
}

/// The plain steps whose pick was the host's sampler's, and whether each asks twice, as a step that runs again.
var sampled_run: u64 = 0;
var asks_twice = false;

/// A plain step that goes on from the host's sampler, whose call must leave the graph unevaluated. `drawn`: what rank 0
/// draws, in place of the exchange a worker would have it from.
fn sampledStep(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut, drawn: ?SamplingParams) !void {
    var g = ops.Graph.init(testing.allocator, trunk.x.s);
    defer g.deinit();
    const f2: abi.Forward = .{ .mode = .decode, .rows = 1, .tokens = f.tokens, .slots = f.slots, .positions = f.positions, .caches = f.caches, .cache_ops = f.cache_ops };
    var o2: abi.ForwardOut = .{};
    if (!llama.table.forward(m, &f2, &o2).isOk()) return error.ForwardRefused;
    const logits = try g.adopt(.{ .ctx = o2.logits.ctx });
    const x = f.samplerOf().?;
    var id: abi.Array = .{};
    if (asks_twice) {
        if (!x.pick(x.ctx, .{ .ctx = logits.ctx }, &id).isOk()) return error.PickRefused;
        _ = try g.adopt(.{ .ctx = id.ctx });
    }
    if (!x.pick(x.ctx, .{ .ctx = logits.ctx }, &id).isOk()) return error.PickRefused;
    const own = try g.adopt(.{ .ctx = id.ctx });
    if (mlx.arrayIsAvailable(logits) or mlx.arrayIsAvailable(own)) return error.PickWaited;
    const pick = try g.astype(if (drawn) |sp| try g.adopt(lazy.sampleTokenLazy(try g.reshape(logits, &.{ 1, 1, -1 }), sp, g.s)) else own, .int32);
    try mlx.check(mlx.mlx_array_eval(pick));
    var next: i32 = 0;
    try mlx.check(mlx.mlx_array_item_int32(&next, pick));
    out.round = .{ .n = 1, .rows = 1, .next_token = @intCast(next), .position = f.positions.slice()[0] + 1 };
    out.round.tokens[0] = f.tokens.slice()[0];
    sampled_run += 1;
}

fn yes(_: *anyopaque) callconv(.c) bool {
    return true;
}

fn no(_: *anyopaque) callconv(.c) bool {
    return false;
}

/// `size`: how much of the drafter's table the plugin says it knows.
fn plainTable(comptime runs: *const fn (*anyopaque) callconv(.c) bool, comptime size: u32) abi.ModelTable {
    const T = struct {
        const nd: abi.NativeDrafter = .{ .size = size, .step = &plainStep, .verify = &sVerify, .finish = &sFinish, .plain_rounds = runs, .plain_sampled = &yes };
        const hooks: abi.SpecHooks = .{ .native_drafter = &nd, .trunk_weight = llama.table.spec.?.trunk_weight };
    };
    var t = llama.table;
    t.spec = &T.hooks;
    return t;
}

/// The group steps the host asked for with its sampler, the greedy ones, and by request which of the last one's were its last.
var group_steps: struct { sampled: u64 = 0, greedy: u64 = 0, last: u64 = 0, refuses: bool = false } = .{};

/// One plain step of several requests: a forward each, one pick over all rows. `drawn`: what rank 0 draws, row by row.
fn groupedStep(m: *anyopaque, fs: []const abi.Forward, outs: []abi.ForwardOut, drawn: ?[]const SamplingParams) !void {
    var g = ops.Graph.init(testing.allocator, trunk.x.s);
    defer g.deinit();
    var rows: [4]mlx.mlx_array = undefined;
    for (fs, rows[0..fs.len]) |*f, *row| {
        if (f.accept_cap != 0 or f.draft_ids.len != 0 or f.samplerOf() != fs[0].samplerOf()) return error.NotOneGroup;
        const f2: abi.Forward = .{ .mode = .decode, .rows = 1, .tokens = f.tokens, .slots = f.slots, .positions = f.positions, .caches = f.caches, .cache_ops = f.cache_ops };
        var o2: abi.ForwardOut = .{};
        if (!llama.table.forward(m, &f2, &o2).isOk()) return error.ForwardRefused;
        row.* = try g.reshape(try g.adopt(.{ .ctx = o2.logits.ctx }), &.{ 1, -1 });
        group_steps.last += @intFromBool(f.endsHere());
    }
    const logits = try g.concat(rows[0..fs.len], 0);
    const pick = if (fs[0].samplerOf()) |x| blk: {
        group_steps.sampled += 1;
        var id: abi.Array = .{};
        for (0..if (asks_twice) 2 else 1) |_| {
            if (!x.pick(x.ctx, .{ .ctx = logits.ctx }, &id).isOk()) return error.PickRefused;
            _ = try g.adopt(.{ .ctx = id.ctx });
        }
        if (mlx.arrayIsAvailable(logits) or mlx.arrayIsAvailable(.{ .ctx = id.ctx })) return error.PickWaited;
        if (drawn) |params| {
            for (params, rows[0..fs.len]) |sp, *row| row.* = try g.reshape(try g.adopt(lazy.sampleTokenLazy(try g.reshape(row.*, &.{ 1, 1, -1 }), sp, g.s)), &.{1});
            break :blk try g.astype(try g.concat(rows[0..fs.len], 0), .int32);
        }
        break :blk try g.astype(.{ .ctx = id.ctx }, .int32);
    } else blk: {
        group_steps.greedy += 1;
        break :blk try g.astype(try g.argmax(logits, -1, false), .int32);
    };
    if (mlx.mlx_array_size(pick) != fs.len) return error.NotOnePickEach;
    try mlx.check(mlx.mlx_array_eval(pick));
    const ids = mlx.mlx_array_data_int32(pick) orelse return error.NoData;
    for (fs, outs, ids[0..fs.len]) |*f, *out, id| {
        out.round = .{ .n = 1, .rows = 1, .next_token = @intCast(id), .position = f.positions.slice()[0] + 1 };
        out.round.tokens[0] = f.tokens.slice()[0];
    }
}

fn plainGroup(m: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
    if (group_steps.refuses) return .refuse(.unsupported, "test filter");
    groupedStep(m, fs[0..n], outs[0..n], null) catch |e| return .named(.failed, @errorName(e));
    return .ok;
}

fn four(_: *anyopaque) callconv(.c) u32 {
    return 4;
}

/// `size`: how much of the drafter's table the plugin says it knows.
fn groupTable(comptime width: *const fn (*anyopaque) callconv(.c) u32, comptime size: u32) abi.ModelTable {
    const T = struct {
        const nd: abi.NativeDrafter = .{ .size = size, .step = &plainStep, .step_group = &plainGroup, .plain_rounds = &yes, .plain_sampled = &yes, .plain_group = width };
        const hooks: abi.SpecHooks = .{ .native_drafter = &nd, .trunk_weight = llama.table.spec.?.trunk_weight };
    };
    var t = llama.table;
    t.spec = &T.hooks;
    return t;
}

const plain_group_table = groupTable(&four, @sizeOf(abi.NativeDrafter));
const lone_group_table = groupTable(&onlyOne, @sizeOf(abi.NativeDrafter));
const old_group_table = groupTable(&four, @offsetOf(abi.NativeDrafter, "plain_group"));

fn onlyOne(_: *anyopaque) callconv(.c) u32 {
    return 1;
}

const plain_rounds_table = plainTable(&yes, @sizeOf(abi.NativeDrafter));
const no_plain_rounds_table = plainTable(&no, @sizeOf(abi.NativeDrafter));
const greedy_plain_rounds_table = plainTable(&yes, @offsetOf(abi.NativeDrafter, "plain_sampled"));
/// Built before the field: the engine reads nothing past the table's size.
const older_table = plainTable(&yes, @offsetOf(abi.NativeDrafter, "plain_rounds"));

/// A sampled drafter's open verify: where it started and how many drafts it verified.
var open_verify: struct { p0: u64 = 0, drafts: u32 = 0 } = .{};

fn sVerify(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const pos = f.positions.slice()[0];
    var ids: [4]u32 = undefined;
    const k = @min(open_verify.drafts, oracleDrafts(f.tokens.slice()[0], pos, &ids));
    out.logits = verifyRows(m, f, ids[0 .. k + 1]) catch return abi.Verdict.refuse(.failed, "test verify");
    open_verify.p0 = pos;
    out.round = .{ .n = k + 1, .rows = k + 1, .position = pos };
    @memcpy(out.round.tokens[0 .. k + 1], ids[0 .. k + 1]);
    return .ok;
}

fn sFinish(_: *anyopaque, accepted: u32, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    out.round = .{ .position = open_verify.p0 + 1 + accepted };
    return .ok;
}

const sampled: abi.NativeDrafter = .{ .step = &dStep, .verify = &sVerify, .finish = &sFinish };
const sampled_hooks: abi.SpecHooks = .{ .native_drafter = &sampled, .trunk_weight = llama.table.spec.?.trunk_weight };
const sampled_table: abi.ModelTable = blk: {
    var t = llama.table;
    t.spec = &sampled_hooks;
    break :blk t;
};

/// The most drafts each split round was asked for.
var caps_asked: [64]u32 = undefined;
var caps_seen: usize = 0;

/// `sVerify` of a drafter that draws as many drafts as it is asked for and cuts none, as a sampled block is drawn.
fn wholeVerify(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    open_verify.drafts = f.accept_cap;
    if (caps_seen < caps_asked.len) caps_asked[caps_seen] = f.accept_cap;
    caps_seen += 1;
    return sVerify(m, f, out);
}

const uncut: abi.NativeDrafter = .{ .step = &dStep, .verify = &wholeVerify, .finish = &sFinish };
const uncut_hooks: abi.SpecHooks = .{ .native_drafter = &uncut, .trunk_weight = llama.table.spec.?.trunk_weight };
const uncut_table: abi.ModelTable = blk: {
    var t = llama.table;
    t.spec = &uncut_hooks;
    break :blk t;
};

/// What a group drafter saw and left open: whether the host settles its rounds, and where each slot's verify started.
var group_seen: struct { settles: bool = false, p0: [8]u64 = @splat(0) } = .{};

/// The rounds a drafter ran whole (`step_group`).
var whole_rounds: usize = 0;

/// `step_group`: each lane's greedy round as `dStep` runs it, every verified row left in that slot's cache.
fn gStepGroup(m: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
    group_seen.settles = true;
    whole_rounds += 1;
    for (fs[0..n], outs[0..n]) |*f, *out| {
        group_seen.settles = group_seen.settles and f.settles_round;
        draftingRound(m, f, out) catch return abi.Verdict.refuse(.failed, "test group round");
    }
    return .ok;
}

/// `verify_group`: each lane's block verified as `sVerify` does, every row appended to that slot's cache.
fn gVerifyGroup(m: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
    group_seen.settles = true;
    for (fs[0..n], outs[0..n], 0..) |*f, *out, k| {
        group_seen.settles = group_seen.settles and f.settles_round;
        const v = sVerify(m, f, out);
        if (!v.isOk()) return v;
        group_seen.p0[k] = open_verify.p0;
    }
    return .ok;
}

fn gFinishGroup(_: *anyopaque, _: [*]const u32, accepted: [*]const u32, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
    for (accepted[0..n], outs[0..n], group_seen.p0[0..n]) |a, *out, p0| out.round = .{ .position = p0 + 1 + a };
    return .ok;
}

const grouped: abi.NativeDrafter = .{ .step = &dStep, .verify = &sVerify, .finish = &sFinish, .verify_group = &gVerifyGroup, .finish_group = &gFinishGroup, .step_group = &gStepGroup };
const grouped_hooks: abi.SpecHooks = .{ .native_drafter = &grouped, .trunk_weight = llama.table.spec.?.trunk_weight };
const grouped_table: abi.ModelTable = blk: {
    var t = llama.table;
    t.spec = &grouped_hooks;
    break :blk t;
};

fn lawVerify(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const v = sVerify(m, f, out);
    if (v.isOk()) pointLaw(f, out);
    return v;
}

fn lawVerifyGroup(m: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
    const v = gVerifyGroup(m, fs, outs, n);
    if (v.isOk()) for (fs[0..n], outs[0..n]) |*f, *o| pointLaw(f, o);
    return v;
}

/// `grouped`, whose every group round is a split one: the host draws for its sampled requests.
const split: abi.NativeDrafter = blk: {
    var d = grouped;
    d.verify = &lawVerify;
    d.verify_group = &lawVerifyGroup;
    d.step_group = null;
    break :blk d;
};
const split_hooks: abi.SpecHooks = .{ .native_drafter = &split, .trunk_weight = llama.table.spec.?.trunk_weight };
const split_table: abi.ModelTable = blk: {
    var t = llama.table;
    t.spec = &split_hooks;
    break :blk t;
};

fn sixteen(_: *anyopaque) callconv(.c) u32 {
    return 16;
}

/// `grouped`, whose group carries at most 16 slots.
const by16: abi.NativeDrafter = blk: {
    var d = grouped;
    d.group_width = &sixteen;
    break :blk d;
};
const by16_hooks: abi.SpecHooks = .{ .native_drafter = &by16, .trunk_weight = llama.table.spec.?.trunk_weight };
const by16_table: abi.ModelTable = blk: {
    var t = llama.table;
    t.spec = &by16_hooks;
    break :blk t;
};

/// A round that reports `t1` committed but appends nothing: it breaks the rows rule.
fn shortStep(_: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    out.round = .{ .n = 1, .rows = 1, .next_token = 1, .position = f.positions.slice()[0] + 1 };
    out.round.tokens[0] = f.tokens.slice()[0];
    return .ok;
}

const short: abi.NativeDrafter = .{ .step = &shortStep };
const short_hooks: abi.SpecHooks = .{ .native_drafter = &short, .trunk_weight = llama.table.spec.?.trunk_weight };
const short_table: abi.ModelTable = blk: {
    var t = llama.table;
    t.spec = &short_hooks;
    break :blk t;
};

const Kind = enum { forward, batched, step, verify, finish, step_group, verify_group, finish_group, release };

/// A tensor group on one thread: `b[0]` is rank zero, the others its workers. A worker runs a step when rank zero sends
/// it, so a call rank zero makes first, or with other inputs, is one whose collectives would not have met.
const Ranks = struct {
    size: usize,
    b: [4]proof.Served = undefined,
    opened: usize = 0,
    hooks: [4]abi.SpecHooks = undefined,
    tables: [4]abi.ModelTable = undefined,
    loop: distributed.TensorLoopback = undefined,
    peer: distributed.Peer = undefined,
    calls: [4]std.ArrayList(struct { kind: Kind, asked: u64, ablated: bool }) = @splat(.empty),
    /// What `start` runs a request under.
    ablation: ?ablation_req.Request = null,
    /// The ids that end its answer.
    stops: []const u32 = &.{masked},
    /// What a verify returned for each request, until its finish: every rank must have evaluated it by then.
    logits: [4][4]mlx.mlx_array = @splat(@splat(.{ .ctx = null })),
    /// Rank zero's call that fails, and the worker whose next group round keeps less for its last request.
    fails: ?Kind = null,
    strays: ?usize = null,
    /// `step_group` refuses every round.
    declines: bool = false,
    /// It refuses the ones that may keep a draft: those are verified and finished in two calls.
    splits: bool = false,
    model: LoadedModel = undefined,
    sch: Scheduler = undefined,

    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };
    /// An id no stream here holds.
    const masked = 200;

    /// What a rank's load drafts with; `stages` 0 = its plugin has no drafter.
    const Load = struct { drafter: *const abi.NativeDrafter = &group_drafter, stages: u32 = 1, block: u32 = 4 };

    fn open(p: *Ranks, loads: []const Load) !void {
        p.* = .{ .size = loads.len };
        errdefer p.close();
        var xfms: [4]*Transformer = undefined;
        for (loads, 0..) |load, k| {
            const b = &p.b[k];
            try b.open(.{ .quantized = true }, 0x9a7e);
            p.opened += 1;
            xfms[k] = &b.xfm;
            const parsed = &b.xfm.config.plugin.?.parsed;
            parsed.caps.tensor_batched = true;
            parsed.caps.batches_decode = true;
            parsed.caps.tensor_drafts = load.stages != 0;
            parsed.spec.native_stages = load.stages;
            parsed.spec.native_block = load.block;
            p.hooks[k] = .{ .native_drafter = load.drafter, .trunk_weight = llama.table.spec.?.trunk_weight };
            p.tables[k] = llama.table;
            p.tables[k].spec = &p.hooks[k];
            p.tables[k].forward = &rForward;
            p.tables[k].release_slot = &rRelease;
            b.xfm.plugin.?.table = &p.tables[k];
            // Every tick is a round, never the plain pipeline.
            b.xfm.plugin.?.ladder = .{ .plain = 1000, .copies = @splat(std.math.inf(f32)), .drafts = @splat(1), .block = 7 };
        }
        const x = xfms[0];
        var mask: [256]bool = @splat(false);
        mask[masked] = true;
        x.suppress_mask = mlx.mlx_array_new_data(&mask, &.{mask.len}, 1, .bool_);
        const slots = distributed.tensorSlots(x.config.caps(), 4);
        x.config.dist_tensor_slots = slots;
        p.peer = p.loop.open(xfms[0..p.size], slots);
        driver.joinGroup(x, &p.peer);
        p.model.engine = null;
        p.model.prefix_cache = null;
        p.model.mtp = null;
        p.model.transformer = x;
        p.model.config = &x.config;
        p.sch.io = std.Io.Threaded.global_single_threaded.io();
        p.sch.allocator = testing.allocator;
        p.sch.metrics = null;
        p.sch.force_batched = false;
        p.sch.decoding = .empty;
        p.sch.inflight_generated_tokens = .init(0);
        ranks = p;
        trunk = .{ .x = x };
        open_verify = .{ .drafts = 3 };
    }

    /// What a request's end reads of the scheduler.
    fn finishes(p: *Ranks) void {
        p.sch.hot_prefix_cache = null;
        p.sch.queue_mu = .init;
        p.sch.digest_mu = .init;
        p.sch.hot_cache_digests = &.{};
        p.sch.pending = .empty;
        p.sch.no_batched_decode = false;
        p.sch.decode_tick = null;
    }

    /// Requests a failed group left behind end here.
    fn close(p: *Ranks) void {
        if (p.opened == p.size) {
            while (p.sch.decoding.pop()) |s| {
                releasePluginSlot(s);
                s.deinit();
            }
            p.loop.close();
            p.sch.decoding.deinit(testing.allocator);
        }
        for (&p.calls, p.logits) |*c, rows| {
            c.deinit(testing.allocator);
            for (rows) |l| if (l.ctx != null) {
                _ = mlx.mlx_array_free(l);
            };
        }
        for (p.b[0..p.opened]) |*b| b.close();
        oracle = .{};
    }

    /// Notes one call; rank zero's must be the one every worker has already made.
    fn note(p: *Ranks, m: *anyopaque, kind: Kind, fs: []const abi.Forward, arg: u32) !usize {
        const rank = for (p.b[0..p.size], 0..) |*b, k| {
            if (m == b.xfm.plugin.?.model) break k;
        } else unreachable;
        if (rank == 0 and p.fails == kind) return error.TestFails;
        var h = std.hash.Wyhash.init(arg);
        for (fs) |*f| {
            inline for (.{ f.tokens, f.slots, f.positions, f.stop_ids, f.draft_ids, f.round_ms }) |x| h.update(std.mem.sliceAsBytes(x.slice()));
            inline for (.{ f.accept_cap, f.draft_temperature, f.draft_seed, f.top_k, f.top_p, f.min_p, f.last }) |v| h.update(std.mem.asBytes(&v));
            h.update(&.{@intFromBool(f.samplerOf() != null)});
            if (f.drawOf()) |d| inline for (.{ d.by_word, d.key, d.rng }) |v| h.update(std.mem.asBytes(&v));
            if (f.suppress_mask.ctx != null) h.update(std.mem.sliceAsBytes(mlx.mlx_array_data_bool(.{ .ctx = f.suppress_mask.ctx }).?[0..256]));
        }
        var ablated = false;
        for (fs) |*f| {
            var table: distributed.AblatedRank = .{};
            try table.keep(f.ablation);
            h.update(table.buf[0..table.len]);
            ablated = ablated or f.ablation != null;
        }
        const at = p.calls[rank].items.len;
        try p.calls[rank].append(testing.allocator, .{ .kind = kind, .asked = h.final(), .ablated = ablated });
        if (rank == 0) for (p.calls[1..p.size]) |c| {
            if (c.items.len <= at or !std.meta.eql(p.calls[0].items[at], c.items[at])) return error.RanksDiffer;
        };
        return rank;
    }

    fn keep(p: *Ranks, rank: usize, outs: []const abi.ForwardOut) void {
        for (outs, p.logits[rank][0..outs.len]) |o, *l| {
            if (l.ctx == null) l.* = mlx.mlx_array_new();
            _ = mlx.mlx_array_set(l, .{ .ctx = o.logits.ctx });
        }
    }

    fn count(p: *const Ranks, kind: Kind) usize {
        var n: usize = 0;
        for (p.calls[0].items) |c| n += @intFromBool(c.kind == kind);
        return n;
    }

    fn countAblated(p: *const Ranks, kind: Kind) usize {
        var n: usize = 0;
        for (p.calls[0].items) |c| n += @intFromBool(c.kind == kind and c.ablated);
        return n;
    }

    /// Every load serves ablation; `rows` layers over the fixture's width, for the caller to free.
    fn ablates(p: *Ranks, rows: usize) ![]f32 {
        for (p.b[0..p.size]) |*b| {
            b.xfm.config.plugin.?.parsed.caps.ablation = true;
            b.xfm.config.plugin.?.parsed.caps.ablation_layers = true;
        }
        const table = try testing.allocator.alloc(f32, rows * p.b[0].xfm.config.hidden_size);
        for (table, 1..) |*v, i| v.* = @floatFromInt(i);
        return table;
    }

    fn start(p: *Ranks, native: bool, sampling: SamplingParams) !*Slot {
        return p.startPrompt(&prompt, native, sampling, .{});
    }

    fn startPrompt(p: *Ranks, ids: []const u32, native: bool, sampling: SamplingParams, options: Generator.InitOptions) !*Slot {
        const a = testing.allocator;
        const s = try Slot.init(a, p.sch.io, &p.b[0].cfg, .{ .model = &p.model, .prompt_ids = ids, .sampling = sampling, .eos_token_ids = p.stops, .max_tokens = 64, .enable_mtp = native, .ablation = p.ablation }, .dense);
        errdefer s.deinit();
        var tok: Tokenizer = undefined; // never read by the Generator
        var opts = options;
        opts.mtp_enabled = native;
        opts.ctx = s.ctx;
        s.legacy_gen = try Generator.initWithOptions(p.sch.io, a, &p.b[0].xfm, &tok, ids, 64, sampling, p.stops, opts);
        s.state = .decoding;
        try p.sch.decoding.append(a, s);
        return s;
    }

    /// The request leaves on every rank, as `finishSlot` ends it.
    fn end(p: *Ranks, s: *Slot) !void {
        const id = s.legacy_gen.?.ctx.plugin_slot;
        _ = p.sch.decoding.orderedRemove(std.mem.indexOfScalar(*Slot, p.sch.decoding.items, s).?);
        driver.noteSequenceWith(&p.b[0].xfm, id, s.full_prompt, s.legacy_gen.?.generated_ids.items, true);
        releasePluginSlot(s);
        s.deinit();
        for (p.loop.workers[1..p.size], p.calls[1..p.size]) |*w, c| {
            try testing.expect(!w.states.contains(id));
            try testing.expectEqualSlices(@TypeOf(c.items[0]), p.calls[0].items, c.items);
        }
    }

    /// One decode tick; every rank then holds each request's committed positions and no more.
    fn tick(p: *Ranks) !void {
        const live = p.sch.decoding.items;
        // A model whose layer 0 is recurrent never moves this counter, and no model that owns its state does on a worker.
        if (p.b[0].xfm.plugin.?.positions != .kv_step) for (live) |s| {
            s.legacy_gen.?.ctx.cache.step = 0;
        };
        for (p.loop.workers[1..p.size]) |*w| for (live) |s| {
            if (w.states.getPtr(s.legacy_gen.?.ctx.plugin_slot)) |st| st.kv.step = 0;
        };
        specYieldTick(live);
        try runDecodeTick(&p.sch, live);
        for (live) |s| {
            try testing.expect(s.error_code == null);
            try p.expectInStep(&s.legacy_gen.?.ctx);
        }
    }

    fn expectInStep(p: *Ranks, ctx: *const ForwardCtx) !void {
        try expectSettled(ctx);
        for (p.loop.workers[1..p.size]) |*w| {
            const st = w.states.getPtr(ctx.plugin_slot).?;
            try testing.expectEqual(ctx.moe_seq_offset.*, st.pos);
            for (st.kv.entries) |e| try testing.expectEqual(st.pos, e.offset);
        }
    }

    /// The tokens a request alone decodes in `ids.len` or a few more.
    fn alone(p: *Ranks, native: bool, sampling: SamplingParams, ids: []u32) !void {
        const s = try p.start(native, sampling);
        const got = &s.legacy_gen.?.generated_ids;
        while (got.items.len < ids.len) try p.tick();
        @memcpy(ids, got.items[0..ids.len]);
        try p.end(s);
    }
};

var ranks: *Ranks = undefined;
const calls_differ: abi.Verdict = .refuse(.failed, "the ranks' calls differ");

fn rForward(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    _ = ranks.note(m, if (f.mode == .batched_rows) .batched else .forward, f[0..1], @backingInt(f.logits)) catch return calls_differ;
    return llama.table.forward(m, f, out);
}

fn rRelease(m: *anyopaque, slot: u32) callconv(.c) void {
    _ = ranks.note(m, .release, &.{}, slot) catch {};
}

fn rStep(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const rank = ranks.note(m, .step, f[0..1], 0) catch return calls_differ;
    if (f.samplerOf() == null) return dStep(m, f, out);
    const drawn = for (ranks.sch.decoding.items) |s| {
        if (s.legacy_gen.?.ctx.plugin_slot == f.slots.slice()[0]) break s.legacy_gen.?.sampling;
    } else unreachable;
    sampledStep(m, f, out, if (rank == 0 or ranks.strays == rank) null else drawn) catch |e| return .named(.failed, @errorName(e));
    return .ok;
}

/// The law of the drafts, all of it on the ones made. A round with a law takes one sampler on every backend, alone and in
/// a group; without it a lone round on Metal draws through `gumbel_reject`, whose draws are others for the same seed.
fn pointLaw(f: *const abi.Forward, out: *abi.ForwardOut) void {
    const k = out.round.n -| 1;
    if (k == 0 or f.draft_temperature == 0) return;
    const shape = mlx.getShape(.{ .ctx = out.logits.ctx });
    const vocab: usize = @intCast(shape[shape.len - 1]);
    var law: [3 * 256]f32 = @splat(0);
    for (out.round.tokens[1..][0..k], 0..) |id, i| law[i * vocab + id] = 1;
    out.draft_probs = .{ .ctx = mlx.mlx_array_new_data(&law, &.{ @intCast(k), @intCast(vocab) }, 2, .float32).ctx };
}

fn rVerify(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const rank = ranks.note(m, .verify, f[0..1], 0) catch return calls_differ;
    const v = sVerify(m, f, out);
    if (v.isOk()) pointLaw(f, out);
    ranks.keep(rank, out[0..1]);
    return v;
}

fn rFinish(m: *anyopaque, accepted: u32, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const rank = ranks.note(m, .finish, &.{}, accepted) catch return calls_differ;
    if (!mlx.arrayIsAvailable(ranks.logits[rank][0])) return .refuse(.failed, "a verify's collectives are still open");
    return sFinish(m, accepted, out);
}

/// The requests of the last group round, in its order, and whether no step was to follow for any of them.
var group_order: [4]u32 = @splat(0);
var group_ends: bool = false;

fn rStepGroup(m: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
    const rank = ranks.note(m, .step_group, fs[0..n], n) catch return calls_differ;
    for (fs[0..n], group_order[0..n]) |*f, *id| id.* = f.slots.slice()[0];
    group_ends = for (fs[0..n]) |*f| {
        if (!f.endsHere()) break false;
    } else true;
    const drafts = for (fs[0..n]) |*f| {
        if (f.accept_cap > 0 or f.draft_ids.len > 0) break true;
    } else false;
    if (ranks.declines or (ranks.splits and drafts)) return .refuse(.unsupported, "test filter");
    if (fs[0].samplerOf() != null) {
        var drawn: [4]SamplingParams = undefined;
        for (fs[0..n], drawn[0..n]) |*f, *sp| sp.* = for (ranks.sch.decoding.items) |s| {
            if (s.legacy_gen.?.ctx.plugin_slot == f.slots.slice()[0]) break s.legacy_gen.?.sampling;
        } else unreachable;
        groupedStep(m, fs[0..n], outs[0..n], if (rank == 0 or ranks.strays == rank) null else drawn[0..n]) catch |e| return .named(.failed, @errorName(e));
        return .ok;
    }
    var asked: [4]abi.Forward = undefined;
    @memcpy(asked[0..n], fs[0..n]);
    if (ranks.strays == rank) asked[n - 1].accept_cap = 0;
    uncapped_drafts = false;
    defer uncapped_drafts = true;
    return gStepGroup(m, &asked, outs, n);
}

fn rVerifyGroup(m: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
    const rank = ranks.note(m, .verify_group, fs[0..n], n) catch return calls_differ;
    const v = gVerifyGroup(m, fs, outs, n);
    if (v.isOk()) for (fs[0..n], outs[0..n]) |*f, *o| pointLaw(f, o);
    ranks.keep(rank, outs[0..n]);
    return v;
}

fn rFinishGroup(m: *anyopaque, slots: [*]const u32, accepted: [*]const u32, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
    const rank = ranks.note(m, .finish_group, &.{.{ .mode = .verify, .rows = 0, .tokens = .of(accepted[0..n]), .slots = .of(slots[0..n]) }}, n) catch return calls_differ;
    for (ranks.logits[rank][0..n]) |l| if (!mlx.arrayIsAvailable(l)) return .refuse(.failed, "a verify's collectives are still open");
    return gFinishGroup(m, slots, accepted, outs, n);
}

fn twoWide(_: *anyopaque) callconv(.c) u32 {
    return 2;
}

const single_drafter: abi.NativeDrafter = .{ .step = &rStep, .verify = &rVerify, .finish = &rFinish };
const split_drafter: abi.NativeDrafter = .{ .step = &rStep, .verify = &rVerify, .finish = &rFinish, .verify_group = &rVerifyGroup, .finish_group = &rFinishGroup };
const group_drafter: abi.NativeDrafter = blk: {
    var nd = split_drafter;
    nd.step_group = &rStepGroup;
    break :blk nd;
};
const plain_drafter: abi.NativeDrafter = blk: {
    var nd = group_drafter;
    nd.plain_rounds = &yes;
    nd.plain_sampled = &yes;
    break :blk nd;
};
const plain_group_drafter: abi.NativeDrafter = blk: {
    var nd = plain_drafter;
    nd.plain_group = &four;
    break :blk nd;
};
const narrow_drafter: abi.NativeDrafter = blk: {
    var nd = group_drafter;
    nd.group_width = &twoWide;
    break :blk nd;
};

/// Without a law of the drafts, as a model's whose drafts are its likeliest tokens.
fn bareVerify(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    return bareVerifyGroup(m, @ptrCast(f), @ptrCast(out), 1);
}

fn bareVerifyGroup(m: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
    const rank = ranks.note(m, .verify_group, fs[0..n], n) catch return calls_differ;
    const v = gVerifyGroup(m, fs, outs, n);
    ranks.keep(rank, outs[0..n]);
    return v;
}

/// The rounds `drawnGroup` ran with a request that draws, and what a test plants in their numbers.
var drawn_run: u64 = 0;
var wrong_draw = false;
/// Commits a stop id among its drafts.
var keeps_stop = false;

/// `step_group` of a model that draws its sampled requests' rounds by the host's numbers.
fn drawnGroup(m: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
    _ = ranks.note(m, .step_group, fs[0..n], n) catch return calls_differ;
    for (fs[0..n]) |*f| if (f.draft_temperature > 0 and f.drawOf() == null) return .refuse(.unsupported, "a sampled round without its numbers");
    if (n == 1 and fs[0].drawOf() == null) return .refuse(.unsupported, "one greedy request");
    if (ranks.declines or ranks.splits) return .refuse(.unsupported, "test filter");
    const v = drawnRounds(m, fs, outs, n);
    if (v.isOk()) drawn_run += 1;
    return v;
}

fn drawnRounds(m: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
    whole_rounds += 1;
    for (fs[0..n], outs[0..n]) |*f, *out| (if (f.drawOf() != null) drawnRound(m, f, out) else draftingRound(m, f, out)) catch |e| return .named(.failed, @errorName(e));
    return .ok;
}

/// `grouped`, which draws its sampled requests' rounds by the host's numbers.
const drawn_here: abi.NativeDrafter = blk: {
    var d = grouped;
    d.step_group = &drawnRounds;
    d.sampled_rounds = &yes;
    break :blk d;
};
const drawn_here_hooks: abi.SpecHooks = .{ .native_drafter = &drawn_here, .trunk_weight = llama.table.spec.?.trunk_weight };
const drawn_here_table: abi.ModelTable = blk: {
    var t = llama.table;
    t.spec = &drawn_here_hooks;
    break :blk t;
};

fn drawnRound(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) !void {
    const d = f.drawOf().?;
    const v = sVerify(m, f, out);
    if (!v.isOk()) return error.VerifyRefused;
    var g = ops.Graph.init(testing.allocator, trunk.x.s);
    defer g.deinit();
    const rows = out.round.rows;
    const logits = try g.adopt(.{ .ctx = out.logits.ctx });
    out.logits = .{};
    const vocab = mlx.getShape(logits)[mlx.getShape(logits).len - 1];
    if (wrong_draw) d.key[1] ^= 1;
    const sp: SamplingParams = .{ .temperature = f.draft_temperature, .top_k = f.top_k, .top_p = f.top_p, .min_p = if (f.min_p > 0) f.min_p else null, .seed = @as(u64, d.key[0]) << 32 | d.key[1], .suppress_mask = if (f.suppress_mask.ctx != null) .{ .ctx = f.suppress_mask.ctx } else null };
    var prng: std.Random.DefaultPrng = .{ .s = d.rng };
    defer d.rng = prng.s;
    const ids = out.round.tokens[0..rows];
    var kept: u32 = 0;
    const x = try g.reshape(logits, &.{ 1, @intCast(rows), vocab });
    if (d.by_word and rows > 1) {
        var keys: [gumbel.MAX_ROWS][6]u32 = undefined;
        for (keys[0..rows]) |*k| for (k) |*w| {
            w.* = prng.random().int(u32);
        };
        const open = if (sp.suppress_mask) |b| try g.where(b, try g.scalar(-std.math.inf(f32), .float32), x) else x;
        var drafts: [gumbel.MAX_ROWS]u32 = @splat(0);
        @memcpy(drafts[0 .. rows - 1], ids[1..]);
        const said = try g.adopt(try gumbel.reject(open, null, drafts[0..rows], 0, sp, keys[0..rows], g.s));
        try ops.eval(said);
        const data = mlx.mlx_array_data_uint32(said) orelse return error.NoData;
        while (kept + 1 < rows and data[2 * kept] != 0) kept += 1;
        out.round.next_token = data[2 * kept + 1];
    } else {
        const probs = try g.adopt(try probsAllPositions(x, sp, g.s));
        if (rows == 1) {
            const id = try g.astype(try g.call(mlx.mlx_random_categorical, .{ try g.log(probs), -1, try g.adopt(lazy.seedKey(sp)) }), .int32);
            try ops.eval(id);
            out.round.next_token = @intCast((mlx.mlx_array_data_int32(id) orelse return error.NoData)[0]);
        } else {
            var drafts: [4]mlx.mlx_array = undefined;
            for (ids[1..], drafts[0 .. rows - 1]) |id, *a| a.* = try g.fromSlice(i32, &.{@intCast(id)}, &.{1});
            var graph = try mtpBatchedAcceptGraph(probs, drafts[0 .. rows - 1], null, rows - 1, sp, g.s);
            defer graph.deinit();
            try ops.evalMany(&.{ graph.accept_p, graph.corr_samples });
            const p = mlx.mlx_array_data_float32(graph.accept_p) orelse return error.NoData;
            while (kept + 1 < rows and prng.random().float(f32) < p[kept]) kept += 1;
            out.round.next_token = @intCast((mlx.mlx_array_data_int32(graph.corr_samples) orelse return error.NoData)[kept]);
        }
    }
    const said = if (keeps_stop) dspark.Verdict{ .accepted = kept, .next_token = out.round.next_token } else dspark.stopPending(.{ .accepted = kept, .next_token = out.round.next_token }, ids, f.stop_ids.slice());
    out.round.accepted = said.accepted;
    out.round.next_token = said.next_token;
    out.round.n = 1 + said.accepted;
    out.round.position += 1 + said.accepted;
}

/// `sampled_rounds` with the table cut to `size`.
fn drawnDrafter(size: u32) abi.NativeDrafter {
    return .{ .size = size, .step = &rStep, .verify = &bareVerify, .finish = &rFinish, .verify_group = &bareVerifyGroup, .finish_group = &rFinishGroup, .step_group = &drawnGroup, .sampled_rounds = &yes };
}
const drawn_drafter = drawnDrafter(@sizeOf(abi.NativeDrafter));
const undrawn_drafter = drawnDrafter(@offsetOf(abi.NativeDrafter, "sampled_rounds"));

/// `drawnGroup` of a model that takes a group's plain steps too.
fn drawnOrPlain(m: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
    if (fs[0].samplerOf() != null) return rStepGroup(m, fs, outs, n);
    uncapped_drafts = false;
    defer uncapped_drafts = true;
    return drawnGroup(m, fs, outs, n);
}

/// A model with both: its own plain step of a group, and with `draws` its own draws of sampled rounds.
fn bothDrafter(draws: bool) abi.NativeDrafter {
    var nd = if (draws) drawn_drafter else undrawn_drafter;
    nd.step_group = &drawnOrPlain;
    nd.plain_rounds = &yes;
    nd.plain_sampled = &yes;
    nd.plain_group = &four;
    return nd;
}
const both_drafter = bothDrafter(true);
const both_undrawn_drafter = bothDrafter(false);

// ── tests ──

test "plugin native drafter: the next round publishes a forced commit's last token, never feeds it to the drafter" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    const forced = [_]u32{ 40, 41 };
    var want: [10]u32 = undefined;
    try decode(&b.xfm, false, false, 3, &forced, &want);
    b.xfm.plugin.?.table = &test_table;
    b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
    b.xfm.config.plugin.?.parsed.spec.native_block = 8;
    b.xfm.plugin.?.ladder = cheapLadder();
    // Every tick a round; then under the request's controller, whose rounds give way to plain ticks as the test
    // drafter's blocks keep verifying nothing, the commit landing among them.
    for ([_]bool{ false, true }) |paced| {
        var got: [10]u32 = undefined;
        rounds_run = 0;
        try decode(&b.xfm, true, paced, 3, &forced, &got);
        try testing.expectEqualSlices(u32, &want, &got);
        try testing.expect(rounds_run > 0 and (!paced or rounds_run < got.len - forced.len));
    }
}

// Bar: a model whose rounds are not timed yet runs none; the request its load times them with runs every cell of the
// ladder, ends by itself and leaves the ladder with the model, and the next request's controller reads it.
test "plugin native drafter: no rounds before the load's timing request, whose ladder the next request reads" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    b.xfm.plugin.?.table = &test_table;
    b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
    b.xfm.config.plugin.?.parsed.spec.native_block = 8;
    const a = testing.allocator;
    var tok: Tokenizer = undefined; // never read by the Generator
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };
    const io = std.Io.Threaded.global_single_threaded.io();
    {
        try b.xfm.resetCache();
        var gen = try Generator.initWithOptions(io, a, &b.xfm, &tok, &prompt, 6, .{ .temperature = 0.0 }, &.{}, .{ .mtp_enabled = true });
        defer gen.deinit(a);
        try testing.expect(gen.dspark_pol.?.rounds == null);
        trunk = .{ .x = &b.xfm, .ctx = &gen.ctx };
        rounds_run = 0;
        while (try gen.nextDspark(a)) |res| a.free(res.tokens);
        try testing.expectEqual(@as(usize, 0), rounds_run);
    }
    {
        try b.xfm.resetCache();
        var gen = try Generator.initWithOptions(io, a, &b.xfm, &tok, &prompt, 2048, .{ .temperature = 0.0 }, &.{}, .{ .mtp_enabled = true });
        defer gen.deinit(a);
        gen.timeRounds();
        trunk = .{ .x = &b.xfm, .ctx = &gen.ctx };
        var ticks: usize = 0;
        while (try gen.nextDspark(a)) |res| : (ticks += 1) a.free(res.tokens);
        // Every cell for `REPS + 1` ticks (the first round's untimed one drains the plain steps' pipeline).
        try testing.expectEqual((rounds.Timing.PLAIN_CELLS + rounds.MAX_ROWS + 7) * (rounds.Timing.REPS + 1), ticks);
        try testing.expect(gen.done and gen.completion_tokens < 2048);
        gen.keepLadder();
    }
    const l = b.xfm.plugin.?.ladder.?;
    try testing.expectEqual(@as(u32, 7), l.block);
    for ([_]f32{l.plain} ++ l.copies ++ l.drafts[0..8].*) |ms| try testing.expect(std.math.isFinite(ms) and ms > 0);
    try b.xfm.resetCache();
    var gen = try Generator.initWithOptions(io, a, &b.xfm, &tok, &prompt, 6, .{ .temperature = 0.0 }, &.{}, .{ .mtp_enabled = true });
    defer gen.deinit(a);
    try testing.expectEqual(l.plain, gen.dspark_pol.?.rounds.?.ladder.plain);
}

// Bar: the load's timing request is sampled (`warm_requests.ROUNDS`) and turns greedy for its last cells. Those price a greedy
// request's plain steps, so they run on the path such a request takes: the model's own step where it has one.
test "plugin native drafter: the load's greedy cells time the model's own plain step" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    b.xfm.plugin.?.table = &plain_rounds_table;
    b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
    b.xfm.config.plugin.?.parsed.spec.native_block = 8;
    const a = testing.allocator;
    var tok: Tokenizer = undefined; // never read by the Generator
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };
    try b.xfm.resetCache();
    var gen = try Generator.initWithOptions(std.Io.Threaded.global_single_threaded.io(), a, &b.xfm, &tok, &prompt, 2048, .{ .temperature = 0.0 }, &.{}, .{ .mtp_enabled = true });
    defer gen.deinit(a);
    gen.answer_temperature = 1; // as the load asks; the test drafter has no sampled rounds
    gen.timeRounds();
    trunk = .{ .x = &b.xfm, .ctx = &gen.ctx };
    var own: [2]u64 = @splat(0);
    while (true) {
        const before = plain_rounds_run;
        const res = (try gen.nextDspark(a)) orelse break;
        a.free(res.tokens);
        // A step's time is taken at the start of the next one, so its cell is still the current one.
        const timing = &gen.dspark_pol.?.timing.?;
        if (timing.greedyPart()) own[@intFromBool(!timing.inGap())] += plain_rounds_run - before;
    }
    // Two plain tokens in each of the two cells between rounds, and all of the two that run nothing else.
    try testing.expectEqual([2]u64{ 4, 2 * (rounds.Timing.REPS + 1) }, own);
}

// Bar: the load prices a sampled request's plain steps on the path such a request takes: the model's own step where it takes
// the host's sampler, in a row and between rounds; without that the serial pipeline.
test "plugin native drafter: the load's sampled cells time the model's own plain step where it draws" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    for ([_]*const abi.ModelTable{ &plain_rounds_table, &greedy_plain_rounds_table }) |table| {
        var b: proof.Served = undefined;
        try b.open(.{ .quantized = true }, 0x9a7e);
        defer b.close();
        b.xfm.plugin.?.table = table;
        b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
        b.xfm.config.plugin.?.parsed.spec.native_block = 8;
        const a = testing.allocator;
        var tok: Tokenizer = undefined; // never read by the Generator
        const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };
        try b.xfm.resetCache();
        var gen = try Generator.initWithOptions(std.Io.Threaded.global_single_threaded.io(), a, &b.xfm, &tok, &prompt, 2048, .{ .temperature = 1, .seed = 1 }, &.{}, .{ .mtp_enabled = true });
        defer gen.deinit(a);
        gen.timeRounds();
        trunk = .{ .x = &b.xfm, .ctx = &gen.ctx };
        open_verify.drafts = 3;
        sampled_run = 0;
        var plain: [2]u64 = @splat(0);
        while (true) {
            const before = sampled_run;
            const res = (try gen.nextDspark(a)) orelse break;
            a.free(res.tokens);
            const timing = &gen.dspark_pol.?.timing.?;
            if (timing.greedyPart()) try testing.expectEqual(before, sampled_run) else plain[@intFromBool(!timing.inGap())] += sampled_run - before;
        }
        // Every plain token of its cells, as in the greedy ones, or none.
        const own = table == &plain_rounds_table;
        try testing.expectEqual(if (own) [2]u64{ 4, 2 * (rounds.Timing.REPS + 1) } else [2]u64{ 0, 0 }, plain);
    }
}

// Bar: a timing request that ends partway keeps the cells it priced on the model, and the next request resumes the
// sweep where it stopped — so a drafter too slow to time inside one request still gets its ladder (#1583). A resume
// that moves nothing marks the drafter off instead of asking forever.
test "plugin native drafter: a cut-short timing request resumes its cells on the next one" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    b.xfm.plugin.?.table = &test_table;
    b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
    b.xfm.config.plugin.?.parsed.spec.native_block = 8;
    const a = testing.allocator;
    var tok: Tokenizer = undefined; // never read by the Generator
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };
    const io = std.Io.Threaded.global_single_threaded.io();
    const total = rounds.Timing.PLAIN_CELLS + rounds.MAX_ROWS + 7;
    var cut: u32 = 0;
    {
        try b.xfm.resetCache();
        var gen = try Generator.initWithOptions(io, a, &b.xfm, &tok, &prompt, 2048, .{ .temperature = 0.0 }, &.{}, .{ .mtp_enabled = true });
        defer gen.deinit(a);
        gen.timeRounds();
        trunk = .{ .x = &b.xfm, .ctx = &gen.ctx };
        // Cut the request a few cells into the sweep and read the boundary off the
        // timing state: how many cells price in 31 ticks is the runner's cadence
        // (the untimed drain and proof-tape timing differ per device), so the cut
        // cell is observed, not assumed.
        var ticks: usize = 0;
        while (ticks <= 6 * (rounds.Timing.REPS + 1)) : (ticks += 1)
            if (try gen.nextDspark(a)) |res| a.free(res.tokens) else break;
        // A runner whose greedy numerics finish this fixture inside the window
        // cannot hold a mid-sweep cut; the bar is exercised on the others.
        if (gen.done) return error.SkipZigTest;
        gen.keepLadder();
        try testing.expect(b.xfm.plugin.?.ladder == null);
        cut = b.xfm.plugin.?.timing.?.cell;
        try testing.expect(cut >= 1 and cut < total);
    }
    {
        // A request can end before the sweep does — the fixture's stream stops on
        // a pad run, an idle window's timeout does it on a server. Each request the
        // sweep outlives saves its cells on the plugin and the next one resumes
        // from them; that is the resume the fix exists for, so the test drives it.
        var attempts: u32 = 0;
        while (b.xfm.plugin.?.ladder == null and b.xfm.plugin.?.timing != null and attempts < 2 * total) : (attempts += 1) {
            try b.xfm.resetCache();
            var gen = try Generator.initWithOptions(io, a, &b.xfm, &tok, &prompt, 2048, .{ .temperature = 0.0 }, &.{}, .{ .mtp_enabled = true });
            defer gen.deinit(a);
            gen.timeRounds();
            trunk = .{ .x = &b.xfm, .ctx = &gen.ctx };
            while (try gen.nextDspark(a)) |res| a.free(res.tokens);
            gen.keepLadder();
            // The first resume picked the sweep up at or past the cut cell —
            // it did not start over.
            if (attempts == 0) {
                if (b.xfm.plugin.?.timing) |t| try testing.expect(t.cell >= cut);
            }
        }
        // The resumed sweep finished: every cell priced, the ladder kept, the
        // timing state gone. A fixture that cannot finish fails here, not skips.
        try testing.expect(b.xfm.plugin.?.timing == null);
        try testing.expect(b.xfm.plugin.?.ladder != null);
        const l = b.xfm.plugin.?.ladder.?;
        try testing.expectEqual(@as(u32, 7), l.block);
        for ([_]f32{l.plain} ++ l.copies ++ l.drafts[0..8].*) |ms| try testing.expect(std.math.isFinite(ms) and ms > 0);
    }
    {
        // A resume that priced nothing: off for good, not asked on every idle window.
        b.xfm.plugin.?.ladder = null;
        b.xfm.plugin.?.timing = .{ .block = 7, .cell = 3, .rep = 2 };
        try b.xfm.resetCache();
        var gen = try Generator.initWithOptions(io, a, &b.xfm, &tok, &prompt, 2048, .{ .temperature = 0.0 }, &.{}, .{ .mtp_enabled = true });
        defer gen.deinit(a);
        gen.timeRounds();
        gen.keepLadder();
        try testing.expect(b.xfm.plugin.?.ladder == null);
        try testing.expect(b.xfm.plugin.?.timing == null);
        try testing.expect(b.xfm.plugin.?.ladder_asked);
    }
}

// Bar: a round is handed the request's stop ids, so the drafter never keeps a row past the end of the turn.
test "plugin native drafter: a round is handed the request's stop ids" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    b.xfm.plugin.?.table = &test_table;
    b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
    const a = testing.allocator;
    try b.xfm.resetCache();
    var tok: Tokenizer = undefined; // never read by the Generator
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };
    const stops = [_]u32{ 61, 62 };
    var gen = try Generator.initWithOptions(std.Io.Threaded.global_single_threaded.io(), a, &b.xfm, &tok, &prompt, 4, .{ .temperature = 0.0 }, &stops, .{ .mtp_enabled = true });
    defer gen.deinit(a);
    gen.dspark_pol = null;
    trunk = .{ .x = &b.xfm, .ctx = &gen.ctx };
    seen_stop_count = 0;
    const res = (try gen.nextDspark(a)) orelse return error.TestUnexpectedStop;
    a.free(res.tokens);
    try testing.expect(gen.eos_token_ids.len > 0);
    try testing.expectEqualSlices(u32, gen.eos_token_ids, seen_stops[0..seen_stop_count]);
}

fn nInactive(_: *anyopaque) callconv(.c) bool {
    return false;
}
const inactive_drafter: abi.NativeDrafter = .{ .step = &nStep, .active = &nInactive };
const inactive_hooks: abi.SpecHooks = .{ .native_drafter = &inactive_drafter, .trunk_weight = llama.table.spec.?.trunk_weight };
const inactive_table: abi.ModelTable = blk: {
    var t = llama.table;
    t.spec = &inactive_hooks;
    break :blk t;
};

// Bar: a drafter its load left out (an M1, the model's kernels off) is no drafter: no stages, so no DSpark arm.
test "plugin native drafter: a load that left its drafter out arms no rounds" {
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
    b.xfm.plugin.?.table = &test_table;
    try testing.expectEqual(@as(u32, 1), driver.nativeStages(&b.xfm));
    b.xfm.plugin.?.table = &inactive_table;
    try testing.expectEqual(@as(u32, 0), driver.nativeStages(&b.xfm));
    const a = testing.allocator;
    var tok: Tokenizer = undefined; // never read by the Generator
    const prompt = [_]u32{ 3, 7, 1 };
    var gen = try Generator.initWithOptions(std.Io.Threaded.global_single_threaded.io(), a, &b.xfm, &tok, &prompt, 4, .{ .temperature = 0.0 }, &.{}, .{ .mtp_enabled = true });
    defer gen.deinit(a);
    try testing.expect(!gen.dspark_enabled);
}

/// The slot the model's forwards were asked to continue (`Forward.adopt_slot`), 0 when none was.
var seen_adopt: u32 = 0;
fn adoptSeeingForward(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    if (f.adopt_slot != 0) seen_adopt = f.adopt_slot;
    return llama.table.forward(m, f, out);
}
const adopt_table: abi.ModelTable = blk: {
    var t = test_table;
    t.forward = &adoptSeeingForward;
    break :blk t;
};

// Bar: a request that must answer the same twice (greedy, or sampled with a seed) takes neither the drafter state nor
// the answer of the request it repeats; an unseeded sampled one continues both.
test "plugin native drafter: only an unseeded sampled request continues an earlier one" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    b.xfm.plugin.?.table = &adopt_table;
    b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
    const a = testing.allocator;
    var tok: Tokenizer = undefined; // never read by the Generator
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };
    const answer = [_]u32{ 9, 9, 4, 2 };
    driver.noteSequence(&b.xfm, 7, &prompt, &answer);
    const Case = struct { temperature: f32, seed: ?u64, slot: u32, indexed: usize };
    for ([_]Case{
        .{ .temperature = 0.0, .seed = null, .slot = 0, .indexed = prompt.len },
        .{ .temperature = 1.0, .seed = 42, .slot = 0, .indexed = prompt.len },
        .{ .temperature = 1.0, .seed = null, .slot = 7, .indexed = prompt.len + answer.len },
    }) |case| {
        try b.xfm.resetCache();
        seen_adopt = 0;
        var gen = try Generator.initWithOptions(std.Io.Threaded.global_single_threaded.io(), a, &b.xfm, &tok, &prompt, 4, .{ .temperature = case.temperature, .seed = case.seed }, &.{}, .{ .mtp_enabled = true });
        defer gen.deinit(a);
        try testing.expectEqual(case.slot, seen_adopt);
        try testing.expectEqual(case.indexed, (try gen.mtpLookupIndex(a)).toks.items.len);
    }
}

// Bar: a drafter that leaves its rejected rows in the engine's cache decodes the plain stream, every round and every
// plain tick of the backoff after it reading only committed rows.
test "plugin native drafter: a drafter on the engine's cache verifies several rows and the rejected ones leave the cache" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    var want: [12]u32 = undefined;
    try decode(&b.xfm, false, false, want.len, &.{}, &want);
    oracle = .{ .want = &want, .prompt_len = 6 };
    defer oracle = .{};
    b.xfm.plugin.?.table = &drafting_table;
    b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
    for ([_]bool{ false, true }) |paced| {
        var got: [12]u32 = undefined;
        try decode(&b.xfm, true, paced, got.len, &.{}, &got);
        try testing.expectEqualSlices(u32, &want, &got);
    }
}

// Bar: what a request leaves after drafted rounds (the prefix cache's snapshot) holds the committed rows only: restored
// into a fresh slot, it continues the plain stream.
test "plugin native drafter: the cache a drafted request leaves restores to the plain stream" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    var want: [10]u32 = undefined;
    try decode(&b.xfm, false, false, want.len, &.{}, &want);
    oracle = .{ .want = &want, .prompt_len = 6 };
    defer oracle = .{};
    b.xfm.plugin.?.table = &drafting_table;
    b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
    const a = testing.allocator;
    try b.xfm.resetCache();
    var tok: Tokenizer = undefined; // never read by the Generator
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };
    var gen = try Generator.initWithOptions(std.Io.Threaded.global_single_threaded.io(), a, &b.xfm, &tok, &prompt, 8, .{ .temperature = 0.0 }, &.{}, .{ .mtp_enabled = true });
    defer gen.deinit(a);
    gen.dspark_pol = null;
    trunk = .{ .x = &b.xfm, .ctx = &gen.ctx };
    var n: usize = 0;
    while (n < 7) {
        const res = (try gen.nextDspark(a)) orelse break;
        defer a.free(res.tokens);
        try testing.expectEqualSlices(u32, want[n..][0..res.tokens.len], res.tokens);
        n += res.tokens.len;
    }
    try testing.expectEqual(prompt.len + n, gen.ctx.cache.step);
    var snap = try gen.ctx.cache.snapshot();
    defer snap.deinit();
    var s: proof.Slot = undefined;
    try s.init(b.layers);
    defer s.deinit();
    try s.kv.restore(&snap);
    s.off = s.kv.step;
    var g = ops.Graph.init(a, b.xfm.s);
    defer g.deinit();
    const ids = [_]i32{@intCast(want[n])};
    const id = try g.argmax(try g.adopt(try b.xfm.forwardWith(&s.ctx, try fixture.tokens(&g, &ids))), -1, false);
    try mlx.check(mlx.mlx_array_eval(id));
    var next: i32 = 0;
    try mlx.check(mlx.mlx_array_item_int32(&next, id));
    try testing.expectEqual(want[n + 1], @as(u32, @intCast(next)));
}

// Bar: a sampled round settles at its finish from where its verify started, whether the verify appended drafts the
// finish rejects or only `t1` (the verify's own appends moved `cache.step` before the finish).
test "plugin native drafter: a sampled round's finish leaves the committed rows only" {
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    const a = testing.allocator;
    var want: [8]u32 = undefined;
    try decode(&b.xfm, false, false, want.len, &.{}, &want);
    oracle = .{ .want = &want, .prompt_len = 6 };
    defer oracle = .{};
    b.xfm.plugin.?.table = &sampled_table;
    const prompt = [_]i32{ 3, 7, 1, 12, 30, 5 };
    for ([_][2]u32{ .{ 3, 1 }, .{ 0, 0 } }) |c| {
        var s: proof.Slot = undefined;
        try s.init(b.layers);
        defer s.deinit();
        trunk = .{ .x = &b.xfm, .ctx = &s.ctx };
        var g = ops.Graph.init(a, b.xfm.s);
        defer g.deinit();
        _ = try g.adopt(try b.xfm.forwardWith(&s.ctx, try fixture.tokens(&g, &prompt)));
        open_verify = .{ .drafts = c[0] };
        // `t1` at the prompt's end; positions past the oracle's start draft from the plain stream.
        const v = try driver.nativeVerify(&b.xfm, &s.ctx, want[0], .{ .cap = 4 });
        _ = mlx.mlx_array_free(v.logits);
        try testing.expectEqual(@as(usize, prompt.len + 1 + c[0]), s.kv.step);
        try testing.expectEqual(@as(u64, prompt.len + 1 + c[1]), try driver.nativeFinish(&b.xfm, &s.ctx, c[1]));
        try testing.expectEqual(@as(usize, prompt.len + 1 + c[1]), s.kv.step);
        try expectSettled(&s.ctx);
    }
}

// Bar: a sampled round keeps nothing past the thinking closer under a split thinking temperature.
test "plugin native drafter: a sampled round stops at the thinking closer under a split thinking temperature" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var b: proof.Served = undefined;
    // A seed whose greedy stream does not repeat.
    try b.open(.{ .quantized = true }, 0x9a87);
    defer b.close();
    const a = testing.allocator;
    var want: [8]u32 = undefined;
    try decode(&b.xfm, false, false, want.len, &.{}, &want);
    oracle = .{ .want = &want, .prompt_len = 6 };
    defer oracle = .{};
    open_verify = .{ .drafts = 3 };
    b.xfm.plugin.?.table = &sampled_table;
    b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
    b.xfm.config.plugin.?.parsed.spec.native_block = 4;
    try b.xfm.resetCache();
    var tok: Tokenizer = undefined; // never read by the Generator
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };
    const closer = want[1];
    var bound: @import("../../../sdk/request/forced.zig").ThinkBound = .{ .budget = std.math.maxInt(u32), .opener_id = null, .closer_id = closer, .forced = &.{}, .in_think = true };
    // Sampled, but min_p 1 leaves only the argmax, so a right draft is always kept.
    var gen = try Generator.initWithOptions(std.Io.Threaded.global_single_threaded.io(), a, &b.xfm, &tok, &prompt, 16, .{ .temperature = 0.6, .thinking_temperature = 0.9, .min_p = 1.0, .think_bound = &bound, .seed = 3 }, &.{}, .{ .mtp_enabled = true });
    defer gen.deinit(a);
    try testing.expect(gen.dspark_stochastic);
    try testing.expectEqual(want[0], gen.next_token_id);
    gen.dspark_pol = null;
    trunk = .{ .x = &b.xfm, .ctx = &gen.ctx };
    const res = (try gen.nextDspark(a)) orelse return error.TestUnexpectedStop;
    defer a.free(res.tokens);
    try testing.expectEqualSlices(u32, want[0..1], res.tokens);
    try testing.expectEqual(closer, gen.next_token_id);
}

// Bar: a round that commits more than it left in the cache fails the request instead of reading a short history.
test "plugin native drafter: a round that appends less than it commits fails" {
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    b.xfm.plugin.?.table = &short_table;
    var s: proof.Slot = undefined;
    try s.init(b.layers);
    defer s.deinit();
    var g = ops.Graph.init(testing.allocator, b.xfm.s);
    defer g.deinit();
    _ = try g.adopt(try b.xfm.forwardWith(&s.ctx, try fixture.tokens(&g, &.{ 3, 7, 1 })));
    try testing.expectError(error.PluginForwardFailed, driver.nativeRound(&b.xfm, &s.ctx, 12, .{ .cap = 4 }));
    try testing.expectEqual(@as(usize, 3), s.kv.step);
}

/// Two slots of `b`'s model at the end of the same prompt, for a group round.
fn groupSlots(b: *proof.Served, s: *[2]proof.Slot) !void {
    const prompt = [_]i32{ 3, 7, 1, 12, 30, 5 };
    var g = ops.Graph.init(testing.allocator, b.xfm.s);
    defer g.deinit();
    for (s) |*x| _ = try g.adopt(try b.xfm.forwardWith(&x.ctx, try fixture.tokens(&g, &prompt)));
}

/// The plain stream after the prompt, and `b`'s model served by the group drafter.
fn groupModel(b: *proof.Served, want: []u32) !void {
    try decode(&b.xfm, false, false, want.len, &.{}, want);
    oracle = .{ .want = want, .prompt_len = 6 };
    b.xfm.plugin.?.table = &grouped_table;
}

// Bar: a fused group round (`step_group`), one greedy slot and one sampled, settles each slot as a one-slot round does:
// the drafter leaves every verified row in each slot's cache, and after the round each slot's layers hold its round's
// position and both counters equal it.
test "plugin native drafter: a fused group round leaves each slot's layers and counters at its round's position" {
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    var want: [8]u32 = undefined;
    try groupModel(&b, &want);
    defer oracle = .{};
    var s: [2]proof.Slot = undefined;
    try s[0].init(b.layers);
    defer s[0].deinit();
    try s[1].init(b.layers);
    defer s[1].deinit();
    try groupSlots(&b, &s);
    const ctxs = [_]*ForwardCtx{ &s[0].ctx, &s[1].ctx };
    // Three drafts each, the second wrong: the greedy slot keeps one, the sampled one (cap 0) none.
    const asks = [_]driver.RoundAsk{ .{ .cap = 4 }, .{ .cap = 0, .law = .{ .temperature = 1.0, .seed = 7 } } };
    var out: [2]abi.Round = undefined;
    try driver.nativeStepGroup(&b.xfm, &ctxs, &.{ want[0], want[0] }, &asks, &out);
    for (&s, out, [_]u64{ 6 + 2, 6 + 1 }) |*x, r, at| {
        try testing.expectEqual(@as(u32, 4), r.rows);
        try testing.expectEqual(at, r.position);
        try expectSettled(&x.ctx);
        try testing.expectEqual(@as(usize, at), x.kv.step);
    }
    try testing.expect(group_seen.settles);
}

// Bar: a split group round (`verify_group`, the engine's accepts, `finish_group`), one greedy slot and one sampled,
// settles each slot from where its verify started: each slot's layers hold its round's position and both counters
// equal it, though the verify appended every row.
test "plugin native drafter: a split group round leaves each slot's layers and counters at its round's position" {
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    var want: [8]u32 = undefined;
    try groupModel(&b, &want);
    defer oracle = .{};
    var s: [2]proof.Slot = undefined;
    try s[0].init(b.layers);
    defer s[0].deinit();
    try s[1].init(b.layers);
    defer s[1].deinit();
    try groupSlots(&b, &s);
    const ctxs = [_]*ForwardCtx{ &s[0].ctx, &s[1].ctx };
    open_verify = .{ .drafts = 3 };
    const asks = [_]driver.RoundAsk{ .{ .cap = 4 }, .{ .cap = 4, .law = .{ .temperature = 1.0, .seed = 7 } } };
    var v: [2]driver.Verified = undefined;
    try driver.nativeVerifyGroup(&b.xfm, &ctxs, &.{ want[0], want[0] }, &asks, &v);
    for (v) |x| _ = mlx.mlx_array_free(x.logits);
    // The verify appended `t1` and three drafts to each slot.
    for (&s) |*x| try testing.expectEqual(@as(usize, 6 + 4), x.kv.step);
    try driver.nativeFinishGroup(&b.xfm, &ctxs, &.{ 1, 0 });
    for (&s, [_]usize{ 6 + 2, 6 + 1 }) |*x, at| {
        try expectSettled(&x.ctx);
        try testing.expectEqual(at, x.kv.step);
    }
    try testing.expect(group_seen.settles);
}

/// A greedy request of `out.len` tokens of DSpark rounds under the policy init gives `x`'s drafter; the plain ticks it ran.
fn decodeRounds(x: *Transformer, sampling: SamplingParams, out: []u32) !u64 {
    const a = testing.allocator;
    try x.resetCache();
    var tok: Tokenizer = undefined; // never read by the Generator
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };
    var gen = try Generator.initWithOptions(std.Io.Threaded.global_single_threaded.io(), a, x, &tok, &prompt, @intCast(out.len), sampling, &.{}, .{ .mtp_enabled = true });
    defer gen.deinit(a);
    try testing.expect(gen.dspark_enabled);
    trunk = .{ .x = x, .ctx = &gen.ctx };
    var n: usize = 0;
    while (n < out.len) {
        const res = (try gen.nextDspark(a)) orelse break;
        defer a.free(res.tokens);
        @memcpy(out[n..][0..res.tokens.len], res.tokens);
        n += res.tokens.len;
        try expectSettled(&gen.ctx);
    }
    try testing.expectEqual(out.len, n);
    return gen.dspark_plain;
}

// Bar: a drafter that declares every round (`NativeDrafter.every_round`) gets no drafting backoff, one that does not
// gets the engine's: init's policy is null for the first, the backoff for the second.
test "plugin native drafter: a drafter that drafts every round gets no backoff, another gets the engine's" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
    const a = testing.allocator;
    var tok: Tokenizer = undefined; // never read by the Generator
    const prompt = [_]u32{ 3, 7, 1 };
    for ([_]bool{ true, false }) |every| {
        b.xfm.plugin.?.table = if (every) &every_round_table else &drafting_table;
        try testing.expectEqual(every, driver.nativeEveryRound(&b.xfm));
        try b.xfm.resetCache();
        var gen = try Generator.initWithOptions(std.Io.Threaded.global_single_threaded.io(), a, &b.xfm, &tok, &prompt, 4, .{ .temperature = 0.0 }, &.{}, .{ .mtp_enabled = true });
        defer gen.deinit(a);
        try testing.expect(gen.dspark_enabled);
        try testing.expectEqual(every, gen.dspark_pol == null);
    }
}

// Bar: an every-round drafter's request runs only rounds (no plain tick) and decodes the plain stream; the same drafter
// without the declaration runs the backoff's plain ticks (the red check) and decodes the same stream.
test "plugin native drafter: an every-round drafter runs no plain tick and decodes the plain stream" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    var want: [12]u32 = undefined;
    try decode(&b.xfm, false, false, want.len, &.{}, &want);
    oracle = .{ .want = &want, .prompt_len = 6 };
    defer oracle = .{};
    b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
    for ([_]bool{ true, false }) |every| {
        b.xfm.plugin.?.table = if (every) &every_round_table else &drafting_table;
        var got: [12]u32 = undefined;
        const plain = try decodeRounds(&b.xfm, .{ .temperature = 0 }, &got);
        try testing.expectEqualSlices(u32, &want, &got);
        if (every) try testing.expectEqual(@as(u64, 0), plain) else try testing.expect(plain > 0);
    }
}

// Bar: a drafter that runs plain steps itself (`NativeDrafter.plain_rounds`) gets each of a greedy request's plain ticks as
// a `step` without drafts, one that says no gets none, and both decode the plain stream.
test "plugin native drafter: a drafter that runs plain steps gets the plain ticks as rounds without drafts" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    var want: [12]u32 = undefined;
    try decode(&b.xfm, false, false, want.len, &.{}, &want);
    oracle = .{ .want = &want, .prompt_len = 6 };
    defer oracle = .{};
    b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
    for ([_]*const abi.ModelTable{ &plain_rounds_table, &no_plain_rounds_table, &older_table }) |table| {
        const runs = table == &plain_rounds_table;
        b.xfm.plugin.?.table = table;
        plain_rounds_run = 0;
        var got: [12]u32 = undefined;
        const plain = try decodeRounds(&b.xfm, .{ .temperature = 0 }, &got);
        try testing.expectEqualSlices(u32, &want, &got);
        try testing.expect(plain > 0);
        // The budget's last token is a round of its own; the serial pipeline has it in flight already.
        try testing.expectEqual(if (runs) plain + 1 else 0, plain_rounds_run);
    }
}

/// Requests with drafts off, or with `drafts` on, on one served model, ticked as the scheduler ticks them.
const Off = struct {
    drafts: bool = false,
    max_tokens: u32 = 12,
    b: proof.Served = undefined,
    model: LoadedModel = undefined,
    sch: Scheduler = undefined,
    const seed = 14; // a reply of ten different tokens in twelve
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };

    fn open(o: *Off) !void {
        try o.b.open(.{ .quantized = true }, seed);
        o.b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
        o.model.engine = null;
        o.model.prefix_cache = null;
        o.model.mtp = null;
        o.model.tokenizer = null;
        o.model.transformer = &o.b.xfm;
        o.model.config = &o.b.xfm.config;
        o.sch.io = std.Io.Threaded.global_single_threaded.io();
        o.sch.allocator = testing.allocator;
        o.sch.metrics = null;
        o.sch.hot_prefix_cache = null;
        o.sch.queue_mu = .init;
        o.sch.digest_mu = .init;
        o.sch.hot_cache_digests = &.{};
        o.sch.pending = .empty;
        o.sch.decoding = .empty;
        o.sch.force_batched = false;
        o.sch.no_batched_decode = false;
        o.sch.decode_tick = null;
        o.sch.inflight_generated_tokens = .init(0);
        oracle = .{};
        plain_rounds_run = 0;
    }

    fn tick(o: *Off, slots: []const *Slot) !void {
        var live: [2]*Slot = undefined;
        @memcpy(live[0..slots.len], slots);
        try runDecodeTick(&o.sch, live[0..slots.len]);
    }

    /// Where the reply first says its last new token: a stop that ends it there and no sooner.
    fn stopAt(want: []const u32) !usize {
        var at: usize = 0;
        for (want[0 .. want.len - 6], 0..) |t, i| if (std.mem.indexOfScalar(u32, want[0..i], t) == null) {
            at = i;
        };
        errdefer std.debug.print("reply {any}\n", .{want});
        try testing.expect(at > 1);
        return at;
    }

    fn start(o: *Off, sampling: SamplingParams, logprobs_n: u32, eos: []const u32) !*Slot {
        const a = testing.allocator;
        const s = try Slot.init(a, o.sch.io, &o.b.cfg, .{ .model = &o.model, .prompt_ids = &prompt, .sampling = sampling, .eos_token_ids = eos, .max_tokens = o.max_tokens, .logprobs_n = logprobs_n, .enable_mtp = o.drafts }, .dense);
        errdefer s.deinit();
        var tok: Tokenizer = undefined; // never read by the Generator
        s.legacy_gen = try Generator.initWithOptions(o.sch.io, a, &o.b.xfm, &tok, &prompt, o.max_tokens, sampling, eos, .{ .mtp_enabled = o.drafts, .logprobs_n = logprobs_n, .ctx = s.ctx });
        s.legacy_gen.?.logprobs_n = logprobs_n;
        s.state = .decoding;
        trunk = .{ .x = &o.b.xfm, .ctx = &s.legacy_gen.?.ctx };
        return s;
    }
};

// Bar: a greedy request with drafts off runs its plain steps as the model's own and drafts nothing; one that asks for
// more than the model's pick stays serial. Either way it says, ends and keeps what it did before, also where the host
// forces tokens or holds a tool's name, and the metrics count every word as a plain step.
test "plugin native drafter: a request with drafts off takes the model's own plain steps, word for word" {
    var o: Off = .{};
    try o.open();
    defer o.b.close();
    const x = &o.b.xfm;
    var want: [12]u32 = undefined;
    try decode(x, false, false, want.len, &.{}, &want);
    const at_stop = try Off.stopAt(&want);
    const arena = std.heap.ArenaAllocator.init(testing.allocator);
    var bytes: [256]?[]const u8 = @splat(null);
    bytes[want[5] ^ 1] = "a";
    var tb = try @import("../../../sdk/grammar/token_mask.zig").TokenBytes.init(arena, &bytes, 2);
    defer tb.deinit();
    var cjk: [256]bool = @splat(false);
    cjk[want[3]] = true;
    x.suppress_mask_cjk = mlx.mlx_array_new_data(&cjk, &.{cjk.len}, 1, .bool_);
    const greedy: SamplingParams = .{ .temperature = 0 };
    const Case = struct { sampling: SamplingParams = greedy, logprobs: u32 = 0, stop: bool = false, think: bool = false, name: bool = false, delta: i32 = 0, runs: u64 = 0 };
    for ([_]Case{
        // The first tick publishes what the prompt's pass left, the last token needs no step.
        .{ .runs = 10 },
        .{ .stop = true, .runs = at_stop - 1 },
        .{ .think = true, .runs = 7 },
        .{ .name = true, .runs = 10 },
        .{ .logprobs = 2 },
        .{ .sampling = .{ .temperature = 0, .repeat_penalty = 1.5 } },
        .{ .sampling = .{ .temperature = 0, .presence_penalty = 1 } },
        .{ .sampling = .{ .temperature = 0, .frequency_penalty = 1 } },
        .{ .sampling = .{ .temperature = 0.8, .seed = 7 } },
        .{ .sampling = .{ .temperature = 0.8, .top_k = 1, .seed = 7 } },
        .{ .sampling = .{ .temperature = 0, .suppress_cjk = true } },
        .{ .delta = 3 },
    }, 0..) |c, at| {
        errdefer std.debug.print("case {d}\n", .{at});
        var said: [2][12]u32 = undefined;
        var n: [2]usize = undefined;
        // The second plugin's table ends before `plain_sampled`: a sampled request stays serial.
        for ([_]*const abi.ModelTable{ &no_plain_rounds_table, &greedy_plain_rounds_table }, 0..) |table, k| {
            x.plugin.?.table = table;
            plain_rounds_run = 0;
            sampled_run = 0;
            var ask = c.sampling;
            var bound: @typeInfo(@TypeOf(ask.think_bound.?)).pointer.child = .{ .budget = 3, .opener_id = 250, .closer_id = 41, .forced = &.{ 40, 41 }, .in_think = true };
            if (c.think) ask.think_bound = &bound;
            var window = try @typeInfo(@TypeOf(ask.tool_window.?)).pointer.child.init(tb.arena.allocator(), want[4], &.{"a"}, &tb);
            if (c.name) ask.tool_window = &window;
            var reader: MeteredReader = .{};
            const s = try o.start(ask, c.logprobs, if (c.stop) want[at_stop..][0..1] else &.{});
            defer s.deinit();
            reader.attach(s);
            const gen = &s.legacy_gen.?;
            if (c.delta != 0) {
                gen.ctx.mrope_pos = &.{};
                gen.ctx.mrope_delta = c.delta;
            }
            while (s.state == .decoding) try o.tick(&.{s});
            try testing.expect(s.error_code == null);
            n[k] = gen.generated_ids.items.len;
            @memcpy(said[k][0..n[k]], gen.generated_ids.items);
            try testing.expectEqualStrings(if (c.stop) "stop" else "length", s.finish_reason);
            try testing.expectEqual(n[k], s.completion_tokens);
            try testing.expectEqual(n[k], reader.decoded());
            try testing.expectEqual(n[k], reader.steps(.plain));
            try reader.expectAllTold();
            try testing.expectEqual(if (k == 1) c.runs else 0, plain_rounds_run);
            try testing.expectEqual(@as(u64, 0), sampled_run);
            try testing.expectEqual(@as(u64, 0), gen.dspark_attempted);
            // The rows left for the prefix cache are the prompt's and the reply's, without the stop.
            if (k == 1 and c.runs > 0) try testing.expectEqual(Off.prompt.len + n[k] - gen.unforwarded_tail, gen.ctx.cache.step);
        }
        try testing.expectEqualSlices(u32, said[0][0..n[0]], said[1][0..n[1]]);
        if (c.name) try testing.expectEqualSlices(u32, &want, &said[1]);
    }
}

// Bar: a prompt-lookup request's drafts are copies in the metrics, and its words are all told after every tick.
test "prompt lookup: the metrics count its drafted words as copies" {
    var o: Off = .{};
    try o.open();
    defer o.b.close();
    var want: [12]u32 = undefined;
    try decode(&o.b.xfm, false, false, want.len, &.{}, &want);
    var reader: MeteredReader = .{};
    const a = testing.allocator;
    const s = try Slot.init(a, o.sch.io, &o.b.cfg, .{ .model = &o.model, .prompt_ids = &Off.prompt, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = want.len, .enable_pld = true, .pld_draft_len = 3, .pld_key_len = 1, .enable_mtp = false }, .dense);
    defer s.deinit();
    reader.attach(s);
    var tok: Tokenizer = undefined; // never read by the Generator
    // The lookup holds the reply, so it drafts the words that follow.
    s.legacy_gen = try Generator.initWithOptions(o.sch.io, a, &o.b.xfm, &tok, &Off.prompt, want.len, .{ .temperature = 0 }, &.{}, .{ .pld_enabled = true, .lookup_prompt = &want, .skip_lazy_preforward = true, .ctx = s.ctx });
    s.state = .decoding;
    while (s.state == .decoding) {
        try o.tick(&.{s});
        try reader.expectAllTold();
    }
    const gen = &s.legacy_gen.?;
    try testing.expectEqualSlices(u32, &want, gen.generated_ids.items);
    try testing.expect(gen.pld_accepted_tokens > 0);
    try testing.expectEqual(gen.pld_accepted_tokens, reader.kept(.copy));
    try testing.expectEqual(gen.pld_attempted, reader.steps(.round));
    try testing.expectEqual(@as(u64, 0), reader.offered(.drafter));
}

/// What a sampled request alone says under `table`, from the same random numbers each time where it has no seed.
fn saidAlone(o: *Off, table: *const abi.ModelTable, ask: SamplingParams, logprobs: u32, eos: []const u32, out: *[12]u32) !struct { []u32, bool } {
    o.b.xfm.plugin.?.table = table;
    sampled_run = 0;
    try mlx.check(mlx.mlx_random_seed(9));
    lazy.unseeded_from = 5;
    defer lazy.unseeded_from = null;
    const s = try o.start(ask, logprobs, eos);
    defer s.deinit();
    while (s.state == .decoding) try o.tick(&.{s});
    try testing.expect(s.error_code == null);
    const gen = &s.legacy_gen.?;
    const n = gen.generated_ids.items.len;
    @memcpy(out[0..n], gen.generated_ids.items);
    return .{ out[0..n], gen.sampling.keyed };
}

// Bar: a sampled request with drafts off runs its plain steps as the model's own, which picks with the request's sampler
// without waiting for it, and says what it says on the serial path: with a seed, keyed, and from fixed numbers without a
// seed, through every filter and the model's mask, to its stop, and where the host forces tokens or holds a tool's name.
test "plugin native drafter: a sampled request takes the model's own plain steps, draw for draw" {
    var o: Off = .{};
    try o.open();
    defer o.b.close();
    const x = &o.b.xfm;
    var buf: [2][12]u32 = undefined;
    const base: SamplingParams = .{ .temperature = 0.8, .seed = 7 };
    // The model may not say the first token this request says without the mask.
    const first = (try saidAlone(&o, &no_plain_rounds_table, base, 0, &.{}, &buf[0]))[0][0];
    var mask: [256]bool = @splat(false);
    mask[first] = true;
    x.suppress_mask = mlx.mlx_array_new_data(&mask, &.{mask.len}, 1, .bool_);
    x.suppress_mask_cjk = mlx.mlx_array_new_data(&mask, &.{mask.len}, 1, .bool_);
    const plain = (try saidAlone(&o, &no_plain_rounds_table, base, 0, &.{}, &buf[0]))[0];
    try testing.expect(std.mem.indexOfScalar(u32, plain, first) == null);
    const want = plain[0..12].*;
    const at_stop = try Off.stopAt(&want);
    // The thinking's opener and close are ids the reply does not say itself.
    var unsaid: [3]u32 = undefined;
    var id: u32 = 0;
    for (&unsaid) |*u| {
        while (std.mem.indexOfScalar(u32, &want, id) != null) id += 1;
        u.* = id;
        id += 1;
    }

    const arena = std.heap.ArenaAllocator.init(testing.allocator);
    var bytes: [256]?[]const u8 = @splat(null);
    bytes[want[5] ^ 1] = "a";
    var tb = try @import("../../../sdk/grammar/token_mask.zig").TokenBytes.init(arena, &bytes, 2);
    defer tb.deinit();
    const Case = struct { sampling: SamplingParams = base, logprobs: u32 = 0, stop: bool = false, think: bool = false, name: bool = false, runs: u64 = 10 };
    for ([_]Case{
        .{},
        .{ .sampling = .{ .temperature = 0.8, .top_k = 20, .seed = 8 } },
        .{ .sampling = .{ .temperature = 0.8, .top_k = 1, .seed = 7 } },
        .{ .sampling = .{ .temperature = 1.3, .top_p = 0.7, .seed = 9 } },
        .{ .sampling = .{ .temperature = 0.9, .min_p = 0.05, .seed = 10 } },
        .{ .sampling = .{ .temperature = 1.1, .top_k = 40, .top_p = 0.9, .min_p = 0.02, .seed = 11 } },
        .{ .sampling = .{ .temperature = 1 } },
        .{ .sampling = .{ .temperature = 0.7, .top_k = 40, .top_p = 0.95, .min_p = 0.02 } },
        .{ .stop = true, .runs = at_stop - 1 },
        .{ .think = true, .runs = 7 },
        .{ .name = true },
        // Serial: what the step's logits or the host's next move decide.
        .{ .logprobs = 2, .runs = 0 },
        .{ .sampling = .{ .temperature = 0.8, .seed = 7, .repeat_penalty = 1.5 }, .runs = 0 },
        .{ .sampling = .{ .temperature = 0.8, .seed = 7, .presence_penalty = 1 }, .runs = 0 },
        .{ .sampling = .{ .temperature = 0.8, .seed = 7, .frequency_penalty = 1 }, .runs = 0 },
        .{ .sampling = .{ .temperature = 0.8, .seed = 7, .suppress_cjk = true }, .runs = 0 },
        .{ .sampling = .{ .temperature = 0.8, .seed = 7, .thinking_temperature = 1.4 }, .think = true, .runs = 0 },
    }, 0..) |c, at| for ([_]bool{ false, true }) |keyed| {
        errdefer std.debug.print("case {d} keyed {}\n", .{ at, keyed });
        const saved = env.override(.MLX_SERVE_KEYED_SAMPLING, if (keyed) "1" else null);
        defer saved.restore();
        var got: [2][]u32 = undefined;
        for ([_]*const abi.ModelTable{ &no_plain_rounds_table, &plain_rounds_table }, 0..) |table, k| {
            var ask = c.sampling;
            var bound: @typeInfo(@TypeOf(ask.think_bound.?)).pointer.child = .{ .budget = 3, .opener_id = unsaid[0], .closer_id = unsaid[2], .forced = unsaid[1..], .in_think = true };
            if (c.think) ask.think_bound = &bound;
            var window = try @typeInfo(@TypeOf(ask.tool_window.?)).pointer.child.init(tb.arena.allocator(), want[4], &.{"a"}, &tb);
            if (c.name) ask.tool_window = &window;
            // A keyed request without a seed gets one from the clock.
            if (keyed and ask.seed == null) ask.seed = 21;
            got[k], const is_keyed = try saidAlone(&o, table, ask, c.logprobs, if (c.stop) want[at_stop..][0..1] else &.{}, &buf[k]);
            try testing.expectEqual(keyed and mlx.metalKernelsAvailable() and !ask.shapesLogits(), is_keyed);
            // Keyed draws are other words: only their count of steps may differ, where a stop, a tool's name or a close comes elsewhere.
            if (k == 0) try testing.expectEqual(@as(u64, 0), sampled_run) else if (!is_keyed or !(c.stop or c.name or c.think)) try testing.expectEqual(c.runs, sampled_run);
        }
        try testing.expectEqualSlices(u32, got[0], got[1]);
        if (at == 0) {
            asks_twice = true;
            defer asks_twice = false;
            const again = try saidAlone(&o, &plain_rounds_table, c.sampling, 0, &.{}, &buf[1]);
            try testing.expectEqualSlices(u32, got[0], again[0]);
        }
        if (c.think and !keyed) try testing.expect(std.mem.indexOf(u32, got[1], unsaid[1..]) != null);
    };
}

// Bar: a sampled request on the model's own plain steps shares the group's while another is there and goes back to its own,
// its draws counted on through both; a drafting one takes them between its rounds.
test "plugin native drafter: a sampled request on the model's own plain steps joins a group, leaves it, and drafts between" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var o: Off = .{};
    try o.open();
    defer o.b.close();
    const x = &o.b.xfm;
    const asks = [_]SamplingParams{ .{ .temperature = 0.8, .top_k = 40, .seed = 7 }, .{ .temperature = 1.2, .top_p = 0.9, .seed = 8 } };
    var want: [2][12]u32 = undefined;
    for (asks, &want) |ask, *w| _ = try saidAlone(&o, &no_plain_rounds_table, ask, 0, &.{}, w);
    x.plugin.?.table = &plain_rounds_table;
    {
        const s = try o.start(asks[0], 0, &.{});
        defer s.deinit();
        for (0..4) |_| try o.tick(&.{s});
        const t = try o.start(asks[1], 0, &.{});
        defer t.deinit();
        const alone = sampled_run;
        try testing.expect(alone > 0);
        for (0..3) |_| try o.tick(&.{ s, t });
        try testing.expectEqual(alone, sampled_run);
        for ([_]*Slot{ s, t }, want) |r, w| {
            while (r.state == .decoding) try o.tick(&.{r});
            try testing.expectEqualSlices(u32, &w, r.legacy_gen.?.generated_ids.items);
        }
        try testing.expect(sampled_run > alone);
    }
    // No round pays on this ladder, so every tick is a plain step: the serial words.
    x.plugin.?.ladder = .{ .plain = 1, .copies = @splat(1000), .drafts = @splat(1000), .block = 3 };
    var got: [2][12]u32 = undefined;
    for ([_]*const abi.ModelTable{ &no_plain_rounds_table, &plain_rounds_table }, &got) |table, *w| {
        x.plugin.?.table = table;
        sampled_run = 0;
        try testing.expect(try decodeRounds(x, asks[0], w) > 0);
        try testing.expectEqual(table == &plain_rounds_table, sampled_run > 0);
    }
    try testing.expectEqualSlices(u32, &got[0], &got[1]);
}

// Bar: requests that decode plain side by side come as one step of the model's own, greedy or through the host's one
// sampler, and each says what it says alone, whoever joins, stops or ends beside it. A request whose budget ends is named
// at its last step. One request with a wish of its own, a drafter that takes fewer, an older one or a refusal: the
// batched forward, the same words.
test "plugin native drafter: a group takes the model's own plain steps, draw for draw" {
    var o: Off = .{};
    try o.open();
    defer o.b.close();
    const x = &o.b.xfm;
    defer group_steps = .{};
    const greedy: SamplingParams = .{ .temperature = 0 };
    const seeded: SamplingParams = .{ .temperature = 0.8, .top_k = 40, .seed = 7 };
    const Case = struct { asks: [2]SamplingParams, table: *const abi.ModelTable = &plain_group_table, arm: enum { greedy, sampled, batched }, refuses: bool = false, stops: bool = false, twice: bool = false };
    for ([_]Case{
        .{ .asks = .{ greedy, greedy }, .arm = .greedy },
        .{ .asks = .{ greedy, greedy }, .arm = .greedy, .stops = true },
        .{ .asks = .{ seeded, .{ .temperature = 0.8, .top_k = 40, .seed = 8 } }, .arm = .sampled },
        .{ .asks = .{ seeded, .{ .temperature = 1.2, .top_p = 0.9, .seed = 8 } }, .arm = .sampled },
        .{ .asks = .{ seeded, .{ .temperature = 0.9, .min_p = 0.05, .seed = 9 } }, .arm = .sampled, .twice = true },
        .{ .asks = .{ greedy, seeded }, .arm = .sampled },
        .{ .asks = .{ seeded, greedy }, .arm = .sampled, .stops = true },
        .{ .asks = .{ seeded, .{ .temperature = 0.8, .presence_penalty = 1, .seed = 8 } }, .arm = .batched },
        .{ .asks = .{ greedy, greedy }, .arm = .batched, .table = &lone_group_table },
        .{ .asks = .{ greedy, greedy }, .arm = .batched, .table = &old_group_table },
        .{ .asks = .{ seeded, greedy }, .arm = .batched, .refuses = true },
        .{ .asks = .{ seeded, greedy }, .arm = .batched, .table = &plain_rounds_table },
    }, 0..) |c, at| {
        errdefer std.debug.print("case {d}\n", .{at});
        var buf: [2][12]u32 = undefined;
        var want: [2][]u32 = undefined;
        for (c.asks, &want, &buf) |ask, *w, *b| w.* = (try saidAlone(&o, &no_plain_rounds_table, ask, 0, &.{}, b))[0];
        var eos: [1]u32 = undefined;
        if (c.stops) {
            const end = try Off.stopAt(want[0]);
            eos[0] = want[0][end];
            for (&want) |*w| w.* = w.*[0 .. std.mem.indexOfScalar(u32, w.*, eos[0]) orelse w.len];
        }
        x.plugin.?.table = c.table;
        group_steps = .{ .refuses = c.refuses };
        asks_twice = c.twice;
        defer asks_twice = false;
        const s = try o.start(c.asks[0], 0, if (c.stops) &eos else &.{});
        defer s.deinit();
        for (0..3) |_| try o.tick(&.{s});
        try testing.expectEqual(@as(u64, 0), group_steps.sampled + group_steps.greedy);
        const t = try o.start(c.asks[1], 0, if (c.stops) &eos else &.{});
        defer t.deinit();
        while (s.state == .decoding and t.state == .decoding) try o.tick(&.{ s, t });
        for ([_]*Slot{ s, t }, want) |r, w| {
            while (r.state == .decoding) try o.tick(&.{r});
            try testing.expect(r.error_code == null);
            try testing.expectEqualSlices(u32, w, r.legacy_gen.?.generated_ids.items);
            try testing.expectEqualStrings(if (w.len < 12) "stop" else "length", r.finish_reason);
        }
        try testing.expectEqual(c.arm == .greedy, group_steps.greedy > 0);
        try testing.expectEqual(c.arm == .sampled, group_steps.sampled > 0);
        // Only the first request ends in the group, by its budget.
        if (c.arm != .batched and !c.stops) try testing.expectEqual(@as(u64, 1), group_steps.last);
    }
}

// Bar: the requests that stay keep their order in the group when one leaves, so what a model began for them is theirs.
test "plugin native drafter: a group keeps its order when one leaves" {
    var p: Ranks = undefined;
    try p.open(&@as([2]Ranks.Load, @splat(.{ .drafter = &plain_group_drafter })));
    defer p.close();
    var s: [4]*Slot = undefined;
    for (&s) |*r| r.* = try p.start(false, .{ .temperature = 0 });
    for (0..3) |_| try p.tick();
    try p.end(s[1]);
    const before = p.count(.step_group);
    for (0..3) |_| try p.tick();
    try testing.expectEqual(before + 3, p.count(.step_group));
    try testing.expectEqualSlices(u32, &.{ slotOf(s[0]), slotOf(s[2]), slotOf(s[3]) }, group_order[0..3]);
}

fn slotOf(s: *const Slot) u32 {
    return s.legacy_gen.?.ctx.plugin_slot;
}

// Bar: a pair runs a group's plain steps on both ranks, from rank 0's draws, with no batched forward beside them: the
// words of the batched path. A refusal on both ranks alike takes the batched path. A worker that goes on from its own
// pick is noticed.
test "plugin native drafter: a pair runs a group's plain steps on both ranks" {
    var want: [2][20]u32 = undefined;
    for ([_][2]SamplingParams{ @splat(.{ .temperature = 0 }), .{ .{ .temperature = 0.9, .top_k = 40, .top_p = 0.95, .seed = 11 }, .{ .temperature = 0.7, .seed = 12 } } }) |asks| {
        for ([_]enum { batched, own, declines }{ .batched, .own, .declines }) |how| {
            var p: Ranks = undefined;
            try p.open(&@as([2]Ranks.Load, @splat(.{ .drafter = if (how == .batched) &plain_drafter else &plain_group_drafter })));
            defer p.close();
            p.declines = how == .declines;
            if (how == .batched) for (asks, &want) |ask, *w| try p.alone(false, ask, w);
            const seen = p.count(.batched);
            const s = try p.start(false, asks[0]);
            for (0..3) |_| try p.tick();
            const t = try p.start(false, asks[1]);
            for (0..8) |_| try p.tick();
            for ([_]*Slot{ s, t }, &want) |r, *w| {
                const got = r.legacy_gen.?.generated_ids.items;
                try testing.expect(got.len >= 7);
                try testing.expectEqualSlices(u32, w[0..got.len], got);
            }
            try testing.expectEqual(how != .own, p.count(.batched) > seen);
            try testing.expectEqual(how != .batched, p.count(.step_group) > 0);
            try p.end(s);
            for (0..3) |_| try p.tick();
            const got = t.legacy_gen.?.generated_ids.items;
            try testing.expectEqualSlices(u32, want[1][0..got.len], got);
            try p.end(t);
        }
    }
    var p: Ranks = undefined;
    try p.open(&@as([2]Ranks.Load, @splat(.{ .drafter = &plain_group_drafter })));
    defer p.close();
    p.strays = 1;
    for (0..2) |_| _ = try p.start(false, .{ .temperature = 0.9, .seed = 11 });
    for (0..3) |_| runDecodeTick(&p.sch, p.sch.decoding.items) catch break;
    try testing.expectEqual(@as(?anyerror, error.DistPeerDiverged), p.loop.ended[1]);
}

/// The calls the requests' last ticks made, one letter each: `p` a plain step of all, `P` one that names itself the last
/// before drafts, `d` a drafted round, `c` a round in which only a copy is verified, `b` the batched forward.
var rounds_seen: [96]u8 = undefined;

fn watched(p: *Ranks, ticks: usize) ![]const u8 {
    for (rounds_seen[0..ticks]) |*r| {
        const steps, const verifies, const batched = .{ p.count(.step_group), p.count(.verify_group), p.count(.batched) };
        var plain: u64 = 0;
        var copies: u64 = 0;
        for (p.sch.decoding.items) |s| {
            plain += s.legacy_gen.?.dspark_group_plain;
            copies += s.legacy_gen.?.dspark_copies;
        }
        try p.tick();
        for (p.sch.decoding.items) |s| {
            plain -%= s.legacy_gen.?.dspark_group_plain;
            copies -%= s.legacy_gen.?.dspark_copies;
        }
        r.* = if (p.count(.batched) > batched) 'b' else if (plain != 0) (if (group_ends) 'P' else 'p') else if (copies != 0) 'c' else 'd';
        try testing.expect(r.* == 'b' or p.count(.step_group) + p.count(.verify_group) > steps + verifies);
    }
    return rounds_seen[0..ticks];
}

// Bar: requests with drafts on that share their rounds take the model's own plain step of all, greedy or with a
// temperature, wherever drafts do not pay for the time they add: until that step's price is known, and while they rest.
// They draft where it pays, look again after a rest whose last step says so, and say the words of the plain stream. A
// model that refuses the step drafts as before; one that has none never comes here.
test "plugin native drafter: requests that share rounds take the group's plain step while drafts do not pay" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    const greedy: SamplingParams = .{ .temperature = 0 };
    const hot: SamplingParams = .{ .temperature = 1, .top_p = 1e-6, .seed = 5 };
    const rest = "pppppppppppppppP";
    for ([_]struct { asks: [2]SamplingParams, step_ms: f32 = 0, declines: bool = false, splits: bool = false, drafter: *const abi.NativeDrafter = &plain_group_drafter, want: []const u8 }{
        // A plain step that takes no time: the drafts lose, though the first round keeps all of them.
        .{ .asks = .{ greedy, greedy }, .step_ms = 1e-3, .want = "dd" ++ rest ++ "d" ++ "pppp" },
        .{ .asks = .{ hot, hot }, .step_ms = 1e-3, .want = "dd" ++ rest ++ "d" ++ "pppp" },
        .{ .asks = .{ greedy, hot }, .step_ms = 1e-3, .want = "dd" ++ rest ++ "d" ++ "pppp" },
        // One that takes an hour: every draft pays.
        .{ .asks = .{ greedy, hot }, .step_ms = 3.6e6, .want = "dddddddd" },
        // Also where the model verifies a drafted round and finishes it in two calls, and each one's own prices say plain.
        .{ .asks = .{ hot, hot }, .step_ms = 3.6e6, .splits = true, .want = "dddddddd" },
        .{ .asks = .{ hot, hot }, .step_ms = 1e-3, .splits = true, .want = "dd" ++ rest ++ "d" },
        // Its price is not known.
        .{ .asks = .{ hot, greedy }, .want = "pppPd" },
        .{ .asks = .{ greedy, greedy }, .step_ms = 1e-3, .drafter = &plain_drafter, .want = "dddddddd" },
        .{ .asks = .{ hot, greedy }, .declines = true, .want = "dddddddd" },
    }, 0..) |c, at| {
        errdefer std.debug.print("case {d}: {s}\n", .{ at, rounds_seen[0..c.want.len] });
        var p: Ranks = undefined;
        try p.open(&@as([2]Ranks.Load, @splat(.{ .drafter = c.drafter })));
        defer p.close();
        var want: [48]u32 = undefined;
        try p.alone(false, greedy, &want);
        // Past these the drafter has nothing to offer.
        oracle = .{ .want = want[0..5], .prompt_len = Ranks.prompt.len };
        p.declines = c.declines;
        p.splits = c.splits;
        if (c.splits) p.b[0].xfm.plugin.?.ladder = .{ .plain = 1, .copies = @splat(1000), .drafts = @splat(1000), .block = 7 };
        const prices = &p.b[0].xfm.plugin.?.company.prices;
        if (c.step_ms > 0) for (0..4) |_| prices.took(2, c.step_ms);
        for (c.asks) |ask| _ = try p.start(true, ask);
        try testing.expectEqualStrings(c.want, try watched(&p, c.want.len));
        for (p.sch.decoding.items) |s| {
            const got = s.legacy_gen.?.generated_ids.items;
            try testing.expectEqualSlices(u32, want[0..got.len], got);
            try testing.expectEqual(c.want.len, s.legacy_gen.?.dspark_group_rounds);
            if (c.splits) try testing.expect(s.legacy_gen.?.dspark_accepted_tokens > 0);
        }
    }
}

// Bar: the metrics tell the drafted words of requests that share their rounds from the model's own as they leave, however
// the model runs the round, and agree with the engine's own counts. Of a round cut short by a budget or by a reader that
// hangs up, only the words that left count.
test "plugin native drafter: the metrics tell a group's drafted words from the model's own" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    for ([_]bool{ false, true }) |splits| {
        errdefer std.debug.print("splits {}\n", .{splits});
        var reader: MeteredReader = .{};
        var p: Ranks = undefined;
        try p.open(&@as([2]Ranks.Load, @splat(.{ .drafter = &plain_group_drafter })));
        defer p.close();
        p.finishes();
        var want: [48]u32 = undefined;
        try p.alone(false, .{ .temperature = 0 }, &want);
        oracle = .{ .want = &want, .prompt_len = Ranks.prompt.len };
        p.splits = splits;
        if (splits) p.b[0].xfm.plugin.?.ladder = .{ .plain = 1, .copies = @splat(1000), .drafts = @splat(1000), .block = 7 };
        // A plain step of an hour: every round drafts.
        for (2..4) |n| for (0..4) |_| p.b[0].xfm.plugin.?.company.prices.took(n, 3.6e6);
        var slots: [3]*Slot = undefined;
        // The last one says words of its own, so its drafts are refused.
        for ([_]SamplingParams{ .{ .temperature = 0 }, .{ .temperature = 1, .top_p = 1e-6, .seed = 5 }, .{ .temperature = 1.5, .seed = 3 } }, &slots) |ask, *s| {
            s.* = try p.start(true, ask);
            reader.attach(s.*);
        }
        for (0..5) |_| {
            const before = reader.kept(.drafter);
            try p.tick();
            try testing.expect(reader.kept(.drafter) > before);
            try reader.expectAllTold();
        }
        var kept: u64 = 0;
        var offered: u64 = 0;
        for (slots) |s| {
            const gen = &s.legacy_gen.?;
            kept += gen.dspark_accepted_tokens;
            for (gen.dspark_stats.rows, 0..) |rounds_of, rows| offered += rounds_of * (rows -| 1);
        }
        try testing.expectEqual(kept, reader.kept(.drafter));
        try testing.expectEqual(offered, reader.offered(.drafter));
        try testing.expect(offered > kept);
        try testing.expectEqual(@as(u64, 15), reader.steps(.round));

        slots[0].max_tokens = slots[0].completion_tokens + 1;
        reader.leaves = @intFromPtr(slots[1]);
        const third = slots[2].legacy_gen.?.dspark_accepted_tokens;
        try runDecodeTick(&p.sch, p.sch.decoding.items);
        try testing.expectEqualStrings("length", slots[0].finish_reason);
        try testing.expect(slots[1].cancelled.load(.acquire));
        for (slots[0..2]) |s| try testing.expect(s.legacy_gen.?.completion_tokens > s.completion_tokens);
        try testing.expectEqual(kept + slots[2].legacy_gen.?.dspark_accepted_tokens - third, reader.kept(.drafter));
        try testing.expectEqual(@as(u64, 18), reader.steps(.round));
        try reader.expectAllTold();
    }
}

// Bar: a request that asks for more than the pick keeps its group on its counts; a third one that joins a rest ends it.
test "plugin native drafter: a request that joins ends the rest, one the plain step cannot serve keeps out of it" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var p: Ranks = undefined;
    try p.open(&@as([2]Ranks.Load, @splat(.{ .drafter = &plain_group_drafter })));
    defer p.close();
    const c = &p.b[0].xfm.plugin.?.company;
    for (2..4) |n| for (0..4) |_| c.prices.took(n, 1e-3);
    for (0..2) |_| _ = try p.start(true, .{ .temperature = 0 });
    try testing.expectEqualStrings("dppp", try watched(&p, 4));
    const t = try p.start(true, .{ .temperature = 0.9, .seed = 3 });
    try testing.expectEqualStrings("dppp", try watched(&p, 4));
    t.legacy_gen.?.ctx.adapter_id = 1;
    try testing.expectEqual(null, dspark.companyOf(&.{ &p.sch.decoding.items[0].legacy_gen.?, &t.legacy_gen.? }));
    t.legacy_gen.?.ctx.adapter_id = 0;
    try testing.expect(dspark.companyOf(&.{ &p.sch.decoding.items[0].legacy_gen.?, &t.legacy_gen.? }) != null);
}

// Bar: while the drafter rests, a copy of the context is still verified, and whoever has none rides on one row undrafted.
// The metrics call the copied words copies, not the drafter's.
test "plugin native drafter: a copy of the context is verified while the drafter rests" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var reader: MeteredReader = .{};
    var p: Ranks = undefined;
    try p.open(&@as([2]Ranks.Load, @splat(.{ .drafter = &plain_group_drafter })));
    defer p.close();
    p.b[0].xfm.plugin.?.ladder.?.copies = @splat(1);
    const c = &p.b[0].xfm.plugin.?.company;
    for (0..4) |_| c.prices.took(2, 1e-3);
    var want: [48]u32 = undefined;
    try p.alone(false, .{ .temperature = 0 }, &want);
    // The greedy request repeats an answer its index holds, the other one says something new.
    const s = try p.start(true, .{ .temperature = 0 });
    const idx = try s.legacy_gen.?.mtpLookupIndex(testing.allocator);
    try idx.extend(&want);
    try idx.extend(&Ranks.prompt);
    const t = try p.start(true, .{ .temperature = 1.5, .seed = 3 });
    for ([_]*Slot{ s, t }) |x| reader.attach(x);
    try testing.expectEqualStrings("dpp", try watched(&p, 3));
    // The drafter would offer this to both.
    oracle = .{ .want = &want, .prompt_len = Ranks.prompt.len };
    defer oracle = .{};
    const rows = &t.legacy_gen.?.dspark_stats.rows;
    const drafted = rows.*;
    var copies: u32 = 0;
    for (0..40) |_| {
        // Stays at rest: a copy says nothing about the drafter.
        c.tab = .{ .won = -2, .pay = 1.0 / 48.0, .resting = true };
        const won = c.tab.won;
        const what = (try watched(&p, 1))[0];
        try testing.expect(what == 'c' or what == 'p');
        if (what == 'c') {
            copies += 1;
            try testing.expectEqual(won, c.tab.won);
        }
        if (s.legacy_gen.?.generated_ids.items.len > 28) break;
    }
    const got = s.legacy_gen.?.generated_ids.items;
    try testing.expectEqualSlices(u32, want[0..got.len], got);
    try testing.expect(copies > 0 and s.legacy_gen.?.dspark_copy_accepted > 0);
    var told = [3]u64{ 0, 0, 0 };
    for ([_]*Slot{ s, t }) |x| {
        const gen = &x.legacy_gen.?;
        for (&told, [3]u64{ gen.dspark_copy_accepted, gen.dspark_copy_drafted, gen.dspark_accepted_tokens - gen.dspark_copy_accepted }) |*sum, v| sum.* += v;
    }
    try testing.expectEqual(told, [3]u64{ reader.kept(.copy), reader.offered(.copy), reader.kept(.drafter) });
    try reader.expectAllTold();
    // Whoever had no copy read one row a round.
    try testing.expectEqualSlices(@TypeOf(rows[0]), drafted[2..], rows[2..]);
    // Nor does a drafted round say anything about the drafter when one of its blocks is a copy.
    c.tab = .{};
    c.prices.ms[2] = 3.6e6;
    try testing.expectEqualStrings("c", try watched(&p, 1));
    try testing.expectEqual(0, c.tab.won);
}

// Bar: a worker that goes on from its own pick, not from rank 0's, is noticed at the first step.
test "plugin native drafter: a pair whose ranks go on from unlike picks ends its group" {
    var p: Ranks = undefined;
    try p.open(&@as([2]Ranks.Load, @splat(.{ .drafter = &plain_drafter })));
    defer p.close();
    p.strays = 1;
    _ = try p.start(false, .{ .temperature = 0.9, .seed = 11 });
    for (0..3) |_| runDecodeTick(&p.sch, p.sch.decoding.items) catch break;
    try testing.expectEqual(@as(?anyerror, error.DistPeerDiverged), p.loop.ended[1]);
}

// Bar: a second request joins one that runs the model's own plain steps: both share the group's steps and the first goes
// back to its own, word for word; one whose last pick was its stop ends there instead of saying it.
test "plugin native drafter: a request on the model's own plain steps joins a group and leaves it" {
    var o: Off = .{};
    try o.open();
    defer o.b.close();
    var want: [12]u32 = undefined;
    try decode(&o.b.xfm, false, false, want.len, &.{}, &want);
    o.b.xfm.plugin.?.table = &plain_rounds_table;
    const at = try Off.stopAt(&want);
    for ([_]bool{ false, true }) |stops| {
        const eos: []const u32 = if (stops) want[at..][0..1] else &.{};
        const s = try o.start(.{ .temperature = 0 }, 0, eos);
        defer s.deinit();
        for (0..at) |_| try o.tick(&.{s});
        const gen = &s.legacy_gen.?;
        try testing.expect(gen.heldPlain() and plain_step.serves(gen));
        // A reply sampled once its thinking ends, under a grammar or for a draft model that reads the trunk's layers is not
        // the model's to pick.
        gen.answer_temperature = 0.6;
        gen.sampling.think_bound = @ptrFromInt(8);
        gen.sampling.thinking_temperature = 0;
        try testing.expect(!plain_step.serves(gen));
        gen.answer_temperature = 0;
        gen.sampling.think_bound = null;
        gen.sampling.thinking_temperature = null;
        gen.sampling.constraint = @ptrFromInt(8);
        try testing.expect(!plain_step.serves(gen));
        gen.sampling.constraint = null;
        var taps: CaptureLayers = .{ .ids = &.{}, .out = &.{} };
        gen.ctx.capture_layers = &taps;
        try testing.expect(!plain_step.serves(gen));
        gen.ctx.capture_layers = null;
        const t = try o.start(.{ .temperature = 0 }, 0, eos);
        defer t.deinit();
        const alone = plain_rounds_run;
        for (0..3) |_| if (s.state == .decoding) try o.tick(&.{ s, t });
        try testing.expectEqual(alone, plain_rounds_run);
        try testing.expectEqual(!stops, s.state == .decoding);
        for ([_]*Slot{ s, t }) |x| while (x.state == .decoding) try o.tick(&.{x});
        for ([_]*Slot{ s, t }) |x| try testing.expectEqualSlices(u32, want[0..if (stops) at else want.len], x.legacy_gen.?.generated_ids.items);
        if (!stops) try testing.expect(plain_rounds_run > alone);
    }
}

test "boundary admission: a tensor pair reads a guest between passes and both replies match their solo words" {
    const Guest = struct {
        pair: *Ranks,
        result: ?anyerror!void = null,
        words: [8]u32 = undefined,

        fn read(ctx: *anyopaque) void {
            const g: *@This() = @ptrCast(@alignCast(ctx));
            if (g.result == null) g.result = g.pair.alone(false, .{ .temperature = 0 }, &g.words);
        }
    };
    var p: Ranks = undefined;
    try p.open(&.{ .{}, .{} });
    defer p.close();
    const greedy: SamplingParams = .{ .temperature = 0 };
    var brief: [8]u32 = undefined;
    try p.alone(false, greedy, &brief);
    var long: [8]u32 = undefined;
    const ids = [_]u32{ 8, 3, 5, 6, 9, 15, 7, 11, 6, 8, 13, 9, 7, 3, 11, 4, 17 };
    for ([_]bool{ false, true }) |host| {
        var guest: Guest = .{ .pair = &p };
        const outer = try p.startPrompt(&ids, false, greedy, .{
            .decode_share_width_cap = 4,
            .adaptive_chunk_width = true,
            .interleave_hook = if (host) .{ .ctx = &guest, .call = Guest.read } else null,
        });
        if (host) {
            try (guest.result orelse return error.NoBoundary);
            try testing.expectEqualSlices(u32, &brief, &guest.words);
        }
        for (0..long.len) |_| try p.tick();
        const got = outer.legacy_gen.?.generated_ids.items;
        if (host) try testing.expectEqualSlices(u32, &long, got) else @memcpy(&long, got);
        try p.end(outer);
    }
}

// Bar: on a pair both ranks run a drafts-off request's plain steps as rounds, and share a group's steps while another
// request is there: the same words as on the serial path.
test "plugin native drafter: a pair runs a drafts-off request's plain steps on both ranks" {
    var want: [20]u32 = undefined;
    for ([_]SamplingParams{ .{ .temperature = 0 }, .{ .temperature = 0.9, .top_k = 40, .top_p = 0.95, .seed = 11 } }) |ask| for ([_]*const abi.NativeDrafter{ &group_drafter, &plain_drafter }) |nd| {
        sampled_run = 0;
        var p: Ranks = undefined;
        try p.open(&@as([2]Ranks.Load, @splat(.{ .drafter = nd })));
        defer p.close();
        const own = nd == &plain_drafter;
        if (!own) try p.alone(false, ask, &want);
        const s = try p.start(false, ask);
        for (0..5) |_| try p.tick();
        const t = try p.start(false, ask);
        for (0..5) |_| try p.tick();
        try p.end(t);
        for (0..5) |_| try p.tick();
        const got = s.legacy_gen.?.generated_ids.items;
        try testing.expectEqualSlices(u32, want[0..got.len], got);
        try testing.expectEqual(own, p.count(.step) > 0);
        try testing.expect(p.count(.batched) > 0);
        try testing.expectEqual(if (own and ask.temperature > 0) p.size * p.count(.step) else 0, sampled_run);
        try p.end(s);
    };
}

// Bar: on two ranks and on four, one request and several draft on every rank through each pair of hooks, and every
// request decodes what it decodes alone, a greedy one the plain stream, while others join and end beside it. Without
// group hooks the requests share plain batched steps instead. A recurrent model's rounds start where its caches end.
test "plugin native drafter: every rank of a tensor group drafts for one request and for several" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    // Sampled from the likeliest token alone: the plain stream, whatever draws it.
    const likeliest: SamplingParams = .{ .temperature = 1, .top_p = 1e-6, .seed = 5 };
    const Draws = enum { likeliest, unlike, alike };
    for ([_]struct { size: usize = 4, drafter: *const abi.NativeDrafter = &group_drafter, declines: bool = false, recurrent: bool = false, draws: Draws = .likeliest }{
        .{ .recurrent = true },
        .{ .declines = true },
        .{ .drafter = &single_drafter },
        .{ .size = 2, .drafter = &split_drafter, .recurrent = true, .draws = .unlike },
        .{ .drafter = &split_drafter, .draws = .alike },
    }) |c| {
        var p: Ranks = undefined;
        try p.open(@as([4]Ranks.Load, @splat(.{ .drafter = c.drafter }))[0..c.size]);
        defer p.close();
        p.declines = c.declines;
        var want: [24]u32 = undefined;
        try p.alone(false, .{ .temperature = 0 }, &want);
        // Past these the drafter has nothing to offer, and a round is one row.
        oracle = .{ .want = want[0..5], .prompt_len = Ranks.prompt.len };
        if (c.recurrent) for (p.b[0..p.size]) |*b| {
            b.xfm.plugin.?.positions = .gdn;
        };
        var asks: [4]SamplingParams = .{ .{ .temperature = 0.7, .top_p = 0.9, .seed = 11 }, .{ .temperature = 1.3, .top_p = 0.6, .seed = 12 }, .{ .temperature = 1, .top_k = 9, .seed = 13 }, .{ .temperature = 0 } };
        if (c.draws != .unlike) for (asks[0..3], 11..) |*x, seed| {
            x.* = if (c.draws == .alike) asks[0] else likeliest;
            x.seed = seed;
        };
        var alone: [asks.len][24]u32 = undefined;
        for (asks, &alone, 0..) |ask, *ids, k| {
            try p.alone(true, ask, ids);
            if (k == 3 or c.draws == .likeliest) try testing.expectEqualSlices(u32, &want, ids);
        }
        // The third joins after two rounds, the first ends after four.
        var s: [asks.len]?*Slot = @splat(null);
        for (0..8) |t| {
            for (asks, &s, 0..) |ask, *x, k| if (t == @as(usize, if (k == 2) 2 else 0)) {
                x.* = try p.start(true, ask);
            };
            try p.tick();
            for (&s, &alone, 0..) |*slot, *ids, k| if (slot.*) |x| if (t == @as(usize, if (k == 0) 3 else 7)) {
                const got = x.legacy_gen.?.generated_ids.items;
                try testing.expectEqualSlices(u32, ids[0..got.len], got);
                if (c.drafter != &single_drafter) try testing.expect(x.legacy_gen.?.dspark_group_rounds > 3);
                try p.end(x);
                slot.* = null;
            };
        }
        try testing.expectEqual(c.drafter == &single_drafter, p.count(.batched) > 0);
        if (c.declines) {
            // An accept that gives up reads none of a verify's rows: the finish still meets no open collective.
            const x = &p.b[0].xfm;
            var ctxs: [2]*ForwardCtx = undefined;
            for (&ctxs) |*ctx| ctx.* = &(try p.start(true, likeliest)).legacy_gen.?.ctx;
            var vs: [2]driver.Verified = undefined;
            try driver.nativeVerifyGroup(x, &ctxs, &.{ want[0], want[0] }, &.{ .{ .cap = 3 }, .{ .cap = 3 } }, &vs);
            for (vs) |v| v.free();
            try driver.nativeFinishGroup(x, &ctxs, &.{ 0, 0 });
            (try driver.nativeVerify(x, ctxs[0], want[0], .{ .cap = 1 })).free();
            _ = try driver.nativeFinish(x, ctxs[0], 0);
            for (ctxs) |ctx| try p.expectInStep(ctx);
        }
    }
}

// Bar: a model that draws its sampled requests' rounds by the host's numbers (`Forward.draw`) says what the host's accept says, on every rank,
// alone and in a group that a request joins and another leaves, without a seed's help from the round; a refused one gives its numbers back.
test "plugin native drafter: a model's own draws of sampled rounds are the host's, word for word" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    const n = 20;
    const asks = [_]SamplingParams{ .{ .temperature = 0.7, .top_p = 0.9, .seed = 11 }, .{ .temperature = 1.3, .min_p = 0.02, .seed = 12 }, .{ .temperature = 1, .top_k = 9, .seed = 13 }, .{ .temperature = 0 } };
    const Way = enum { split, drawn, declined, wrong, own_mask };
    var said: [@typeInfo(Way).@"enum".field_names.len][asks.len][2][n]u32 = undefined;
    for (std.enums.values(Way), &said) |way, *words| {
        var p: Ranks = undefined;
        try p.open(@as([2]Ranks.Load, @splat(.{ .drafter = if (way == .split) &undrawn_drafter else &drawn_drafter }))[0..2]);
        defer p.close();
        p.declines = way == .declined;
        wrong_draw = way == .wrong;
        defer wrong_draw = false;
        drawn_run = 0;
        var want: [n]u32 = undefined;
        try p.alone(false, .{ .temperature = 0 }, &want);
        // Past these a round is one row.
        oracle = .{ .want = want[0..9], .prompt_len = Ranks.prompt.len };
        for (asks, words) |ask, *ids| try p.alone(true, ask, &ids[0]);
        // The load's mask once more, as a request's own.
        var mask: [256]bool = @splat(false);
        mask[Ranks.masked] = true;
        const own = mlx.mlx_array_new_data(&mask, &.{mask.len}, 1, .bool_);
        defer _ = mlx.mlx_array_free(own);
        // The third joins after two rounds.
        var s: [asks.len]*Slot = undefined;
        for (asks, &s, 0..) |ask, *x, k| if (k != 2) {
            x.* = try p.start(true, ask);
            // A request with a mask of its own is not the model's to draw.
            if (way == .own_mask) x.*.legacy_gen.?.sampling.suppress_mask = own;
        };
        for (0..2) |_| try p.tick();
        s[2] = try p.start(true, asks[2]);
        while (for (s) |x| {
            if (x.legacy_gen.?.generated_ids.items.len < n) break true;
        } else false) try p.tick();
        for (s, words) |x, *ids| @memcpy(&ids[1], x.legacy_gen.?.generated_ids.items[0..n]);
        try testing.expectEqual(way == .drawn or way == .wrong or way == .own_mask, drawn_run > 0);
        if (way == .own_mask) {
            const before = drawn_run;
            for (0..3) |_| try p.tick();
            try testing.expectEqual(before, drawn_run);
        }
    }
    for ([_]Way{ .drawn, .declined, .own_mask }) |way| for (said[@backingInt(way)], said[@backingInt(Way.split)]) |got, want| for (got, want) |x, y| try testing.expectEqualSlices(u32, &y, &x);
    var unlike: usize = 0;
    for (said[@backingInt(Way.wrong)][0..3], said[@backingInt(Way.split)][0..3]) |got, want| unlike += @intFromBool(!std.mem.eql(u32, &got[0], &want[0]));
    try testing.expectEqual(3, unlike);
}

// Bar: the request that is left when its company ends weighs its rounds as a lone one again, from its next tick on.
test "plugin native drafter: lone rule: a request whose company has left weighs its rounds alone" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var p: Ranks = undefined;
    try p.open(&@as([2]Ranks.Load, @splat(.{})));
    defer p.close();
    const s = try p.start(true, .{ .temperature = 0 });
    const t = try p.start(true, .{ .temperature = 0 });
    const ctl = &s.legacy_gen.?.dspark_pol.?.rounds.?;
    for (0..2) |_| try p.tick();
    try testing.expect(ctl.shared);
    try p.end(t);
    try p.tick();
    try testing.expect(!ctl.shared);
}

// Bar: a split sampled round, whose drafter cuts nothing, gets narrower for a lone request whose drafts keep missing.
test "plugin native drafter: lone rule: the counts size a drawn block that no drafter cuts" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    var want: [48]u32 = undefined;
    try decode(&b.xfm, false, false, want.len, &.{}, &want);
    oracle = .{ .want = &want, .prompt_len = 6 };
    defer oracle = .{};
    b.xfm.plugin.?.table = &uncut_table;
    b.xfm.plugin.?.ladder = cheapLadder();
    b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
    b.xfm.config.plugin.?.parsed.spec.native_block = 4;
    caps_seen = 0;
    var got: [40]u32 = undefined;
    _ = try decodeRounds(&b.xfm, .{ .temperature = 1.5, .seed = 3 }, &got);
    const caps = caps_asked[0..@min(caps_seen, 8)];
    errdefer std.debug.print("asked for {any}\n", .{caps});
    try testing.expectEqual(3, caps[0]);
    try testing.expect(std.mem.indexOfScalar(u32, caps, 1) != null);
}

/// `watched` for rounds the tab is made to choose: `d` drafts, `p` the plain step of all. After each the model has read what the
/// request has said, but for the tail it owes: from there the end of an answer is kept (`commitModuleDecodeEnd`).
fn driven(p: *Ranks, script: []const u8) !void {
    const c = &p.b[0].xfm.plugin.?.company;
    const n = p.sch.decoding.items.len;
    for (script, 0..) |what, at| {
        errdefer std.debug.print("round {d} of {s}: {s}\n", .{ at, script, rounds_seen[0..1] });
        c.prices.seen[n] = 4;
        c.prices.ms[n] = if (what == 'd') 3.6e6 else 1e-3;
        c.tab = if (what == 'd') .{} else .{ .won = -2, .pay = 1.0 / 48.0, .resting = true };
        try testing.expectEqualStrings(&.{what}, try watched(p, 1));
        for (p.sch.decoding.items) |s| try expectReadWhatItSaid(&s.legacy_gen.?);
    }
}

fn expectReadWhatItSaid(gen: *const Generator) !void {
    try testing.expectEqual(Ranks.prompt.len + gen.generated_ids.items.len - gen.unforwarded_tail + gen.forwarded_stop_len, gen.ctx.moe_seq_offset.*);
}

// Bar: where rounds the model draws itself take turns with its plain step of all, one request joins and one leaves, each says the
// words of the host's own accept on every rank, also when the model refuses every drawn round.
test "plugin native drafter: a model's own draws and its plain step of a group take turns, word for word" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    const asks = [_]SamplingParams{ .{ .temperature = 0 }, .{ .temperature = 0.7, .top_p = 0.9, .seed = 11 }, .{ .temperature = 1.3, .min_p = 0.02, .seed = 12 } };
    const Way = enum { split, drawn, refused, wrong };
    var said: [@typeInfo(Way).@"enum".field_names.len][asks.len][64]u32 = @splat(@splat(@splat(0)));
    for (std.enums.values(Way), &said) |way, *words| {
        var p: Ranks = undefined;
        try p.open(&@as([2]Ranks.Load, @splat(.{ .drafter = if (way == .split) &both_undrawn_drafter else &both_drafter })));
        defer p.close();
        p.splits = way == .refused;
        wrong_draw = way == .wrong;
        defer wrong_draw = false;
        var want: [48]u32 = undefined;
        try p.alone(false, asks[0], &want);
        // Past these a round is one row.
        oracle = .{ .want = want[0..9], .prompt_len = Ranks.prompt.len };
        drawn_run = 0;
        var s: [asks.len]*Slot = undefined;
        for (asks[0..2], s[0..2]) |ask, *x| x.* = try p.start(true, ask);
        try driven(&p, "dpdpp");
        s[2] = try p.start(true, asks[2]);
        try driven(&p, "dppdp");
        const first = s[0].legacy_gen.?.generated_ids.items;
        try testing.expectEqualSlices(u32, want[0..first.len], first);
        try p.end(s[0]);
        try driven(&p, "pdpdd");
        for (s[1..], words[1..]) |x, *ids| {
            const got = x.legacy_gen.?.generated_ids.items;
            @memcpy(ids[0..got.len], got);
        }
        try testing.expectEqual(way == .drawn or way == .wrong, drawn_run > 0);
    }
    for ([_]Way{ .drawn, .refused }) |way| for (said[@backingInt(way)], said[@backingInt(Way.split)]) |got, want| try testing.expectEqualSlices(u32, &want, &got);
    for (said[@backingInt(Way.wrong)][1..], said[@backingInt(Way.split)][1..]) |got, want| try testing.expect(!std.mem.eql(u32, &got, &want));
}

// Bar: an answer that ends in a round the model draws, in a plain step of all, or in its own step alone leaves the model where the
// answer ended or on its stop token, on every rank: only there is its end kept.
test "plugin native drafter: a model of its own draws and plain steps stands at the end of an answer" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    const likeliest: SamplingParams = .{ .temperature = 1, .top_p = 1e-6, .seed = 5 };
    defer keeps_stop = false;
    for ([_][]const u8{ "d", "p", "", "d" }, 0..) |how, k| {
        keeps_stop = k == 3;
        var p: Ranks = undefined;
        try p.open(&@as([2]Ranks.Load, @splat(.{ .drafter = &both_drafter })));
        defer p.close();
        var want: [24]u32 = undefined;
        try p.alone(false, .{ .temperature = 0 }, &want);
        oracle = .{ .want = &want, .prompt_len = Ranks.prompt.len };
        const at = for (want[6..], 6..) |id, i| {
            if (std.mem.indexOfScalar(u32, want[0..i], id) == null) break i;
        } else return error.NoStop;
        p.stops = want[at..][0..1];
        const s = try p.start(how.len > 0, likeliest);
        if (how.len > 0) _ = try p.start(true, likeliest);
        // The answer's end is looked at here, before a finish lets the model's state go.
        for (p.sch.decoding.items) |x| @memset(x.eos_token_ids, Ranks.masked);
        const gen = &s.legacy_gen.?;
        // The first round behind a join asks the drafter; at most four tokens.
        if (how.len > 0) try driven(&p, "d");
        for (0..want.len) |_| {
            if (try gen.checkStop()) break;
            if (how.len > 0) try driven(&p, how) else try p.tick();
        }
        try testing.expectEqual(!keeps_stop, std.mem.eql(u32, want[0..at], gen.generated_ids.items));
        if (keeps_stop) continue;
        try testing.expect(gen.forwarded_stop_len < gen.forwarded_stop.len);
        try expectReadWhatItSaid(gen);
        try p.expectInStep(&gen.ctx);
    }
}

// Bar: a request with a word mask of its own (`suppress_cjk`) says in drafted rounds what it says without drafts, greedy or sampled, alone or beside
// another, whichever rounds its drafter has. The other one keeps its words, and alone the rounds its model runs whole.
test "plugin native drafter: a request keeps a word mask of its own in every drafted round" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    // The second draws from the likeliest word alone.
    const ways = [_]SamplingParams{ .{ .temperature = 0 }, .{ .temperature = 1, .top_p = 1e-6, .seed = 5 } };
    var wrong: usize = 0;
    for ([_]*const abi.ModelTable{ &drafting_table, &sampled_table, &split_table, &grouped_table, &drawn_here_table }, [_][]const u8{ "step", "verify", "verify_group", "step_group", "sampled_rounds" }) |table, name| {
        var o: Off = .{ .max_tokens = 64 };
        try o.open();
        defer o.b.close();
        const x = &o.b.xfm;
        var said: [12]u32 = undefined;
        try decode(x, false, false, said.len, &.{}, &said);
        var mask: [256]bool = @splat(false);
        mask[Ranks.masked] = true;
        x.suppress_mask = mlx.mlx_array_new_data(&mask, &.{mask.len}, 1, .bool_);
        for ([_]usize{ 2, 3, 5 }) |i| mask[said[i]] = true;
        x.suppress_mask_cjk = mlx.mlx_array_new_data(&mask, &.{mask.len}, 1, .bool_);
        const n = 10;
        var own_ask = ways[0];
        own_ask.suppress_cjk = true;
        var want: [n]u32 = undefined;
        {
            const s = try o.start(own_ask, 0, &.{});
            defer s.deinit();
            while (s.legacy_gen.?.generated_ids.items.len < n) try o.tick(&.{s});
            @memcpy(&want, s.legacy_gen.?.generated_ids.items[0..n]);
        }
        for (want) |id| try testing.expect(!mask[id]);
        // The drafts are the words of a request without the mask.
        oracle = .{ .want = &said, .prompt_len = Off.prompt.len };
        defer oracle = .{};
        open_verify = .{ .drafts = 3 };
        o.drafts = true;
        const p = &x.plugin.?;
        p.*.table = table;
        // Every tick is a round, never the plain pipeline.
        p.*.ladder = .{ .plain = 1000, .copies = @splat(std.math.inf(f32)), .drafts = @splat(1), .block = 7 };
        x.config.plugin.?.parsed.spec.native_block = 4;
        const whole = table.spec.?.native_drafter.?.step_group != null;
        for (ways, 0..) |own_way, i| for ([_]?SamplingParams{ null, ways[0], ways[1] }, 0..) |other, j| {
            own_ask = own_way;
            own_ask.suppress_cjk = true;
            var s: [2]*Slot = undefined;
            var live: usize = 0;
            defer for (s[0..live]) |y| y.deinit();
            for ([_]?SamplingParams{ own_ask, other }) |ask| if (ask) |sp| {
                s[live] = try o.start(sp, 0, &.{});
                live += 1;
            };
            whole_rounds = 0;
            while (for (s[0..live]) |y| {
                if (y.legacy_gen.?.generated_ids.items.len < n) break true;
            } else false) try o.tick(s[0..live]);
            const got = s[0].legacy_gen.?.generated_ids.items[0..n];
            // A drafter that cannot hand its verify back leaves the request without drafts.
            const drafted = s[0].legacy_gen.?.dspark_enabled;
            if (drafted != (table != &drafting_table) or whole_rounds != 0 or !std.mem.eql(u32, &want, got)) {
                wrong += 1;
                std.debug.print("{s}, way {d}, beside {d}: drafts {}, {d} whole rounds, said {any} for {any}\n", .{ name, i, j, drafted, whole_rounds, got, want });
            }
            if (live == 2) {
                try testing.expectEqualSlices(u32, said[0..n], s[1].legacy_gen.?.generated_ids.items[0..n]);
                // Its company gone, the other one's rounds are the model's again.
                if (s[1].legacy_gen.?.dspark_enabled) {
                    whole_rounds = 0;
                    for (0..2) |_| try o.tick(s[1..2]);
                    try testing.expectEqual(whole, whole_rounds > 0);
                }
            }
        };
    }
    try testing.expectEqual(0, wrong);
}

// Bar: a group round evaluates once for all its sampled requests, with drafts or without, and each draws what its seed
// draws alone, while others join, end or pick greedily beside it.
test "plugin native drafter: a group round evaluates its sampled requests once and keeps each one's draws" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    // Past these the drafter has nothing to offer, and a round is one row.
    var want: [8]u32 = undefined;
    try groupModel(&b, &want);
    defer oracle = .{};
    b.xfm.plugin.?.table = &split_table;
    // A request alone runs the drafter's rounds too, never the plain pipeline.
    b.xfm.plugin.?.ladder = .{ .plain = 1000, .copies = @splat(std.math.inf(f32)), .drafts = @splat(1), .block = 7 };
    b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
    b.xfm.config.plugin.?.parsed.spec.native_block = 4;
    trunk = .{ .x = &b.xfm };
    open_verify = .{ .drafts = 3 };
    var model: LoadedModel = undefined;
    model.engine = null;
    model.prefix_cache = null;
    model.mtp = null;
    model.transformer = &b.xfm;
    model.config = &b.xfm.config;
    var sch: Scheduler = undefined;
    sch.io = std.Io.Threaded.global_single_threaded.io();
    sch.allocator = testing.allocator;
    sch.metrics = null;
    sch.force_batched = false;
    sch.no_batched_decode = false;
    sch.decode_tick = null;
    sch.inflight_generated_tokens = .init(0);
    const Run = struct {
        fn start(m: *LoadedModel, sampling: SamplingParams) !*Slot {
            const io = std.Io.Threaded.global_single_threaded.io();
            const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };
            const s = try Slot.init(testing.allocator, io, m.config.?, .{ .model = m, .prompt_ids = &prompt, .sampling = sampling, .eos_token_ids = &.{}, .max_tokens = 64, .enable_mtp = true }, .dense);
            errdefer s.deinit();
            var tok: Tokenizer = undefined; // never read by the Generator
            s.legacy_gen = try Generator.initWithOptions(io, testing.allocator, m.transformer.?, &tok, &prompt, 64, sampling, &.{}, .{ .mtp_enabled = true, .ctx = s.ctx });
            s.state = .decoding;
            return s;
        }
    };
    for ([_]bool{ false, true }) |alike| {
        var asks = [_]SamplingParams{
            .{ .temperature = 0.7, .top_p = 0.9, .seed = 11 },
            .{ .temperature = 1.3, .top_p = 0.6, .seed = 12 },
            .{ .temperature = 1, .top_k = 9, .seed = 13 },
            .{ .temperature = 0 },
        };
        if (alike) for (asks[1..3], 12..) |*x, seed| {
            x.* = asks[0];
            x.seed = seed;
        };
        var alone: [asks.len][32]u32 = undefined;
        for (asks, &alone) |ask, *ids| {
            const x = try Run.start(&model, ask);
            defer x.deinit();
            var one = [_]*Slot{x};
            while (x.legacy_gen.?.generated_ids.items.len < ids.len) try runDecodeTick(&sch, &one);
            @memcpy(ids, x.legacy_gen.?.generated_ids.items[0..ids.len]);
        }
        // The third joins after three rounds, the first ends after six.
        var s: [asks.len]*Slot = undefined;
        for (asks, &s) |ask, *x| x.* = try Run.start(&model, ask);
        defer for (s) |x| x.deinit();
        for (0..12) |t| {
            var active: [asks.len]*Slot = undefined;
            var n: usize = 0;
            for (s, 0..) |x, k| if ((k != 2 or t >= 3) and (k != 0 or t < 6)) {
                active[n] = x;
                n += 1;
            };
            const before = dspark.verdict_evals;
            try runDecodeTick(&sch, active[0..n]);
            try testing.expectEqual(1, dspark.verdict_evals - before);
        }
        for (s, &alone, [_]u64{ 6, 12, 9, 12 }) |x, *ids, ran| {
            const got = x.legacy_gen.?.generated_ids.items;
            try testing.expectEqualSlices(u32, ids[0..got.len], got);
            try testing.expectEqual(ran, x.legacy_gen.?.dspark_group_rounds);
        }
    }
}

// Bar: one worker of three whose load does not draft, or drafts otherwise, leaves the whole group on plain decode.
test "plugin native drafter: a tensor group whose ranks do not draft alike decodes plain" {
    for ([_]Ranks.Load{ .{ .stages = 0 }, .{ .stages = 2 }, .{ .block = 5 }, .{ .drafter = &single_drafter }, .{ .drafter = &split_drafter }, .{ .drafter = &narrow_drafter }, .{ .drafter = &plain_group_drafter }, .{ .drafter = &drawn_drafter }, .{} }, 0..) |other, k| {
        var p: Ranks = undefined;
        try p.open(&.{ .{}, .{}, other, .{} });
        defer p.close();
        try testing.expectEqual(k == 8, driver.nativeDrafter(&p.b[0].xfm) != null);
    }
}

// Bar: a round that fails on rank zero, ends otherwise on a worker, or cannot reach one ends the group: rank zero sends
// no worker a further step, which it would pair with the wrong collectives.
test "plugin native drafter: a tensor group whose ranks part in a round takes no further step" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    const Case = struct { requests: usize = 2, declines: bool = false, sampled: bool = false, fails: ?Kind = null, lost: ?i32 = null, strays: bool = false, ahead: bool = false };
    for ([_]Case{
        .{ .fails = .step_group },
        .{ .declines = true, .fails = .verify_group },
        .{ .declines = true, .fails = .finish_group },
        .{ .declines = true, .requests = 1, .fails = .step },
        .{ .declines = true, .requests = 1, .sampled = true, .fails = .verify },
        .{ .declines = true, .requests = 1, .sampled = true, .fails = .finish },
        .{ .lost = distributed.OP_PLUGIN_TP_DRAFT },
        .{ .lost = distributed.OP_PLUGIN_TP_COMMIT },
        .{ .declines = true, .lost = distributed.OP_PLUGIN_TP_COMMIT },
        .{ .strays = true },
        .{ .ahead = true },
    }) |c| {
        var p: Ranks = undefined;
        try p.open(&@as([4]Ranks.Load, @splat(.{})));
        defer p.close();
        p.declines = c.declines;
        var want: [24]u32 = undefined;
        try p.alone(false, .{ .temperature = 0 }, &want);
        oracle = .{ .want = &want, .prompt_len = Ranks.prompt.len };
        for (0..c.requests) |_| _ = try p.start(true, .{ .temperature = if (c.sampled) 1 else 0, .top_p = 1e-6, .seed = 5 });
        const live = p.sch.decoding.items;
        p.fails = c.fails;
        if (c.lost) |op| p.loop.lost = .{ .rank = 2, .op = op };
        if (c.strays) p.strays = 2;
        if (c.ahead) p.loop.workers[2].states.getPtr(live[1].legacy_gen.?.ctx.plugin_slot).?.pos += 1;
        // A worker that stops by itself tells rank zero nothing: the next round fails there.
        const alone = c.strays or c.ahead;
        if (runDecodeTick(&p.sch, live)) |_| try testing.expect(alone) else |_| try testing.expect(!alone or c.ahead);
        if (alone) {
            try testing.expectEqual(@as(?anyerror, error.DistPeerDiverged), p.loop.ended[2]);
            continue;
        }
        try testing.expect(p.peer.failed and !p.peer.ready);
        const sent = p.calls[1].items.len;
        try testing.expectError(error.DistWorkerLoadFailed, runDecodeTick(&p.sch, live));
        try testing.expectEqual(sent, p.calls[1].items.len);
    }
}

// Bar: a worker stops on a round for no request, for too many or with a cut body, on another step while a
// verify is open, and on a count its verify did not reach though the digest agrees. A round that carries what no worker
// is told about is not sent at all.
test "plugin native drafter: a tensor group's worker refuses a malformed round and a message out of turn" {
    const op = distributed.OP_PLUGIN_TP_DRAFT;
    const whole = @backingInt(distributed.DraftKind.group);
    var p: Ranks = undefined;
    try p.open(&@as([2]Ranks.Load, @splat(.{})));
    defer p.close();
    const ctx = &(try p.start(true, .{ .temperature = 0 })).legacy_gen.?.ctx;
    const x = &p.b[0].xfm;
    const f: abi.Forward = .{ .mode = .verify, .rows = 1, .tokens = .of(&.{9}), .slots = .of((&ctx.plugin_slot)[0..1]), .positions = .of(&.{Ranks.prompt.len}), .glp = true };
    try testing.expectError(error.PluginForwardUnsupported, distributed.broadcastPluginTpDraft(&p.peer, .group, &.{f}));
    try testing.expect(p.peer.ready);
    const calls = p.calls[1].items.len;
    for ([_][8]i32{ .{ op, 0, 1, whole, 0, 0, 0, 0 }, .{ op, driver.max_native_group + 1, 1, whole, 0, 0, 0, 0 }, .{ op, 1, 1, whole, 0, 0, 0, 0 } }) |m| {
        try distributed.sendPluginStep(p.peer.split_link, m, &.{7}, .{});
        try testing.expectEqual(@as(?anyerror, error.DistBadMessage), p.loop.ended[1]);
        p.loop.ended[1] = null;
    }
    try testing.expectEqual(calls, p.calls[1].items.len);
    oracle = .{ .want = &@as([8]u32, @splat(9)), .prompt_len = Ranks.prompt.len };
    (try driver.nativeVerify(x, ctx, 9, .{ .cap = 3 })).free();
    try distributed.broadcastPluginTpFinish(&p.peer, &.{p.peer.open_rounds[0].n});
    try testing.expectEqual(@as(?anyerror, error.DistPeerDiverged), p.loop.ended[1]);
    p.loop.ended[1] = null;
    distributed.broadcastPluginTpFree(&p.peer, ctx.plugin_slot);
    try testing.expectEqual(@as(?anyerror, error.DistPeerDiverged), p.loop.ended[1]);
    try testing.expectEqual(calls + 1, p.calls[1].items.len);
}

// Bar: an ablated request's prompt, whole rounds and verifies run under rank zero's own table on every worker, byte for
// byte (`note`), beside plain requests that draft as a group. No group round takes an ablated one, on any rank.
test "plugin native drafter: a tensor group ablates a request's rounds alike on every rank" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    for ([_]bool{ false, true }) |declines| {
        var p: Ranks = undefined;
        try p.open(&@as([2]Ranks.Load, @splat(.{})));
        defer p.close();
        p.declines = declines;
        const rows = try p.ablates(4);
        defer testing.allocator.free(rows);
        const half = rows.len / 2;
        var want: [24]u32 = undefined;
        try p.alone(false, .{ .temperature = 0 }, &want);
        oracle = .{ .want = &want, .prompt_len = Ranks.prompt.len };
        var s: [4]*Slot = undefined;
        p.ablation = .{ .direction = rows[0..half], .read = rows[half..], .rows = 2, .sites = abi.ablation_site_attn, .strength = 0.5, .key = 7 };
        s[0] = try p.start(true, .{ .temperature = 0 });
        p.ablation = .{ .direction = rows[0 .. half / 2], .strength = 1, .key = 9, .prefix = .shared };
        s[1] = try p.start(true, .{ .temperature = 1, .top_p = 1e-6, .seed = 5 });
        p.ablation = null;
        for (s[2..]) |*x| x.* = try p.start(true, .{ .temperature = 0 });
        try testing.expect(p.countAblated(.forward) > 0);
        for (0..3) |_| try p.tick();
        // The greedy one takes `step`, the sampled one a round of one, split where the drafter declines it.
        try testing.expectEqual(3, p.countAblated(.step));
        try testing.expectEqual(3, p.countAblated(.step_group));
        try testing.expectEqual(@as(usize, if (declines) 3 else 0), p.countAblated(.verify));
        try testing.expectEqual(3 + 3, p.count(.step_group));
        try testing.expectEqual(@as(usize, if (declines) 3 else 0), p.count(.verify_group));

        const x = &p.b[0].xfm;
        const mixed = [_]*ForwardCtx{ &s[0].legacy_gen.?.ctx, &s[2].legacy_gen.?.ctx };
        const asks: [2]driver.RoundAsk = @splat(.{ .cap = 3 });
        const calls = p.calls[1].items.len;
        var whole: [2]abi.Round = undefined;
        var open: [2]driver.Verified = undefined;
        try testing.expectError(error.PluginForwardUnsupported, driver.nativeStepGroup(x, &mixed, &.{ 1, 1 }, &asks, &whole));
        try testing.expectError(error.PluginForwardUnsupported, driver.nativeVerifyGroup(x, &mixed, &.{ 1, 1 }, &asks, &open));
        try testing.expect(p.peer.ready and p.calls[1].items.len == calls);
        for (s) |y| {
            const got = y.legacy_gen.?.generated_ids.items;
            try testing.expectEqualSlices(u32, want[0..got.len], got);
            try p.end(y);
        }
    }
}

// Bar: an ablated request that comes while a verify is open ends the group, as any message out of turn does.
test "plugin native drafter: a tensor group's worker takes no ablation between a verify and its finish" {
    var p: Ranks = undefined;
    try p.open(&@as([2]Ranks.Load, @splat(.{})));
    defer p.close();
    const rows = try p.ablates(1);
    defer testing.allocator.free(rows);
    oracle = .{ .want = &@as([8]u32, @splat(9)), .prompt_len = Ranks.prompt.len };
    const s = try p.start(true, .{ .temperature = 0 });
    const x = &p.b[0].xfm;
    (try driver.nativeVerify(x, &s.legacy_gen.?.ctx, 9, .{ .cap = 3 })).free();
    var other = s.ctx;
    other.plugin_slot = 0;
    other.ablation = .{ .direction = rows, .strength = 1, .key = 9 };
    const id = settle.slotId(x.plugin.?, &other);
    try testing.expectEqual(@as(?anyerror, error.DistPeerDiverged), p.loop.ended[1]);
    try testing.expect(!p.loop.workers[1].states.contains(id));
}

fn asManyAsAsked(_: *anyopaque) callconv(.c) u32 {
    return plain_width;
}
var plain_width: u32 = 0;
const many_group_table = groupTable(&asManyAsAsked, @sizeOf(abi.NativeDrafter));

// Bar: a plain step of a group never has more requests than the arrays it fills (`plain_step.group`), whatever the drafter says it takes.
test "plugin native drafter: a group's plain step stays within the engine's batch, also where group rounds are wider" {
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    b.xfm.plugin.?.table = &many_group_table;
    b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
    const most = @import("../scheduler.zig").MAX_BATCH_GROUP;
    try testing.expect(driver.max_native_group > most);
    for ([_][2]u32{ .{ 0, 0 }, .{ 4, 4 }, .{ most, most }, .{ most + 1, most }, .{ driver.max_native_group, most }, .{ std.math.maxInt(u32), most } }) |c| {
        plain_width = c[0];
        try testing.expectEqual(c[1], driver.nativePlainGroup(&b.xfm));
    }
}

// Bar: a drafter without a width of its own takes `max_native_group` requests in one round, at a tick of the loop and at one inside another
// request's prompt. None of them stands still, and every answer is the plain stream.
test "plugin native drafter: a group round carries as many requests as the drafter takes, also while a prompt is read" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    var want: [24]u32 = undefined;
    try groupModel(&b, &want);
    defer oracle = .{};
    b.xfm.plugin.?.ladder = cheapLadder();
    b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
    b.xfm.config.plugin.?.parsed.spec.native_block = 4;
    trunk = .{ .x = &b.xfm };
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };
    const greedy: SamplingParams = .{ .temperature = 0 };
    var tok: Tokenizer = undefined; // never read by the Generator
    var model: LoadedModel = undefined;
    model.engine = null;
    model.prefix_cache = null;
    model.mtp = null;
    model.transformer = &b.xfm;
    model.config = &b.xfm.config;
    var sch: Scheduler = undefined;
    sch.io = io;
    sch.allocator = a;
    sch.metrics = null;
    sch.queue_mu = .init;
    sch.force_batched = false;
    sch.no_batched_decode = false;
    sch.decode_tick = null;
    sch.promise_ledger = .{};
    sch.inflight_generated_tokens = .init(0);
    for ([_]usize{ 2, 33, 65, driver.max_native_group }) |n| {
        errdefer std.debug.print("{d} requests\n", .{n});
        sch.decoding = .empty;
        defer {
            for (sch.decoding.items) |s| s.deinit();
            sch.decoding.deinit(a);
        }
        for (0..n) |_| {
            const s = try Slot.init(a, io, &b.cfg, .{ .model = &model, .prompt_ids = &prompt, .sampling = greedy, .eos_token_ids = &.{}, .max_tokens = want.len, .enable_mtp = true }, .dense);
            try sch.decoding.append(a, s);
            s.legacy_gen = try Generator.initWithOptions(io, a, &b.xfm, &tok, &prompt, want.len, greedy, &.{}, .{ .mtp_enabled = true, .ctx = s.ctx });
            s.state = .decoding;
        }
        for (0..4) |tick| {
            const before = whole_rounds;
            if (tick % 2 == 0) try runDecodeTick(&sch, sch.decoding.items) else try testing.expect(interleaveDecodeTick(&sch) > 0);
            try testing.expectEqual(1, whole_rounds - before);
            for (sch.decoding.items) |s| {
                const gen = &s.legacy_gen.?;
                try testing.expect(s.error_code == null);
                try testing.expectEqual(tick + 1, gen.dspark_group_rounds);
                try testing.expectEqualSlices(u32, want[0..gen.generated_ids.items.len], gen.generated_ids.items);
            }
        }
    }
}

// Bar: requests that gave up drafting for the batched group, being more than a group round carries (17 for 16) or beside
// one that never drafts, stay plain while that company lasts and draft again once it has left. Every answer is the plain
// stream.
test "plugin native drafter: requests draft again once the company they decoded plain with has left" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    var want: [40]u32 = undefined;
    try groupModel(&b, &want);
    defer oracle = .{};
    b.xfm.plugin.?.table = &by16_table;
    b.xfm.plugin.?.ladder = cheapLadder();
    b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
    b.xfm.config.plugin.?.parsed.spec.native_block = 4;
    trunk = .{ .x = &b.xfm };
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };
    const greedy: @FieldType(Generator, "sampling") = .{ .temperature = 0.0 };
    var tok: Tokenizer = undefined; // never read by the Generator
    var model: LoadedModel = undefined;
    model.engine = null;
    model.prefix_cache = null;
    model.mtp = null;
    model.transformer = &b.xfm;
    model.config = &b.xfm.config;
    var sch: Scheduler = undefined;
    sch.io = io;
    sch.allocator = a;
    sch.metrics = null;
    sch.force_batched = false;
    sch.no_batched_decode = false;
    sch.decode_tick = null;
    sch.inflight_generated_tokens = .init(0);
    // `stay` of the `drafting` requests outlast the others.
    for ([_]struct { drafting: usize, plain: usize, stay: usize }{ .{ .drafting = 17, .plain = 0, .stay = 8 }, .{ .drafting = 1, .plain = 1, .stay = 1 } }) |c| {
        var buf: [17]*Slot = undefined;
        var n: usize = 0;
        defer for (buf[0..n]) |s| s.deinit();
        while (n < c.drafting + c.plain) {
            const native = n < c.drafting;
            const s = try Slot.init(a, io, &b.cfg, .{ .model = &model, .prompt_ids = &prompt, .sampling = greedy, .eos_token_ids = &.{}, .max_tokens = want.len, .enable_mtp = native }, .dense);
            buf[n] = s;
            n += 1;
            s.legacy_gen = try Generator.initWithOptions(io, a, &b.xfm, &tok, &prompt, want.len, greedy, &.{}, .{ .mtp_enabled = native, .ctx = s.ctx });
            s.state = .decoding;
        }
        const stayed = buf[0..c.stay];
        var rounds_at: [17]u64 = undefined;
        for (0..12) |tick| {
            const active = if (tick < 6) buf[0..n] else stayed;
            specYieldTick(active);
            try runDecodeTick(&sch, active);
            for (active) |s| {
                const gen = &s.legacy_gen.?;
                try testing.expect(s.error_code == null);
                try testing.expectEqualSlices(u32, want[0..gen.generated_ids.items.len], gen.generated_ids.items);
            }
            if (tick >= 1) for (stayed, rounds_at[0..c.stay]) |s, *at| {
                const now = s.legacy_gen.?.dspark_attempted;
                if (tick > 1 and tick < 6) try testing.expectEqual(at.*, now);
                if (tick < 6) at.* = now;
            };
        }
        for (stayed, rounds_at[0..c.stay]) |s, at| try testing.expect(s.legacy_gen.?.dspark_attempted > at);
    }
}
