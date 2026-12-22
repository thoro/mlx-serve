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
const env = @import("../../../env.zig");
const driver = @import("driver.zig");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const fixture = @import("../../../sdk/bases/proof/fixture.zig");
const llama = @import("../../../plugins/llama/plugin.zig");
const proof = @import("proof.zig");
const rounds = @import("../../../sdk/spec/rounds.zig");
const ForwardCtx = @import("../forward_ctx.zig").ForwardCtx;
const Generator = @import("../generate/generator.zig").Generator;
const Tokenizer = @import("../../../sdk/tokenizer/tokenizer.zig").Tokenizer;
const Transformer = @import("../transformer.zig").Transformer;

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
fn draftingRound(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) !void {
    const pos = f.positions.slice()[0];
    var ids: [4]u32 = undefined;
    const k = oracleDrafts(f.tokens.slice()[0], pos, &ids);
    try verifyGreedy(m, f, out, ids[0 .. k + 1]);
}

fn verifyGreedy(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut, ids: []const u32) !void {
    const pos = f.positions.slice()[0];
    const k: u32 = @intCast(ids.len - 1);
    var g = ops.Graph.init(testing.allocator, trunk.x.s);
    defer g.deinit();
    const logits = try g.adopt(.{ .ctx = (try verifyRows(m, f, ids)).ctx });
    const arg = try g.astype(try g.argmax(try g.reshape(logits, &.{ @intCast(k + 1), -1 }), -1, false), .int32);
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

/// What a group drafter saw and left open: whether the host settles its rounds, and where each slot's verify started.
var group_seen: struct { settles: bool = false, p0: [2]u64 = .{ 0, 0 } } = .{};

/// `step_group`: each lane's greedy round as `dStep` runs it, every verified row left in that slot's cache.
fn gStepGroup(m: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
    group_seen.settles = true;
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
fn decodeRounds(x: *Transformer, out: []u32) !u64 {
    const a = testing.allocator;
    try x.resetCache();
    var tok: Tokenizer = undefined; // never read by the Generator
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };
    var gen = try Generator.initWithOptions(std.Io.Threaded.global_single_threaded.io(), a, x, &tok, &prompt, @intCast(out.len), .{ .temperature = 0.0 }, &.{}, .{ .mtp_enabled = true });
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
        const plain = try decodeRounds(&b.xfm, &got);
        try testing.expectEqualSlices(u32, &want, &got);
        if (every) try testing.expectEqual(@as(u64, 0), plain) else try testing.expect(plain > 0);
    }
}

const TensorPair = struct {
    const dist = @import("../cluster/distributed.zig");
    leader: proof.Served,
    follower: proof.Served,
    loop: dist.TensorLoopback,
    peer: dist.Peer,

    fn open(pair: *TensorPair, table: *const abi.ModelTable, batched: bool) !void {
        try pair.leader.open(.{ .quantized = true, .cpu = true }, 0x9a7e);
        errdefer pair.leader.close();
        try pair.follower.open(.{ .quantized = true, .cpu = true }, 0x9a7e);
        const x = &pair.leader.xfm;
        const y = &pair.follower.xfm;
        for ([_]*Transformer{ x, y }) |t| {
            t.plugin.?.table = table;
            const p = &t.config.plugin.?.parsed;
            p.spec.native_stages = 1;
            p.spec.native_block = 4;
            p.caps.tensor_native_drafter = true;
            p.caps.tensor_batched = batched;
        }
        const limit = dist.tensorSlots(x.config.caps(), 3);
        pair.loop = .{ .worker = .{
            .allocator = testing.allocator,
            .config = &y.config,
            .bound = y.plugin.?,
            .s = y.s,
            .base = .{ .kv = &y.cache },
            .limit = limit,
            .drafter = y,
        } };
        pair.peer = .{ .mode = .tensor, .link = undefined, .model = "", .split = null, .ready = true, .tensor_slots = limit, .split_link = pair.loop.link() };
        x.plugin.?.dist_peer = &pair.peer;
        x.config.dist_tensor_slots = limit;
    }

    fn close(pair: *TensorPair) void {
        pair.leader.xfm.plugin.?.dist_peer = null;
        pair.loop.deinit();
        pair.follower.close();
        pair.leader.close();
    }
};

test "dist: tensor native drafter matches plain greedy tokens and settles the same rounds on both ranks" {
    const dist = @import("../cluster/distributed.zig");
    const Trace = struct {
        rounds: [12]abi.Round = @splat(.{}),
        count: usize = 0,
        verified: u32 = 0,
        finished: ?u32 = null,
        pos: u64 = 0,
        var host: *anyopaque = undefined;
        var ranks: [2]@This() = undefined;
        fn rank(m: *anyopaque) *@This() {
            return &ranks[@intFromBool(m != host)];
        }
        fn step(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            const r = rank(m);
            if (f.mode != .decode or !f.settles_round or (r.count != 0 and r.pos != f.positions.slice()[0]))
                return .refuse(.failed, "wrong draft position");
            const v = dStep(m, f, out);
            if (!v.isOk()) return v;
            r.rounds[r.count] = out.round;
            r.count += 1;
            r.pos = out.round.position;
            return .ok;
        }
        fn verify(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            const r = rank(m);
            if (f.mode != .verify or !f.settles_round or f.accept_cap != 3 or f.draft_temperature != 0.75 or
                f.draft_seed != 0xfedcba9876543210 or !std.mem.eql(u32, f.stop_ids.slice(), &.{ 99, 100 }) or
                !std.mem.eql(u32, f.draft_ids.slice(), &.{ 3, 5, 7 }) or !std.mem.eql(f32, f.round_ms.slice(), &.{ 1, 1.5, 2, 3 }) or
                f.suppress_mask.ctx == null or !(mlx.mlx_array_data_bool(.{ .ctx = f.suppress_mask.ctx }) orelse return .refuse(.failed, "mask"))[5])
                return .refuse(.failed, "wrong verify inputs");
            out.round = .{ .n = 4, .rows = 4, .position = f.positions.slice()[0] };
            out.round.tokens[0] = f.tokens.slice()[0];
            @memcpy(out.round.tokens[1..4], f.draft_ids.slice());
            out.logits = verifyRows(m, f, out.round.tokens[0..4]) catch return .refuse(.failed, "test verify");
            r.verified = out.round.n;
            r.pos = f.positions.slice()[0];
            return .ok;
        }
        fn finish(m: *anyopaque, accepted: u32, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            const r = rank(m);
            r.finished = accepted;
            r.pos += 1 + accepted;
            out.round.position = r.pos;
            return .ok;
        }
    };
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var native = grouped;
    native.step = Trace.step;
    native.verify = Trace.verify;
    native.finish = Trace.finish;
    var table = grouped_table;
    table.spec = &.{ .native_drafter = &native };
    var pair: TensorPair = undefined;
    try pair.open(&table, false);
    defer pair.close();
    const x = &pair.leader.xfm;
    const y = &pair.follower.xfm;
    const loop = &pair.loop;
    Trace.host = x.plugin.?.model;
    Trace.ranks = @splat(.{});
    try testing.expectEqual(1, pair.peer.tensor_slots);
    try testing.expectEqualDeep(dist.TensorDraft.of(x), dist.TensorDraft.of(y));
    try testing.expect(driver.nativeDrafter(x) == &native);
    try testing.expect(!driver.nativeGroups(x) and !driver.nativeStepGroupAvail(x, 1));
    var want: [12]u32 = undefined;
    try decode(x, false, false, want.len, &.{}, &want);
    oracle = .{ .want = &want, .prompt_len = 6 };
    defer oracle = .{};
    var got: [want.len]u32 = undefined;
    try decode(x, true, false, got.len, &.{}, &got);
    try testing.expectEqualSlices(u32, &want, &got);
    const a, const b = Trace.ranks;
    try testing.expect(a.count > 1 and a.rounds[0].accepted == 1 and a.rounds[0].rows == 4);
    try testing.expectEqual(a.count, b.count);
    try testing.expectEqualDeep(a, b);
    try testing.expectEqual(0, loop.worker.states.count());

    var slot: proof.Slot = undefined;
    try slot.init(pair.leader.layers);
    defer slot.deinit();
    defer @import("settle.zig").release(x, &slot.ctx);
    var g = ops.Graph.init(testing.allocator, x.s);
    defer g.deinit();
    _ = try g.adopt(try x.forwardWith(&slot.ctx, try fixture.tokens(&g, &.{ 3, 7, 1, 12, 30, 5 })));
    x.suppress_mask = try @import("../sampling/params.zig").buildSuppressMask(&.{5}, 0, x.config.vocab_size, x.s);
    const v = try driver.nativeVerify(x, &slot.ctx, want[0], .{
        .cap = 3,
        .stops = &.{ 99, 100 },
        .copy = &.{ 3, 5, 7 },
        .round_ms = &.{ 1, 1.5, 2, 3 },
        .law = .{ .temperature = 0.75, .seed = 0xfedcba9876543210 },
    });
    defer _ = mlx.mlx_array_free(v.logits);
    try testing.expectEqual(4, v.round.n);
    try testing.expectEqual(8, try driver.nativeFinish(x, &slot.ctx, 1));
    try testing.expectEqualDeep(Trace.ranks[0], Trace.ranks[1]);
    try testing.expectEqual(1, Trace.ranks[1].finished.?);
    try expectSettled(&slot.ctx);
    const st = loop.worker.states.getPtr(slot.ctx.plugin_slot).?;
    try testing.expectEqual(slot.kv.step, st.pos);
    for (st.kv.entries) |e| try testing.expectEqual(st.pos, e.offset);
    driver.noteSequence(x, slot.ctx.plugin_slot, &.{ 1, 2 }, &.{3});
    try testing.expect(driver.adoptRetainedFor(x, &.{ 1, 2 }) == null);
}

const scheduler = @import("../scheduler.zig");
const registry = @import("../../../host/registry/registry.zig");
const chatPass = @import("../step.zig").chatPass;

const TensorSchedule = struct {
    tok: Tokenizer,
    lm: registry.LoadedModel,
    sch: scheduler.Scheduler,

    fn init(f: *TensorSchedule, x: *Transformer) !void {
        const a = testing.allocator;
        const io = std.Io.Threaded.global_single_threaded.io();
        f.tok = Tokenizer.initEmptyForTests(a, .byte_level_bpe);
        f.lm = std.mem.zeroInit(registry.LoadedModel, .{ .allocator = a, .id = "test", .state = .ready, .transformer = x, .config = &x.config, .tokenizer = &f.tok });
        f.sch = std.mem.zeroInit(scheduler.Scheduler, .{
            .allocator = a,
            .io = io,
            .registry = try registry.ModelRegistry.init(a, io, null, 1, 0, null),
            .kv_quant_config = @import("../transformer.zig").KVQuantConfig.dense,
            .max_concurrent = 3,
            .queue_cap = 3,
        });
    }

    fn deinit(f: *TensorSchedule) void {
        _ = @import("../runtime/loop.zig").drainSideQueues(&f.sch);
        f.sch.cleanup_queue.deinit(testing.allocator);
        f.sch.decoding.deinit(testing.allocator);
        f.sch.pending.deinit(testing.allocator);
        f.sch.registry.deinit();
        f.tok.deinit();
    }

    fn requests(f: *TensorSchedule) [2]scheduler.SubmitParams {
        const first: scheduler.SubmitParams = .{ .model = &f.lm, .prompt_ids = &.{ 3, 7, 1, 12, 30, 5 }, .max_tokens = 12, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{} };
        var second = first;
        second.prompt_ids = &.{ 7, 9, 3, 8, 11, 6 };
        second.max_tokens = 5;
        return .{ first, second };
    }

    fn solo(f: *TensorSchedule, p: scheduler.SubmitParams, ids: []u32) !void {
        const s = try scheduler.submitNow(&f.sch, p);
        defer scheduler.complete(&f.sch, s);
        for (0..p.max_tokens + 1) |_| {
            try testing.expectEqual(.ran, chatPass(&f.sch, .yield));
            if (s.finished) break;
        }
        try testing.expectEqual(p.max_tokens, s.out_buf.items.len);
        @memcpy(ids[0..p.max_tokens], s.out_buf.items);
    }
};

test "dist: a lone tensor native drafter keeps the rounds and accepts of direct decode" {
    try checkSpecYield(.lone);
}

test "dist: tensor native drafter yields on the second tick with company on both ranks" {
    try checkSpecYield(.staggered);
}

test "dist: tensor native drafter batches on the second interleaved tick with company" {
    try checkSpecYield(.native_burst);
}

test "prefill_interleave: PLD keeps looking up through interleaved ticks with company" {
    try checkSpecYield(.pld_burst);
}

fn checkSpecYield(scenario: enum { lone, staggered, native_burst, pld_burst }) !void {
    const Trace = struct {
        drafts: usize = 0,
        accepted: usize = 0,
        batches: usize = 0,
        slots: [2]u32 = @splat(0),
        positions: [2]u32 = @splat(0),
        tokens: [2]u32 = @splat(0),
        var host: *anyopaque = undefined;
        var ranks: [2]@This() = undefined;
        fn rank(m: *anyopaque) *@This() {
            return &ranks[@intFromBool(m != host)];
        }
        fn step(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            const v = dStep(m, f, out);
            if (!v.isOk()) return v;
            rank(m).drafts += 1;
            rank(m).accepted += out.round.accepted;
            return .ok;
        }
        fn forward(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            if (f.mode == .batched_rows) {
                if (f.slots.len != 2 or f.rows != 1) return .refuse(.failed, "expected two plain rows");
                const r = rank(m);
                r.batches += 1;
                r.slots = f.slots.slice()[0..2].*;
                r.positions = f.positions.slice()[0..2].*;
                r.tokens = f.tokens.slice()[0..2].*;
            }
            return llama.table.forward(m, f, out);
        }
    };
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var native = grouped;
    native.step = Trace.step;
    native.every_round = scenario != .lone;
    var table = llama.table;
    table.forward = Trace.forward;
    var pair: TensorPair = undefined;
    if (scenario == .pld_burst) {
        // A tensor worker cannot roll back a rejected lookup, so only the local trunk arms PLD.
        try pair.leader.open(.{ .quantized = true, .cpu = true }, 0x9a7e);
        pair.leader.xfm.plugin.?.table = &table;
    } else {
        table.spec = &.{ .native_drafter = &native };
        try pair.open(&table, true);
    }
    defer if (scenario == .pld_burst) pair.leader.close() else pair.close();
    const x = &pair.leader.xfm;
    trunk.x = x;
    Trace.host = x.plugin.?.model;
    Trace.ranks = @splat(.{});

    var session: TensorSchedule = undefined;
    try session.init(x);
    defer session.deinit();
    const sch = &session.sch;
    const clock = @import("../../../sdk/testing/clock.zig").Frozen.init(sch.io);
    if (scenario != .staggered) sch.io = clock.io();
    var requests = session.requests();
    for (&requests) |*p| {
        p.enable_mtp = scenario == .native_burst or scenario == .lone;
        p.enable_pld = scenario == .pld_burst;
    }
    var first, const second = requests;
    if (scenario == .lone) {
        var want: [12]u32 = undefined;
        try decode(x, false, false, want.len, &.{}, &want);
        oracle = .{ .want = &want, .prompt_len = @intCast(first.prompt_ids.len) };
        defer oracle = .{};
        // Price both paths on the same ladder, with plain ticks as well as accepted drafts.
        var ladder = cheapLadder();
        ladder.block = x.config.plugin.?.parsed.spec.native_block - 1;
        ladder.plain = 6;
        x.plugin.?.ladder = ladder;
        var direct: [want.len]u32 = undefined;
        const plain = try decodeRounds(x, &direct);
        const expected = Trace.ranks[0];
        try testing.expectEqualSlices(u32, &want, &direct);
        try testing.expect(expected.drafts > 1 and expected.accepted > 0 and plain > 0);
        for ([_]bool{ false, true }) |interleave| {
            Trace.ranks = @splat(.{});
            const s = try scheduler.submitNow(sch, first);
            defer scheduler.complete(sch, s);
            for (0..first.max_tokens + 1) |_| {
                try testing.expectEqual(.ran, chatPass(sch, .yield));
                if (interleave and !s.finished) _ = @import("../prefill_interleave.zig").interleaveDecodeTick(sch);
                if (s.finished) break;
            }
            const gen = &s.legacy_gen.?;
            try testing.expectEqual(expected.drafts, gen.dspark_attempted);
            try testing.expectEqual(expected.accepted, gen.dspark_accepted_tokens);
            try testing.expectEqual(plain, gen.dspark_plain);
            for (Trace.ranks) |rank| try testing.expectEqualDeep(expected, rank);
            try testing.expectEqualSlices(u32, &direct, s.out_buf.items);
        }
        return;
    }
    if (scenario != .staggered) {
        // The pair ticks before the third prompt, then once between its two chunks on the frozen clock.
        const chunk = 32;
        x.config.pinned_prefill_chunk = chunk;
        const prompt: [chunk + @import("../generate/prefill_chunk.zig").TAIL_MERGE_MAX + 1]u32 = @splat(3);
        var third = first;
        third.prompt_ids = &prompt;
        var slots: [3]*scheduler.Slot = undefined;
        var submitted: usize = 0;
        defer for (slots[0..submitted]) |slot| scheduler.complete(sch, slot);
        for ([_]scheduler.SubmitParams{ first, second, third }) |p| {
            slots[submitted] = try scheduler.submitNow(sch, p);
            submitted += 1;
        }
        try testing.expectEqual(.ran, chatPass(sch, .yield));
        try testing.expectEqual(3, sch.decoding.items.len);
        if (scenario == .pld_burst) {
            try testing.expectEqual(0, Trace.ranks[0].batches);
            for (slots, [_]u64{ 4, 3, 1 }) |slot, steps| {
                try testing.expectEqual(steps, slot.legacy_gen.?.yield_steps);
                try testing.expect(!slot.legacy_gen.?.spec_disabled_runtime);
                try testing.expectEqual(@as(u8, @intFromBool(mlx.cudaAvailable())), slot.company_ticks);
            }
        } else {
            try testing.expectEqualDeep(Trace.ranks[0], Trace.ranks[1]);
            try testing.expectEqual(2, Trace.ranks[0].batches);
            try testing.expectEqual(4, Trace.ranks[0].drafts);
            for (slots[0..2]) |slot| try testing.expectEqual(.company, slot.legacy_gen.?.spec_disable_reason);
            try testing.expectEqual(1, slots[2].company_ticks);
        }
        return;
    }
    var want: [2][12]u32 = undefined;
    try session.solo(first, &want[0]);
    try session.solo(second, &want[1]);
    oracle = .{ .want = &want[0], .prompt_len = @intCast(first.prompt_ids.len) };
    defer oracle = .{};
    for ([_]bool{ true, false }) |draft| {
        Trace.ranks = @splat(.{});
        first.enable_mtp = draft;
        const s = try scheduler.submitNow(sch, first);
        defer scheduler.complete(sch, s);
        try testing.expectEqual(.ran, chatPass(sch, .yield));
        try testing.expectEqual(@as(usize, @intFromBool(draft)), Trace.ranks[0].drafts);
        const other = try scheduler.submitNow(sch, second);
        defer scheduler.complete(sch, other);
        try testing.expectEqual(.ran, chatPass(sch, .yield));
        try testing.expectEqual(2, sch.decoding.items.len);
        try testing.expectEqual(2, pair.loop.worker.states.count());
        try testing.expectEqualDeep(Trace.ranks[0], Trace.ranks[1]);

        if (draft) {
            try testing.expectEqual(1, s.company_ticks);
            try testing.expect(!s.legacy_gen.?.spec_disabled_runtime);
            try testing.expectEqual(2, Trace.ranks[0].drafts);
            try testing.expectEqual(0, Trace.ranks[0].batches);
            try testing.expectEqual(.ran, chatPass(sch, .yield));
            try testing.expect(s.legacy_gen.?.spec_disabled_runtime);
            try testing.expectEqual(.company, s.legacy_gen.?.spec_disable_reason);
        }
        try testing.expectEqual(1, Trace.ranks[0].batches);
        try testing.expectEqualDeep(Trace.ranks[0], Trace.ranks[1]);
        for ([_]@TypeOf(s){ s, other }) |slot| {
            const st = pair.loop.worker.states.getPtr(slot.legacy_gen.?.ctx.plugin_slot).?;
            try testing.expectEqual(slot.cache.step, st.pos);
        }
        // The second request ends first. The remaining slot must keep decoding plain.
        for (0..first.max_tokens) |_| {
            if (s.finished and other.finished) break;
            try testing.expectEqual(.ran, chatPass(sch, .yield));
            try testing.expectEqualDeep(Trace.ranks[0], Trace.ranks[1]);
        }
        try testing.expectEqual(if (draft) @as(usize, 2) else 0, Trace.ranks[0].drafts);
        try testing.expectEqualSlices(u32, &want[0], s.out_buf.items);
        try testing.expectEqualSlices(u32, want[1][0..second.max_tokens], other.out_buf.items);
        try testing.expectEqual(0, pair.loop.worker.states.count());
    }
}

test "dist: tensor native drafter groups two slots, matches solo greedy and repeats seeded sampling" {
    const Trace = struct {
        solo: usize = 0,
        groups: usize = 0,
        fused: usize = 0,
        slots: [2]u32 = @splat(0),
        starts: [2]u32 = @splat(0),
        drafts: [2][4]u32 = @splat(@splat(0)),
        accepted: [2]u32 = @splat(0),
        positions: [2]u64 = @splat(0),
        seed: u64 = 0,
        var host: *anyopaque = undefined;
        var ranks: [2]@This() = undefined;
        var decline = false;
        var wrong: u32 = undefined;
        fn rank(m: *anyopaque) *@This() {
            return &ranks[@intFromBool(m != host)];
        }
        fn step(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            rank(m).solo += 1;
            return dStep(m, f, out);
        }
        fn run(m: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32, fused: bool) abi.Verdict {
            const r = rank(m);
            if (n != 2) return .refuse(.failed, "wrong group width");
            r.groups += 1;
            for (fs[0..n], outs[0..n], 0..) |*f, *out, i| {
                if (!f.settles_round or f.mode != .verify or f.rows != 1) return .refuse(.failed, "wrong group input");
                r.slots[i] = f.slots.slice()[0];
                r.starts[i] = f.positions.slice()[0];
                r.drafts[i] = @splat(0);
                const k = @min(f.accept_cap, oracleDrafts(f.tokens.slice()[0], r.starts[i], &r.drafts[i]));
                if (i == 1 and r.groups == 1) r.drafts[i][1] = wrong;
                const ids = r.drafts[i][0 .. k + 1];
                if (fused) {
                    verifyGreedy(m, f, out, ids) catch return .refuse(.failed, "greedy verify");
                    r.accepted[i] = out.round.accepted;
                    r.positions[i] = out.round.position;
                } else {
                    out.logits = verifyRows(m, f, ids) catch return .refuse(.failed, "split verify");
                    out.round = .{ .n = k + 1, .rows = k + 1 };
                    @memcpy(out.round.tokens[0..ids.len], ids);
                }
            }
            return .ok;
        }
        fn stepGroup(m: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
            const r = rank(m);
            r.fused += 1;
            if (n != 2) return .refuse(.failed, "wrong fused width");
            if (fs[1].draft_temperature > 0) {
                if (fs[1].draft_temperature != 0.75 or fs[1].top_k != 7 or fs[1].top_p != 0.9 or fs[1].min_p != 0.01)
                    return .refuse(.failed, "sampling filters");
                r.seed = fs[1].draft_seed;
            }
            if (decline) return .refuse(.unsupported, "split");
            return run(m, fs, outs, n, true);
        }
        fn verify(m: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
            return run(m, fs, outs, n, false);
        }
        fn finish(m: *anyopaque, slots: [*]const u32, accepted: [*]const u32, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
            const r = rank(m);
            if (!std.mem.eql(u32, &r.slots, slots[0..n])) return .refuse(.failed, "finish order");
            for (accepted[0..n], outs[0..n], 0..) |a, *out, i| {
                r.accepted[i] = a;
                r.positions[i] = r.starts[i] + 1 + a;
                out.round.position = r.positions[i];
            }
            return .ok;
        }
    };
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    const keyed = env.override(.MLX_SERVE_KEYED_SAMPLING, null);
    defer keyed.restore();
    const groups = env.override(.MLX_SERVE_NATIVE_GROUPS, null);
    defer groups.restore();
    var native = grouped;
    native.step = Trace.step;
    native.verify_group = Trace.verify;
    native.finish_group = Trace.finish;
    native.step_group = Trace.stepGroup;
    var table = grouped_table;
    table.spec = &.{ .native_drafter = &native };
    var pair: TensorPair = undefined;
    try pair.open(&table, true);
    defer pair.close();
    const x = &pair.leader.xfm;
    trunk.x = x;
    Trace.host = x.plugin.?.model;
    Trace.ranks = @splat(.{});
    x.plugin.?.ladder = cheapLadder();
    var session: TensorSchedule = undefined;
    try session.init(x);
    defer session.deinit();
    const sch = &session.sch;
    var req = session.requests();
    var plain: [12]u32 = undefined;
    try session.solo(req[0], &plain);
    oracle = .{ .want = &plain, .prompt_len = 6 };
    defer oracle = .{};
    var solo: [2][12]u32 = undefined;
    for (&req, &solo) |*p, *ids| {
        p.enable_mtp = true;
        try session.solo(p.*, ids);
    }
    try testing.expect(Trace.ranks[0].solo > 1);
    try testing.expectEqual(0, Trace.ranks[0].fused);
    try testing.expectEqualDeep(Trace.ranks[0], Trace.ranks[1]);

    Trace.wrong = (solo[1][1] + 1) % 64;
    var sampled_ids: [5]u32 = undefined;
    const Arm = enum { fused, split, sampled };
    for ([_]Arm{ .fused, .split, .sampled }) |arm| for (0..2) |rep| {
        Trace.decline = arm != .fused;
        if (arm == .sampled) req[1].sampling = .{ .temperature = 0.75, .top_k = 7, .top_p = 0.9, .min_p = 0.01, .seed = 19 };
        Trace.ranks = @splat(.{});
        const a = try scheduler.submitNow(sch, req[0]);
        defer scheduler.complete(sch, a);
        const b = try scheduler.submitNow(sch, req[1]);
        defer scheduler.complete(sch, b);
        for (0..plain.len) |tick| {
            if (a.finished and b.finished) break;
            // Make just one slot due for allocator maintenance during the next
            // grouped commit. Keep its remaining budget and sampling unchanged.
            const interval = @import("../generate/prefill_chunk.zig").CACHE_CLEAR_INTERVAL;
            const due = if (rep == 0) a else b;
            if (tick == 1) {
                const gen = &due.legacy_gen.?;
                gen.step += interval;
                gen.max_tokens += interval;
                gen.last_cache_clear_step = gen.step - interval + 1;
            }
            try testing.expectEqual(.ran, chatPass(sch, .yield));
            if (tick == 1) {
                const gen = &due.legacy_gen.?;
                try testing.expectEqual(gen.step, gen.last_cache_clear_step);
                gen.step -= interval;
                gen.max_tokens -= interval;
                gen.last_cache_clear_step -= interval;
                const peer = &(if (rep == 0) b else a).legacy_gen.?;
                try testing.expectEqual(peer.step, peer.last_cache_clear_step);
            }
            const r = Trace.ranks[0];
            try testing.expectEqual(r.groups, Trace.ranks[1].groups);
            try testing.expectEqualDeep(r, Trace.ranks[1]);
            if (tick == 0) {
                try testing.expectEqual(1, r.groups);
                try testing.expectEqual(1, r.fused);
                if (arm == .sampled) try testing.expect(r.seed != 0) else try testing.expectEqualSlices(u32, &.{ 1, 0 }, &r.accepted);
            }
            for ([_]*scheduler.Slot{ a, b }, 0..) |slot, i| {
                if (slot.finished) continue;
                const gen = &slot.legacy_gen.?;
                const st = pair.loop.worker.states.getPtr(gen.ctx.plugin_slot).?;
                try expectSettled(&gen.ctx);
                try testing.expectEqual(slot.cache.step, st.pos);
                for (st.kv.entries) |e| try testing.expectEqual(st.pos, e.offset);
                if (!a.finished and !b.finished) {
                    try testing.expectEqual(tick + 1, gen.dspark_group_rounds);
                    try testing.expectEqual(gen.ctx.plugin_slot, r.slots[i]);
                    try testing.expectEqual(r.starts[i] + 1 + r.accepted[i], r.positions[i]);
                    try testing.expectEqual(r.positions[i], st.pos);
                }
            }
        }
        try testing.expect(Trace.ranks[0].groups >= 2);
        try testing.expectEqualSlices(u32, &solo[0], a.out_buf.items);
        if (arm == .sampled and rep == 0) {
            try testing.expectEqual(sampled_ids.len, b.out_buf.items.len);
            @memcpy(&sampled_ids, b.out_buf.items);
        }
        try testing.expectEqualSlices(u32, if (arm == .sampled) &sampled_ids else solo[1][0..req[1].max_tokens], b.out_buf.items);
        try testing.expectEqual(0, pair.loop.worker.states.count());
    };
}

test "dist: a tensor pair runs a lone sampled round whole, and splits for good once the plugin refuses its filter" {
    const Trace = struct {
        solo: usize = 0,
        fused: usize = 0,
        split: usize = 0,
        refused: usize = 0,
        seed: u64 = 0,
        var host: *anyopaque = undefined;
        var ranks: [2]@This() = undefined;
        var decline = false;
        fn rank(m: *anyopaque) *@This() {
            return &ranks[@intFromBool(m != host)];
        }
        fn step(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            rank(m).solo += 1;
            return dStep(m, f, out);
        }
        fn verify(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            rank(m).split += 1;
            return sVerify(m, f, out);
        }
        fn stepGroup(m: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
            const r = rank(m);
            if (n != 1 or fs[0].draft_temperature != 0.75 or fs[0].top_p != 0.9 or fs[0].min_p != 0.01) return .refuse(.failed, "sampling filters");
            if (decline) {
                r.refused += 1;
                return .refuse(.unsupported, "split");
            }
            r.fused += 1;
            r.seed = fs[0].draft_seed;
            return gStepGroup(m, fs, outs, n);
        }
    };
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    const keyed = env.override(.MLX_SERVE_KEYED_SAMPLING, null);
    defer keyed.restore();
    var native = grouped;
    native.step = Trace.step;
    native.verify = Trace.verify;
    native.step_group = Trace.stepGroup;
    var table = grouped_table;
    table.spec = &.{ .native_drafter = &native };
    var pair: TensorPair = undefined;
    try pair.open(&table, true);
    defer pair.close();
    const x = &pair.leader.xfm;
    trunk.x = x;
    Trace.host = x.plugin.?.model;
    Trace.ranks = @splat(.{});
    x.plugin.?.ladder = cheapLadder();
    var session: TensorSchedule = undefined;
    try session.init(x);
    defer session.deinit();
    var p = session.requests()[0];
    var want: [12]u32 = undefined;
    try session.solo(p, &want);
    oracle = .{ .want = &want, .prompt_len = 6 };
    defer oracle = .{};
    p.enable_mtp = true;
    var got: [12]u32 = undefined;
    try session.solo(p, &got);
    // A greedy request keeps `step`.
    try testing.expect(Trace.ranks[0].solo > 1 and Trace.ranks[0].fused == 0);
    try testing.expectEqualDeep(Trace.ranks[0], Trace.ranks[1]);
    p.sampling = .{ .temperature = 0.75, .top_p = 0.9, .min_p = 0.01, .seed = 19 };
    var first: ?u32 = null;
    for ([_]bool{ false, true }) |decline| {
        Trace.decline = decline;
        Trace.ranks = @splat(.{});
        try session.solo(p, &got);
        const r = Trace.ranks[0];
        try testing.expectEqualDeep(r, Trace.ranks[1]);
        try testing.expectEqual(0, r.solo);
        if (decline) {
            try testing.expect(r.refused == 1 and r.fused == 0 and r.split > 1);
        } else {
            try testing.expect(r.refused == 0 and r.fused > 1 and r.split == 0 and r.seed != 0);
            // This drafter's fused round keeps its argmax: greedy decode after the word the prompt drew.
            var drawn = session.requests()[0];
            drawn.prompt_ids = &.{ 3, 7, 1, 12, 30, 5, got[0] };
            drawn.max_tokens = got.len - 1;
            var after: [got.len - 1]u32 = undefined;
            try session.solo(drawn, &after);
            try testing.expectEqualSlices(u32, &after, got[1..]);
        }
        // The prompt draws the first word, before any round: the same one on either route.
        try testing.expectEqual(first orelse got[0], got[0]);
        first = got[0];
        try testing.expectEqual(0, pair.loop.worker.states.count());
    }
}

test "dist: tensor native drafter observes the load width and opt-out on both ranks" {
    const Trace = struct {
        var host: *anyopaque = undefined;
        var groups: [2]u32 = undefined;
        fn width(_: *anyopaque) callconv(.c) u32 {
            return 2;
        }
        fn stepGroup(m: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
            if (n != 2) return .refuse(.failed, "wrong width");
            groups[@intFromBool(m != host)] += 1;
            return gStepGroup(m, fs, outs, n);
        }
    };
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    const groups = env.override(.MLX_SERVE_NATIVE_GROUPS, null);
    defer groups.restore();
    var native = grouped;
    native.step_group = Trace.stepGroup;
    var table = grouped_table;
    table.spec = &.{ .native_drafter = &native };
    var pair: TensorPair = undefined;
    try pair.open(&table, true);
    defer pair.close();
    const x = &pair.leader.xfm;
    trunk.x = x;
    Trace.host = x.plugin.?.model;
    x.plugin.?.ladder = cheapLadder();
    try testing.expectEqual(driver.max_native_group, driver.nativeGroupWidth(x));
    native.group_width = Trace.width;
    try testing.expectEqual(2, driver.nativeGroupWidth(x));
    var session: TensorSchedule = undefined;
    try session.init(x);
    defer session.deinit();
    const sch = &session.sch;
    var p = session.requests()[0];
    var want: [12]u32 = undefined;
    try session.solo(p, &want);
    oracle = .{ .want = &want, .prompt_len = 6 };
    defer oracle = .{};
    p.enable_mtp = true;
    for ([_]bool{ true, false }) |enabled| {
        Trace.groups = @splat(0);
        for ([_]*Transformer{ x, &pair.follower.xfm }) |t| t.config.plugin.?.parsed.caps.tensor_native_drafter = enabled;
        try testing.expectEqual(enabled, driver.nativeGroups(x));
        const first = try scheduler.submitNow(sch, p);
        defer scheduler.complete(sch, first);
        const second = try scheduler.submitNow(sch, p);
        defer scheduler.complete(sch, second);
        try testing.expectEqual(.ran, chatPass(sch, .yield));
        const third = try scheduler.submitNow(sch, p);
        defer scheduler.complete(sch, third);
        for (0..want.len + 1) |tick| {
            if (first.finished and second.finished and third.finished) break;
            try testing.expectEqual(.ran, chatPass(sch, .yield));
            try testing.expectEqual(Trace.groups[0], Trace.groups[1]);
            if (enabled and tick == 1) {
                for ([_]*scheduler.Slot{ first, second, third }) |slot| try testing.expectEqual(.company, slot.legacy_gen.?.spec_disable_reason);
            }
        }
        try testing.expectEqual(if (enabled) @as(u32, 2) else 0, Trace.groups[0]);
        for ([_]*scheduler.Slot{ first, second, third }) |slot| try testing.expectEqualSlices(u32, &want, slot.out_buf.items);
    }
}
