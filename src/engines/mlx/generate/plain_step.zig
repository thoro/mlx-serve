//! A plain step the served model runs itself: a round without drafts, its pick included, of one request
//! (`NativeDrafter.plain_rounds`) or of several at once (`NativeDrafter.plain_group`).

const std = @import("std");
const Generator = @import("generator.zig").Generator;
const dsparkArmFor = @import("../spec/dspark.zig").dsparkArmFor;
const plugin_driver = @import("../plugin/driver.zig");
const plugin_settle = @import("../plugin/settle.zig");
const abi = @import("../../../abi/plugin.zig");
const mlx = @import("../../../mlx/ffi.zig");
const lazy = @import("../sampling/lazy.zig");
const SamplingParams = @import("../sampling/params.zig").SamplingParams;
const MAX_BATCH_GROUP = @import("../batching/verdict.zig").MAX_BATCH_GROUP;
const Slot = @import("../slot.zig").Slot;

/// Whether this request's next plain step is the model's own.
pub fn serves(gen: *const Generator) bool {
    return pickOf(gen) != null;
}

/// Who picks in the model's own step: the model, greedily under its own mask, or the request's sampler, which the step
/// calls. The step runs at the cache's position and hands back no logits: a request that asks for more is null and stays
/// on the serial pipeline.
fn pickOf(gen: *const Generator) ?enum { greedy, sampled } {
    if (!gen.dflashCanPipeline() or !plugin_driver.nativePlainRounds(gen.xfm)) return null;
    var asked = gen.sampling;
    asked.temperature = gen.answer_temperature;
    // With drafts off the sampler breaks a top-k of 1's ties, not the argmax.
    if (!gen.dspark_enabled) asked.top_k = 0;
    if (gen.ctx.mrope_pos != null) return null;
    if (!modelsMask(gen)) return null;
    switch (dsparkArmFor(asked, gen.logprobs_n)) {
        .greedy => return .greedy,
        .stochastic => {},
        .off => return null,
    }
    // A temperature that changes with the thinking is the serial pipeline's to follow.
    if (asked.think_bound != null and (asked.thinking_temperature orelse asked.temperature) != asked.temperature) return null;
    return if (plugin_driver.nativePlainSampled(gen.xfm)) .sampled else null;
}

/// Whether the request draws under the model's own mask and no other.
pub fn modelsMask(gen: *const Generator) bool {
    const mask = if (gen.sampling.suppress_mask) |m| m.ctx else null;
    return mask == if (gen.xfm.suppress_mask) |m| m.ctx else null;
}

/// Whether the request can take a group's step: it wants nothing but the pick of its next token.
pub fn servesInGroup(gen: *const Generator) bool {
    return gen.logprobs_n == 0 and !gen.sampling.penalized() and gen.sampling.constraint == null and gen.speech == null and
        gen.ctx.mrope_pos == null and gen.ctx.ablation == null and gen.ctx.adapter_id == 0 and !gen.ctx.glp and modelsMask(gen);
}

/// `Forward.sampler` of a group's step: every request's own draw, as `sampleRows` makes it.
const GroupDraw = struct { params: []const SamplingParams, s: mlx.mlx_stream };

fn drawGroup(ctx: *anyopaque, logits: abi.Array, id: *abi.Array) callconv(.c) abi.Verdict {
    const d: *const GroupDraw = @ptrCast(@alignCast(ctx));
    const picked = drawEach(d, .{ .ctx = logits.ctx }) catch |e| return .named(.failed, @errorName(e));
    id.* = .{ .ctx = picked.ctx };
    return .ok;
}

fn drawEach(d: *const GroupDraw, logits: mlx.mlx_array) !mlx.mlx_array {
    const n = d.params.len;
    // A copy: a step that runs again draws the same numbers.
    var params: [MAX_BATCH_GROUP]SamplingParams = undefined;
    @memcpy(params[0..n], d.params);
    const shape = mlx.getShape(logits);
    if (shape.len != 2 or shape[0] != n) return error.LogitsNotOneRowEach;
    var rows: [MAX_BATCH_GROUP]mlx.mlx_array = undefined;
    var made: usize = 0;
    defer for (rows[0..made]) |r| {
        _ = mlx.mlx_array_free(r);
    };
    for (0..n) |k| {
        var row = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(row);
        const at: c_int = @intCast(k);
        try mlx.check(mlx.mlx_slice(&row, logits, &.{ at, 0 }, 2, &.{ at + 1, shape[1] }, 2, &.{ 1, 1 }, 2, d.s));
        rows[k] = mlx.mlx_array_new();
        made += 1;
        try mlx.check(mlx.mlx_reshape(&rows[k], row, &.{ 1, 1, shape[1] }, 3, d.s));
    }
    return lazy.drawRows(rows[0..n], params[0..n], d.s);
}

/// One step of every request in `slots` as the model's own, from the tokens `t1s`; `out` gets their next tokens. False,
/// with nothing done, where the model or one of the requests does not take it. `drafts_next`: a drafted round follows, so
/// no step is to be begun behind this one.
pub fn group(slots: []const *Slot, t1s: []const u32, out: []i32, drafts_next: bool) !bool {
    const xfm = slots[0].legacy_gen.?.xfm;
    const n = slots.len;
    if (n > plugin_driver.nativePlainGroup(xfm)) return false;
    var ctxs: [MAX_BATCH_GROUP]*@FieldType(Generator, "ctx") = undefined;
    var params: [MAX_BATCH_GROUP]SamplingParams = undefined;
    var asks: [MAX_BATCH_GROUP]plugin_driver.RoundAsk = undefined;
    var rounds: [MAX_BATCH_GROUP]abi.Round = undefined;
    var greedy = true;
    for (slots, 0..) |slot, k| {
        const gen = &slot.legacy_gen.?;
        if (!servesInGroup(gen)) return false;
        greedy = greedy and gen.sampling.temperature < 0.01;
        ctxs[k] = &gen.ctx;
        params[k] = gen.sampling;
    }
    var draws: GroupDraw = .{ .params = params[0..n], .s = xfm.s };
    const sampler: abi.Sampler = .{ .ctx = &draws, .pick = &drawGroup };
    for (slots, asks[0..n]) |slot, *ask| {
        const gen = &slot.legacy_gen.?;
        try plugin_settle.activate(xfm, &gen.ctx);
        ask.* = .{
            .cap = 0,
            .stops = gen.dsparkStops(),
            .sampler = if (greedy) null else &sampler,
            .last = drafts_next or gen.step + 1 >= gen.max_tokens or gen.completion_tokens + 1 >= slot.max_tokens or slot.cancelled.load(.acquire),
        };
    }
    plugin_driver.nativeStepGroup(xfm, ctxs[0..n], t1s, asks[0..n], rounds[0..n]) catch |e| return if (e == error.PluginStepGroupUnsupported) false else e;
    for (slots, rounds[0..n], out) |slot, *r, *id| {
        if (r.n != 1) return error.PluginForwardFailed;
        slot.legacy_gen.?.sampling.draw +%= 1;
        id.* = @intCast(r.next_token);
    }
    return true;
}

/// `Forward.sampler` of one step of `gen`: draw number `at`, still lazy, also where the step runs again.
const Draw = struct { gen: *Generator, at: @FieldType(@FieldType(Generator, "sampling"), "draw") };

fn draw(ctx: *anyopaque, logits: abi.Array, id: *abi.Array) callconv(.c) abi.Verdict {
    const d: *const Draw = @ptrCast(@alignCast(ctx));
    const gen = d.gen;
    gen.sampling.draw = d.at;
    var row = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(row);
    if (mlx.mlx_reshape(&row, .{ .ctx = logits.ctx }, &.{ 1, 1, -1 }, 3, gen.xfm.s) != 0) return .refuse(.failed, "the logits are not one row");
    const picked = gen.sampleLazy(row);
    if (picked.ctx == null) return .refuse(.failed, "the sampler gave no token");
    id.* = .{ .ctx = picked.ctx };
    return .ok;
}

/// One step from a decided token outside the state; what the serial pipeline left in flight is published first.
pub fn next(gen: *Generator, allocator: std.mem.Allocator) !?u32 {
    const token = switch (try gen.drainPipelineForSpec(allocator)) {
        .drained => |t| t,
        .stopped => {
            if (gen.ssmWrittenInPlace() or gen.xfm.ownsModuleDecodeState()) {
                gen.forwarded_stop = .{ gen.next_token_id, 0 };
                gen.forwarded_stop_len = 1;
            }
            return null;
        },
        .stay_disabled => return error.PipelineHalfState,
        .already_clean => blk: {
            if (try gen.checkStop()) return null;
            try plugin_settle.activate(gen.xfm, &gen.ctx);
            const t = gen.next_token_id;
            var own: Draw = .{ .gen = gen, .at = gen.sampling.draw };
            const sampler: abi.Sampler = .{ .ctx = &own, .pick = &draw };
            const r = try plugin_driver.nativeRound(gen.xfm, &gen.ctx, t, .{ .cap = 0, .stops = gen.dsparkStops(), .sampler = if (pickOf(gen) == .sampled) &sampler else null });
            try gen.generated_ids.append(allocator, t);
            gen.ctx.cache.step = @intCast(r.position);
            gen.advanceStep(1);
            gen.next_token_id = r.next_token;
            break :blk t;
        },
    };
    if (!gen.dspark_enabled) gen.plain_step_at = gen.step;
    return token;
}

/// Whether the pending token is one the serial pipeline would have forwarded already.
pub fn held(gen: *const Generator) bool {
    return !gen.has_pending_logits and !gen.has_pending_token and gen.plain_step_at == gen.step;
}
