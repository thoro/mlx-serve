//! A plain step the served model runs itself (`NativeDrafter.plain_rounds`): a round without drafts, its pick included.

const std = @import("std");
const Generator = @import("generator.zig").Generator;
const dsparkArmFor = @import("../spec/dspark.zig").dsparkArmFor;
const plugin_driver = @import("../plugin/driver.zig");
const plugin_settle = @import("../plugin/settle.zig");
const abi = @import("../../../abi/plugin.zig");
const mlx = @import("../../../mlx/ffi.zig");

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
    const mask = if (gen.sampling.suppress_mask) |m| m.ctx else null;
    if (mask != if (gen.xfm.suppress_mask) |m| m.ctx else null) return null;
    switch (dsparkArmFor(asked, gen.logprobs_n)) {
        .greedy => return .greedy,
        .stochastic => {},
        .off => return null,
    }
    // A temperature that changes with the thinking is the serial pipeline's to follow.
    if (asked.think_bound != null and (asked.thinking_temperature orelse asked.temperature) != asked.temperature) return null;
    return if (plugin_driver.nativePlainSampled(gen.xfm)) .sampled else null;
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
