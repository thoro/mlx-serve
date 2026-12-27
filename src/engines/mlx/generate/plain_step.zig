//! A plain step the served model runs itself (`NativeDrafter.plain_rounds`): a round without drafts, its pick included.

const std = @import("std");
const Generator = @import("generator.zig").Generator;
const dsparkArmFor = @import("../spec/dspark.zig").dsparkArmFor;
const plugin_driver = @import("../plugin/driver.zig");
const plugin_settle = @import("../plugin/settle.zig");

/// Whether this request's next plain step is the model's own. The model picks greedily under its own mask, at the
/// cache's position, and hands back no logits: a request that asks for more stays on the serial pipeline.
pub fn serves(gen: *const Generator) bool {
    if (!gen.dflashCanPipeline() or !plugin_driver.nativePlainRounds(gen.xfm)) return false;
    var asked = gen.sampling;
    asked.temperature = gen.answer_temperature;
    // With drafts off the sampler breaks a top-k of 1's ties, not the argmax.
    if (!gen.dspark_enabled) asked.top_k = 0;
    if (dsparkArmFor(asked, gen.logprobs_n) != .greedy or gen.ctx.mrope_pos != null) return false;
    const mask = if (gen.sampling.suppress_mask) |m| m.ctx else null;
    return mask == if (gen.xfm.suppress_mask) |m| m.ctx else null;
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
            const r = try plugin_driver.nativeRound(gen.xfm, &gen.ctx, t, .{ .cap = 0, .stops = gen.dsparkStops() });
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
