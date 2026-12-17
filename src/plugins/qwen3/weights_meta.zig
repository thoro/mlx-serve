//! The weight names qwen3's load reads, as pure predicates over tensor names (MLX-free): the parse decides the GB10
//! join from the shard headers with them (`Caps.embed_pads`), the load from its tensors, so admission and the load
//! read one rule.

const std = @import("std");

/// The prefixes tried after the caller's own, in the engine's order (`resolveWeightPrefix`).
const fallbacks = [_][]const u8{ "language_model.model", "model.language_model", "model" };

/// The decoder prefix whose `leaf` the pack holds: `preferred`, else the first of `fallbacks`.
/// `has(ctx, name)` answers whether tensor `name` is in the pack.
pub fn prefixOf(preferred: []const u8, leaf: []const u8, ctx: anytype, comptime has: fn (@TypeOf(ctx), []const u8) bool) ?[]const u8 {
    var nb: [96]u8 = undefined;
    for ([_][]const u8{ preferred, fallbacks[0], fallbacks[1], fallbacks[2] }) |p| {
        const key = std.fmt.bufPrint(&nb, "{s}.{s}", .{ p, leaf }) catch continue;
        if (has(ctx, key)) return p;
    }
    return null;
}

/// The seven projections of a dense layer the GB10 join pads.
pub const projections = [_][]const u8{ "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj" };

/// The names an LM head goes by under `prefix`: the decoder's own (`language_model` for the nested layout) and the root.
pub fn headKeys(buf: *[160]u8, prefix: []const u8) [2][]const u8 {
    const nested = if (std.mem.eql(u8, prefix, "language_model.model")) "language_model" else prefix;
    const own = std.fmt.bufPrint(buf, "{s}.lm_head.weight", .{nested}) catch "lm_head.weight";
    return .{ own, "lm_head.weight" };
}

test "weights_meta: the prefix is the caller's, else the engine's fallback order (a nested decoder before a flat one)" {
    const Set = struct {
        names: []const []const u8,
        fn has(s: @This(), name: []const u8) bool {
            for (s.names) |n| if (std.mem.eql(u8, n, name)) return true;
            return false;
        }
    };
    // qwen3_5's preference missing, both others present: the nested decoder, as on main.
    const both: Set = .{ .names = &.{ "model.embed_tokens.weight", "model.language_model.embed_tokens.weight" } };
    try std.testing.expectEqualStrings("model.language_model", prefixOf("language_model.model", "embed_tokens.weight", both, Set.has).?);
    try std.testing.expectEqualStrings("model", prefixOf("model", "embed_tokens.weight", both, Set.has).?);
    try std.testing.expect(prefixOf("model", "embed_tokens.weight", Set{ .names = &.{} }, Set.has) == null);
}

test "weights_meta: the head's names under each prefix" {
    var buf: [160]u8 = undefined;
    try std.testing.expectEqualStrings("model.lm_head.weight", headKeys(&buf, "model")[0]);
    try std.testing.expectEqualStrings("language_model.lm_head.weight", headKeys(&buf, "language_model.model")[0]);
    try std.testing.expectEqualStrings("lm_head.weight", headKeys(&buf, "model")[1]);
}
