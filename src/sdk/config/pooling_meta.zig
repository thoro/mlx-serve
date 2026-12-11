//! A pack's pooling as its own metadata declares it: config.json's `pooling_mode` and the sentence-transformers
//! `1_Pooling/config.json` sidecar. The host's config (`sdk/config/model.zig`) and qwen3's GB10 join read it here, so
//! the padding admission bills and the padding the loader makes follow one decision.

const std = @import("std");

/// Sentence-transformers pooling operation for embedding requests (issue
/// #116): masked mean over real positions, the CLS token (position 0), or the
/// last real (non-padding) token. Every mode is followed by L2 normalization.
pub const Mode = enum {
    mean,
    cls,
    last_token,

    pub fn fromString(s: []const u8) ?Mode {
        if (std.mem.eql(u8, s, "mean")) return .mean;
        if (std.mem.eql(u8, s, "cls")) return .cls;
        if (std.mem.eql(u8, s, "last_token")) return .last_token;
        return null;
    }
};

/// Parse a sentence-transformers `1_Pooling/config.json`. Returns the pooling
/// mode when the file declares one we implement, null when the content isn't a
/// pooling config at all (malformed JSON, unrelated object — best-effort, like
/// generation_config.json), and `error.UnsupportedPoolingMode` when the file
/// DOES declare pooling but only modes we don't implement (weighted-mean,
/// max): serving those checkpoints mean-pooled would be silent corruption.
pub fn parseSidecar(content: []const u8) !?Mode {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), content, .{}) catch return null;
    if (parsed != .object) return null;
    const obj = parsed.object;

    const getBool = struct {
        fn get(o: std.json.ObjectMap, key: []const u8) bool {
            if (o.get(key)) |v| {
                if (v == .bool) return v.bool;
            }
            return false;
        }
    }.get;
    // ST configs set exactly one mode true; check ours most-specific first.
    if (getBool(obj, "pooling_mode_lasttoken")) return .last_token;
    if (getBool(obj, "pooling_mode_cls_token")) return .cls;
    if (getBool(obj, "pooling_mode_mean_tokens")) return .mean;
    // ST 6 names the mode in one string instead of a boolean per mode.
    if (obj.get("pooling_mode")) |v| if (v == .string) {
        if (std.mem.eql(u8, v.string, "mean")) return .mean;
        if (std.mem.eql(u8, v.string, "cls")) return .cls;
        if (std.mem.eql(u8, v.string, "lasttoken")) return .last_token;
        return error.UnsupportedPoolingMode;
    };
    // Declares pooling, but none we support → refuse rather than mean-pool.
    var it = obj.iterator();
    while (it.next()) |e| {
        if (std.mem.startsWith(u8, e.key_ptr.*, "pooling_mode_")) return error.UnsupportedPoolingMode;
    }
    return null;
}

/// The reason a plugin declines a pack whose metadata names a mode this server does not implement; the host fails
/// such a load as `UnsupportedPoolingMode` (`plugin/config.bindServed`).
pub const unsupported_why = "a pooling mode the server does not implement";

/// The largest `1_Pooling/config.json` either reader takes; a larger one declares nothing.
pub const SIDECAR_MAX: usize = 1024 * 1024;

/// The pooling mode a pack's metadata declares: config.json's `pooling_mode` (`key`, the field's JSON value) when it
/// is a string, else the `1_Pooling/config.json` content (`sidecar`). A mode this server does not implement is an
/// error, never a fallback; a folder name never counts.
pub fn resolve(key: ?std.json.Value, sidecar: ?[]const u8) error{UnsupportedPoolingMode}!?Mode {
    if (key) |v| if (v == .string) return Mode.fromString(v.string) orelse error.UnsupportedPoolingMode;
    return parseSidecar(sidecar orelse return null);
}

test "pooling_meta: an explicit mode decides and an unsupported one is refused; else the sidecar, an empty one declaring nothing" {
    const t = std.testing;
    const last = "{\"pooling_mode_lasttoken\": true}";
    try t.expectEqual(@as(?Mode, .last_token), try resolve(.{ .string = "last_token" }, null));
    try t.expectError(error.UnsupportedPoolingMode, resolve(.{ .string = "max" }, last));
    try t.expectEqual(@as(?Mode, .cls), try resolve(.{ .string = "cls" }, last));
    try t.expectEqual(@as(?Mode, .last_token), try resolve(.null, last));
    try t.expectEqual(@as(?Mode, .last_token), try resolve(null, last));
    try t.expectEqual(@as(?Mode, null), try resolve(null, "{}"));
    try t.expectEqual(@as(?Mode, null), try resolve(null, "not json"));
    try t.expectEqual(@as(?Mode, null), try resolve(null, null));
    try t.expectError(error.UnsupportedPoolingMode, resolve(null, "{\"pooling_mode_max_tokens\": true}"));
}
