//! Private DSpark comparison. Exact native f32 prices shared by a pair of identical hosts.
const std = @import("std");
const Ladder = @import("../../../sdk/spec/rounds.zig").Ladder;
const Prices = [23]f32;

pub fn encode(l: Ladder) [184]u8 {
    const prices: Prices = .{l.plain} ++ l.copies ++ l.drafts[0..6].*;
    return std.fmt.bytesToHex(std.mem.asBytes(&prices), .lower);
}
pub fn apply(l: Ladder, value: []const u8) ?Ladder {
    if (l.block != 5) return null;
    if (std.mem.eql(u8, value, "record")) return l;
    if (value.len != 184) return null;
    var prices: Prices = undefined;
    _ = std.fmt.hexToBytes(std.mem.asBytes(&prices), value) catch return null;
    for (prices) |ms| if (!std.math.isFinite(ms) or ms <= 0) return null;
    var out = l;
    out.plain = prices[0];
    @memcpy(&out.copies, prices[1..17]);
    @memcpy(out.drafts[0..6], prices[17..23]);
    return out;
}

test "private DSpark price fixture preserves every used float, validates block and ignores inactive cells" {
    const prior: Ladder = .{ .block = 5, .plain = 12.4321, .copies = @splat(1.25), .drafts = @splat(2.5) };
    var measured = prior;
    measured.plain = 11;
    measured.copies[15] = 45;
    measured.drafts[5] = 27.12345;
    measured.drafts[6] = 81;
    const saved = encode(prior);
    const got = apply(measured, &saved).?;
    try std.testing.expectEqual(prior.plain, got.plain);
    try std.testing.expectEqualSlices(f32, &prior.copies, &got.copies);
    try std.testing.expectEqualSlices(f32, prior.drafts[0..6], got.drafts[0..6]);
    try std.testing.expectEqual(measured.drafts[6], got.drafts[6]);
    try std.testing.expectEqualDeep(measured, apply(measured, "record").?);
    try std.testing.expect(apply(measured, "bad") == null);
    try std.testing.expect(apply(measured, &(@as([184]u8, @splat('z')))) == null);
    measured.plain = std.math.inf(f32);
    try std.testing.expect(apply(prior, &encode(measured)) == null);
    measured.block = 4;
    try std.testing.expect(apply(measured, &saved) == null);
}
