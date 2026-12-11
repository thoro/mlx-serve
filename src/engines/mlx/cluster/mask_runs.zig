//! True intervals of a vocabulary mask. Each mask starts with a u32 count then that many [lo, hi) pairs.
const std = @import("std");

pub fn encode(mask: []const bool, out: []u8) ?usize {
    if (out.len < 4 or mask.len > std.math.maxInt(u32)) return null;
    const bytes = std.mem.sliceAsBytes(mask);
    var n: usize = 4;
    var start: usize = 0;
    while (std.mem.findScalarPos(u8, bytes, start, 1)) |lo| {
        if (n + 8 > out.len) return null;
        const hi = std.mem.findScalarPos(u8, bytes, lo, 0) orelse mask.len;
        std.mem.writeInt(u32, out[n..][0..4], @intCast(lo), .little);
        std.mem.writeInt(u32, out[n + 4 ..][0..4], @intCast(hi), .little);
        n += 8;
        start = hi;
    }
    std.mem.writeInt(u32, out[0..4], @intCast((n - 4) / 8), .little);
    return n;
}

pub fn decode(body: []const u8, mask: []bool) !usize {
    if (body.len < 4) return error.DistBadMessage;
    const count: usize = std.mem.readInt(u32, body[0..4], .little);
    if (count > (body.len - 4) / 8) return error.DistBadMessage;
    @memset(mask, false);
    var last: usize = 0;
    for (0..count) |j| {
        const pair = body[4 + 8 * j ..];
        const lo = std.mem.readInt(u32, pair[0..4], .little);
        const hi = std.mem.readInt(u32, pair[4..8], .little);
        if (lo < last or hi <= lo or hi > mask.len) return error.DistBadMessage;
        @memset(mask[lo..hi], true);
        last = hi;
    }
    return 4 + 8 * count;
}

test "tensor inline masks preserve two vocabulary masks and decline a full packet" {
    const t = std.testing;
    const mask = try t.allocator.alloc(bool, 129280);
    defer t.allocator.free(mask);
    const got = try t.allocator.alloc(bool, mask.len);
    defer t.allocator.free(got);
    @memset(mask, false);
    mask[0] = true;
    mask[125001] = true;
    @memset(mask[128977..], true);
    var body: [32]u8 = undefined;
    const n = encode(mask, &body).?;
    try t.expectEqual(28, n);
    try t.expect(encode(mask, body[0 .. n - 1]) == null);
    @memset(got, false);
    try t.expectEqual(4, encode(got, body[n..]).?);
    try t.expectEqual(n, try decode(&body, got));
    try t.expectEqualSlices(bool, mask, got);
    mask[0] = false;
    try t.expect(!std.mem.eql(bool, mask, got));
    try t.expectEqual(4, try decode(body[n..], got));
    try t.expect(std.mem.allEqual(bool, got, false));
    try t.expectError(error.DistBadMessage, decode(body[0 .. n - 1], got));
    try t.expectError(error.DistBadMessage, decode(&body, got[0 .. got.len - 1]));
    std.mem.writeInt(u32, body[12..16], 0, .little);
    try t.expectError(error.DistBadMessage, decode(&body, got));
}
