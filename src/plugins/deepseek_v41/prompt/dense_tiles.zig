//! Threadgroup schedules for the prompt's regular NAX GEMMs.
const std = @import("std");

pub const Op = enum { wo_a, wq_b };
pub const Plan = std.EnumArray(Op, ?Variant);
pub const off = Plan.initFill(null);
/// A tensor pair's plans: `wo_a` in column bands and `wq_b` on its own threadgroup schedule.
pub const pair = Plan.init(.{ .wo_a = .woa4, .wq_b = .wqb2 });
/// 128 rows by 64 weight rows, the weight tile 128 deep in threadgroup memory (17 KB): `dsv41-dense-staged`'s tile for
/// wq_b, wo_b, q_kv and the shared expert's gate/up (gate_gemm.zig `Staged`).
pub const staged_tile: Tile = schedule(128, 64, 128, 2);
pub const Tile = struct { bm: u16, bn: u16, bk: u16, wm: u8, wn: u8, swz: u8 };

fn schedule(bm: u16, bn: u16, bk: u16, swz: u8) Tile {
    return .{ .bm = bm, .bn = bn, .bk = bk, .wm = @intCast(bm / 32), .wn = @intCast(bn / 32), .swz = swz };
}

pub const Variant = enum {
    woa4,
    wqb2,
    staged,
    /// MLX's own pick on the Ultra (64 x 128 x 512, swizzle 2) on the in-tree loop: `dsv41-dense-memfed`'s routing.
    ultra,

    pub fn op(v: Variant) Op {
        return switch (v) {
            .woa4 => .wo_a,
            .wqb2, .staged, .ultra => .wq_b,
        };
    }

    pub fn tile(v: Variant) ?Tile {
        return switch (v) {
            .woa4 => null, // MLX batches independent output bands.
            .wqb2 => schedule(64, 128, 256, 0),
            .staged => staged_tile,
            .ultra => schedule(64, 128, 512, 2),
        };
    }

    // BF16 projections at the pair's widths. Leave short, thin and split-K dispatches to MLX.
    pub fn serves(v: Variant, m: usize, n: usize, k: usize) bool {
        if (m < 1024 or !mlxRegular(@intCast(m), @intCast(n), @intCast(k))) return false;
        return switch (v) {
            .wqb2 => n == 16384 and k == 1280,
            .staged, .ultra => true,
            else => false,
        };
    }
};

/// MLX's regular NAX kernel vs its large-K split, for a single matrix.
pub fn mlxRegular(m: u32, n: u32, k: u32) bool {
    const mx = @max(m, n);
    return !(k >= 3 * mx or (mx <= 1024 and k > 2 * mx));
}

test "dsv41 dense tile plans preserve each SIMD tile and admit only regular release GEMMs" {
    for (std.enums.values(Variant)) |variant| if (variant.tile()) |t| {
        try std.testing.expectEqual(@as(u16, 32), t.bm / t.wm);
        try std.testing.expectEqual(@as(u16, 32), t.bn / t.wn);
        try std.testing.expect(t.bk != 0 and t.bk % 32 == 0);
        try std.testing.expect(@as(u32, t.wm) * t.wn <= 32);
    };
    try std.testing.expect(Variant.wqb2.serves(4096, 16384, 1280));
    try std.testing.expect(!Variant.wqb2.serves(128, 16384, 1280));
    try std.testing.expect(!Variant.woa4.serves(4096, 16384, 1280));
    try std.testing.expectEqual(Variant.woa4, pair.get(.wo_a).?);
    try std.testing.expectEqual(Variant.wqb2, pair.get(.wq_b).?);
}
