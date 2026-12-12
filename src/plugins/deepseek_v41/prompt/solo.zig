//! The resident single-Mac prompt. Naming any of the original lift tokens isolates that set for measurement.
const std = @import("std");
const env = @import("../../../env.zig");

pub const Mode = enum {
    off,
    isolated,
    all,

    pub fn select(eligible: bool) Mode {
        if (!eligible or env.on(.DSV41_SOLO_OFF)) return .off;
        inline for (.{
            .DSV41_SOLO_HC,       .DSV41_SOLO_COMBINE, .DSV41_SOLO_CSORT,      .DSV41_SOLO_FP4_GU,
            .DSV41_SOLO_WHOLE,    .DSV41_SOLO_WOA4,    .DSV41_SOLO_DENSE_KEEP, .DSV41_SOLO_POOL,
            .DSV41_SOLO_POOL_CAP,
        }) |token| if (env.on(token)) return .isolated;
        return .all;
    }

    pub fn on(mode: Mode, comptime token: @EnumLiteral()) bool {
        return mode == .all or (mode == .isolated and env.on(token));
    }

    // The pool and reader are width-independent. The automatic compute paths assume unsliced release weights.
    pub fn forWidths(mode: Mode, cfg: anytype) Mode {
        if (mode != .all) return mode;
        return if (cfg.hidden_size == 5120 and cfg.num_attention_heads == 64 and cfg.moe_intermediate_size == 2304) .all else .off;
    }
};

pub const wide_rows = 16384;

// Join two complete 8192-row calls only. A shorter second call keeps its original router and expert shapes.
pub fn chunkRows(left: usize) usize {
    const merge = @import("../../../sdk/bases/run.zig").TAIL_MERGE_MAX;
    if (left == wide_rows or left >= wide_rows + merge) return wide_rows;
    return if (left >= wide_rows / 2 + merge) wide_rows / 2 else left;
}

pub fn hasRoom() bool {
    return roomForCopies(std.process.totalSystemMemory() catch return false);
}

fn roomForCopies(bytes: u64) bool {
    return bytes >= 384 << 30;
}

test "dsv41 solo defaults respect the off switch, isolated lifts and split loads" {
    const unset = env.override(.MLX_SERVE_DIAG, null);
    defer unset.restore();
    try std.testing.expectEqual(Mode.all, Mode.select(true));
    try std.testing.expectEqual(Mode.off, Mode.select(false));
    const one = env.override(.MLX_SERVE_DIAG, "dsv41-solo-hc");
    defer one.restore();
    try std.testing.expect(Mode.select(true).on(.DSV41_SOLO_HC) and !Mode.select(true).on(.DSV41_SOLO_WHOLE));
    const off = env.override(.MLX_SERVE_DIAG, "dsv41-solo-hc,dsv41-solo-off");
    defer off.restore();
    try std.testing.expectEqual(Mode.off, Mode.select(true));
}

test "dsv41 solo defaults: only the full head and expert widths get the release prompt kernels" {
    var cfg = .{ .hidden_size = @as(u32, 5120), .num_attention_heads = @as(u32, 64), .moe_intermediate_size = @as(u32, 2304) };
    try std.testing.expectEqual(Mode.all, Mode.all.forWidths(&cfg));
    try std.testing.expectEqual(Mode.off, Mode.off.forWidths(&cfg));
    cfg.num_attention_heads /= 2;
    try std.testing.expectEqual(Mode.off, Mode.all.forWidths(&cfg));
    cfg.num_attention_heads = 64;
    cfg.moe_intermediate_size /= 2;
    try std.testing.expectEqual(Mode.off, Mode.all.forWidths(&cfg));
    try std.testing.expectEqual(Mode.isolated, Mode.isolated.forWidths(&cfg));
}

test "dsv41 solo memory: a 384 GiB minimum for the extra copies and enlarged pool" {
    try std.testing.expect(!roomForCopies(0));
    try std.testing.expect(!roomForCopies((384 << 30) - 1));
    try std.testing.expect(roomForCopies(384 << 30));
    try std.testing.expect(roomForCopies(512 << 30));
}
