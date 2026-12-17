//! A GLM rank owns one cursor. The ordered tensor steps supply the same prompt boundaries on both ranks.
const std = @import("std");
const env = @import("../../../env.zig");
const Rotation = @This();

pub const Arm = enum { off, route, mhc, groups, single, window, down, lift, all, off2, last, order, exchange, split, both };
const capacity = 256;
pub const max_bytes = capacity * 9;
arms: [capacity]Arm = undefined,
len: usize = 0,
cursor: usize = 0,
n: u64 = 0,

pub fn raw() []const u8 {
    return env.span(.GLM5_TP_ROTATE) orelse "";
}

pub fn read() !Rotation {
    const list = raw();
    if (list.len == 0) return .{};
    if (env.on(.GLM5_TP_PROFILE) or env.onValue(env.byName("GLM5_TP_PROFILE"))) return error.GlmRotationProfile;
    var r: Rotation = .{};
    var names = std.mem.splitScalar(u8, list, ',');
    while (names.next()) |name| {
        if (r.len == capacity) return error.GlmRotationTooLong;
        r.arms[r.len] = std.meta.stringToEnum(Arm, name) orelse return error.GlmRotationArm;
        r.len += 1;
    }
    return r;
}

pub fn uses(r: *const Rotation, arm: Arm) bool {
    return has(r.arms[0..r.len], arm);
}

fn has(arms: []const Arm, arm: Arm) bool {
    for (arms) |a| if (a == arm or a == .all) return true;
    return false;
}

pub fn prepare(r: *const Rotation, o: anytype) void {
    if (r.len != 0) apply(r.arms[0..r.len], o);
}

pub fn off(o: anytype) void {
    apply(&.{}, o);
}

fn apply(arms: []const Arm, o: anytype) void {
    o.kda160 = false;
    o.route_fuse = has(arms, .route);
    o.mhc_one = has(arms, .mhc);
    o.wide_groups = has(arms, .groups);
    o.kda_single = has(arms, .single);
    o.kda_window = has(arms, .window);
    o.down_2x2 = has(arms, .down);
    o.keep_lift = has(arms, .lift);
    o.last_rows = false;
    o.row_split = .off;
    for (arms) |arm| switch (arm) {
        .last => o.last_rows = true,
        .both => {
            o.last_rows = true;
            o.row_split = .split;
        },
        .split => o.row_split = .split,
        .exchange => if (o.row_split != .split) {
            o.row_split = .exchange;
        },
        .order => if (o.row_split == .off) {
            o.row_split = .order;
        },
        else => {},
    };
}

pub fn start(r: *Rotation, pos: u32, rows: u32, o: anytype) ?Arm {
    if (pos != 0 or r.len == 0) return null;
    r.n += 1;
    var arm: Arm = .off;
    if (rows > 16 and rows != 2049) {
        arm = r.arms[r.cursor];
        r.cursor = (r.cursor + 1) % r.len;
    }
    apply(&.{arm}, o);
    return arm;
}
