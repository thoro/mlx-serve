//! A GLM rank owns one cursor. The ordered tensor steps supply the same chunk boundaries on both ranks.
const std = @import("std");
const env = @import("../../../env.zig");
const Rotation = @This();

pub const Arm = enum { off, route, mhc, groups, single, window, down, lift, all, off2, set, last };
const Suffix = enum { none, select, select_last, select_last_index };
const Entry = struct { arm: Arm, suffix: Suffix = .none };
const capacity = 512;
const default_arm = "set+select+last+index";
pub const max_bytes = capacity * (default_arm.len + 1) - 1;
arms: [capacity]Entry = undefined,
len: usize = 0,
cursor: usize = 0,
n: u64 = 0,
suffix: []const u8 = "",

/// A fixed switch inherits SET unless explicitly enabled or disabled. Rotation names its own switches.
pub fn setFlag(comptime flag: @EnumLiteral()) bool {
    return if (env.notOff(.GLM5_TP_SET)) env.notOff(flag) else env.on(flag);
}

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
        const end = std.mem.indexOfScalar(u8, name, '+') orelse name.len;
        const arm = std.meta.stringToEnum(Arm, name[0..end]) orelse return error.GlmRotationArm;
        const tail = name[end..];
        const suffix: Suffix = if (tail.len == 0) .none else if (std.mem.eql(u8, tail, "+select"))
            .select
        else if (arm == .set and std.mem.eql(u8, tail, "+select+last"))
            .select_last
        else if (arm == .set and std.mem.eql(u8, tail, "+select+last+index"))
            .select_last_index
        else
            return error.GlmRotationArm;
        r.arms[r.len] = .{ .arm = arm, .suffix = suffix };
        r.len += 1;
    }
    return r;
}

pub fn uses(r: *const Rotation, arm: Arm) bool {
    return has(r.arms[0..r.len], arm);
}

fn has(arms: []const Entry, arm: Arm) bool {
    for (arms) |a| {
        if (a.arm == arm) return true;
        if (a.arm == .all) switch (arm) {
            .route, .mhc, .groups, .single, .window, .down, .lift => return true,
            else => {},
        };
    }
    return false;
}

pub fn prepare(r: *const Rotation, o: anytype) void {
    if (r.len != 0) apply(r.arms[0..r.len], o);
}

pub fn off(o: anytype) void {
    apply(&.{}, o);
}

/// Match the configured switches before the chunk's position and width gates.
pub fn fixedName(o: anytype) []const u8 {
    if (!o.set) return "custom";
    var expected = o;
    apply(&.{.{ .arm = .set, .suffix = if (o.index_split) .select_last_index else .select_last }}, &expected);
    if (!std.meta.eql(o, expected)) return "custom";
    return if (o.index_split) default_arm else "set+select+last";
}

fn apply(arms: []const Entry, o: anytype) void {
    o.dsa_select = false;
    o.index_split = false;
    o.last_rows = has(arms, .last);
    for (arms) |a| {
        if (a.suffix != .none) o.dsa_select = true;
        if (a.suffix == .select_last or a.suffix == .select_last_index) o.last_rows = true;
        if (a.suffix == .select_last_index) o.index_split = true;
    }
    o.route_fuse = has(arms, .route);
    o.mhc_one = has(arms, .mhc);
    o.wide_groups = has(arms, .groups);
    o.kda_single = has(arms, .single);
    o.kda_window = has(arms, .window);
    o.down_2x2 = has(arms, .down);
    o.keep_lift = has(arms, .lift);
    if (has(arms, .set)) o.includeSet(o.dsa_select);
}

pub fn start(r: *Rotation, pos: u32, rows: u32, o: anytype) ?Arm {
    if (rows <= 16) return null;
    if (r.len == 0) {
        o.* = o.gated(pos, rows);
        return null;
    }
    r.n += 1;
    var entry = Entry{ .arm = .off };
    if (rows != 2049) {
        entry = r.arms[r.cursor];
        r.cursor = (r.cursor + 1) % r.len;
    }
    r.suffix = switch (entry.suffix) {
        .none => "",
        .select => "+select",
        .select_last => "+select+last",
        .select_last_index => "+select+last+index",
    };
    apply(&.{entry}, o);
    if (entry.arm == .set) o.* = o.gated(pos, rows);
    return entry.arm;
}
