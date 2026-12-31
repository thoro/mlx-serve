//! A model's `tool_reminder` setting: a text behind every batch of tool results, asking for more work per answer.
//! It goes into the rendered prompt only. Earlier reminders never change, so a longer chat still begins with the shorter one.

const std = @import("std");
const Message = @import("types.zig").Message;

/// `"tool_reminder": true`. `{step}` = the answers so far.
pub const default_text =
    \\<system-reminder>
    \\Step {step} is done. Aim to finish what is left in at most 4 more answers, however long this session has been:
    \\1. Name everything you still need to know. Ask for all of it in this answer: 5 to 15 tool calls side by side.
    \\2. Then make every change, code and tests, in one answer.
    \\3. Then run all tests and checks in one answer, and correct everything they show in one answer.
    \\What stands above is still valid: do not read it again. Leave nothing out: few answers, not less work.
    \\</system-reminder>
;

/// `messages` with `text` behind each run of tool results: at the end of the user turn that follows, else as a user
/// turn of its own. The slices live in `arena` or in `messages`.
pub fn apply(arena: std.mem.Allocator, messages: []const Message, text: []const u8, separator: []const u8) ![]const Message {
    var out: std.ArrayList(Message) = .empty;
    var step: usize = 0;
    var after_tools = false;
    for (messages) |m| {
        const tool = std.mem.eql(u8, m.role, "tool");
        if (after_tools and !tool) {
            after_tools = false;
            if (std.mem.eql(u8, m.role, "user")) {
                var turn = m;
                turn.content = try std.mem.concat(arena, u8, &.{ m.content, if (m.content.len > 0) separator else "", try fill(arena, text, step) });
                try out.append(arena, turn);
                continue;
            }
            try out.append(arena, .{ .role = "user", .content = try fill(arena, text, step) });
        }
        if (std.mem.eql(u8, m.role, "assistant")) step += 1;
        after_tools = tool;
        try out.append(arena, m);
    }
    if (after_tools) try out.append(arena, .{ .role = "user", .content = try fill(arena, text, step) });
    return out.items;
}

fn fill(arena: std.mem.Allocator, text: []const u8, step: usize) ![]const u8 {
    return std.mem.replaceOwned(u8, arena, text, "{step}", try std.fmt.allocPrint(arena, "{d}", .{step}));
}

// ── tests ──

test "tool_reminder: one text behind each run of tool results, and a longer chat begins with the shorter one" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const chat = [_]Message{
        .{ .role = "system", .content = "s" },       .{ .role = "user", .content = "do it" },
        .{ .role = "assistant", .content = "" },     .{ .role = "tool", .content = "r1" },
        .{ .role = "tool", .content = "r2" },        .{ .role = "assistant", .content = "" },
        .{ .role = "tool", .content = "r3" },        .{ .role = "user", .content = "and this" },
        .{ .role = "assistant", .content = "done" }, .{ .role = "user", .content = "next" },
    };
    const got = try apply(a, &chat, "n{step}", "\n\n");
    const want = [_][2][]const u8{
        .{ "system", "s" },  .{ "user", "do it" }, .{ "assistant", "" }, .{ "tool", "r1" },             .{ "tool", "r2" },
        .{ "user", "n1" },   .{ "assistant", "" }, .{ "tool", "r3" },    .{ "user", "and this\n\nn2" }, .{ "assistant", "done" },
        .{ "user", "next" },
    };
    try std.testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| {
        try std.testing.expectEqualStrings(w[0], g.role);
        try std.testing.expectEqualStrings(w[1], g.content);
    }
    const shorter = try apply(a, chat[0..5], "n{step}", "\n\n");
    try std.testing.expectEqual(@as(usize, 6), shorter.len);
    for (shorter, got[0..6]) |s, g| try std.testing.expectEqualStrings(s.content, g.content);
}
