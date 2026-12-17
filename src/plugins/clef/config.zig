//! Clef's joint head marker outranks the underlying Qwen chat model's type claim.

const std = @import("std");
const abi = @import("../../abi/media.zig");
const bill = @import("../../sdk/media/bill.zig");
const ple = @import("../../sdk/weights/pack_index.zig");

pub const plugin = @import("../../sdk/plugin.zig").Plugin{
    .name = "clef",
    .kind = .media,
    .claims = &model_types,
    .gate_models = &.{},
};

pub const modality: abi.Modality = .decision;

pub const model_types = [_][]const u8{"clef"};

pub fn claims(model_type: abi.Str, dir: *const abi.PackDir) callconv(.c) abi.Claim {
    const base = model_type.slice();
    if (!std.mem.eql(u8, base, "qwen3_5") and !std.mem.eql(u8, base, "qwen3_5_text") and !std.mem.eql(u8, base, "qwen4_moe")) return .no;
    return if (dir.has("joint_head_config.json")) .by_marker else .no;
}

/// No completeness marker: the pack counts as discovered (legacy had none).
pub const required_file = "";

pub fn caps(dir: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
    _ = dir;
    out.* = .{};
}

pub fn billLoad(dir: *const abi.PackDir, m: *const abi.Machine) callconv(.c) u64 {
    _ = m;
    const total = bill.safetensorsIn(dir, "");
    const paged = pagedBytes(dir) catch return total;
    return if (paged < total) total - paged else total;
}

// Qwen4 reads n-gram rows on demand. A shard can contain both the table and resident weights.
fn pagedBytes(dir: *const abi.PackDir) !u64 {
    const index = "model.safetensors.index.json";
    if (!dir.has(index)) return 0;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var why: abi.Verdict = .{};
    const bytes = dir.readFile(index, try a.alloc(u8, 16 << 20), &why) orelse return 0;
    if (std.mem.indexOf(u8, bytes, "ngram_embedding") == null) return 0;
    const Index = struct { weight_map: std.json.ArrayHashMap([]const u8) };
    const idx = try std.json.parseFromSliceLeaky(Index, a, bytes, .{ .ignore_unknown_fields = true });
    const Header = std.json.ArrayHashMap(struct { data_offsets: [2]u64 = .{ 0, 0 } });
    const buf = try a.alloc(u8, 16 << 20);
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    var total: u64 = 0;
    var it = idx.weight_map.map.iterator();
    while (it.next()) |e| {
        if (!ple.embeddedTensorName(e.key_ptr.*)) continue;
        const name = e.value_ptr.*;
        if ((try seen.getOrPut(a, name)).found_existing) continue;
        var len: usize = 0;
        if (!dir.safetensors_header(dir.ctx, .of(name), buf.ptr, buf.len, &len).isOk()) return 0;
        const header = try std.json.parseFromSlice(Header, std.heap.page_allocator, buf[0..len], .{ .ignore_unknown_fields = true });
        defer header.deinit();
        var tensors = header.value.map.iterator();
        while (tensors.next()) |t| {
            if (!ple.embeddedTensorName(t.key_ptr.*)) continue;
            const start, const end = t.value_ptr.data_offsets;
            total = try std.math.add(u64, total, end -| start);
        }
    }
    return total;
}

pub fn billRequest(dir: *const abi.PackDir, m: *const abi.Machine, body: abi.Str) callconv(.c) u64 {
    _ = .{ dir, m, body };
    return 0;
}

test "clef: the joint head marker selects the supported Qwen bases" {
    const t = std.testing;
    const mem: @import("../../sdk/testing/fixture.zig").MemDir = .{ .files = &.{.{ .name = "joint_head_config.json", .bytes = "{}" }} };
    const dir = mem.packDir();
    try t.expectEqual(abi.Claim.by_marker, claims(.of("qwen3_5"), &dir));
    try t.expectEqual(abi.Claim.by_marker, claims(.of("qwen3_5_text"), &dir));
    try t.expectEqual(abi.Claim.by_marker, claims(.of("qwen4_moe"), &dir));
    const plain: @import("../../sdk/testing/fixture.zig").MemDir = .{ .files = &.{} };
    try t.expectEqual(abi.Claim.no, claims(.of("qwen4_moe"), &plain.packDir()));
    try t.expectEqual(abi.Claim.no, claims(.of("qwen3_5_moe"), &dir));
}

test "clef: the n-gram table is paged even in a mixed shard with resident weights" {
    const fixture = @import("../../sdk/testing/fixture.zig");
    const key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
    const shard = try fixture.safetensors(std.testing.allocator, &.{
        .{ .name = key, .shape = &.{ 1, 2 }, .data = &.{ 1, 2 } },
        .{ .name = "lm_head.weight", .shape = &.{ 1, 1 }, .data = &.{1} },
    });
    defer std.testing.allocator.free(shard);
    const mem: fixture.MemDir = .{ .files = &.{
        .{ .name = "joint_head.safetensors", .bytes = "head" },
        .{ .name = "shard.safetensors", .bytes = shard },
        .{ .name = "model.safetensors.index.json", .bytes = "{\"weight_map\":{\"" ++ key ++ "\":\"shard.safetensors\"}}" },
    } };
    try std.testing.expectEqual(shard.len + 4 - 8, billLoad(&mem.packDir(), &.{}));
}
