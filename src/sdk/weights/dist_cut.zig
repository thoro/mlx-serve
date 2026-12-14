//! Cut a safetensors pack in place for one tensor-parallel rank.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const Value = std.json.Value;
const shard = @import("shard.zig");
const Shard = shard.Shard;
const Cut = shard.TensorCut;
const engram = @import("engram_table.zig");
const Options = struct { sh: Shard, engram: bool = false };

fn arguments(args: []const []const u8) !Options {
    if (args.len == 0 or args[0].len == 0 or args[0][0] == '-') return error.Usage;
    var rank: ?u32 = null;
    var size: ?u32 = null;
    var stages = false;
    var tables = false;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const flag = args[i];
        if (std.mem.eql(u8, flag, "--stages") and !stages) {
            stages = true;
            continue;
        }
        if (std.mem.eql(u8, flag, "--engram") and !tables) {
            tables = true;
            continue;
        }
        i += 1;
        if (i == args.len) return error.Usage;
        const n = Cut.decimal(u32, args[i]) catch return error.Usage;
        if (std.mem.eql(u8, flag, "--rank") and rank == null) {
            rank = n;
        } else if (std.mem.eql(u8, flag, "--size") and size == null) {
            size = n;
        } else return error.Usage;
    }
    const sh: Shard = .{ .rank = rank orelse return error.Usage, .size = size orelse return error.Usage, .stages = stages };
    if (sh.size < 2 or sh.rank >= sh.size) return error.Usage;
    return .{ .sh = sh, .engram = tables };
}

pub fn run(io: Io, a: Allocator, args: []const []const u8) !void {
    const opts = try arguments(args);
    var dir = try Io.Dir.cwd().openDir(io, args[0], .{ .iterate = true });
    defer dir.close(io);
    var buf: [4096]u8 = undefined;
    var stdout = Io.File.stdout().writerStreaming(io, &buf);
    defer stdout.interface.flush() catch {};
    try cutDir(a, io, dir, opts, &stdout.interface);
}

fn readHeader(a: Allocator, r: *Io.Reader) !Value {
    var prefix: [8]u8 = undefined;
    try r.readSliceAll(&prefix);
    const len = std.mem.readInt(u64, &prefix, .little);
    if (len > 100_000_000) return error.InvalidSafetensors;
    const raw = try r.readAllocAll(a, @intCast(len));
    const doc = try std.json.parseFromSliceLeaky(Value, a, raw, .{});
    if (doc != .object) return error.InvalidSafetensors;
    return doc;
}

fn writeHeader(a: Allocator, doc: Value, w: *Io.Writer) !void {
    const json = try std.json.Stringify.valueAlloc(a, doc, .{});
    const padded = std.mem.alignForward(usize, json.len, 8);
    if (padded > 100_000_000) return error.InvalidSafetensors;
    try w.writeInt(u64, padded, .little);
    try w.writeAll(json);
    try w.splatByteAll(' ', padded - json.len);
}

fn natural(v: Value) !usize {
    if (v != .integer or v.integer < 0) return error.InvalidSafetensors;
    return @intCast(v.integer);
}

const Tensor = struct {
    name: []const u8,
    shape: []Value,
    offsets: []Value,
    start: usize,
    end: usize,
    runs: usize = 1,
    skip: usize = 0,
    take: usize,

    fn parse(name: []const u8, desc: Value) !Tensor {
        if (desc != .object) return error.InvalidSafetensors;
        const shape = desc.object.get("shape") orelse return error.InvalidSafetensors;
        const offsets = desc.object.get("data_offsets") orelse return error.InvalidSafetensors;
        const dtype = desc.object.get("dtype") orelse return error.InvalidSafetensors;
        if (dtype != .string or shape != .array or offsets != .array or offsets.array.items.len != 2) return error.InvalidSafetensors;
        const start = try natural(offsets.array.items[0]);
        const end = try natural(offsets.array.items[1]);
        if (end < start) return error.InvalidSafetensors;
        return .{ .name = name, .shape = shape.array.items, .offsets = offsets.array.items, .start = start, .end = end, .take = end - start };
    }

    fn before(_: void, x: Tensor, y: Tensor) bool {
        return x.start < y.start or (x.start == y.start and x.end < y.end);
    }

    fn split(t: *Tensor, sh: Shard, axis: Shard.Axis, out: *Io.Writer) !void {
        if (t.shape.len == 0 or (axis == .rows and t.shape.len < 2)) return error.InvalidSafetensors;
        const ax = axis.of(t.shape.len);
        const mid = try natural(t.shape[ax]);
        if (mid % sh.size != 0) {
            try out.print("[dist] {d} ranks cannot split {s} ({d} wide) evenly\n", .{ sh.size, t.name, mid });
            return error.DistShardUneven;
        }
        // Each outer row contributes one contiguous run, including for packed quantization words.
        var elements: usize = 1;
        for (t.shape, 0..) |dim, i| {
            if (i == ax) t.runs = elements;
            elements = try std.math.mul(usize, elements, try natural(dim));
        }
        const bytes = t.end - t.start;
        if ((elements == 0) != (bytes == 0) or (elements != 0 and bytes % elements != 0)) return error.InvalidSafetensors;
        t.shape[ax] = .{ .integer = @intCast(mid / sh.size) };
        t.take = if (bytes == 0) 0 else bytes / t.runs / sh.size;
        t.skip = sh.rank * t.take;
    }
};

/// Pairing and preflight need the original header size too. Older cuts only tell us the missing payload.
pub fn wholeFileBytes(io: Io, dir: Io.Dir, name: []const u8) u64 {
    const st = dir.statFile(io, name, .{}) catch return 0;
    if (st.kind != .file) return 0;
    const file = dir.openFile(io, name, .{}) catch return st.size;
    defer file.close(io);
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var reader = file.reader(io, &.{});
    const doc = readHeader(a, &reader.interface) catch return st.size;
    var meta = doc.object.get("__metadata__") orelse return st.size;
    if (meta != .object) return st.size;
    // A malformed optional size must not invalidate the rank and tensor list.
    const recorded = meta.object.fetchSwapRemove(Cut.whole_key);
    const cut = Cut.fromMetadata(a, meta) catch return st.size;
    const part = cut.part orelse return st.size;
    var bytes: u64 = 0;
    var it = cut.names.keyIterator();
    while (it.next()) |key| {
        const t = Tensor.parse(key.*, doc.object.get(key.*) orelse return st.size) catch return st.size;
        bytes +|= t.end - t.start;
    }
    if (recorded) |entry| {
        if (entry.value == .string) {
            const whole = Cut.decimal(u64, entry.value.string) catch 0;
            if (whole >= st.size) return whole;
            // Small Engram tables can save fewer bytes than their new metadata costs.
            for (meta.object.keys()) |key| {
                if (std.mem.startsWith(u8, key, engram.rows_prefix) and cut.names.contains(key[engram.rows_prefix.len..]) and
                    whole >= 8 + st.size - reader.logicalPos()) return whole;
            }
        }
    }
    return st.size +| (part.size - 1) *| bytes;
}

const Plan = struct {
    tensors: []Tensor = &.{},
    count: usize = 0,
    bytes: usize,
};

/// Header order is independent of data order. Keep the original ranges for reading while rewriting the JSON offsets.
fn plan(a: Allocator, doc: *Value, whole: u64, base: u64, sh: Shard, tables: []const engram.Spec, out: *Io.Writer) !Plan {
    const bytes: usize = @intCast(whole - base);
    var meta = doc.object.get("__metadata__") orelse Value{ .object = .empty };
    const cut = try Cut.fromMetadata(a, meta);
    if (cut.part) |p| {
        var it = cut.names.keyIterator();
        while (it.next()) |name| {
            if (!doc.object.contains(name.*) or std.mem.eql(u8, name.*, "__metadata__")) return error.InvalidTensorCut;
        }
        if (p.rank != sh.rank or p.size != sh.size) {
            try out.print("File already cut for {d}/{d}, requested {d}/{d}\n", .{ p.rank, p.size, sh.rank, sh.size });
            return error.DistTensorPartMismatch;
        }
    }
    var ranges: std.StringHashMapUnmanaged([2]u64) = .empty;
    for (tables) |spec| {
        const layout = try spec.layout(a, doc.*, meta, cut, bytes);
        if (layout.part != null) continue;
        for (spec.names) |name| {
            const entry = try ranges.getOrPut(a, name);
            if (entry.found_existing) return error.InvalidEngramCut;
            entry.value_ptr.* = sh.rowRange(layout.rows);
        }
        try meta.object.put(a, try spec.rowKey(a), .{ .string = try std.fmt.allocPrint(a, "{d}", .{layout.rows}) });
    }
    if (cut.part != null and ranges.count() == 0) return .{ .bytes = bytes };

    var tensors: std.ArrayList(Tensor) = .empty;
    var it = doc.object.iterator();
    while (it.next()) |e| {
        if (std.mem.eql(u8, e.key_ptr.*, "__metadata__")) continue;
        try tensors.append(a, try Tensor.parse(e.key_ptr.*, e.value_ptr.*));
    }
    std.mem.sort(Tensor, tensors.items, {}, Tensor.before);
    var result: Plan = .{ .tensors = tensors.items, .bytes = 0 };
    var names: std.ArrayList([]const u8) = .empty;
    var pos: usize = 0;
    for (tensors.items) |*t| {
        if (t.start != pos or t.end > bytes) return error.InvalidSafetensors;
        pos = t.end;
        const range = ranges.get(t.name);
        const axis = if (tables.len == 0) sh.axisOf(shard.dsv41Name(t.name)) else null;
        if (range) |bounds| {
            const stride = t.take / try natural(t.shape[0]);
            t.shape[0] = .{ .integer = @intCast(bounds[1] - bounds[0]) };
            t.take = (bounds[1] - bounds[0]) * stride;
            t.skip = bounds[0] * stride;
        } else if (axis) |ax| try t.split(sh, ax, out);
        if (range != null or axis != null or cut.names.contains(t.name)) {
            if (std.mem.indexOfAny(u8, t.name, ",\x00") != null) return error.InvalidTensorCut;
            try names.append(a, t.name);
        }
        t.offsets[0] = .{ .integer = @intCast(result.bytes) };
        result.bytes += t.runs * t.take;
        t.offsets[1] = .{ .integer = @intCast(result.bytes) };
    }
    if (pos != bytes) return error.InvalidSafetensors;
    result.count = names.items.len - cut.names.count();
    if (result.count > 0) {
        try meta.object.put(a, Cut.part_key, .{ .string = try std.fmt.allocPrint(a, "{d}/{d}", .{ sh.rank, sh.size }) });
        try meta.object.put(a, Cut.cut_key, .{ .string = try std.mem.join(a, ",", names.items) });
        if (cut.part == null) try meta.object.put(a, Cut.whole_key, .{ .string = try std.fmt.allocPrint(a, "{d}", .{whole}) });
        try doc.object.put(a, "__metadata__", meta);
    }
    return result;
}

fn createTemp(io: Io, dir: Io.Dir, name: []const u8, permissions: Io.File.Permissions) !Io.File {
    // Unlink a stale temp before creating it exclusively so a symlink can never truncate the source.
    dir.deleteFile(io, name) catch |err| if (err != error.FileNotFound) return err;
    return dir.createFile(io, name, .{ .exclusive = true, .permissions = permissions });
}

const Result = struct { payload: usize, saved: i128 = 0 };

fn cutFile(gpa: Allocator, io: Io, dir: Io.Dir, name: []const u8, sh: Shard, tables: []const engram.Spec, apply: bool, out: *Io.Writer) !Result {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const file = try dir.openFile(io, name, .{});
    defer file.close(io);
    const stat = try file.stat(io);
    var reader = file.reader(io, try a.alloc(u8, 256 * 1024));
    var doc = try readHeader(a, &reader.interface);
    const base = reader.logicalPos();
    const p = try plan(a, &doc, stat.size, base, sh, tables, out);
    if (!apply or p.count == 0) return .{ .payload = p.bytes };

    const tmp = try std.mem.concat(a, u8, &.{ name, ".cut.tmp" });
    const dst = try createTemp(io, dir, tmp, stat.permissions);
    defer dst.close(io);
    var writer = dst.writer(io, try a.alloc(u8, 1024 * 1024));
    try writeHeader(a, doc, &writer.interface);
    reader.mode = .positional_simple;
    for (p.tensors) |t| {
        if (t.take == 0) continue;
        const stride = (t.end - t.start) / t.runs;
        for (0..t.runs) |i| {
            try reader.seekTo(base + t.start + i * stride + t.skip);
            try reader.interface.streamExact(&writer.interface, t.take);
        }
    }
    try writer.interface.flush();
    try dst.sync(io);
    try dir.rename(tmp, dir, name, io);
    const after = writer.logicalPos();
    try out.print("{s}: {d} tensors cut, {d} -> {d} bytes\n", .{ name, p.count, stat.size, after });
    try out.flush();
    return .{ .payload = p.bytes, .saved = @as(i128, stat.size) - after };
}

const index_name = "model.safetensors.index.json";

fn cutDir(gpa: Allocator, io: Io, dir: Io.Dir, opts: Options, out: *Io.Writer) !void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const raw = dir.readFileAlloc(io, index_name, a, .limited(64 * 1024 * 1024)) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
    var index = if (raw) |json| try std.json.parseFromSliceLeaky(Value, a, json, .{}) else Value{ .object = .empty };
    if (index != .object) return error.InvalidIndex;
    var referenced: std.StringHashMapUnmanaged(void) = .empty;
    var dirs: std.StringHashMapUnmanaged(void) = .empty;
    if (index.object.get("weight_map")) |wm| {
        if (wm != .object) return error.InvalidIndex;
        for (wm.object.values()) |v| {
            if (v != .string) return error.InvalidIndex;
            if ((try referenced.getOrPut(a, v.string)).found_existing) continue;
            for (v.string, 0..) |c, i| if (c == '/') try dirs.put(a, v.string[0..i], {});
        }
    }
    var tables: std.StringHashMapUnmanaged(std.ArrayList(engram.Spec)) = .empty;
    if (opts.engram) {
        if (dir.access(io, "engram/engram-manifest.json", .{})) {
            try out.writeAll("--engram cannot cut repacked engram/engram-manifest.json tables\n");
            return error.DistEngramManifestUnsupported;
        } else |err| if (err != error.FileNotFound) return err;
        for (try engram.discover(a, io, dir, index)) |spec| {
            const entry = try tables.getOrPut(a, spec.file);
            if (!entry.found_existing) entry.value_ptr.* = .empty;
            try entry.value_ptr.append(a, spec);
            for (spec.file, 0..) |c, i| if (c == '/') try dirs.put(a, spec.file[0..i], {});
        }
        if (tables.count() == 0) return error.EngramTableMissing;
    }
    // Include indexed subdirectories (Engram), without following arbitrary paths supplied by the index.
    var files: std.ArrayList([]const u8) = .empty;
    var it = try dir.walkSelectively(a);
    defer it.deinit();
    var indexed = false;
    var found: usize = 0;
    while (try it.next(io)) |entry| {
        if (entry.kind == .directory and dirs.contains(entry.path)) try it.enter(io, entry);
        if (entry.kind != .file and entry.kind != .sym_link) continue;
        if (!std.mem.endsWith(u8, entry.basename, ".safetensors")) continue;
        const table = tables.contains(entry.path);
        if (table) found += 1;
        if (referenced.contains(entry.path)) indexed = true else if (!table and entry.depth() > 1) continue;
        try files.append(a, try a.dupe(u8, entry.path));
    }
    if (found != tables.count()) return error.EngramTableMissing;
    if (files.items.len == 0) return error.NoWeightFiles;

    // Check every header before changing the first file, especially on a restart with the wrong rank.
    var saved: i128 = 0;
    var payload: usize = 0;
    for ([_]bool{ false, true }) |apply| {
        for (files.items) |name| {
            const specs = if (tables.get(name)) |t| t.items else &.{};
            const billed = if (indexed) referenced.contains(name) else std.mem.indexOfScalar(u8, name, '/') == null;
            if (!billed and specs.len == 0) continue;
            const result = cutFile(gpa, io, dir, name, opts.sh, specs, apply, out) catch |err| {
                try out.print("{s}: {t}\n", .{ name, err });
                return err;
            };
            if (apply) {
                saved += result.saved;
                if (billed) payload = try std.math.add(usize, payload, result.payload);
            }
        }
    }

    try updateIndex(a, io, dir, &index, payload);
    try out.print("Total saved: {d} bytes\n", .{saved});
}

/// Count every shard, including those renamed before an interrupted run.
fn updateIndex(a: Allocator, io: Io, dir: Io.Dir, index: *Value, payload: usize) !void {
    const meta = index.object.getPtr("metadata") orelse return;
    if (meta.* != .object) return;
    const total = meta.object.getPtr("total_size") orelse return;
    if (total.* == .integer and total.integer == payload) return;
    total.* = .{ .integer = std.math.cast(i64, payload) orelse return error.Overflow };
    const tmp = index_name ++ ".cut.tmp";
    const dst = try createTemp(io, dir, tmp, (try dir.statFile(io, index_name, .{})).permissions);
    defer dst.close(io);
    try dst.writeStreamingAll(io, try std.json.Stringify.valueAlloc(a, index.*, .{}));
    try dst.sync(io);
    try dir.rename(tmp, dir, index_name, io);
}

const testing = std.testing;

fn fixture(dir: Io.Dir, file: []const u8, header: []const u8, data: []const u8) !void {
    const f = try dir.createFile(testing.io, file, .{});
    defer f.close(testing.io);
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, header.len, .little);
    try f.writeStreamingAll(testing.io, &len);
    try f.writeStreamingAll(testing.io, header);
    try f.writeStreamingAll(testing.io, data);
}

/// One split tensor and a whole MTP projection for the preflight and cluster tests.
pub fn writeTestPack(dir: Io.Dir, file: []const u8, rank: ?u32, comptime fc_bytes: usize) !u64 {
    const header = std.fmt.comptimePrint(
        \\{{"mtp.0.attn.attn_sink":{{"dtype":"BF16","shape":[256],"data_offsets":[0,512]}},
        \\"mtp.fc.weight":{{"dtype":"U8","shape":[1,{d}],"data_offsets":[512,{d}]}}}}
    , .{ fc_bytes, 512 + fc_bytes });
    const data: [512 + fc_bytes]u8 = @splat(0);
    try fixture(dir, file, header, &data);
    const whole = (try dir.statFile(testing.io, file, .{})).size;
    if (rank) |r| {
        var out: Io.Writer.Discarding = .init(&.{});
        try cutDir(testing.allocator, testing.io, dir, .{ .sh = .{ .rank = r, .size = 2, .stages = true } }, &out.writer);
        try testing.expect((try dir.statFile(testing.io, file, .{})).size < whole);
    }
    return whole;
}

test "dist-cut recovers the source file size even when the header grows" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const file = "w.safetensors";
    for (0..2) |rank| {
        const whole = try writeTestPack(tmp.dir, file, @intCast(rank), 4);
        try testing.expectEqual(whole, wholeFileBytes(testing.io, tmp.dir, file));
    }
}

test "dist-cut accepts a decimal whole size only on a cut file and falls back to the missing slices" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = "w.safetensors";
    const tensor =
        \\{"w":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},
    ;
    const prefix = tensor ++
        \\"__metadata__":{"mlx_serve.tensor_part":"0/2","mlx_serve.tensor_cut":"w"
    ;
    const key = ",\"mlx_serve.tensor_whole\":";
    inline for (.{ "", "500", "\"\"", "\"1\"", "\"+500\"", "\"5_00\"", "\"500 \"", "\"18446744073709551616\"" }) |value| {
        const hdr = prefix ++ (if (value.len == 0) "" else key ++ value) ++ "}}";
        try fixture(tmp.dir, file, hdr, "abcd");
        try testing.expectEqual(8 + hdr.len + 8, wholeFileBytes(testing.io, tmp.dir, file));
    }
    try fixture(tmp.dir, file, prefix ++ key ++ "\"5000000000\"}}", "abcd");
    try testing.expectEqual(5_000_000_000, wholeFileBytes(testing.io, tmp.dir, file));
    inline for (.{
        tensor ++ "\"__metadata__\":{\"mlx_serve.tensor_whole\":\"500\"}}",
        \\{"__metadata__":{"mlx_serve.tensor_part":"0/2","mlx_serve.tensor_cut":"absent","mlx_serve.tensor_whole":"500"}}
    }) |uncut| {
        try fixture(tmp.dir, file, uncut, "abcd");
        try testing.expectEqual(8 + uncut.len + 4, wholeFileBytes(testing.io, tmp.dir, file));
    }
}

test "dist-cut header round trip preserves dtype, offsets, names and metadata and aligns the payload" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const raw =
        \\{"__metadata__":{"note":"escaped \"quote\""},"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}
    ;
    var bytes = Io.Writer.Allocating.init(a);
    try writeHeader(a, try std.json.parseFromSliceLeaky(Value, a, raw, .{}), &bytes.writer);
    try testing.expect(bytes.written().len > 8 and bytes.written().len % 8 == 0);
    var r = Io.Reader.fixed(bytes.written());
    const doc = try readHeader(a, &r);
    try testing.expectEqualStrings(raw, try std.json.Stringify.valueAlloc(a, doc, .{}));
    try testing.expectEqual(bytes.written().len, r.seek);
}

test "dist-cut 3-D and 2-D rows, columns and sinks match Shard.slice for every rank in data order" {
    const raw =
        \\{"__metadata__":{"format":"mlx"},
        \\"layers.0.attn.wo_b.weight":{"dtype":"U32","shape":[3,8],"data_offsets":[171,267]},
        \\"language_model.layers.0.ffn.experts.w2.scales":{"dtype":"BF16","shape":[2,3,8],"data_offsets":[51,147]},
        \\"layers.0.ffn.gate.weight":{"dtype":"U8","shape":[3],"data_offsets":[48,51]},
        \\"layers.0.attn.attn_sink":{"dtype":"BF16","shape":[8],"data_offsets":[267,283]},
        \\"language_model.layers.0.ffn.experts.w1.weight":{"dtype":"U8","shape":[2,8,3],"data_offsets":[0,48]},
        \\"layers.0.ffn.shared_experts.w3.weight":{"dtype":"U8","shape":[8,3],"data_offsets":[147,171]}}
    ;
    var data: [283]u8 = undefined;
    for (&data, 0..) |*b, i| b.* = @truncate(i * 37);
    for (0..4) |rank| {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const file = "w.safetensors";
        try fixture(tmp.dir, file, raw, &data);
        const sh: Shard = .{ .rank = @intCast(rank), .size = 4 };
        var out = Io.Writer.Allocating.init(a);
        try cutDir(testing.allocator, testing.io, tmp.dir, .{ .sh = sh }, &out.writer);
        const got = try tmp.dir.readFileAlloc(testing.io, file, a, .limited(4096));
        var r = Io.Reader.fixed(got);
        const doc = try readHeader(a, &r);
        // On this tiny file the list of cut names costs more than the slices saved.
        try testing.expect(got.len > 8 + raw.len + data.len);
        try testing.expectEqual(r.seek + data.len, wholeFileBytes(testing.io, tmp.dir, file));
        var expected: [73]u8 = undefined;
        sh.slice(expected[0..12], data[0..48], 2, 8, 3);
        @memcpy(expected[12..15], data[48..51]);
        sh.slice(expected[15..39], data[51..147], 6, 8, 2);
        sh.slice(expected[39..45], data[147..171], 1, 8, 3);
        sh.slice(expected[45..69], data[171..267], 3, 8, 4);
        sh.slice(expected[69..73], data[267..], 1, 8, 2);
        try testing.expectEqualSlices(u8, &expected, got[r.seek..]);
        const meta = doc.object.get("__metadata__").?.object;
        try testing.expectEqual(@as(usize, 4), meta.count());
        try testing.expectEqualStrings(try std.fmt.allocPrint(a, "{d}", .{8 + raw.len + data.len}), meta.get("mlx_serve.tensor_whole").?.string);
        try testing.expectEqualStrings("mlx", meta.get("format").?.string);
        try testing.expectEqualStrings(try std.fmt.allocPrint(a, "{d}/4", .{rank}), meta.get("mlx_serve.tensor_part").?.string);
        const list = "language_model.layers.0.ffn.experts.w1.weight,language_model.layers.0.ffn.experts.w2.scales,layers.0.ffn.shared_experts.w3.weight,layers.0.attn.wo_b.weight,layers.0.attn.attn_sink";
        try testing.expectEqualStrings(list, meta.get("mlx_serve.tensor_cut").?.string);
        const w2 = doc.object.get("language_model.layers.0.ffn.experts.w2.scales").?;
        try testing.expectEqualStrings(
            \\{"dtype":"BF16","shape":[2,3,2],"data_offsets":[15,39]}
        , try std.json.Stringify.valueAlloc(a, w2, .{}));
        const w1 = doc.object.get("language_model.layers.0.ffn.experts.w1.weight").?;
        try testing.expectEqual(@as(i64, 2), w1.object.get("shape").?.array.items[1].integer);
    }
}

test "dist-cut opts prefixed DSpark stages in, leaving heads and Engram whole" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const a = testing.allocator;
    const io = testing.io;
    const raw =
        \\{"language_model.mtp.0.attn.wo_b.weight":{"dtype":"U8","shape":[2,4],"data_offsets":[0,8]},
        \\"language_model.mtp.0.markov_head.head.weight":{"dtype":"U8","shape":[2,1],"data_offsets":[8,10]},
        \\"language_model.head.weight":{"dtype":"U8","shape":[2,1],"data_offsets":[10,12]},
        \\"layers.0.engram.embed.weight":{"dtype":"U8","shape":[2,1],"data_offsets":[12,14]}}
    ;
    const file = "draft.safetensors";
    try fixture(tmp.dir, file, raw, "abcdefghijkLMN");
    const before = try tmp.dir.readFileAlloc(io, file, a, .limited(4096));
    defer a.free(before);
    var out = Io.Writer.Allocating.init(a);
    defer out.deinit();
    try cutDir(a, io, tmp.dir, .{ .sh = .{ .rank = 1, .size = 2 } }, &out.writer);
    const whole = try tmp.dir.readFileAlloc(io, file, a, .limited(4096));
    defer a.free(whole);
    try testing.expectEqualSlices(u8, before, whole);
    try cutDir(a, io, tmp.dir, .{ .sh = .{ .rank = 1, .size = 2, .stages = true } }, &out.writer);
    const cut = try tmp.dir.readFileAlloc(io, file, a, .limited(4096));
    defer a.free(cut);
    try testing.expect(std.mem.endsWith(u8, cut, "cdghijkLMN"));
    var r = Io.Reader.fixed(cut);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const doc = try readHeader(arena.allocator(), &r);
    try testing.expectEqualStrings("language_model.mtp.0.attn.wo_b.weight", doc.object.get("__metadata__").?.object.get(Cut.cut_key).?.string);
}

test "dist-cut resumes past a leftover temp, repairs the index and refuses a different part" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const a = testing.allocator;
    const io = testing.io;
    const sh: Shard = .{ .rank = 1, .size = 2 };
    const file = "one.safetensors";
    const index = "model.safetensors.index.json";
    const ix =
        \\{"metadata":{"total_size":12,"other":3},"weight_map":{"x.attn.attn_sink":"one.safetensors","x":"engram/two.safetensors"}}
    ;
    try fixture(tmp.dir, file,
        \\{"x.attn.attn_sink":{"dtype":"U8","shape":[8],"data_offsets":[0,8]}}
    , "abcdefgh");
    try tmp.dir.createDir(io, "engram", .default_dir);
    try fixture(tmp.dir, "engram/two.safetensors",
        \\{"x":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}
    , "ijkl");
    try tmp.dir.writeFile(io, .{ .sub_path = "stray.safetensors", .data = "unreferenced" });
    try tmp.dir.writeFile(io, .{ .sub_path = index, .data = ix });
    try tmp.dir.writeFile(io, .{ .sub_path = file ++ ".cut.tmp", .data = "partial" });
    var out = Io.Writer.Allocating.init(a);
    defer out.deinit();
    try cutDir(a, io, tmp.dir, .{ .sh = sh }, &out.writer);
    try testing.expectError(error.FileNotFound, tmp.dir.access(io, file ++ ".cut.tmp", .{}));
    const first = try tmp.dir.readFileAlloc(io, file, a, .limited(4096));
    defer a.free(first);
    try testing.expect(std.mem.endsWith(u8, first, "efgh"));
    try testing.expect(std.mem.indexOf(u8, out.written(), file) != null);
    try tmp.dir.writeFile(io, .{ .sub_path = index, .data = ix });
    try cutDir(a, io, tmp.dir, .{ .sh = sh }, &out.writer);
    const second = try tmp.dir.readFileAlloc(io, file, a, .limited(4096));
    defer a.free(second);
    try testing.expectEqualSlices(u8, first, second);
    const updated = try tmp.dir.readFileAlloc(io, index, a, .limited(4096));
    defer a.free(updated);
    const parsed = try std.json.parseFromSlice(Value, a, updated, .{});
    defer parsed.deinit();
    const meta = parsed.value.object.get("metadata").?.object;
    try testing.expectEqual(@as(i64, 8), meta.get("total_size").?.integer);
    try testing.expectEqual(@as(i64, 3), meta.get("other").?.integer);
    try testing.expectEqualStrings(file, parsed.value.object.get("weight_map").?.object.get("x.attn.attn_sink").?.string);
    try testing.expectError(error.DistTensorPartMismatch, cutDir(a, io, tmp.dir, .{ .sh = .{ .rank = 0, .size = 2 } }, &out.writer));
}

test "dist-cut refuses an uneven width or truncated data without replacing the file" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const a = testing.allocator;
    const io = testing.io;
    const file = "w.safetensors";
    const hdr =
        \\{"x.attn.wo_b.weight":{"dtype":"U8","shape":[2,3],"data_offsets":[0,6]}}
    ;
    var out = Io.Writer.Allocating.init(a);
    defer out.deinit();
    try fixture(tmp.dir, file, hdr, "123456");
    try testing.expectError(error.DistShardUneven, cutDir(a, io, tmp.dir, .{ .sh = .{ .rank = 0, .size = 2 } }, &out.writer));
    try testing.expect(std.mem.indexOf(u8, out.written(), "2 ranks cannot split x.attn.wo_b.weight (3 wide) evenly") != null);
    try fixture(tmp.dir, file, hdr, "12345");
    try testing.expectError(error.InvalidSafetensors, cutDir(a, io, tmp.dir, .{ .sh = .{ .rank = 0, .size = 3 } }, &out.writer));
    try testing.expectEqual(@as(u64, 8 + hdr.len + 5), (try tmp.dir.statFile(io, file, .{})).size);
}

test "dist-cut requires a directory, explicit valid rank and size, and accepts --stages and --engram once" {
    for ([_][]const []const u8{
        &.{},                                      &.{"dir"},                                 &.{ "dir", "--rank", "0" },                 &.{ "dir", "--size", "2" },
        &.{ "dir", "--size", "1", "--rank", "0" }, &.{ "dir", "--size", "2", "--rank", "2" }, &.{ "dir", "--size", "2", "--rank", "-1" }, &.{ "dir", "--size", "2", "--rank", "1", "--stage" },
    }) |bad| try testing.expectError(error.Usage, arguments(bad));
    try testing.expectError(error.Usage, arguments(&.{ "dir", "--rank", "0", "--size", "2", "--engram", "--engram" }));
    try testing.expectEqual(Options{ .sh = .{ .rank = 0, .size = 2 } }, try arguments(&.{ "dir", "--rank", "0", "--size", "2" }));
    try testing.expectEqual(Options{ .sh = .{ .rank = 2, .size = 4, .stages = true } }, try arguments(&.{ "dir", "--size", "4", "--stages", "--rank", "2" }));
}

pub fn cutTestEngram(dir: Io.Dir, rank: u32) !void {
    var path: [std.fs.max_path_bytes]u8 = undefined;
    const root = path[0..try dir.realPath(testing.io, &path)];
    try run(testing.io, testing.allocator, &.{ root, "--rank", if (rank == 0) "0" else "1", "--size", "2", "--stages", "--engram" });
}

test "dist-cut --engram cuts only owned rows of an unindexed raw table and resumes after --stages" {
    const io = testing.io;
    const a = testing.allocator;
    const file = "engram/layer.safetensors";
    const w = "layers.1.engram.embed.weight";
    const s = "layers.1.engram.embed.scale";
    const cfg =
        \\{"omlx_deepseek_v41":{"engram_tables":{"language_model.layers.1.engram.embed":{
        \\"weight_file":"engram/layer.safetensors","weight_key":"layers.1.engram.embed.weight",
        \\"scale_file":"engram/layer.safetensors","scale_key":"layers.1.engram.embed.scale","bits":null}}}}
    ;
    const hdr =
        \\{"layers.1.engram.embed.scale":{"dtype":"F8_E8M0","shape":[5,2],"data_offsets":[328,338]},
        \\"layers.1.engram.q_weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[320,328]},
        \\"layers.1.engram.embed.weight":{"dtype":"F8_E4M3","shape":[5,64],"data_offsets":[0,320]},
        \\"layers.1.engram.wkv.weight":{"dtype":"F8_E4M3","shape":[2,4],"data_offsets":[338,346]}}
    ;
    var data: [346]u8 = undefined;
    for (&data, 0..) |*b, i| b.* = @truncate(i * 13);
    for (0..2) |r| {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const mem = arena.allocator();
        const dir = tmp.dir;
        try dir.createDir(io, "engram", .default_dir);
        try dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg });
        try dir.writeFile(io, .{ .sub_path = index_name, .data =
            \\{"metadata":{"total_size":516},"weight_map":{"mtp.fc.weight":"main.safetensors"}}
        });
        try fixture(dir, file, hdr, &data);
        const rank: u32 = @intCast(r);
        _ = try writeTestPack(dir, "main.safetensors", rank, 4);
        const before = try dir.readFileAlloc(io, "main.safetensors", mem, .limited(4096));
        const ix = try dir.readFileAlloc(io, index_name, mem, .limited(4096));
        const whole = 8 + hdr.len + data.len;
        try testing.expectEqual(whole, (try dir.statFile(io, file, .{})).size);
        const wrong = "{\"text_config\":{\"engram_layer_ids\":[1],\"engram_num_embeddings\":[6]}," ++ cfg[1..];
        try dir.writeFile(io, .{ .sub_path = "config.json", .data = wrong });
        try testing.expectError(error.EngramTableSize, cutTestEngram(dir, rank));
        try testing.expectEqual(whole, (try dir.statFile(io, file, .{})).size);
        try dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg });
        try cutTestEngram(dir, rank);
        const cut = try dir.readFileAlloc(io, file, mem, .limited(4096));
        var reader = Io.Reader.fixed(cut);
        const doc = try readHeader(mem, &reader);
        const meta = doc.object.get("__metadata__").?.object;
        try testing.expectEqualStrings(if (r == 0) "0/2" else "1/2", meta.get(Cut.part_key).?.string);
        try testing.expectEqualStrings(w ++ "," ++ s, meta.get(Cut.cut_key).?.string);
        try testing.expectEqualStrings("5", meta.get("mlx_serve.engram_rows." ++ w).?.string);
        try testing.expectEqualStrings(std.fmt.comptimePrint("{d}", .{whole}), meta.get(Cut.whole_key).?.string);
        try testing.expectEqual(whole, wholeFileBytes(io, dir, file));
        const lo = 5 * r / 2;
        const hi = 5 * (r + 1) / 2;
        for ([_][]const u8{ w, s }) |name| try testing.expectEqual(hi - lo, try natural((try Tensor.parse(name, doc.object.get(name).?)).shape[0]));
        const expected = try std.mem.concat(mem, u8, &.{ data[lo * 64 .. hi * 64], data[320..328], data[328 + lo * 2 .. 328 + hi * 2], data[338..] });
        try testing.expectEqualSlices(u8, expected, cut[reader.seek..]);
        try cutTestEngram(dir, rank);
        try testing.expectEqualSlices(u8, cut, try dir.readFileAlloc(io, file, mem, .limited(4096)));
        try testing.expectEqualSlices(u8, before, try dir.readFileAlloc(io, "main.safetensors", mem, .limited(4096)));
        try testing.expectEqualSlices(u8, ix, try dir.readFileAlloc(io, index_name, mem, .limited(4096)));
        const restored = try writeTestPack(dir, "main.safetensors", null, 4);
        try testing.expectError(error.DistTensorPartMismatch, cutTestEngram(dir, 1 - rank));
        try testing.expectEqual(restored, (try dir.statFile(io, "main.safetensors", .{})).size);
    }
}

test "dist-cut --engram refuses a repacked manifest before rewriting any shard" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const before = try writeTestPack(tmp.dir, "main.safetensors", null, 4);
    try tmp.dir.createDir(testing.io, "engram", .default_dir);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "engram/engram-manifest.json", .data = "{}" });
    try testing.expectError(error.DistEngramManifestUnsupported, cutTestEngram(tmp.dir, 0));
    try testing.expectEqual(before, (try tmp.dir.statFile(testing.io, "main.safetensors", .{})).size);
}
