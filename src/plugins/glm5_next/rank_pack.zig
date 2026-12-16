//! GLM-5.3-Flash's two-rank release layout. Header validation and billing use the cutter's plan.

const std = @import("std");
const shard = @import("../../sdk/weights/shard.zig");
const Shard = shard.Shard;
const Bytes = []const u8;

pub const Pin = struct { name: Bytes, digest: [64]u8 };

const glm = @import("../../sdk/weights/glm5_cut.zig");
const cutter = @import("../../sdk/weights/dist_cut.zig");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const buffer_bytes = 256 << 10;
const mtp_prefix = "model.language_model.layers.45.";
const expert_marker = ".mlp.experts.";

fn checkedShard(part: ?Shard) !Shard {
    const sh = part orelse return error.DistTensorPartMismatch;
    if (sh.size != 2 or sh.rank >= 2 or sh.stages) return error.DistTensorPartMismatch;
    return sh;
}

fn matches(obj: std.json.ObjectMap, name: Bytes, want: Bytes) bool {
    const v = obj.get(name) orelse return false;
    return v == .string and std.mem.eql(u8, v.string, want);
}

pub fn declared(root: std.json.ObjectMap) !bool {
    const text = root.get("text_config") orelse std.json.Value.null;
    if (text == .object) if (text.object.get("quantization_config")) |nested| {
        if (nested == .object and matches(nested.object, "quant_method", "fp8")) return error.GlmQuantization;
    };
    const qc = root.get("quantization_config") orelse return false;
    if (qc != .object) return false;
    const q = qc.object;
    if (matches(q, "quant_method", "modelopt")) return false;
    if (!matches(q, "quant_method", "fp8") and !q.contains("weight_block_size") and !q.contains("fmt")) return false;
    if (text != .object or !matches(q, "quant_method", "fp8") or !matches(q, "fmt", "e4m3") or !matches(q, "activation_scheme", "dynamic") or
        root.contains("quantization") or text.object.contains("quantization") or root.contains("expert_streaming") or text.object.contains("quantization_config")) return error.GlmQuantization;
    const block = q.get("weight_block_size") orelse return error.GlmQuantization;
    if (block != .array or block.array.items.len != 2) return error.GlmQuantization;
    for (block.array.items) |d| if (d != .integer or d.integer != 128) return error.GlmQuantization;
    return true;
}

pub const Widths = struct {
    sh: Shard,
    kda: u32,
    dsa: u32,
    expert: u32,
    dense: u32,
    vocab_rows: u32,

    pub fn init(c: anytype, part: ?Shard) !Widths {
        const sh = try checkedShard(part);
        if (c.linear_num_key_heads != c.linear_num_value_heads or c.shared_expert_intermediate_size != c.moe_intermediate_size)
            return error.GlmRankGeometry;
        for ([_]u32{ c.linear_num_key_heads, c.num_attention_heads, c.vocab_size }) |d| if (d == 0 or d % 2 != 0) return error.GlmRankGeometry;
        for ([_]u32{ c.intermediate_size, c.moe_intermediate_size }) |d| if (d == 0 or d % 256 != 0) return error.GlmRankGeometry;
        return .{
            .sh = sh,
            .kda = c.linear_num_key_heads / 2,
            .dsa = c.num_attention_heads / 2,
            .expert = c.moe_intermediate_size / 2,
            .dense = c.intermediate_size / 2,
            .vocab_rows = c.vocab_size / 2,
        };
    }

    pub fn apply(w: Widths, local: anytype) void {
        local.linear_num_key_heads = w.kda;
        local.linear_num_value_heads = w.kda;
        local.num_attention_heads = w.dsa;
        local.num_key_value_heads = w.dsa;
        local.intermediate_size = w.dense;
        local.moe_intermediate_size = w.expert;
        local.shared_expert_intermediate_size = w.expert;
    }
};

/// The pinned shard schemas describe exactly one global geometry.
pub fn release(c: anytype, w: Widths, vision: bool) !Options {
    if (!c.glm_fp8 or c.dist_span != null or c.dist_dsv41 != null or c.stream_experts_override != null or
        c.modelopt or c.expert_bank or c.num_hidden_layers != 45 or c.first_k_dense_replace != 3 or
        c.hidden_size != 4096 or c.num_experts != 288 or c.num_experts_per_tok != 8 or
        w.kda != 32 or w.dsa != 32 or w.expert != 1024 or w.dense != 6144 or w.vocab_rows != 77440 or
        c.linear_key_head_dim != 128 or c.linear_conv_kernel_dim != 4 or c.dsa_head_dim != 256 or
        c.dsa_index_heads != 32 or c.dsa_index_head_dim != 128 or c.dsa_index_kpool != 4 or
        c.dsa_q_lora_rank != 1536 or c.dsa_kv_lora_rank != 512) return error.GlmRankGeometry;
    return .{ .sh = w.sh, .experts = c.num_experts, .vision = vision and c.has_vision, .mtp = c.mtp_override };
}

pub const Options = struct {
    sh: ?Shard,
    experts: u32,
    vision: bool = false,
    mtp: ?bool = null,
};

pub const Family = enum { embedding, head, norms, mhc, kda, dsa, indexer, dense, router, shared, experts, mtp, vision };

fn family(k: Bytes) Family {
    if (std.mem.startsWith(u8, k, mtp_prefix)) return .mtp;
    if (std.mem.startsWith(u8, k, "model.visual.")) return .vision;
    if (std.mem.startsWith(u8, k, "lm_head.")) return .head;
    if (std.mem.endsWith(u8, k, "embed_tokens.weight")) return .embedding;
    if (std.mem.indexOf(u8, k, ".hc_") != null) return .mhc;
    if (std.mem.indexOf(u8, k, expert_marker) != null) return .experts;
    if (std.mem.indexOf(u8, k, ".mlp.shared_experts.") != null) return .shared;
    if (std.mem.indexOf(u8, k, ".mlp.gate.") != null) return .router;
    if (std.mem.indexOf(u8, k, ".mlp.") != null) return .dense;
    if (std.mem.indexOf(u8, k, ".indexer.") != null) return .indexer;
    if (std.mem.indexOf(u8, k, ".self_attn.") != null) {
        const s = k["model.language_model.layers.".len..];
        const i = shard.TensorCut.decimal(u32, s[0..std.mem.indexOfScalar(u8, s, '.').?]) catch unreachable;
        return if (i % 4 == 3) .dsa else .kda;
    }
    return .norms;
}

pub const Bill = struct {
    families: std.EnumArray(Family, u64) = .initFill(0),
    widened: u64 = 0,
    temporary: u64 = 0,
    join: u64 = 0,

    pub fn get(b: Bill, f: Family) u64 {
        return b.families.get(f);
    }

    pub fn payload(b: Bill) u64 {
        var n: u64 = 0;
        for (b.families.values) |v| n += v;
        return n;
    }

    pub fn resident(b: Bill) u64 {
        return b.payload() + b.widened;
    }

    pub fn peak(b: Bill) u64 {
        return b.resident() + b.temporary + b.join + buffer_bytes;
    }

    fn add(b: *Bill, k: Bytes, f: Family, bytes: u64) void {
        b.families.getPtr(f).* += bytes;
        if (std.mem.endsWith(u8, k, "_fn") or std.mem.endsWith(u8, k, ".mlp.gate.weight") or
            std.mem.endsWith(u8, k, "index_kpool_compress_gate") or std.mem.endsWith(u8, k, "index_kpool_compress_ape"))
        {
            b.widened += bytes;
            b.temporary += bytes;
        }
        // The source holds the old tables through binding. Each joined projection replaces its three sources.
        if (f == .kda and std.mem.endsWith(u8, k, ".q_proj.weight")) b.join = @max(b.join, bytes * 3);
        if (std.mem.endsWith(u8, k, ".kv_b_proj.weight")) b.join = @max(b.join, bytes);
        if (f == .kda and std.mem.endsWith(u8, k, ".dt_bias")) b.widened += bytes;
        if (f == .kda and std.mem.endsWith(u8, k, "_conv1d.weight")) b.temporary += bytes;
    }
};

pub const Destination = struct {
    name: Bytes,
    dtype: @FieldType(glm.Placement, "dtype"),
    dims: [5]i32 = @splat(0),
    ndim: usize,
    bytes: usize,
};

const Read = struct {
    dest: Destination,
    offset: usize = 0,
    pos: u64,
    runs: usize,
    take: usize,
    skip: usize,

    fn fill(r: Read, reader: *Io.File.Reader, sink: anytype) !void {
        const buf = try sink.buffer(r.dest);
        if (buf.len != r.dest.bytes) return error.GlmBankGeometry;
        const dst = buf[r.offset..][0 .. r.runs * r.take];
        try reader.seekTo(r.pos + if (r.runs == 1) r.skip else 0);
        if (r.runs == 1) return reader.interface.readSliceAll(dst);
        // Whole-pack column slices only. A cut tensor is always a single contiguous read.
        for (0..r.runs) |i| {
            const row = try reader.interface.take(2 * r.take);
            @memcpy(dst[i * r.take ..][0..r.take], row[r.skip..][0..r.take]);
        }
    }
};

fn target(a: Allocator, tensor: anytype, key: Bytes, base: u64, experts: u32) !Read {
    const n = tensor.runs * tensor.take;
    var r: Read = .{
        .pos = base + tensor.start,
        .runs = tensor.runs,
        .take = tensor.take,
        .skip = tensor.skip,
        .dest = .{ .name = key, .dtype = (try glm.placement(key)).dtype, .ndim = tensor.shape.len, .bytes = n },
    };
    const d = &r.dest;
    if (std.mem.indexOf(u8, key, expert_marker)) |at| {
        const prefix = at + expert_marker.len;
        const rest = key[prefix..];
        const dot = std.mem.indexOfScalar(u8, rest, '.').?;
        const expert = try shard.TensorCut.decimal(usize, rest[0..dot]);
        if (expert >= experts or tensor.shape.len != 2) return error.GlmBankGeometry;
        d.name = try std.mem.concat(a, u8, &.{ key[0..prefix], rest[dot + 1 ..] });
        d.dims[0] = @intCast(experts);
        d.ndim += 1;
        d.bytes = try std.math.mul(usize, experts, n);
        r.offset = expert * n;
    }
    for (tensor.shape, d.ndim - tensor.shape.len..) |dim, i| d.dims[i] = std.math.cast(i32, dim.integer) orelse return error.GlmBankGeometry;
    return r;
}

const Source = struct { file: Io.File, reads: std.ArrayList(Read) = .empty };

/// A null sink is the admission pass. Only the tiny test packs supply their own schema digests.
pub fn read(gpa: Allocator, io: Io, dir: Io.Dir, options: Options, pins: ?[]const Pin, sink: anytype) !Bill {
    if (!@import("builtin").is_test and pins != null) return error.GlmUnknownShard;
    const sh = try checkedShard(options.sh);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const raw = try dir.readFileAlloc(io, "model.safetensors.index.json", a, .limited(64 << 20));
    const index = try std.json.parseFromSliceLeaky(std.json.Value, a, raw, .{});
    if (index != .object) return error.InvalidIndex;
    var map = index.object.get("weight_map") orelse return error.InvalidIndex;
    if (map != .object) return error.InvalidIndex;
    var sources: std.ArrayList(Source) = .empty;
    defer for (sources.items) |src| src.file.close(io);
    var bill: Bill = .{};
    var cut: ?bool = null;
    var head = false;
    const count = if (pins) |p| p.len else 62;
    try sources.ensureTotalCapacity(a, count);
    for (0..count) |i| {
        var file_arena = std.heap.ArenaAllocator.init(gpa);
        defer file_arena.deinit();
        const fa = file_arena.allocator();
        const name = if (pins) |p| p[i].name else try std.fmt.allocPrint(fa, "model-{d:0>5}-of-00062.safetensors", .{i + 1});
        const expected = if (pins) |p| &p[i].digest else try glm.pin(name);
        const file = try dir.openFile(io, name, .{});
        sources.appendAssumeCapacity(.{ .file = file });
        const src = &sources.items[i];
        var reader = file.reader(io, &.{});
        var doc = try cutter.readHeader(fa, &reader.interface);
        const base = reader.logicalPos();
        const size = (try file.stat(io)).size;
        if (size < base) return error.InvalidSafetensors;
        var out: Io.Writer.Discarding = .init(&.{});
        const plan = try cutter.plan(fa, &doc, size, base, sh, expected, &out.writer);
        const local = plan.count == 0;
        if (cut != null and cut.? != local) return error.MixedTensorPlans;
        cut = local;
        for (plan.tensors) |tensor| {
            const kv = map.object.fetchSwapRemove(tensor.name) orelse return error.InvalidIndex;
            if (kv.value != .string or !std.mem.eql(u8, kv.value.string, name)) return error.InvalidIndex;
            const key = kv.key;
            const f = family(key);
            if (f == .vision and (!options.vision or sh.rank != 0)) continue;
            if (f == .mtp and !(options.mtp orelse true)) continue;
            if (std.mem.eql(u8, key, mtp_prefix ++ "eh_proj.weight")) head = true;
            bill.add(key, f, tensor.runs * tensor.take);
            if (@TypeOf(sink) != @TypeOf(null)) try src.reads.append(a, try target(a, tensor, key, base, options.experts));
        }
    }
    if (map.object.count() != 0) return error.InvalidIndex;
    if ((options.mtp == true or bill.get(.mtp) != 0) and !head) return error.NoMtpHead;
    if (@TypeOf(sink) != @TypeOf(null)) {
        const buf = try a.alloc(u8, buffer_bytes);
        for (sources.items) |src| {
            if (comptime @import("builtin").os.tag.isDarwin()) {
                if (std.c.fcntl(src.file.handle, std.c.F.NOCACHE, @as(c_int, 1)) != 0) return error.NoCacheFcntl;
            }
            var reader = src.file.reader(io, buf);
            reader.mode = .positional_simple;
            for (src.reads.items) |r| try r.fill(&reader, sink);
        }
    }
    return bill;
}

const t = std.testing;
const fixture = @import("rank_fixture.zig");

test "glm5_next rank pack: validated local tensors are consumed exactly once" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const pins = try fixture.write(tmp.dir, true);
    const sh: Shard = .{ .rank = 1, .size = 2 };
    try fixture.split(tmp.dir, sh, &pins);
    const file = try tmp.dir.openFile(t.io, pins[0].name, .{});
    defer file.close(t.io);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var reader = file.reader(t.io, &.{});
    var doc = try cutter.readHeader(a, &reader.interface);
    var out: std.Io.Writer.Discarding = .init(&.{});
    const p = try cutter.plan(a, &doc, (try file.stat(t.io)).size, reader.logicalPos(), sh, &pins[0].digest, &out.writer);
    try t.expectEqual(doc.object.count() - 1, p.tensors.len);
    try t.expectEqual(0, p.count);
    try t.expectEqual(128, p.tensors[0].shape[0].integer);
    try t.expectEqual(128 * 128 * 2, p.tensors[0].take);
}

const Buffers = struct {
    data: std.StringHashMap([]u8),
    fn init() Buffers {
        return .{ .data = .init(t.allocator) };
    }
    fn deinit(b: *Buffers) void {
        var it = b.data.iterator();
        while (it.next()) |e| {
            t.allocator.free(e.key_ptr.*);
            t.allocator.free(e.value_ptr.*);
        }
        b.data.deinit();
    }
    pub fn buffer(b: *Buffers, dest: Destination) ![]u8 {
        if (b.data.get(dest.name)) |v| return v;
        const bytes = try t.allocator.alloc(u8, dest.bytes);
        @memset(bytes, 0);
        try b.data.put(try t.allocator.dupe(u8, dest.name), bytes);
        return bytes;
    }
};

test "glm5_next rank pack: both cut ranks match whole slices, numeric banks, optional MTP and vision bills" {
    for (0..2) |r| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const pins = try fixture.write(tmp.dir, true);
        const sh: Shard = .{ .rank = @intCast(r), .size = 2 };
        var opt: Options = .{ .sh = sh, .experts = 3, .vision = true, .mtp = true };
        var whole = Buffers.init();
        defer whole.deinit();
        const before = try read(t.allocator, t.io, tmp.dir, opt, &pins, &whole);
        try fixture.split(tmp.dir, sh, &pins);
        var local = Buffers.init();
        defer local.deinit();
        const after = try read(t.allocator, t.io, tmp.dir, opt, &pins, &local);
        try t.expectEqualDeep(before, after);
        try t.expectEqual(whole.data.count(), local.data.count());
        var bytes: u64 = 0;
        var it = whole.data.iterator();
        while (it.next()) |e| {
            try t.expectEqualSlices(u8, e.value_ptr.*, local.data.get(e.key_ptr.*).?);
            bytes += e.value_ptr.*.len;
        }
        try t.expectEqual(bytes, after.payload());
        try t.expect(after.peak() > after.resident() and after.resident() > bytes);
        try t.expectEqual(if (r == 0) @as(u64, 256) else 0, after.get(.vision));
        try t.expectEqual(r == 0, local.data.contains("model.visual.post_layernorm.weight"));
        const mlp = "model.language_model.layers.3.mlp.";
        try t.expectEqual(3 * 3 * (256 * 128 + 8), after.get(.experts));
        try t.expectEqual(3 * (256 * 128 + 8), after.get(.shared));
        inline for (.{ "gate_proj", "up_proj", "down_proj" }) |proj| {
            inline for (.{ "weight", "weight_scale_inv" }) |leaf| {
                const bank = local.data.get(mlp ++ "experts." ++ proj ++ "." ++ leaf).?;
                const size = if (leaf.len == 6) @as(usize, 256 * 128) else 8;
                try t.expectEqual(3 * size, bank.len);
                for (0..3) |id| {
                    var buf: [128]u8 = undefined;
                    const key = try std.fmt.bufPrint(&buf, mlp ++ "experts.{d}." ++ proj ++ "." ++ leaf, .{id});
                    const first = if (leaf.len == 6 and proj[0] == 'd') r * 256 else r * size;
                    const expected: u8 = @truncate(std.hash.Wyhash.hash(7, key) +% first +% (first / 127));
                    try t.expectEqual(expected, bank[id * size]);
                }
            }
        }
        opt.mtp = false;
        opt.vision = false;
        const lean = try read(t.allocator, t.io, tmp.dir, opt, &pins, null);
        try t.expectEqual(bytes - after.get(.mtp) - after.get(.vision), lean.payload());
        try t.expect(after.get(.mtp) > after.get(.experts));
    }
}

test "glm5_next rank pack: refuse wrong rank, no pair, mixed plans, unmarked local and missing requested head" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const pins = try fixture.write(tmp.dir, false);
    const sh: Shard = .{ .rank = 0, .size = 2 };
    var opt: Options = .{ .sh = sh, .experts = 3, .mtp = true };
    try t.expectError(error.NoMtpHead, read(t.allocator, t.io, tmp.dir, opt, &pins, null));
    opt.mtp = false;
    try fixture.split(tmp.dir, sh, pins[0..1]);
    try t.expectError(error.MixedTensorPlans, read(t.allocator, t.io, tmp.dir, opt, &pins, null));
    try fixture.split(tmp.dir, sh, pins[1..]);
    _ = try read(t.allocator, t.io, tmp.dir, opt, &pins, null);
    for ([_]?Shard{ null, .{ .rank = 1, .size = 2 }, .{ .rank = 0, .size = 3 }, .{ .rank = 0, .size = 2, .stages = true } }) |wrong| {
        opt.sh = wrong;
        try t.expectError(error.DistTensorPartMismatch, read(t.allocator, t.io, tmp.dir, opt, &pins, null));
    }
    opt.sh = sh;
    const raw = try tmp.dir.readFileAlloc(t.io, pins[0].name, t.allocator, .limited(8 << 20));
    defer t.allocator.free(raw);
    for ([_]Bytes{ "mlx_serve.tensor_part", "mlx_serve.tensor_cut", "mlx_serve.tensor_whole" }) |field| raw[std.mem.indexOf(u8, raw, field).?] = 'X';
    try tmp.dir.writeFile(t.io, .{ .sub_path = pins[0].name, .data = raw });
    try t.expectError(error.DistShardUneven, read(t.allocator, t.io, tmp.dir, opt, &pins, null));
}

test "glm5_next rank pack: tensor list, original size and grid must still match the whole schema" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const pins = try fixture.write(tmp.dir, true);
    const sh: Shard = .{ .rank = 1, .size = 2 };
    const opt: Options = .{ .sh = sh, .experts = 3 };
    try fixture.split(tmp.dir, sh, &pins);
    const raw = try tmp.dir.readFileAlloc(t.io, pins[0].name, t.allocator, .limited(8 << 20));
    defer t.allocator.free(raw);
    const Case = struct { field: Bytes, err: anyerror };
    for ([_]Case{
        .{ .field = "\"mlx_serve.tensor_whole\":\"", .err = error.GlmHeaderMismatch },
        .{ .field = "\"mlx_serve.tensor_cut\":\"", .err = error.InvalidTensorCut },
        .{ .field = ".weight_scale_inv\":{\"dtype\":\"F32\",\"shape\":[", .err = error.GlmScaleGrid },
    }) |case| {
        const pos = (std.mem.indexOf(u8, raw, case.field) orelse return error.MissingField) + case.field.len;
        const old = raw[pos];
        raw[pos] = if (old == '8') '9' else '8';
        try tmp.dir.writeFile(t.io, .{ .sub_path = pins[0].name, .data = raw });
        raw[pos] = old;
        try t.expectError(case.err, read(t.allocator, t.io, tmp.dir, opt, &pins, null));
    }
}

test "glm5_next rank pack: a mismatched index fails before the first destination allocation" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const pins = try fixture.write(tmp.dir, false);
    const sh: Shard = .{ .rank = 0, .size = 2 };
    try fixture.split(tmp.dir, sh, &pins);
    const index = "model.safetensors.index.json";
    const raw = try tmp.dir.readFileAlloc(t.io, index, t.allocator, .limited(1 << 20));
    defer t.allocator.free(raw);
    raw[std.mem.indexOf(u8, raw, pins[1].name).?] = 'X';
    try tmp.dir.writeFile(t.io, .{ .sub_path = index, .data = raw });
    var buffers = Buffers.init();
    defer buffers.deinit();
    try t.expectError(error.InvalidIndex, read(t.allocator, t.io, tmp.dir, .{ .sh = sh, .experts = 3 }, &pins, &buffers));
    try t.expectEqual(0, buffers.data.count());
}
