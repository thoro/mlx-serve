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
const ExpertTiles = @import("../../sdk/quant/fp8_block128_gemv.zig").ExpertTiles;
const buffer_bytes = 4 << 20;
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
pub fn releaseGeometry(c: anytype, w: Widths) !void {
    if (!c.glm_fp8 or c.modelopt or c.num_hidden_layers != 45 or c.first_k_dense_replace != 3 or
        c.hidden_size != 4096 or c.num_experts != 288 or c.num_experts_per_tok != 8 or
        w.kda != 32 or w.dsa != 32 or w.expert != 1024 or w.dense != 6144 or w.vocab_rows != 77440 or
        c.linear_key_head_dim != 128 or c.linear_conv_kernel_dim != 4 or c.dsa_head_dim != 256 or
        c.dsa_index_heads != 32 or c.dsa_index_head_dim != 128 or c.dsa_index_kpool != 4 or
        c.dsa_q_lora_rank != 1536 or c.dsa_kv_lora_rank != 512) return error.GlmRankGeometry;
}

pub fn release(c: anytype, w: Widths, vision: bool) !Options {
    try releaseGeometry(c, w);
    if (c.dist_span != null or c.dist_dsv41 != null or c.stream_experts_override != null or c.expert_bank)
        return error.GlmRankGeometry;
    const env = @import("../../env.zig");
    const Rotation = @import("../../sdk/bases/kda_hybrid/pair_rotation.zig");
    const rotation = try Rotation.read();
    return .{
        .sh = w.sh,
        .experts = c.num_experts,
        .vision = vision and c.has_vision,
        .mtp = c.mtp_override,
        .route_fuse = if (rotation.len == 0) Rotation.setFlag(.GLM5_TP_ROUTE_FUSE) else rotation.uses(.route) or rotation.uses(.set),
        .mhc_one = if (rotation.len == 0) env.on(.GLM5_TP_MHC_ONE) else rotation.uses(.mhc),
        .draft4 = c.glm_mtp_depth != 0 and env.notOff(.GLM5_TP_DRAFT4),
        .kda_int8 = env.on(.GLM5_TP_KDA_INT8),
    };
}

pub const Options = struct {
    sh: ?Shard,
    experts: u32,
    vision: bool = false,
    mtp: ?bool = null,
    require_cut: bool = false,
    tiled: bool = false,
    route_fuse: bool = false,
    mhc_one: bool = false,
    kda_int8: bool = false,
    draft4: bool = false,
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

fn widen(k: Bytes) bool {
    return std.mem.endsWith(u8, k, "_fn") or std.mem.endsWith(u8, k, ".mlp.gate.weight") or
        std.mem.endsWith(u8, k, "index_kpool_compress_gate") or std.mem.endsWith(u8, k, "index_kpool_compress_ape");
}

pub fn int8Bytes(codes: u64) u64 {
    return codes + codes / (128 * 128) * @sizeOf(f32);
}

// Four bits per weight and two BF16 parameters per group of 64.
pub fn draftBytes(bf16_bytes: u64) u64 {
    return bf16_bytes / 4 + bf16_bytes / 32;
}

pub const Bill = struct {
    families: std.EnumArray(Family, u64) = .initFill(0),
    widened: u64 = 0,
    include_int8: bool = false,
    kda_int8: u64 = 0,
    draft_head: u64 = 0,
    expanded: u64 = 0,
    plan_bytes: u64 = 0,
    split: u64 = 0,

    pub fn get(b: Bill, f: Family) u64 {
        return b.families.get(f);
    }

    pub fn payload(b: Bill) u64 {
        var n: u64 = 0;
        for (b.families.values) |v| n += v;
        return n;
    }

    pub fn resident(b: Bill) u64 {
        return b.payload() + b.widened + b.expanded + b.kda_int8 + b.draft_head;
    }

    pub fn peak(b: Bill) u64 {
        // The read plan and its page buffer go away before the first KV split. Derived KDA copies are built last.
        return b.payload() + b.widened + @max(b.plan_bytes + buffer_bytes, b.split, b.expanded + b.kda_int8 + b.draft_head);
    }

    fn add(b: *Bill, k: Bytes, f: Family, bytes: u64) void {
        b.families.getPtr(f).* += bytes;
        if (b.include_int8 and f == .kda) inline for (.{ "q", "k", "v", "o" }) |proj| {
            if (std.mem.endsWith(u8, k, "self_attn." ++ proj ++ "_proj.weight")) {
                b.kda_int8 += int8Bytes(bytes / 2);
            }
        };
        if (widen(k)) b.widened += bytes;
        if (std.mem.endsWith(u8, k, ".kv_b_proj.weight")) b.split = @max(b.split, bytes);
        if (f == .kda and std.mem.endsWith(u8, k, ".dt_bias")) b.expanded += bytes;
    }
};

pub const Destination = struct {
    name: Bytes,
    dtype: @FieldType(glm.Placement, "dtype"),
    dims: [5]i32 = @splat(0),
    ndim: usize,
    bytes: usize,
};

// Darwin needs a page boundary for the offset, length and address of each uncached read.
// The window also serves adjacent tensors and the two halves of whole-pack rows.
const Pages = struct {
    file: Io.File,
    io: Io,
    buf: []u8,
    scratch: []u8 = &.{},
    start: u64 = 0,
    len: usize = 0,

    fn copy(p: *Pages, off: u64, dst: []u8, sink: anytype) !void {
        var done: usize = 0;
        while (done < dst.len) {
            const pos = off + done;
            if (pos < p.start or pos >= p.start + p.len) {
                try sink.check();
                p.start = std.mem.alignBackward(u64, pos, std.heap.pageSize());
                p.len = try p.file.readPositional(p.io, &.{p.buf}, p.start);
                if (pos >= p.start + p.len) return error.EndOfStream;
            }
            const at: usize = @intCast(pos - p.start);
            const n = @min(p.len - at, dst.len - done);
            @memcpy(dst[done..][0..n], p.buf[at..][0..n]);
            done += n;
        }
    }
};

const Read = struct {
    dest: Destination,
    offset: usize = 0,
    pos: u64,
    runs: usize,
    take: usize,
    skip: usize,
    bank_layer: ?u8 = null,
    to_f32: bool = false,

    fn fill(r: Read, pages: *Pages, sink: anytype) !void {
        const buf = try sink.buffer(r.dest);
        if (buf.len != r.dest.bytes) return error.GlmBankGeometry;
        const dst = buf[r.offset..][0 .. r.runs * r.take];
        if (r.bank_layer != null and r.dest.ndim == 5) {
            const k = @as(usize, @intCast(r.dest.dims[2])) * 128;
            if (k * 32 > pages.scratch.len or dst.len % (k * 32) != 0 or (r.runs != 1 and r.take != k)) return error.GlmBankGeometry;
            const rows = pages.scratch[0 .. k * 32];
            for (0..dst.len / rows.len) |group| {
                const off = group * rows.len;
                if (r.runs == 1) {
                    try pages.copy(r.pos + r.skip + off, rows, sink);
                } else for (0..32) |i| {
                    try pages.copy(r.pos + r.skip + 2 * (off + i * k), rows[i * k ..][0..k], sink);
                }
                try ExpertTiles.pack(dst[off..][0..rows.len], rows, k);
            }
            return;
        }
        for (0..r.runs) |i| {
            try pages.copy(r.pos + r.skip + i * 2 * r.take, dst[i * r.take ..][0..r.take], sink);
        }
        // BF16 is the high half of F32. Expand backwards in the final allocation.
        if (r.to_f32) {
            var i = dst.len / 2;
            while (i != 0) {
                i -= 1;
                const bits = std.mem.readInt(u16, dst[i * 2 ..][0..2], .little);
                std.mem.writeInt(u32, buf[i * 4 ..][0..4], @as(u32, bits) << 16, .little);
            }
        }
    }
};

fn target(a: Allocator, tensor: anytype, key: Bytes, base: u64, experts: u32, keep_bf16: bool) !Read {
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
        r.bank_layer = try shard.TensorCut.decimal(u8, key["model.language_model.layers.".len..at]);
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
    if (r.bank_layer != null) return r;
    if (!keep_bf16 and widen(key)) {
        r.to_f32 = true;
        d.dtype = .F32;
        d.bytes *= 2;
    }
    inline for (.{ "q", "k", "v" }, 0..) |part, i| {
        const proj = ".self_attn." ++ part ++ "_proj.weight";
        const conv = ".self_attn." ++ part ++ "_conv1d.weight";
        const is_conv = std.mem.endsWith(u8, key, conv);
        if (is_conv or std.mem.endsWith(u8, key, proj)) {
            const suffix = if (is_conv) conv else proj;
            d.name = try std.mem.concat(a, u8, &.{ key[0 .. key.len - suffix.len], if (is_conv) ".self_attn.conv1d.weight" else ".self_attn.qkv_proj.weight" });
            r.offset = i * n;
            d.bytes *= 3;
            d.dims[0] *= 3;
            // [C,1,K] and [C,K,1] have identical contiguous bytes.
            if (is_conv) std.mem.swap(i32, &d.dims[1], &d.dims[2]);
            return r;
        }
    }
    d.name = try a.dupe(u8, key);
    return r;
}

const Source = struct { file: Io.File, reads: std.ArrayList(Read) = .empty };

/// A null sink is the admission pass. Only the tiny test packs supply their own schema digests.
pub fn read(gpa: Allocator, io: Io, dir: Io.Dir, options: Options, pins: ?[]const Pin, sink: anytype) !Bill {
    if (!@import("builtin").is_test and pins != null) return error.GlmUnknownShard;
    const sh = try checkedShard(options.sh);
    const loading = @TypeOf(sink) != @TypeOf(null);
    if (loading) try sink.check();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const raw = try dir.readFileAlloc(io, "model.safetensors.index.json", a, .limited(64 << 20));
    const index = try std.json.parseFromSliceLeaky(std.json.Value, a, raw, .{});
    if (index != .object) return error.InvalidIndex;
    var map = index.object.get("weight_map") orelse return error.InvalidIndex;
    if (map != .object) return error.InvalidIndex;
    const count = if (pins) |p| p.len else 62;
    // Keep only the read descriptors and names through the payload reads. Only q_proj -> qkv_proj grows.
    var names_len: usize = 0;
    for (map.object.keys()) |key| names_len += key.len + 2;
    const names = try gpa.alloc(u8, if (loading) names_len else 0);
    defer gpa.free(names);
    var strings = std.heap.FixedBufferAllocator.init(names);
    var sources: std.ArrayList(Source) = .empty;
    defer sources.deinit(gpa);
    defer for (sources.items) |*src| {
        src.file.close(io);
        src.reads.deinit(gpa);
    };
    var bill: Bill = .{ .include_int8 = options.kda_int8, .plan_bytes = names_len + map.object.count() * @sizeOf(Read) + count * @sizeOf(Source) };
    var pending: [46]usize = @splat(0);
    var cut: ?bool = null;
    var head = false;
    try sources.ensureTotalCapacityPrecise(gpa, count);
    for (0..count) |i| {
        if (loading) try sink.check();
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
        if (options.require_cut and !local) return error.GlmPairNeedsCut;
        if (cut != null and cut.? != local) return error.MixedTensorPlans;
        cut = local;
        if (loading) try src.reads.ensureTotalCapacityPrecise(gpa, plan.tensors.len);
        for (plan.tensors) |tensor| {
            const kv = map.object.fetchSwapRemove(tensor.name) orelse return error.InvalidIndex;
            if (kv.value != .string or !std.mem.eql(u8, kv.value.string, name)) return error.InvalidIndex;
            const key = kv.key;
            const f = family(key);
            if (f == .vision and (!options.vision or sh.rank != 0)) continue;
            if (f == .mtp and !(options.mtp orelse true)) continue;
            if (std.mem.eql(u8, key, mtp_prefix ++ "eh_proj.weight")) head = true;
            bill.add(key, f, tensor.runs * tensor.take);
            const keep_bf16 = ((options.route_fuse and f == .router and std.mem.endsWith(u8, key, ".gate.weight")) or
                (options.mhc_one and f == .mhc and std.mem.endsWith(u8, key, "_fn"))) and
                (try glm.placement(key)).dtype == .BF16;
            // Decode still reads the widened table. The original rows stay resident for prefill.
            if (keep_bf16) bill.expanded += tensor.runs * tensor.take;
            if (!loading) continue;
            var r = try target(strings.allocator(), tensor, key, base, options.experts, keep_bf16);
            if (options.tiled and r.bank_layer != null and r.dest.dtype == .F8_E4M3) {
                const dims = r.dest.dims;
                r.dest.dims = try ExpertTiles.shape(dims[0], dims[1], dims[2]);
                r.dest.ndim = 5;
            }
            if (r.bank_layer) |layer| pending[layer] += 1;
            src.reads.appendAssumeCapacity(r);
        }
    }
    if (options.draft4 and head) bill.draft_head = draftBytes(bill.get(.head));
    if (map.object.count() != 0) return error.InvalidIndex;
    if ((options.mtp == true or bill.get(.mtp) != 0) and !head) return error.NoMtpHead;
    if (loading) {
        _ = arena.reset(.free_all);
        try sink.start(bill);
        const buf = try std.heap.page_allocator.alloc(u8, buffer_bytes);
        defer std.heap.page_allocator.free(buf);
        for (sources.items, 1..) |src, i| {
            if (comptime @import("builtin").os.tag.isDarwin()) {
                if (std.c.fcntl(src.file.handle, std.c.F.NOCACHE, @as(c_int, 1)) != 0 or
                    std.c.fcntl(src.file.handle, std.c.F.RDAHEAD, @as(c_int, 0)) != 0) return error.NoCacheFcntl;
            }
            // Borrow one group of 32 rows from the page buffer, keeping the load budget fixed.
            const end = if (options.tiled) buffer_bytes - 32 * 4096 else buf.len;
            var pages: Pages = .{ .file = src.file, .io = io, .buf = buf[0..end], .scratch = buf[end..] };
            for (src.reads.items) |r| {
                try r.fill(&pages, sink);
                if (r.bank_layer) |layer| {
                    pending[layer] -= 1;
                    if (pending[layer] == 0 and (layer % 10 == 0 or layer == 3 or layer == 45))
                        try sink.stage("banks", layer);
                }
            }
            try sink.stage("file", i);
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
    files: usize = 0,
    n_banks: usize = 0,
    banks: [2]usize = undefined,
    stop_after_file: ?usize = null,

    pub fn start(_: *Buffers, _: Bill) !void {}

    pub fn check(b: *Buffers) !void {
        if (b.stop_after_file == b.files) return error.GlmRankMemoryGuard;
    }

    pub fn stage(b: *Buffers, tag: []const u8, number: usize) !void {
        if (std.mem.eql(u8, tag, "file")) b.files = number else {
            b.banks[b.n_banks] = number;
            b.n_banks += 1;
        }
    }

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
        var with_copy = opt;
        with_copy.kda_int8 = true;
        const extra = try read(t.allocator, t.io, tmp.dir, with_copy, &pins, null);
        try t.expectEqual(after.payload(), extra.payload());
        try t.expectEqual(after.resident() + 3 * 4 * (128 * 128 + 4), extra.resident());
        try t.expectEqual(whole.data.count(), local.data.count());
        var bytes: u64 = 0;
        var it = whole.data.iterator();
        while (it.next()) |e| {
            try t.expectEqualSlices(u8, e.value_ptr.*, local.data.get(e.key_ptr.*).?);
            bytes += e.value_ptr.*.len;
        }
        try t.expectEqual(bytes, after.payload() + after.widened);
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
        try t.expectEqual(after.payload() - after.get(.mtp) - after.get(.vision), lean.payload());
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

test "glm5_next rank pack: read directly into the joined rows and widened tables" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const pins = try fixture.write(tmp.dir, true);
    for (0..2) |r| {
        const sh: Shard = .{ .rank = @intCast(r), .size = 2 };
        var sink = Buffers.init();
        defer sink.deinit();
        const b = try read(t.allocator, t.io, tmp.dir, .{ .sh = sh, .experts = 3 }, &pins, &sink);
        const base = "model.language_model.layers.0.self_attn.";
        const joined = sink.data.get(base ++ "qkv_proj.weight") orelse return error.MissingJoinedRows;
        const conv = sink.data.get(base ++ "conv1d.weight") orelse return error.MissingJoinedConv;
        inline for (.{ "q", "k", "v" }, 0..) |p, i| {
            inline for (.{ "_proj.weight", "_conv1d.weight" }, .{ joined, conv }) |suffix, data| {
                const key = base ++ p ++ suffix;
                try t.expect(!sink.data.contains(key));
                const n = data.len / 3;
                const tag = std.hash.Wyhash.hash(7, key);
                for (data[i * n ..][0..n], r * n..) |byte, j|
                    try t.expectEqual(@as(u8, @truncate(tag +% j +% (j / 127))), byte);
            }
        }
        const router = "model.language_model.layers.45.mlp.gate.weight";
        const wide = sink.data.get(router).?;
        try t.expectEqual(3 * 128 * 4, wide.len);
        const tag = std.hash.Wyhash.hash(7, router);
        for (0..3 * 128) |i| {
            const j = 2 * i;
            try t.expectEqualSlices(u8, &.{ 0, 0, @truncate(tag +% j +% (j / 127)), @truncate(tag +% j +% 1 +% ((j + 1) / 127)) }, wide[i * 4 ..][0..4]);
        }
        var allocated: u64 = 0;
        var it = sink.data.valueIterator();
        while (it.next()) |v| allocated += v.len;
        try t.expectEqual(allocated + 3 * 128 * 4, b.resident());
    }
}

test "glm5_next rank pack: report completed banks across shards and stop between reads" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const pins = try fixture.write(tmp.dir, true);
    const opt: Options = .{ .sh = .{ .rank = 0, .size = 2 }, .experts = 3 };
    try fixture.split(tmp.dir, opt.sh.?, &pins);
    var complete = Buffers.init();
    defer complete.deinit();
    _ = try read(t.allocator, t.io, tmp.dir, opt, &pins, &complete);
    try t.expectEqual(2, complete.files);
    try t.expectEqualSlices(usize, &.{ 3, 45 }, complete.banks[0..complete.n_banks]);
    var stopped = Buffers.init();
    defer stopped.deinit();
    stopped.stop_after_file = 1;
    try t.expectError(error.GlmRankMemoryGuard, read(t.allocator, t.io, tmp.dir, opt, &pins, &stopped));
    try t.expectEqual(1, stopped.files);
    try t.expectEqual(0, stopped.n_banks);
}

test "glm5_next rank pack: one unaligned tensor spans full windows and a short final page" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const page = std.heap.pageSize();
    const src = try t.allocator.alloc(u8, 3 * page + 37);
    defer t.allocator.free(src);
    for (src, 0..) |*b, i| b.* = @truncate(i + i / 127);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "pages", .data = src });
    const file = try tmp.dir.openFile(t.io, "pages", .{});
    defer file.close(t.io);
    const buf = try std.heap.page_allocator.alloc(u8, page);
    defer std.heap.page_allocator.free(buf);
    var pages: Pages = .{ .io = t.io, .file = file, .buf = buf };
    var sink = Buffers.init();
    defer sink.deinit();
    const dst = try t.allocator.alloc(u8, src.len - 13);
    defer t.allocator.free(dst);
    try pages.copy(13, dst, &sink);
    try t.expectEqualSlices(u8, src[13..], dst);
    try t.expectEqual(page * 3, pages.start);
    try t.expectEqual(37, pages.len);
    try t.expectError(error.EndOfStream, pages.copy(src.len, dst[0..1], &sink));
}

test "glm5_next rank pack: a memory refusal before validation leaves the sink empty" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const pins = try fixture.write(tmp.dir, true);
    var sink = Buffers.init();
    defer sink.deinit();
    sink.stop_after_file = 0;
    try t.expectError(error.GlmRankMemoryGuard, read(t.allocator, t.io, tmp.dir, .{ .sh = .{ .rank = 0, .size = 2 }, .experts = 3 }, &pins, &sink));
    try t.expectEqual(0, sink.data.count());
}

test "glm5_next rank pack: KV splits and the reader peak at different times" {
    var b = Bill{};
    for (0..12) |_| b.add("self_attn.kv_b_proj.weight", .dsa, 16 << 20);
    b.add("layer.mlp.gate.weight", .router, 2304 << 10);
    b.add("self_attn.dt_bias", .kda, 16384);
    const loaded = (12 * 16 << 20) + (2 * 2304 << 10) + 16384;
    try t.expectEqual(loaded + 16384, b.resident());
    try t.expectEqual(loaded + (16 << 20), b.peak());
    b.plan_bytes = 16 << 20;
    try t.expectEqual(loaded + b.plan_bytes + buffer_bytes, b.peak());
}

test "glm5_next pair: a distributed load requires a marked cut" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const pins = try fixture.write(tmp.dir, false);
    const opts: Options = .{ .sh = .{ .rank = 0, .size = 2 }, .experts = 3, .require_cut = true };
    try t.expectError(error.GlmPairNeedsCut, read(t.allocator, t.io, tmp.dir, opts, &pins, null));
    try fixture.split(tmp.dir, opts.sh.?, &pins);
    _ = try read(t.allocator, t.io, tmp.dir, opts, &pins, null);
}

test "glm5_next rank pack: tile only routed codes on either rank and preserve every scale and byte count" {
    for (0..2) |r| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const pins = try fixture.write(tmp.dir, true);
        const sh: Shard = .{ .rank = @intCast(r), .size = 2 };
        var opt: Options = .{ .sh = sh, .experts = 3, .vision = true, .mtp = true };
        var plain = Buffers.init();
        defer plain.deinit();
        const bill = try read(t.allocator, t.io, tmp.dir, opt, &pins, &plain);
        opt.tiled = true;
        for ([_]bool{ false, true }) |cut| {
            if (cut) try fixture.split(tmp.dir, sh, &pins);
            var tiled = Buffers.init();
            defer tiled.deinit();
            try t.expectEqualDeep(bill, try read(t.allocator, t.io, tmp.dir, opt, &pins, &tiled));
            var it = plain.data.iterator();
            var banks: usize = 0;
            while (it.next()) |e| {
                const name = e.key_ptr.*;
                const src = e.value_ptr.*;
                const dst = tiled.data.get(name).?;
                if (std.mem.indexOf(u8, name, expert_marker) == null or !std.mem.endsWith(u8, name, ".weight")) {
                    try t.expectEqualSlices(u8, src, dst);
                    continue;
                }
                banks += 1;
                const k: usize = if (std.mem.endsWith(u8, name, "down_proj.weight")) 256 else 128;
                for (src, 0..) |v, i| {
                    const row = i / k;
                    const j = (row / 32 * k + (i % k) / 128 * 128) * 32 + row % 32 * 128 + i % 128;
                    if (v != dst[j]) return error.WrongExpertTile;
                }
                if (k == 256) try t.expect(!std.mem.eql(u8, src, dst));
            }
            try t.expectEqual(6, banks);
        }
    }
}

test "glm5_next pair: route fuse keeps the BF16 trunk router and bills the F32 decode copy" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const pins = try fixture.numeric(tmp.dir);
    var opts: Options = .{ .sh = .{ .rank = 0, .size = 2 }, .experts = 3 };
    var plain = Buffers.init();
    defer plain.deinit();
    const off = try read(t.allocator, t.io, tmp.dir, opts, &pins, &plain);
    opts.route_fuse = true;
    var fused = Buffers.init();
    defer fused.deinit();
    const on = try read(t.allocator, t.io, tmp.dir, opts, &pins, &fused);
    const key = "model.language_model.layers.3.mlp.gate.weight";
    const raw = fused.data.get(key).?;
    const wide = plain.data.get(key).?;
    try t.expectEqual(raw.len * 2, wide.len);
    for (0..raw.len / 2) |i| try t.expectEqualSlices(u8, raw[2 * i ..][0..2], wide[4 * i + 2 ..][0..2]);
    try t.expectEqual(off.resident() + raw.len, on.resident());
    try t.expectEqualDeep(on, try read(t.allocator, t.io, tmp.dir, opts, &pins, null));
}

test "glm5_next pair: one-launch mHC retains the exact BF16 mixes with and without fused routing" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const pins = try fixture.numeric(tmp.dir);
    const sh: Shard = .{ .rank = 1, .size = 2 };
    try fixture.split(tmp.dir, sh, &pins);
    for ([_]bool{ false, true }) |route| {
        var opts: Options = .{ .sh = sh, .experts = 3, .route_fuse = route };
        var plain = Buffers.init();
        defer plain.deinit();
        const off = try read(t.allocator, t.io, tmp.dir, opts, &pins, &plain);
        opts.mhc_one = true;
        var fused = Buffers.init();
        defer fused.deinit();
        const on = try read(t.allocator, t.io, tmp.dir, opts, &pins, &fused);
        var bytes: usize = 0;
        var it = plain.data.iterator();
        while (it.next()) |entry| {
            const key = entry.key_ptr.*;
            const raw = fused.data.get(key).?;
            const wide = entry.value_ptr.*;
            if (!std.mem.endsWith(u8, key, "_fn")) {
                try t.expectEqualSlices(u8, wide, raw);
                continue;
            }
            try t.expectEqual(raw.len * 2, wide.len);
            for (0..raw.len / 2) |i| {
                try t.expectEqualSlices(u8, &.{ 0, 0, raw[2 * i], raw[2 * i + 1] }, wide[4 * i ..][0..4]);
            }
            bytes += raw.len;
        }
        try t.expectEqual(8 * 24 * 512 * 2, bytes);
        try t.expectEqual(off.resident() + bytes, on.resident());
        try t.expectEqualDeep(on, try read(t.allocator, t.io, tmp.dir, opts, &pins, null));
    }
}

test "glm5_next pair: resident KDA int8 copy includes QKV and O scale grids on each rank" {
    var b = Bill{ .include_int8 = true };
    for (0..34) |_| inline for (.{ "q", "k", "v", "o" }) |p| {
        b.add("self_attn." ++ p ++ "_proj.weight", .kda, 4096 * 4096 * 2);
    };
    b.add("self_attn.o_proj.weight", .dsa, 4096 * 8192);
    b.add("self_attn.g_b_proj.weight", .kda, 128 * 4096 * 2);
    var off = Bill{};
    off.add("self_attn.q_proj.weight", .kda, 4096 * 4096 * 2);
    try t.expectEqual(off.payload(), off.resident());
    const bytes = 34 * 4 * (4096 * 4096 + 32 * 32 * 4);
    try t.expectEqual(bytes, b.kda_int8);
    try t.expectEqual(b.payload() + bytes, b.resident());
    try t.expectEqual(b.resident(), b.peak());
}

test "glm5_next pair: 4-bit draft head bills one half including both affine tables" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const pins = try fixture.numericHead(tmp.dir);
    var opts: Options = .{ .sh = .{ .rank = 0, .size = 2 }, .experts = 3, .mtp = true };
    const plain = try read(t.allocator, t.io, tmp.dir, opts, &pins, null);
    opts.draft4 = true;
    const draft = try read(t.allocator, t.io, tmp.dir, opts, &pins, null);
    try t.expectEqual(plain.payload(), draft.payload());
    try t.expectEqual(plain.resident() + 128 * (64 + 2 * 4), draft.resident());
    try t.expectEqual(178421760, draftBytes(77440 * 4096 * 2));
}
