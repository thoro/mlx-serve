//! GLM-5.3-Flash release layout, before loader renaming or expert stacking.

const std = @import("std");
const Value = std.json.Value;
const shard = @import("shard.zig");
const Axis = shard.Shard.Axis;
const Bytes = []const u8;

fn eq(x: Bytes, y: Bytes) bool {
    return std.mem.eql(u8, x, y);
}

fn oneOf(x: Bytes, keys: []const Bytes) bool {
    for (keys) |key| if (eq(x, key)) return true;
    return false;
}

fn field(v: Value, key: Bytes) Value {
    return if (v == .object) v.object.get(key) orelse .null else .null;
}

fn string(v: Value, key: Bytes) Bytes {
    const s = field(v, key);
    return if (s == .string) s.string else "";
}

pub fn selected(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, sh: shard.Shard) !bool {
    const raw = dir.readFileAlloc(io, "config.json", a, .limited(16 << 20)) catch |err| switch (err) {
        error.FileNotFound => return false,
        else => return err,
    };
    const root = try std.json.parseFromSliceLeaky(Value, a, raw, .{});
    const text = field(root, "text_config");
    const types = &.{ "glm5_next", "glm5_next_text" };
    if (!oneOf(string(root, "model_type"), types) and !oneOf(string(text, "model_type"), types)) return false;
    const tq = field(text, "quantization_config");
    const q = if (tq != .null) tq else field(root, "quantization_config");
    if (!eq(string(q, "quant_method"), "fp8")) return false;
    const block = field(q, "weight_block_size");
    if (!eq(string(q, "fmt"), "e4m3") or block != .array or block.array.items.len != 2) return error.GlmQuantization;
    for (block.array.items) |d| if (d != .integer or d.integer != 128) return error.GlmQuantization;
    if (sh.size != 2 or sh.rank >= 2 or sh.stages) return error.Usage;
    return true;
}

pub const Placement = struct {
    axis: ?Axis = null,
    dtype: enum { BF16, F32, F8_E4M3 } = .BF16,
};

fn strip(key: Bytes, prefix: Bytes) ?Bytes {
    return if (std.mem.startsWith(u8, key, prefix)) key[prefix.len..] else null;
}

fn numbered(key: *Bytes, limit: u32) !u32 {
    const end = std.mem.indexOfScalar(u8, key.*, '.') orelse return error.GlmUnknownTensor;
    if (end > 1 and key.*[0] == '0') return error.GlmUnknownTensor;
    const n = shard.TensorCut.decimal(u32, key.*[0..end]) catch return error.GlmUnknownTensor;
    if (n >= limit) return error.GlmUnknownTensor;
    key.* = key.*[end + 1 ..];
    return n;
}

fn vision(key: Bytes) !Placement {
    const suffix = std.mem.lastIndexOfScalar(u8, key, '.') orelse return error.GlmUnknownTensor;
    const weight = eq(key[suffix..], ".weight");
    if (!weight and !eq(key[suffix..], ".bias")) return error.GlmUnknownTensor;
    const stem = key[0..suffix];
    if (strip(stem, "blocks.")) |b| {
        var name = b;
        _ = try numbered(&name, 24);
        if (oneOf(name, &.{ "attn.qkv", "attn.proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj" })) return .{};
        if (weight and oneOf(name, &.{ "norm1", "norm2", "attn.q_norm", "attn.k_norm" })) return .{};
    } else {
        if (oneOf(stem, &.{ "patch_embed.proj", "downsample", "merger.post_projection_norm" })) return .{};
        if (weight and oneOf(stem, &.{ "post_layernorm", "merger.proj", "merger.gate_proj", "merger.up_proj", "merger.down_proj" })) return .{};
    }
    return error.GlmUnknownTensor;
}

fn projection(key: Bytes, attention: bool) !Placement {
    const dot = std.mem.lastIndexOfScalar(u8, key, '.') orelse return error.GlmUnknownTensor;
    const stem = key[0..dot];
    const axis: ?Axis = if (attention) blk: {
        if (oneOf(stem, &.{ "q_a_proj", "kv_a_proj_with_mqa" })) break :blk null;
        if (eq(stem, "q_b_proj")) break :blk .rows;
        if (eq(stem, "o_proj")) break :blk .cols;
        return error.GlmUnknownTensor;
    } else if (oneOf(stem, &.{ "gate_proj", "up_proj" })) .rows else if (eq(stem, "down_proj")) .cols else return error.GlmUnknownTensor;
    if (eq(key[dot..], ".weight")) return .{ .axis = axis, .dtype = .F8_E4M3 };
    if (eq(key[dot..], ".weight_scale_inv")) return .{ .axis = axis, .dtype = .F32 };
    return error.GlmUnknownTensor;
}

/// A null axis is an explicit replica. An unrecognized stored key is an error.
pub fn placement(key: Bytes) !Placement {
    if (eq(key, "lm_head.weight")) return .{ .axis = .rows };
    if (strip(key, "model.visual.")) |v| return vision(v);
    const lang = strip(key, "model.language_model.") orelse return error.GlmUnknownTensor;
    if (oneOf(lang, &.{ "embed_tokens.weight", "norm.weight" })) return .{};
    var name = strip(lang, "layers.") orelse return error.GlmUnknownTensor;
    const layer = try numbered(&name, 46);
    if (oneOf(name, &.{ "input_layernorm.weight", "post_attention_layernorm.weight" })) return .{};
    if (layer == 45) {
        if (oneOf(name, &.{ "enorm.weight", "hnorm.weight", "eh_proj.weight", "shared_head.norm.weight" })) return .{};
    } else {
        if (oneOf(name, &.{ "hc_attn_fn", "hc_ffn_fn" })) return .{};
        if (oneOf(name, &.{ "hc_attn_base", "hc_attn_scale", "hc_ffn_base", "hc_ffn_scale" })) return .{ .dtype = .F32 };
    }
    if (strip(name, "mlp.")) |m| {
        if (layer < 3) return projection(m, false);
        if (eq(m, "gate.weight")) return .{};
        if (eq(m, "gate.e_score_correction_bias")) return .{ .dtype = .F32 };
        if (strip(m, "shared_experts.")) |s| return projection(s, false);
        var e = strip(m, "experts.") orelse return error.GlmUnknownTensor;
        _ = try numbered(&e, 288);
        return projection(e, false);
    }
    const attn = strip(name, "self_attn.") orelse return error.GlmUnknownTensor;
    if (layer == 45 or layer % 4 == 3) {
        if (eq(attn, "kv_b_proj.weight")) return .{ .axis = .rows };
        if (oneOf(attn, &.{ "q_a_layernorm.weight", "kv_a_layernorm.weight" })) return .{};
        if (strip(attn, "indexer.")) |i| {
            if (oneOf(i, &.{ "wk.weight", "wq_b.weight", "weights_proj.weight", "k_norm.weight", "k_norm.bias", "index_kpool_compress_gate", "index_kpool_compress_ape" })) return .{};
            return error.GlmUnknownTensor;
        }
        return projection(attn, true);
    }
    if (oneOf(attn, &.{ "q_proj.weight", "k_proj.weight", "v_proj.weight", "f_b_proj.weight", "g_b_proj.weight", "b_proj.weight" })) return .{ .axis = .rows };
    if (oneOf(attn, &.{ "q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight" })) return .{ .axis = .vec };
    if (oneOf(attn, &.{ "A_log", "dt_bias" })) return .{ .axis = .vec, .dtype = .F32 };
    if (oneOf(attn, &.{ "f_a_proj.weight", "g_a_proj.weight", "o_norm.weight" })) return .{};
    if (eq(attn, "o_proj.weight")) return .{ .axis = .cols };
    return error.GlmUnknownTensor;
}

/// One schema SHA-256 per shard in zai-org/GLM-5.3-Flash at 46a050bec13002ad29ee795c16e61cf4fa3c4a9c.
pub fn pin(file: Bytes) !Bytes {
    const digits = strip(file, "model-") orelse return error.GlmUnknownShard;
    if (digits.len < 5 or !eq(digits[5..], "-of-00062.safetensors")) return error.GlmUnknownShard;
    const n = shard.TensorCut.decimal(usize, digits[0..5]) catch return error.GlmUnknownShard;
    if (n < 1 or n > 62) return error.GlmUnknownShard;
    var lines = std.mem.tokenizeAny(u8, @embedFile("glm5_headers.sha256"), "\r\n");
    for (1..n) |_| _ = lines.next() orelse return error.GlmUnknownShard;
    return lines.next() orelse error.GlmUnknownShard;
}

fn dim(v: Value) !usize {
    if (v != .integer or v.integer <= 0) return error.InvalidSafetensors;
    return @intCast(v.integer);
}

const Sha = std.crypto.hash.sha2.Sha256;

/// Hash the original schema in payload order, expanding a resumed rank back to whole dimensions.
pub const Schema = struct {
    sha: Sha = Sha.init(.{}),

    pub fn add(self: *Schema, doc: Value, key: Bytes, shape: []const Value, bytes: usize, local: bool) !?Axis {
        const rule = try placement(key);
        if (!eq(string(doc.object.get(key).?, "dtype"), @tagName(rule.dtype))) return error.GlmDtype;
        if (shape.len == 0 or shape.len > 5 or (rule.axis != null and rule.axis != .vec and shape.len != 2)) return error.InvalidSafetensors;
        const axis = if (rule.axis) |ax| ax.of(shape.len) else null;
        var size: usize = switch (rule.dtype) {
            .BF16 => 2,
            .F32 => 4,
            .F8_E4M3 => 1,
        };
        self.sha.update(key);
        self.sha.update(" ");
        self.sha.update(@tagName(rule.dtype));
        var buf: [256]u8 = undefined;
        const alignment: usize = if (rule.dtype == .F8_E4M3) 256 else 2;
        for (shape, 0..) |v, i| {
            const n = try dim(v);
            size = try std.math.mul(usize, size, n);
            const whole = if (local and axis == i) try std.math.mul(usize, n, 2) else n;
            if (axis == i and whole % alignment != 0) return error.DistShardUneven;
            self.sha.update(try std.fmt.bufPrint(&buf, " {d}", .{whole}));
        }
        self.sha.update("\n");
        if (size != bytes) return error.InvalidSafetensors;
        if (rule.dtype == .F8_E4M3) {
            const mate = try std.fmt.bufPrint(&buf, "{s}_scale_inv", .{key});
            const grid = field(doc.object.get(mate) orelse return error.GlmMissingMate, "shape");
            if (shape.len != 2 or grid != .array or grid.array.items.len != 2) return error.GlmScaleGrid;
            for (shape, grid.array.items) |w, g| {
                const n = try dim(w);
                if (n % 128 != 0 or n / 128 != try dim(g)) return error.GlmScaleGrid;
            }
        } else if (std.mem.endsWith(u8, key, "_scale_inv") and !doc.object.contains(key[0 .. key.len - "_scale_inv".len])) return error.GlmMissingMate;
        return rule.axis;
    }

    pub fn finish(self: *Schema, whole: u64, expected: Bytes) !void {
        var buf: [32]u8 = undefined;
        self.sha.update(try std.fmt.bufPrint(&buf, "{d}\n", .{whole}));
        if (!eq(&std.fmt.bytesToHex(self.sha.finalResult(), .lower), expected)) return error.GlmHeaderMismatch;
    }
};

test "dist-cut GLM selects block FP8 only for this family and rejects the wrong grid" {
    const t = std.testing;
    const fp8 =
        \\"quantization_config":{"quant_method":"fp8","fmt":"e4m3","weight_block_size":[128,128]}
    ;
    const text = "\"model_type\":\"glm5_next_text\"";
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const sh: shard.Shard = .{ .rank = 0, .size = 2 };
    for ([_]Bytes{ "{" ++ text ++ "}", "{\"model_type\":\"qwen4\"," ++ fp8 ++ "}" }) |other| {
        try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = other });
        try t.expect(!try selected(a, t.io, tmp.dir, sh));
    }
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"text_config\":{" ++ text ++ "," ++ fp8 ++ "}}" });
    try t.expect(try selected(a, t.io, tmp.dir, sh));
    const wrong = "{\"model_type\":\"glm5_next\",\"quantization_config\":{\"quant_method\":\"fp8\",\"fmt\":\"e4m3\",\"weight_block_size\":[128,64]}}";
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = wrong });
    try t.expectError(error.GlmQuantization, selected(a, t.io, tmp.dir, sh));
    try t.expectError(error.GlmUnknownShard, pin("model-00000-of-00062.safetensors"));
    try t.expectError(error.GlmUnknownShard, pin("model-00001-of-00061.safetensors"));
}
