//! Two shards split through each routed layer, shuffled expert numbers. Layer 45 keeps its release number.

const std = @import("std");
const t = std.testing;
const cut = @import("../../sdk/weights/dist_cut.zig");
const glm = @import("../../sdk/weights/glm5_cut.zig");
const Shard = @import("../../sdk/weights/shard.zig").Shard;
const pack = @import("rank_pack.zig");
const Bytes = []const u8;
const Writer = std.Io.Writer.Allocating;

pub const json = configJson(false);

fn configJson(comptime joined: bool) Bytes {
    const heads = if (joined)
        \\"index_n_heads":32,"num_attention_heads":64,"qk_nope_head_dim":256,"v_head_dim":256,"q_lora_rank":128,"kv_lora_rank":512,
    else
        \\"index_n_heads":2,"num_attention_heads":2,"qk_nope_head_dim":128,"v_head_dim":128,"q_lora_rank":128,"kv_lora_rank":128,
    ;
    return
    \\{"model_type":"glm5_next","text_config":{"vocab_size":256,"hidden_size":128,"num_hidden_layers":4,
    ++ "\n" ++ heads ++ "\n" ++
        \\"index_head_dim":128,"index_kpool":4,"index_topk":8,"intermediate_size":256,
        \\"n_routed_experts":3,"num_experts_per_tok":2,"first_k_dense_replace":3,"moe_intermediate_size":512,
        \\"routed_scaling_factor":2.5,"swiglu_limit":10,"n_shared_experts":1,"linear_attn_config":{"num_heads":2,"head_dim":128,"short_conv_kernel_size":4}},
        \\"quantization_config":{"quant_method":"fp8","fmt":"e4m3","activation_scheme":"dynamic","weight_block_size":[128,128]}}
    ;
}

const File = struct {
    header: Writer,
    data: Writer,
    schema: Writer,
    numeric: bool = false,

    fn init(a: std.mem.Allocator) File {
        return .{ .header = .init(a), .data = .init(a), .schema = .init(a) };
    }

    fn add(f: *File, key: Bytes, dims: []const usize) !void {
        const rule = try glm.placement(key);
        const dt = @tagName(rule.dtype);
        var bytes: usize = switch (rule.dtype) {
            .F8_E4M3 => 1,
            .F32 => 4,
            .BF16 => 2,
        };
        try f.schema.writer.print("{s} {s}", .{ key, dt });
        for (dims) |d| {
            bytes *= d;
            try f.schema.writer.print(" {d}", .{d});
        }
        try f.schema.writer.writeByte('\n');
        const start = f.data.written().len;
        try f.header.writer.print("{c}\"{s}\":{{\"dtype\":\"{s}\",\"shape\":{f},\"data_offsets\":[{d},{d}]}}", .{
            @as(u8, if (start == 0) '{' else ','), key, dt, std.json.fmt(dims, .{}), start, start + bytes,
        });
        const buf = try f.data.writer.writableSlice(bytes);
        const tag = std.hash.Wyhash.hash(7, key);
        if (!f.numeric) {
            for (buf, 0..) |*b, i| b.* = @truncate(tag +% i +% (i / 127));
            return;
        }
        var prng = std.Random.DefaultPrng.init(tag);
        const rng = prng.random();
        switch (rule.dtype) {
            .F8_E4M3 => for (buf) |*b| {
                const v = rng.int(u8);
                b.* = (v & 128) | (32 + (v & 31));
            },
            .BF16 => for (std.mem.bytesAsSlice(u16, buf)) |*b| {
                const norm = std.mem.endsWith(u8, key, "norm.weight");
                const scale: f32 = if (std.mem.endsWith(u8, key, "conv1d.weight")) 0.8 else if (std.mem.endsWith(u8, key, "embed_tokens.weight")) 0.5 else 0.0625;
                const x = if (norm) 1 else (2 * rng.float(f32) - 1) * scale;
                b.* = @import("../../sdk/quant/fp8_block128_gemv.zig").f32ToBf16(x);
            },
            .F32 => for (std.mem.bytesAsSlice(f32, buf)) |*v| {
                v.* = if (std.mem.endsWith(u8, key, "_scale_inv")) (1 + rng.float(f32)) * 0.023 else rng.float(f32) - 0.5;
            },
        }
    }

    fn tensor(f: *File, base: Bytes, leaf: Bytes, shape: []const usize) !void {
        var buf: [192]u8 = undefined;
        const key = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ base, leaf });
        try f.add(key, shape);
        if ((try glm.placement(key)).dtype == .F8_E4M3)
            try f.add(try std.fmt.bufPrint(&buf, "{s}.{s}_scale_inv", .{ base, leaf }), &.{ shape[0] / 128, shape[1] / 128 });
    }

    fn mlp(f: *File, base: Bytes, width: usize) !void {
        for ([_]Bytes{ "gate_proj.weight", "up_proj.weight" }) |leaf| try f.tensor(base, leaf, &.{ width, 128 });
        try f.tensor(base, "down_proj.weight", &.{ 128, width });
    }

    fn write(f: *File, dir: std.Io.Dir, name: Bytes) ![64]u8 {
        try f.header.writer.writeByte('}');
        const n = f.header.written().len;
        try f.schema.writer.print("{d}\n", .{8 + n + f.data.written().len});
        var hash: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(f.schema.written(), &hash, .{});
        const file = try dir.createFile(t.io, name, .{});
        defer file.close(t.io);
        var len: [8]u8 = undefined;
        std.mem.writeInt(u64, &len, n, .little);
        for ([_]Bytes{ &len, f.header.written(), f.data.written() }) |s| try file.writeStreamingAll(t.io, s);
        return std.fmt.bytesToHex(hash, .lower);
    }
};

pub const names = [_]Bytes{ "first.safetensors", "second.safetensors" };

pub fn write(dir: std.Io.Dir, mtp: bool) ![2]pack.Pin {
    return writePack(dir, mtp, false, false);
}

pub fn numeric(dir: std.Io.Dir) ![2]pack.Pin {
    return writePack(dir, false, true, false);
}

pub fn numericHead(dir: std.Io.Dir) ![2]pack.Pin {
    return writePack(dir, true, true, false);
}

pub fn joinedHead(dir: std.Io.Dir) ![2]pack.Pin {
    return writePack(dir, true, true, true);
}

fn writePack(dir: std.Io.Dir, mtp: bool, finite: bool, joined: bool) ![2]pack.Pin {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var files = [_]File{ .init(a), .init(a) };
    for (&files) |*file| file.numeric = finite;
    const f = &files[0];
    const root = "model.language_model";
    try f.add("lm_head.weight", &.{ 256, 128 });
    try f.tensor(root, "embed_tokens.weight", &.{ 256, 128 });
    try f.tensor(root, "norm.weight", &.{128});
    try f.add("model.visual.post_layernorm.weight", &.{128});
    for ([_]u32{ 0, 1, 2, 3, 45 }) |i| {
        if (i == 45 and !mtp) continue;
        const base = try std.fmt.allocPrint(a, root ++ ".layers.{d}", .{i});
        for ([_]Bytes{ "input_layernorm.weight", "post_attention_layernorm.weight" }) |leaf| try f.tensor(base, leaf, &.{128});
        if (i == 45) {
            for ([_]Bytes{ "enorm.weight", "hnorm.weight", "shared_head.norm.weight" }) |leaf| try f.tensor(base, leaf, &.{128});
            try f.tensor(base, "eh_proj.weight", &.{ 128, 256 });
        } else inline for (.{ "hc_attn_", "hc_ffn_" }) |p| {
            try f.tensor(base, p ++ "fn", &.{ 24, 512 });
            try f.tensor(base, p ++ "scale", &.{3});
            try f.tensor(base, p ++ "base", &.{24});
        }
        const attn = try std.mem.concat(a, u8, &.{ base, ".self_attn" });
        if (i < 3) {
            inline for (.{ "q", "k", "v" }) |p| {
                try f.tensor(attn, p ++ "_proj.weight", &.{ 256, 128 });
                try f.tensor(attn, p ++ "_conv1d.weight", &.{ 256, 1, 4 });
            }
            inline for (.{ "f", "g" }) |p| {
                try f.tensor(attn, p ++ "_a_proj.weight", &.{ 128, 128 });
                try f.tensor(attn, p ++ "_b_proj.weight", &.{ 256, 128 });
            }
            try f.tensor(attn, "A_log", &.{2});
            try f.tensor(attn, "dt_bias", &.{256});
            try f.tensor(attn, "o_norm.weight", &.{128});
            try f.tensor(attn, "o_proj.weight", &.{ 128, 256 });
            const offset = f.data.written().len;
            try f.tensor(attn, "b_proj.weight", &.{ 2, 128 });
            // A one-head rank uses a scalar dot for b. Keep one product per head when comparing to a padded GEMV.
            if (joined) for (0..2) |h| {
                const b = std.mem.bytesAsSlice(u16, f.data.written()[offset..]);
                @memset(b[h * 128 + 1 ..][0..127], 0);
            };
            try f.mlp(try std.mem.concat(a, u8, &.{ base, ".mlp" }), 256);
        } else {
            const latent: usize = if (joined) 512 else 128;
            const width: usize = if (joined) 64 * 256 else 256;
            try f.tensor(attn, "q_a_proj.weight", &.{ 128, 128 });
            try f.tensor(attn, "kv_a_proj_with_mqa.weight", &.{ latent, 128 });
            for ([_]Bytes{ "indexer.wk.weight", "indexer.index_kpool_compress_gate" }) |leaf|
                try f.tensor(attn, leaf, &.{ 128, 128 });
            try f.tensor(attn, "q_a_layernorm.weight", &.{128});
            try f.tensor(attn, "kv_a_layernorm.weight", &.{latent});
            for ([_]Bytes{ "indexer.k_norm.weight", "indexer.k_norm.bias" }) |leaf|
                try f.tensor(attn, leaf, &.{128});
            try f.tensor(attn, "q_b_proj.weight", &.{ width, 128 });
            try f.tensor(attn, "kv_b_proj.weight", &.{ 2 * width, latent });
            try f.tensor(attn, "o_proj.weight", &.{ 128, width });
            try f.tensor(attn, "indexer.index_kpool_compress_ape", &.{ 4, 128 });
            const index_heads: usize = if (joined) 32 else 2;
            try f.tensor(attn, "indexer.wq_b.weight", &.{ 128 * index_heads, 128 });
            try f.tensor(attn, "indexer.weights_proj.weight", &.{ index_heads, 128 });
            try f.tensor(base, "mlp.gate.weight", &.{ 3, 128 });
            try f.tensor(base, "mlp.gate.e_score_correction_bias", &.{3});
            try f.mlp(try std.mem.concat(a, u8, &.{ base, ".mlp.shared_experts" }), 512);
            for ([_]usize{ 2, 0, 1 }) |e|
                try files[e % 2].mlp(try std.fmt.allocPrint(a, "{s}.mlp.experts.{d}", .{ base, e }), 512);
        }
    }
    try dir.writeFile(t.io, .{ .sub_path = "config.json", .data = if (joined) configJson(true) else json });
    var pins: [2]pack.Pin = undefined;
    var index = Writer.init(a);
    try index.writer.writeAll("{\"weight_map\":{");
    var first = true;
    for (&files, names, &pins) |*file, name, *pin| {
        pin.* = .{ .name = name, .digest = try file.write(dir, name) };
        const doc = try std.json.parseFromSliceLeaky(std.json.Value, a, file.header.written(), .{});
        for (doc.object.keys()) |key| {
            if (!first) try index.writer.writeByte(',');
            try index.writer.print("\"{s}\":\"{s}\"", .{ key, name });
            first = false;
        }
    }
    try index.writer.writeAll("}}");
    try dir.writeFile(t.io, .{ .sub_path = "model.safetensors.index.json", .data = index.written() });
    return pins;
}

pub fn split(dir: std.Io.Dir, sh: Shard, pins: []const pack.Pin) !void {
    var out: std.Io.Writer.Discarding = .init(&.{});
    for (pins) |pin| _ = try cut.cutFile(t.allocator, t.io, dir, pin.name, sh, &pin.digest, true, &out.writer);
}
