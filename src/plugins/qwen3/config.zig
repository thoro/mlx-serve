//! Qwen3 packs (mlx-lm's `qwen3` and `qwen3_moe` layouts): the claim, and the parse into `Parsed` plus this plugin's
//! own fields. MLX-free. The JSON readers here are the Qwen family's (qwen3_5 and qwen3_asr parse through them). A
//! config this plugin does not model the way the engine always served it is refused `unsupported`, so the legacy path
//! keeps it.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const sdk = @import("../../sdk/root.zig");
const generation = @import("../../sdk/config/generation.zig");
const quant_config = @import("../../sdk/config/quantization_config.zig");
const rope_scaling = @import("../../sdk/config/rope_scaling.zig");
const json_read = @import("../../sdk/config/json.zig");
const Span = @import("../../sdk/bases/span.zig").Span;
const pooling_meta = @import("../../sdk/config/pooling_meta.zig");
const weights_meta = @import("weights_meta.zig");

pub const plugin = @import("../../sdk/plugin.zig").Plugin{
    .name = "qwen3",
    .kind = .model,
    .claims = &model_types,
    .gate_models = &.{ "mlx-community/Qwen3-4B-4bit", "mlx-community/Qwen3-30B-A3B-4bit" },
};

pub const model_types = [_][]const u8{ "qwen3", "qwen3_moe", "qwen3_moe_text" };

pub const claims = sdk.claimsByType(&model_types);

/// The fields the forward and the load read.
pub const Config = struct {
    moe: bool = false,
    vocab_size: u32,
    hidden_size: u32,
    intermediate_size: u32 = 0,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    rms_norm_eps: f32,
    rope_theta: f32,
    /// `1 / sqrt(query_pre_attn_scalar)` is the attention scale; the head width when the config omits it.
    query_pre_attn_scalar: u32,
    /// The `rope_scaling` block (mlx-lm's `initialize_rope`).
    rope: rope_scaling.Scaling = .none,
    max_position_embeddings: u32 = 0,
    tie_word_embeddings: bool = false,
    embedding_pack: bool = false,
    /// The pack's metadata names a pooling mode (`pooling_meta.resolve`, as the host's config reads it): the GB10 join
    /// and the padding admission bills follow it, never the folder name. Set by the load's parse only.
    pooling_declared: bool = false,
    /// The GB10 join pads this pack (`Caps.embed_pads`, what admission bills); the load joins no other.
    joins: bool = false,
    num_experts: u32 = 0,
    num_experts_per_tok: u32 = 0,
    moe_intermediate_size: u32 = 0,
    /// The `quantization` block as the quant formats read it (bits 0 = a dense pack).
    quant: abi.Quant = .{},
    /// `{"bits":..,"group_size":..,"mode":".."}` for the quant format's `open`.
    block_json: []const u8 = "{}",
    /// The layers this process loads (`--dist pipeline`, dense only); `num_hidden_layers` is the checkpoint's.
    span: Span = .{ .count = 0, .total = 0 },
};

pub const gpa = std.heap.c_allocator;

pub fn unsupported(comptime name: []const u8, comptime why: []const u8) abi.Verdict {
    return abi.Verdict.refuse(.unsupported, name ++ ": " ++ why);
}

/// A config value as the engine reads it: JSON null is absent.
pub fn field(o: std.json.ObjectMap, key: []const u8) ?std.json.Value {
    const v = o.get(key) orelse return null;
    return if (v == .null) null else v;
}

pub fn int(v: ?std.json.Value) ?u32 {
    const x = v orelse return null;
    if (x != .integer) return null;
    return std.math.cast(u32, x.integer);
}

pub fn float(v: ?std.json.Value) ?f64 {
    const x = v orelse return null;
    const f: f64 = switch (x) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => return null,
    };
    return if (std.math.isFinite(f)) f else null;
}

pub fn boolean(v: ?std.json.Value) ?bool {
    const x = v orelse return null;
    return if (x == .bool) x.bool else null;
}

/// The root object and the text config the engine reads (`text_config` when nested, else the root).
pub const Doc = struct {
    root: std.json.ObjectMap,
    cfg: std.json.ObjectMap,
    model_type: []const u8,
};

pub const DocError = error{ Broken, NotAnObject, NoModelType, BadTextConfig };

pub fn doc(arena: std.mem.Allocator, json: []const u8) DocError!Doc {
    const v = std.json.parseFromSliceLeaky(std.json.Value, arena, json, .{}) catch return error.Broken;
    if (v != .object) return error.NotAnObject;
    const root = v.object;
    const mt = field(root, "model_type") orelse return error.NoModelType;
    if (mt != .string) return error.NoModelType;
    const cfg = if (field(root, "text_config")) |tc| (if (tc == .object) tc.object else return error.BadTextConfig) else root;
    return .{ .root = root, .cfg = cfg, .model_type = mt.string };
}

/// `rope_theta` as the engine reads it: the config's, a `rope_parameters` block's winning.
pub fn ropeTheta(cfg: std.json.ObjectMap) ?f64 {
    var theta = float(field(cfg, "rope_theta"));
    if (field(cfg, "rope_parameters")) |rp| if (rp == .object) if (float(field(rp.object, "rope_theta"))) |t| {
        theta = t;
    };
    return theta;
}

/// The `partial_rotary_factor` the engine reads (in `rope_parameters`, or at the root of the text config); 1 when absent.
pub fn partialRotary(cfg: std.json.ObjectMap, root_too: bool) error{Unsupported}!f64 {
    var p: f64 = 1.0;
    if (root_too) if (field(cfg, "partial_rotary_factor")) |v| {
        p = float(v) orelse return error.Unsupported;
    };
    if (field(cfg, "rope_parameters")) |rp| if (rp == .object) if (field(rp.object, "partial_rotary_factor")) |v| {
        p = float(v) orelse return error.Unsupported;
    };
    return p;
}

fn quantMode(name: []const u8) ?abi.QuantMode {
    inline for (.{ .affine, .nvfp4, .mxfp4, .mxfp8 }) |m| if (std.mem.eql(u8, name, @tagName(m))) return m;
    return null;
}

/// The outer `quantization` block as the engine reads it; `error.Unsupported` for what the native formats cannot
/// serve here (an unknown mode, an affine width MLX has no kernels for, a 2-bit group-128 pack that may be ternary).
pub fn quantization(root: std.json.ObjectMap) error{Unsupported}!abi.Quant {
    return quantizationOf(root, false);
}

/// `quantization`; `rotated` (a Hadamard pack) also takes 2-bit group 128, whose rotated arm the plugin carries.
pub fn quantizationOf(root: std.json.ObjectMap, rotated: bool) error{Unsupported}!abi.Quant {
    // A `--mlx-gguf` file's rebuilt block: the GGUF format reads each tensor's own block type.
    if (json_read.ggufQuant(root) catch return error.Unsupported) |g| return g;
    const q = field(root, "quantization") orelse return .{};
    if (q != .object) return error.Unsupported;
    var out: abi.Quant = .{ .bits = std.math.cast(u8, int(field(q.object, "bits")) orelse 0) orelse return error.Unsupported, .group_size = 64, .mode = .affine };
    if (field(q.object, "group_size")) |g| out.group_size = int(g) orelse return error.Unsupported;
    if (field(q.object, "mode")) |m| if (m == .string) {
        out.mode = quantMode(m.string) orelse return error.Unsupported;
    };
    var it = q.object.iterator();
    while (it.next()) |kv| if (kv.value_ptr.* == .object) if (kv.value_ptr.object.get("mode")) |m| {
        if (m != .string or quantMode(m.string) == null) return error.Unsupported;
    };
    if (out.mode == .affine and out.bits != 0) switch (out.bits) {
        3, 4, 5, 6, 8 => {},
        2 => if (out.group_size == 128 and !rotated) return error.Unsupported,
        else => return error.Unsupported,
    };
    return if (out.bits == 0) .{} else out;
}

/// The quant block as the format's `open` reads it (owned by `gpa`).
pub fn blockJson(q: abi.Quant) ![]const u8 {
    if (q.bits == 0) return gpa.dupe(u8, "{}");
    return std.fmt.allocPrint(gpa, "{{\"bits\":{d},\"group_size\":{d},\"mode\":\"{t}\"}}", .{ q.bits, q.group_size, q.mode });
}

/// Shell facts every Qwen trunk reads the same way: the context, bos, config.json's eos list, the quant block.
pub fn shellCommon(root: std.json.ObjectMap, cfg: std.json.ObjectMap, s: *abi.Shell) error{Unsupported}!void {
    var max_pos = int(field(cfg, "max_position_embeddings")) orelse 0;
    if (max_pos == 0) max_pos = int(field(root, "max_position_embeddings")) orelse 0;
    s.max_position_embeddings = max_pos;
    s.context_cap = max_pos;
    if (field(cfg, "bos_token_id")) |v| if (v == .integer and v.integer >= 0) {
        s.bos = int(v) orelse return error.Unsupported;
    };
    if (field(root, "eos_token_id")) |v| switch (v) {
        .integer => generation.addEos(s, int(v) orelse return error.Unsupported),
        .array => |arr| for (arr.items) |item| if (item == .integer) generation.addEos(s, int(item) orelse return error.Unsupported),
        else => {},
    };
}

pub fn tied(root: std.json.ObjectMap, cfg: std.json.ObjectMap) bool {
    var t = false;
    if (boolean(field(root, "tie_word_embeddings"))) |v| t = v;
    if (boolean(field(cfg, "tie_word_embeddings"))) |v| t = v;
    return t;
}

/// Keys whose presence means a shape this plugin does not serve (another family's, or a feature the base lacks).
const foreign_keys = [_][]const u8{
    "vision_config",               "audio_config", "linear_num_key_heads",        "full_attention_interval", "expert_quant",
    "use_bidirectional_attention", "modules",      "hidden_size_per_layer_input", "qk_scale_factor",         "query_pre_attn_scalar_global",
};

const P = "qwen3";

pub fn parse(dir: *const abi.PackDir, config_json: abi.Str, settings_json: abi.Str, span: ?*const abi.LayerSpan, stub: bool, out: *abi.Parsed) callconv(.c) abi.Verdict {
    _ = settings_json;
    return parseAs(false, dir, config_json, span, stub, out);
}

/// The parse of a `qwen3` / `qwen3_moe` pack, or (`asr`) of Qwen3-ASR's: a dense qwen3 trunk nested under
/// `thinker_config` (its `text_config`), the pack's quantization at the outer root, audio rows spliced at its
/// `audio_token_id` (the engine runs the audio tower).
pub fn parseAs(comptime asr: bool, dir: *const abi.PackDir, config_json: abi.Str, span: ?*const abi.LayerSpan, stub: bool, out: *abi.Parsed) abi.Verdict {
    if (asr and span != null) return unsupported(P, "a layer span (the cluster split)");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const d = doc(arena.allocator(), config_json.slice()) catch |e| return switch (e) {
        error.Broken => abi.Verdict.refuse(.failed, "qwen3: config.json does not parse"),
        error.NotAnObject => abi.Verdict.refuse(.failed, "qwen3: config.json is not an object"),
        else => unsupported(P, "no model_type or text_config"),
    };
    const types: []const []const u8 = if (asr) &.{"qwen3_asr"} else &model_types;
    const type_name = for (types) |t| {
        if (std.mem.eql(u8, t, d.model_type)) break t;
    } else return unsupported(P, "another model_type");
    const moe = !asr and !std.mem.eql(u8, type_name, "qwen3");
    const outer = d.root;
    const root = if (asr) thinker: {
        const t = field(outer, "thinker_config") orelse return unsupported(P, "no thinker_config");
        break :thinker if (t == .object) t.object else return unsupported(P, "thinker_config");
    } else outer;
    const cfg = if (asr) text: {
        const t = field(root, "text_config") orelse return unsupported(P, "no thinker text_config");
        if (t != .object) return unsupported(P, "thinker text_config");
        const mt = field(t.object, "model_type") orelse return unsupported(P, "a thinker trunk other than qwen3");
        if (mt != .string or !std.mem.eql(u8, mt.string, "qwen3")) return unsupported(P, "a thinker trunk other than qwen3");
        break :text t.object;
    } else d.cfg;
    if (quant_config.foreign(outer)) return unsupported(P, "a quantization_config naming a quant_method");
    for (foreign_keys) |k| {
        // Qwen3-ASR's audio tower is the engine's; its rows splice at the placeholder.
        if (asr and std.mem.eql(u8, k, "audio_config")) continue;
        if (field(cfg, k) != null or field(root, k) != null) return unsupported(P, "a key this plugin does not model");
    }
    if (!json_read.allFullAttention(cfg)) return unsupported(P, "layer_types other than full attention");
    // An embedding pack (Qwen3-Embedding: `pooling_mode` or a sentence-transformers sidecar) is the dense trunk; the
    // engine reads its pooling, the dense attention serves the padded batch.
    const pooling_key = field(root, "pooling_mode");
    const sidecar = dir.presence("1_Pooling/config.json");
    const embedding_pack = pooling_key != null or sidecar == .present;
    if ((moe or asr) and embedding_pack) return unsupported(P, "an embedding pack on the MoE layout");
    const act = field(cfg, "hidden_act") orelse return unsupported(P, "no hidden_act");
    if (act != .string or !std.mem.eql(u8, act.string, "silu")) return unsupported(P, "hidden_act other than silu");

    var c: Config = .{
        .moe = moe,
        .embedding_pack = embedding_pack,
        .vocab_size = int(field(cfg, "vocab_size")) orelse return unsupported(P, "vocab_size"),
        .hidden_size = int(field(cfg, "hidden_size")) orelse return unsupported(P, "hidden_size"),
        .num_hidden_layers = int(field(cfg, "num_hidden_layers")) orelse return unsupported(P, "num_hidden_layers"),
        .num_attention_heads = int(field(cfg, "num_attention_heads")) orelse return unsupported(P, "num_attention_heads"),
        .num_key_value_heads = int(field(cfg, "num_key_value_heads")) orelse return unsupported(P, "num_key_value_heads"),
        .head_dim = 0,
        .rms_norm_eps = @floatCast(float(field(cfg, "rms_norm_eps")) orelse return unsupported(P, "rms_norm_eps")),
        .rope_theta = @floatCast(ropeTheta(cfg) orelse return unsupported(P, "no rope_theta")),
        .query_pre_attn_scalar = 0,
    };
    if (c.vocab_size == 0 or c.vocab_size > 1 << 22 or c.hidden_size == 0 or c.hidden_size > 1 << 16 or
        c.num_hidden_layers == 0 or c.num_hidden_layers > 1024 or c.num_attention_heads == 0 or
        c.num_key_value_heads == 0 or c.num_attention_heads % c.num_key_value_heads != 0)
        return unsupported(P, "dimensions out of range");
    // The MoE parse keeps the engine's stale 256 when the config omits head_dim; refuse that instead.
    c.head_dim = if (field(cfg, "head_dim")) |v| int(v) orelse return unsupported(P, "head_dim") else if (moe) return unsupported(P, "no head_dim") else c.hidden_size / c.num_attention_heads;
    if (c.head_dim == 0 or c.head_dim % 2 != 0 or c.head_dim > 512) return unsupported(P, "head_dim");
    c.query_pre_attn_scalar = if (field(cfg, "query_pre_attn_scalar")) |v| int(v) orelse return unsupported(P, "query_pre_attn_scalar") else c.head_dim;
    if (c.query_pre_attn_scalar == 0) return unsupported(P, "query_pre_attn_scalar");
    if ((partialRotary(cfg, false) catch return unsupported(P, "partial_rotary_factor")) != 1.0) return unsupported(P, "a partial rotary factor");
    c.rope = rope_scaling.parse(cfg);
    c.max_position_embeddings = int(field(cfg, "max_position_embeddings")) orelse int(field(root, "max_position_embeddings")) orelse 0;
    if (c.rope == .dynamic and c.max_position_embeddings == 0) c.rope = .unmodeled;
    c.tie_word_embeddings = tied(root, cfg);
    // The load resolves the pack's pooling as the host does and publishes it (`EmbedFacts.pooling`, what the host's
    // config holds when its own parse refuses the pack); discovery's stub reads no sidecar.
    var pooling: ?pooling_meta.Mode = null;
    var resolved = !stub and !moe and !asr and span == null;
    var unread = false;
    if (resolved) {
        pooling = declaredPooling(dir, pooling_key, sidecar) catch |e| switch (e) {
            error.UnsupportedPoolingMode => return unsupported(P, pooling_meta.unsupported_why),
            // A sidecar it could not read: the host reads it itself.
            error.SidecarUnread => blk: {
                resolved = false;
                unread = true;
                break :blk null;
            },
        };
        c.pooling_declared = pooling != null;
    }
    if (moe) {
        c.num_experts = int(field(cfg, "num_experts")) orelse return unsupported(P, "num_experts");
        c.num_experts_per_tok = int(field(cfg, "num_experts_per_tok")) orelse return unsupported(P, "num_experts_per_tok");
        c.moe_intermediate_size = int(field(cfg, "moe_intermediate_size")) orelse return unsupported(P, "moe_intermediate_size");
        if (c.num_experts < 2 or c.num_experts > 1024 or c.num_experts_per_tok == 0 or c.num_experts_per_tok > c.num_experts or c.moe_intermediate_size == 0)
            return unsupported(P, "expert dimensions out of range");
        // Every layer routed, no shared expert: the layout the engine's MoE parse serves.
        if (field(cfg, "mlp_only_layers")) |v| if (v != .array or v.array.items.len != 0) return unsupported(P, "mlp_only_layers");
        if (field(cfg, "decoder_sparse_step")) |v| if ((int(v) orelse 0) != 1) return unsupported(P, "decoder_sparse_step");
        if ((int(field(cfg, "shared_expert_intermediate_size")) orelse 0) != 0) return unsupported(P, "a shared expert");
        c.intermediate_size = int(field(cfg, "intermediate_size")) orelse 0;
    } else {
        c.intermediate_size = int(field(cfg, "intermediate_size")) orelse return unsupported(P, "intermediate_size");
        if (c.intermediate_size == 0) return unsupported(P, "intermediate_size");
        if (field(cfg, "num_experts")) |v| if ((int(v) orelse 0) > 0) return unsupported(P, "experts on the dense layout");
    }
    c.quant = quantization(outer) catch return unsupported(P, "quantization");
    // The MoE layout's loader streams and routes every layer's experts; only the dense trunk loads a span.
    if (moe and span != null) return unsupported(P, "a layer span of the MoE layout");
    c.span = Span.of(span, c.num_hidden_layers) catch return unsupported(P, "a layer span past the checkpoint");

    var p: abi.Parsed = .{ .caps = .{ .batches_decode = !moe and c.rope != .dynamic, .moe = moe, .dflash_capture = true, .experts_stream = moe } };
    if (pooling) |m| p.embed.pooling = switch (m) {
        .mean => .mean,
        .cls => .cls,
        .last_token => .last_token,
    };
    // The load's parse of a dense pack resolved its pooling metadata (`.unset`: none declared).
    p.caps.pooling_resolved = resolved;
    p.caps.pooling_unread = unread;
    // The GB10 join (`plugin.zig`'s `join_dense`): a pack whose metadata this parse read as declaring a mode, with no
    // quantization block at all (not even per-weight entries), untied, no chat head and every projection bf16 (read
    // from the weight headers, which no other pack has read).
    c.joins = c.pooling_declared and field(outer, "quantization") == null and !c.tie_word_embeddings and padsWeights(dir, &c);
    p.caps.embed_pads = c.joins;
    const s = &p.shell;
    s.* = .{
        .vocab_size = c.vocab_size,
        .hidden_size = c.hidden_size,
        .intermediate_size = c.intermediate_size,
        .num_hidden_layers = c.span.count,
        .num_attention_heads = c.num_attention_heads,
        .num_key_value_heads = c.num_key_value_heads,
        .head_dim = c.head_dim,
        .num_experts_per_tok = c.num_experts_per_tok,
        .moe_intermediate_size = c.moe_intermediate_size,
        .act_dtype = .bf16,
        .quant = c.quant,
        .model_type = abi.Str.of(if (moe) "qwen3_moe" else "qwen3"),
    };
    shellCommon(root, cfg, s) catch return unsupported(P, "bos or eos ids");
    if (rope_scaling.layoutNamespace(c.rope)) |ns| p.cache.layout_namespace = abi.Str.of(ns);
    p.chat.sampling_defaults = .{ .top_k = 20, .top_p = 0.95 };
    // Thinking stays off unless the pack's generation_config asks (the host reads that).
    p.chat.thinking_default = .off;
    p.chat.reasoning_dialect = .think_tags;
    // Discovery's stub parse stops at config.json; the load's parse reads the sidecar too.
    if (!stub) generation.apply(dir, s);
    if (asr) p.placeholder_ids.audio = int(field(root, "audio_token_id")) orelse return unsupported(P, "audio_token_id");

    const cfg_out = gpa.create(Config) catch return abi.Verdict.refuse(.failed, "qwen3: out of memory");
    cfg_out.* = c;
    cfg_out.block_json = blockJson(c.quant) catch {
        gpa.destroy(cfg_out);
        return abi.Verdict.refuse(.failed, "qwen3: out of memory");
    };
    p.private = cfg_out;
    out.* = p;
    return .ok;
}

pub fn freeParsed(p: *abi.Parsed) callconv(.c) void {
    if (p.private) |ptr| {
        const c: *Config = @ptrCast(@alignCast(ptr));
        gpa.free(c.block_json);
        gpa.destroy(c);
    }
    p.private = null;
}

/// The pooling the pack's metadata declares (`pooling_meta.resolve`), its sidecar read whole up to the host's bound.
fn declaredPooling(dir: *const abi.PackDir, key: ?std.json.Value, sidecar: abi.FilePresence) error{ UnsupportedPoolingMode, SidecarUnread }!?pooling_meta.Mode {
    const rel = "1_Pooling/config.json";
    if (key) |v| if (v == .string) return pooling_meta.resolve(key, null);
    if (sidecar == .absent) return null;
    if (sidecar == .unknown) return error.SidecarUnread;
    const n = dir.fileBytes(rel);
    if (n > pooling_meta.SIDECAR_MAX) return null;
    // An existing sidecar it cannot size, allocate or read is not "declares none".
    if (n == 0) return error.SidecarUnread;
    const buf = gpa.alloc(u8, @intCast(n)) catch return error.SidecarUnread;
    defer gpa.free(buf);
    var why: abi.Verdict = .{};
    return pooling_meta.resolve(null, dir.readFile(rel, buf, &why) orelse return error.SidecarUnread);
}

/// Whether the pack's weights are those the GB10 join pads, from the headers of the shards the load opens
/// (`loadedShards`): no LM head (`weights_meta.headKeys`), every layer's seven projections bf16 of the shape admission
/// bills from `c`, no scales or bias, no tensor in two shards. False when they do not read.
fn padsWeights(dir: *const abi.PackDir, c: *const Config) bool {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const shards = loadedShards(a, dir) orelse return false;
    const buf = a.alloc(u8, 16 << 20) catch return false;
    // Each tensor name, and its [rows, cols] when it is a 2-D bf16 matrix.
    var shapes: std.StringHashMapUnmanaged(?[2]u64) = .empty;
    for (shards) |name| {
        var len: usize = 0;
        if (!dir.safetensors_header(dir.ctx, .of(name), buf.ptr, buf.len, &len).isOk()) return false;
        const h = std.json.parseFromSliceLeaky(std.json.Value, a, buf[0..len], .{ .allocate = .alloc_always }) catch return false;
        if (h != .object) return false;
        var t = h.object.iterator();
        while (t.next()) |e| {
            // Tensors only: every shard carries its own `__metadata__` (safetensors' reserved name).
            if (std.mem.eql(u8, e.key_ptr.*, "__metadata__")) continue;
            if (e.value_ptr.* != .object or e.value_ptr.object.get("data_offsets") == null) continue;
            const gop = shapes.getOrPut(a, e.key_ptr.*) catch return false;
            if (gop.found_existing) return false;
            gop.value_ptr.* = bf16Matrix(e.value_ptr.*);
        }
    }
    const Map = struct {
        fn has(m: *const std.StringHashMapUnmanaged(?[2]u64), key: []const u8) bool {
            return m.contains(key);
        }
        fn shapeOf(m: *const std.StringHashMapUnmanaged(?[2]u64), key: []const u8) ?[2]u64 {
            return m.get(key) orelse null;
        }
    };
    const prefix = weights_meta.prefixOf("model", "embed_tokens.weight", &shapes, Map.has) orelse return false;
    var hb: [160]u8 = undefined;
    for (weights_meta.headKeys(&hb, prefix)) |key| if (shapes.contains(key)) return false;
    return projectionsMatch(c, prefix, &shapes, Map.shapeOf, Map.has);
}

/// Whether every layer's seven projections (`weights_meta.projections`) are bf16 matrices of the [out, in] shapes
/// admission bills from `c`, with no scales or bias: the parse asks the shard headers, the load its resident tensors
/// before the first padded allocation. `shapeOf`: a bf16 matrix's [rows, cols], else null; `has`: the tensor exists.
pub fn projectionsMatch(c: *const Config, prefix: []const u8, ctx: anytype, comptime shapeOf: fn (@TypeOf(ctx), []const u8) ?[2]u64, comptime has: fn (@TypeOf(ctx), []const u8) bool) bool {
    const q: u64 = @as(u64, c.num_attention_heads) * c.head_dim;
    const kv: u64 = @as(u64, c.num_key_value_heads) * c.head_dim;
    const hid: u64 = c.hidden_size;
    const inter: u64 = c.intermediate_size;
    // `weights_meta.projections`' order: q, k, v, o, gate, up, down, each [out, in].
    const want = [7][2]u64{ .{ q, hid }, .{ kv, hid }, .{ kv, hid }, .{ hid, q }, .{ inter, hid }, .{ inter, hid }, .{ hid, inter } };
    var nb: [256]u8 = undefined;
    for (0..c.num_hidden_layers) |l| for (weights_meta.projections, want) |proj, shape| {
        const base = std.fmt.bufPrint(&nb, "{s}.layers.{d}.{s}", .{ prefix, l, proj }) catch return false;
        const at = base.len;
        const got = shapeOf(ctx, std.fmt.bufPrint(nb[at..], "{s}.weight", .{base}) catch return false) orelse return false;
        if (got[0] != shape[0] or got[1] != shape[1]) return false;
        for ([_][]const u8{ "scales", "bias" }) |leaf| {
            if (has(ctx, std.fmt.bufPrint(nb[at..], "{s}.{s}", .{ base, leaf }) catch return false)) return false;
        }
    };
    return true;
}

/// The shards the weight loader opens, by its rule (`sdk/weights/load.zig` and `resident.indexShardSet`): the root's
/// `*.safetensors` files, those the index names when one of its names exists (an index that does not parse, or names
/// nothing present, is ignored). Null where this parse cannot follow the rule (an absolute name, a folder named like a
/// shard, an empty or unreadable file) or a live index names an LM head, so the join declines.
fn loadedShards(a: std.mem.Allocator, dir: *const abi.PackDir) ?[]const []const u8 {
    const index = "model.safetensors.index.json";
    var named: ?std.StringHashMapUnmanaged(void) = null;
    const n = dir.fileBytes(index);
    if (n > 64 << 20) return null;
    if (n > 0) parsed: {
        const raw = a.alloc(u8, @intCast(n)) catch return null;
        var why: abi.Verdict = .{};
        const v = std.json.parseFromSliceLeaky(std.json.Value, a, dir.readFile(index, raw, &why) orelse return null, .{}) catch break :parsed;
        const wm = (if (v == .object) v.object.get("weight_map") else null) orelse break :parsed;
        if (wm != .object) break :parsed;
        var set: std.StringHashMapUnmanaged(void) = .empty;
        var live = false;
        var head = false;
        var it = wm.object.iterator();
        while (it.next()) |e| {
            head = head or std.mem.endsWith(u8, e.key_ptr.*, "lm_head.weight");
            const name = e.value_ptr.*;
            if (name != .string) continue;
            if (std.fs.path.isAbsolute(name.string)) return null;
            // Each distinct name probed once, until one exists (as `indexShardSet`).
            const gop = set.getOrPut(a, name.string) catch return null;
            if (!gop.found_existing and !live) live = dir.has(name.string);
        }
        // A chat head a live index names rules the join out before any shard is read.
        if (live and head) return null;
        if (live) named = set;
    }
    const list_buf = a.alloc(u8, 4 << 20) catch return null;
    var it = dir.entries("", list_buf) orelse return null;
    var out: std.ArrayList([]const u8) = .empty;
    while (it.next()) |name| {
        if (std.mem.endsWith(u8, name, ".safetensors/")) return null;
        if (!std.mem.endsWith(u8, name, ".safetensors") or std.mem.indexOfScalar(u8, name, '/') != null) continue;
        if (named) |*set| if (!set.contains(name)) continue;
        if (dir.fileBytes(name) == 0) return null;
        out.append(a, name) catch return null;
    }
    return out.items;
}

/// A safetensors header entry's [rows, cols] when it is a 2-D bf16 matrix.
fn bf16Matrix(v: std.json.Value) ?[2]u64 {
    if (v != .object) return null;
    const dt = v.object.get("dtype") orelse return null;
    const shape = v.object.get("shape") orelse return null;
    if (dt != .string or !std.mem.eql(u8, dt.string, "BF16") or shape != .array or shape.array.items.len != 2) return null;
    var out: [2]u64 = undefined;
    for (shape.array.items, &out) |d, *o| o.* = if (d == .integer and d.integer > 0) @intCast(d.integer) else return null;
    return out;
}

pub fn of(p: *const abi.Parsed) *const Config {
    return @ptrCast(@alignCast(p.private.?));
}

// ── tests ──

const testing = std.testing;
const fixture = sdk.fixture;

fn parseJson(json: []const u8, stub: bool, out: *abi.Parsed) abi.Verdict {
    const mem: fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = json }} };
    const dir = mem.packDir();
    return parse(&dir, abi.Str.of(json), .{}, null, stub, out);
}

const qwen3_8b =
    \\{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":4096,"intermediate_size":12288,
    \\ "num_hidden_layers":36,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"vocab_size":151936,
    \\ "rms_norm_eps":1e-6,"rope_theta":1000000,"rope_scaling":null,"max_position_embeddings":40960,"hidden_act":"silu",
    \\ "sliding_window":null,"use_sliding_window":false,"max_window_layers":36,"tie_word_embeddings":false,
    \\ "bos_token_id":151643,"eos_token_id":151645,"quantization":{"group_size":64,"bits":4}}
;

const qwen3_30b_a3b =
    \\{"model_type":"qwen3_moe","hidden_size":2048,"intermediate_size":6144,"num_hidden_layers":48,
    \\ "num_attention_heads":32,"num_key_value_heads":4,"head_dim":128,"vocab_size":151936,"rms_norm_eps":1e-6,
    \\ "rope_theta":1000000.0,"max_position_embeddings":40960,"hidden_act":"silu","num_experts":128,
    \\ "num_experts_per_tok":8,"moe_intermediate_size":768,"norm_topk_prob":true,"decoder_sparse_step":1,
    \\ "mlp_only_layers":[],"tie_word_embeddings":false,"eos_token_id":151645,"quantization":{"group_size":64,"bits":4}}
;

test "qwen3 config: pooling_declared follows the sidecar's content, an empty one declaring nothing (as the host reads it)" {
    for ([_][]const u8{ "{}", "{\"pooling_mode_lasttoken\": true}" }, [_]bool{ false, true }) |side, want| {
        const mem: fixture.MemDir = .{ .files = &.{ .{ .name = "config.json", .bytes = qwen3_8b }, .{ .name = "1_Pooling/config.json", .bytes = side } } };
        const dir = mem.packDir();
        var p: abi.Parsed = .{};
        try testing.expect(parse(&dir, abi.Str.of(qwen3_8b), .{}, null, false, &p).isOk());
        defer freeParsed(&p);
        try testing.expect(of(&p).embedding_pack);
        try testing.expectEqual(want, of(&p).pooling_declared);
        try testing.expectEqual(want, (try pooling_meta.resolve(null, side)) != null);
    }
}

test "qwen3 config: Caps.embed_pads follows the shards the load opens: no LM head, every projection bf16 of the billed shape, untied" {
    const a = testing.allocator;
    const dense = try std.mem.replaceOwned(u8, a, qwen3_8b, ",\"quantization\":{\"group_size\":64,\"bits\":4}}", ",\"pooling_mode\":\"last_token\"}");
    defer a.free(dense);
    const tied_cfg = try std.mem.replaceOwned(u8, a, dense, "\"tie_word_embeddings\":false", "\"tie_word_embeddings\":true");
    defer a.free(tied_cfg);
    const narrow = try std.mem.replaceOwned(u8, a, dense, "\"intermediate_size\":12288", "\"intermediate_size\":8192");
    defer a.free(narrow);
    const Shard = struct {
        const layers = 36;
        // qwen3_8b's [out, in] per projection, in `weights_meta.projections`' order.
        const shapes = [7][]const u8{ "4096,4096", "1024,4096", "1024,4096", "4096,4096", "12288,4096", "12288,4096", "4096,12288" };
        // A safetensors file's header alone (its u64 little-endian length, then the JSON): every layer's projections,
        // bf16 but for `odd` (layer, projection, dtype), and an LM head when asked.
        fn of(al: std.mem.Allocator, head: bool, odd: ?struct { usize, usize, []const u8 }) ![]u8 {
            return part(al, 0, layers, head, odd);
        }
        // Layers `from..to` (the embedding with layer 0) behind a `__metadata__` entry, as every real shard has.
        fn part(al: std.mem.Allocator, from: usize, to: usize, head: bool, odd: ?struct { usize, usize, []const u8 }) ![]u8 {
            var out: std.ArrayList(u8) = .empty;
            errdefer out.deinit(al);
            try out.appendSlice(al, "01234567{\"__metadata__\":{\"format\":\"pt\",\"data_offsets\":\"relative\"}");
            if (from == 0) try out.appendSlice(al, ",\"model.embed_tokens.weight\":{\"dtype\":\"BF16\",\"shape\":[151936,4096],\"data_offsets\":[0,2]}");
            if (head) try out.appendSlice(al, ",\"lm_head.weight\":{\"dtype\":\"BF16\",\"shape\":[1,1],\"data_offsets\":[0,2]}");
            for (from..to) |l| for (weights_meta.projections, 0..) |proj, k| {
                const dt = if (odd) |o| (if (o[0] == l and o[1] == k) o[2] else "BF16") else "BF16";
                const e = try std.fmt.allocPrint(al, ",\"model.layers.{d}.{s}.weight\":{{\"dtype\":\"{s}\",\"shape\":[{s}],\"data_offsets\":[0,2]}}", .{ l, proj, dt, shapes[k] });
                defer al.free(e);
                try out.appendSlice(al, e);
            };
            try out.append(al, '}');
            std.mem.writeInt(u64, out.items[0..8], out.items.len - 8, .little);
            return out.toOwnedSlice(al);
        }
        fn header(al: std.mem.Allocator, json: []const u8) ![]u8 {
            const out = try al.alloc(u8, 8 + json.len);
            std.mem.writeInt(u64, out[0..8], json.len, .little);
            @memcpy(out[8..], json);
            return out;
        }
    };
    const bf16 = try Shard.of(a, false, null);
    defer a.free(bf16);
    const mixed = try Shard.of(a, false, .{ 17, 6, "F16" });
    defer a.free(mixed);
    const head = try Shard.of(a, true, null);
    defer a.free(head);
    const first = try Shard.part(a, 0, 18, false, null);
    defer a.free(first);
    const second = try Shard.part(a, 18, Shard.layers, false, null);
    defer a.free(second);
    const index2 = "{\"metadata\":{\"total_size\":1},\"weight_map\":{\"model.embed_tokens.weight\":\"model-00001-of-00002.safetensors\",\"model.layers.20.mlp.up_proj.weight\":\"model-00002-of-00002.safetensors\"}}";
    // A second copy of one projection in another shard (the index may name either).
    const dup = try Shard.header(a, "{\"model.layers.17.mlp.down_proj.weight\":{\"dtype\":\"F16\",\"shape\":[4096,12288],\"data_offsets\":[0,2]}}");
    defer a.free(dup);
    const index = "{\"weight_map\":{\"model.embed_tokens.weight\":\"model-00001.safetensors\"}}";
    const gone = "{\"weight_map\":{\"model.embed_tokens.weight\":\"model-00001-of-00004.safetensors\",\"model.norm.weight\":\"model-00004-of-00004.safetensors\"}}";
    const stale = "{\"weight_map\":{\"model.embed_tokens.weight\":\"../x.safetensors\"}}";
    const index_up = "{\"weight_map\":{\"lm_head.weight\":\"../x.safetensors\",\"model.embed_tokens.weight\":\"model-00001.safetensors\"}}";
    const File = fixture.File;
    const Case = struct { cfg: []const u8, files: []const File, pads: bool };
    for ([_]Case{
        .{ .cfg = dense, .files = &.{.{ .name = "model.safetensors", .bytes = bf16 }}, .pads = true },
        // One shard under another name: the load opens every top-level safetensors when there is no index.
        .{ .cfg = dense, .files = &.{.{ .name = "weights.safetensors", .bytes = bf16 }}, .pads = true },
        .{ .cfg = dense, .files = &.{.{ .name = "weights.safetensors", .bytes = mixed }}, .pads = false },
        .{ .cfg = dense, .files = &.{.{ .name = "model.safetensors", .bytes = head }}, .pads = false },
        .{ .cfg = tied_cfg, .files = &.{.{ .name = "model.safetensors", .bytes = bf16 }}, .pads = false },
        .{ .cfg = qwen3_8b, .files = &.{.{ .name = "model.safetensors", .bytes = bf16 }}, .pads = false },
        // An index: its shards only (an extra file with a head is not opened).
        .{ .cfg = dense, .files = &.{ .{ .name = "model.safetensors.index.json", .bytes = index }, .{ .name = "model-00001.safetensors", .bytes = bf16 }, .{ .name = "extra.safetensors", .bytes = head } }, .pads = true },
        .{ .cfg = dense, .files = &.{ .{ .name = "model.safetensors.index.json", .bytes = index }, .{ .name = "model-00001.safetensors", .bytes = mixed } }, .pads = false },
        // A live index naming a head declines unread; a stale one (the source repo's) is ignored, as the loader does.
        .{ .cfg = dense, .files = &.{ .{ .name = "model.safetensors.index.json", .bytes = index_up }, .{ .name = "model-00001.safetensors", .bytes = bf16 }, .{ .name = "../x.safetensors", .bytes = head } }, .pads = false },
        .{ .cfg = dense, .files = &.{ .{ .name = "model.safetensors.index.json", .bytes = "{\"weight_map\":{\"lm_head.weight\":\"model-00004-of-00004.safetensors\"}}" }, .{ .name = "model.safetensors", .bytes = bf16 } }, .pads = true },
        .{ .cfg = dense, .files = &.{ .{ .name = "model.safetensors.index.json", .bytes = "{\"weight_map\":{\"w\":\"/abs.safetensors\"}}" }, .{ .name = "model.safetensors", .bytes = bf16 } }, .pads = false },
        // Two shards, each with its own `__metadata__` (holding a `data_offsets` string), indexed or not: the 8B's layout.
        .{ .cfg = dense, .files = &.{ .{ .name = "model.safetensors.index.json", .bytes = index2 }, .{ .name = "model-00001-of-00002.safetensors", .bytes = first }, .{ .name = "model-00002-of-00002.safetensors", .bytes = second } }, .pads = true },
        .{ .cfg = dense, .files = &.{ .{ .name = "model-00001-of-00002.safetensors", .bytes = first }, .{ .name = "model-00002-of-00002.safetensors", .bytes = second } }, .pads = true },
        // The loader's rule: an index that does not parse, or names no file present (the 8B's own index names the
        // source repo's shards), is ignored; one naming a file present, even outside the root, filters the root.
        .{ .cfg = dense, .files = &.{ .{ .name = "model.safetensors.index.json", .bytes = "{\"weight_map\":1}" }, .{ .name = "model.safetensors", .bytes = bf16 } }, .pads = true },
        .{ .cfg = dense, .files = &.{ .{ .name = "model.safetensors.index.json", .bytes = gone }, .{ .name = "model-00001-of-00002.safetensors", .bytes = first }, .{ .name = "model-00002-of-00002.safetensors", .bytes = second } }, .pads = true },
        .{ .cfg = dense, .files = &.{ .{ .name = "model.safetensors.index.json", .bytes = stale }, .{ .name = "weights.safetensors", .bytes = bf16 }, .{ .name = "../x.safetensors", .bytes = bf16 } }, .pads = false },
        // Shapes other than those admission bills from the config.
        .{ .cfg = narrow, .files = &.{.{ .name = "model.safetensors", .bytes = bf16 }}, .pads = false },
        // A projection in two shards declines, in either listing order.
        .{ .cfg = dense, .files = &.{ .{ .name = "model-00001.safetensors", .bytes = bf16 }, .{ .name = "model-00002.safetensors", .bytes = dup } }, .pads = false },
        .{ .cfg = dense, .files = &.{ .{ .name = "model-00002.safetensors", .bytes = dup }, .{ .name = "model-00001.safetensors", .bytes = bf16 } }, .pads = false },
    }) |case| {
        var files: [4]File = undefined;
        files[0] = .{ .name = "config.json", .bytes = case.cfg };
        @memcpy(files[1 .. 1 + case.files.len], case.files);
        const mem: fixture.MemDir = .{ .files = files[0 .. 1 + case.files.len] };
        const dir = mem.packDir();
        var p: abi.Parsed = .{};
        try testing.expect(parse(&dir, abi.Str.of(case.cfg), .{}, null, false, &p).isOk());
        defer freeParsed(&p);
        try testing.expectEqual(case.pads, p.caps.embed_pads);
        try testing.expectEqual(case.pads, of(&p).joins);
    }
}

test "qwen3 config: a pooled, untied pack with any quantization block (per-weight entries only) reads no shard header" {
    const a = testing.allocator;
    const per_weight = try std.mem.replaceOwned(u8, a, qwen3_8b, ",\"quantization\":{\"group_size\":64,\"bits\":4}}", ",\"pooling_mode\":\"last_token\",\"quantization\":{\"model.layers.0.mlp.gate_proj\":{\"group_size\":64,\"bits\":4}}}");
    defer a.free(per_weight);
    const Count = struct {
        var reads: usize = 0;
        var inner: abi.PackDir = undefined;
        fn header(ctx: ?*anyopaque, rel: abi.Str, buf: [*]u8, cap: usize, len: *usize) callconv(.c) abi.Verdict {
            reads += 1;
            return inner.safetensors_header(ctx, rel, buf, cap, len);
        }
    };
    // A shard header any read would find, so a read is what the count sees.
    const st = "\x02\x00\x00\x00\x00\x00\x00\x00{}";
    const mem: fixture.MemDir = .{ .files = &.{ .{ .name = "config.json", .bytes = per_weight }, .{ .name = "model.safetensors", .bytes = st } } };
    Count.inner = mem.packDir();
    Count.reads = 0;
    var dir = Count.inner;
    dir.safetensors_header = Count.header;
    var p: abi.Parsed = .{};
    try testing.expect(parse(&dir, abi.Str.of(per_weight), .{}, null, false, &p).isOk());
    defer freeParsed(&p);
    try testing.expect(of(&p).pooling_declared and of(&p).quant.bits == 0 and !of(&p).tie_word_embeddings);
    try testing.expect(!p.caps.embed_pads);
    try testing.expectEqual(@as(usize, 0), Count.reads);
}

test "qwen3 config: a pooling sidecar it cannot read leaves the pooling unresolved, so the host reads it itself" {
    const Refuse = struct {
        fn read(_: ?*anyopaque, _: abi.Str, _: [*]u8, _: usize, _: *usize) callconv(.c) abi.Verdict {
            return abi.Verdict.refuse(.failed, "unreadable");
        }
    };
    const mem: fixture.MemDir = .{ .files = &.{ .{ .name = "config.json", .bytes = qwen3_8b }, .{ .name = "1_Pooling/config.json", .bytes = "{\"pooling_mode_lasttoken\": true}" } } };
    var dir = mem.packDir();
    dir.read = &Refuse.read;
    var p: abi.Parsed = .{};
    try testing.expect(parse(&dir, abi.Str.of(qwen3_8b), .{}, null, false, &p).isOk());
    defer freeParsed(&p);
    try testing.expect(!p.caps.pooling_resolved and p.caps.pooling_unread and !p.caps.embed_pads and !of(&p).pooling_declared and p.embed.pooling == .unset);
}

test "qwen3 config: the load's parse refuses an unsupported explicit pooling mode and reads a sidecar past 4 KiB; discovery's stub resolves none" {
    const a = testing.allocator;
    const last = "{\"pooling_mode_lasttoken\": true}";
    const max = try std.mem.replaceOwned(u8, a, qwen3_8b, "\"quantization\"", "\"pooling_mode\":\"max\",\"quantization\"");
    defer a.free(max);
    const big = "{\"pooling_mode_lasttoken\": true, \"note\": \"" ++ @as([5000]u8, @splat('x')) ++ "\"}";
    for ([_][]const u8{ max, qwen3_8b }, [_][]const u8{ last, big }, [_]bool{ false, true }) |cfg, side, loads| {
        const mem: fixture.MemDir = .{ .files = &.{ .{ .name = "config.json", .bytes = cfg }, .{ .name = "1_Pooling/config.json", .bytes = side } } };
        const dir = mem.packDir();
        var p: abi.Parsed = .{};
        const ok = parse(&dir, abi.Str.of(cfg), .{}, null, false, &p).isOk();
        defer if (ok) freeParsed(&p);
        try testing.expectEqual(loads, ok);
        if (ok) try testing.expect(of(&p).pooling_declared and p.embed.pooling == .last_token and p.caps.pooling_resolved and !p.caps.pooling_unread);
        var stub: abi.Parsed = .{};
        try testing.expect(parse(&dir, abi.Str.of(cfg), .{}, null, true, &stub).isOk());
        defer freeParsed(&stub);
        try testing.expect(!of(&stub).pooling_declared and stub.embed.pooling == .unset and !stub.caps.pooling_resolved);
    }
}

test "qwen3 config: a Qwen3-8B pack parses into the shell, batching, the family sampling defaults" {
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(qwen3_8b, true, &p).isOk());
    defer freeParsed(&p);
    try testing.expect(p.caps.batches_decode and !p.caps.moe);
    try testing.expectEqual(@as(u32, 128), of(&p).query_pre_attn_scalar);
    try testing.expectEqualSlices(u32, &.{151645}, p.shell.eos[0..p.shell.eos_count]);
    try testing.expectEqualStrings("qwen3", p.shell.model_type.slice());
    try testing.expectEqual(@as(i32, 20), p.chat.sampling_defaults.top_k);
    try testing.expect(p.chat.thinking_default == .off and p.chat.reasoning_dialect == .think_tags);
}

test "qwen3 config: a Qwen3-30B-A3B pack is the MoE layout, serial, its expert facts in the shell" {
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(qwen3_30b_a3b, true, &p).isOk());
    defer freeParsed(&p);
    try testing.expect(!p.caps.batches_decode and p.caps.moe);
    try testing.expectEqual(@as(u32, 8), p.shell.num_experts_per_tok);
    try testing.expectEqual(@as(u32, 128), of(&p).num_experts);
    try testing.expectEqualStrings("qwen3_moe", p.shell.model_type.slice());
}

test "qwen3 config: a dense pack parses a pipeline span to its own layers; the MoE layout and a span past the end are refused" {
    const mem: fixture.MemDir = .{ .files = &.{} };
    const dir = mem.packDir();
    var p: abi.Parsed = .{};
    try testing.expect(parse(&dir, .of(qwen3_8b), .{}, &.{ .first = 20, .count = 16 }, true, &p).isOk());
    defer freeParsed(&p);
    try testing.expectEqual(@as(u32, 16), p.shell.num_hidden_layers);
    try testing.expect(!of(&p).span.keeps("model.embed_tokens.weight") and of(&p).span.keeps("model.layers.35.mlp.up_proj.weight"));
    var past: abi.Parsed = .{};
    try testing.expect(parse(&dir, .of(qwen3_8b), .{}, &.{ .first = 20, .count = 17 }, true, &past).code == .unsupported);
    var moe: abi.Parsed = .{};
    try testing.expect(parse(&dir, .of(qwen3_30b_a3b), .{}, &.{ .first = 0, .count = 24 }, true, &moe).code == .unsupported);
}

test "qwen3 config: shapes this plugin does not serve are refused unsupported, broken JSON failed" {
    inline for (.{
        "{\"model_type\":\"llama\"}",
        qwen3_8b[0 .. qwen3_8b.len - 1] ++ ",\"layer_types\":[\"sliding_attention\"]}",
        qwen3_30b_a3b[0 .. qwen3_30b_a3b.len - 1] ++ ",\"pooling_mode\":\"last_token\"}",
        qwen3_30b_a3b[0 .. qwen3_30b_a3b.len - 1] ++ ",\"shared_expert_intermediate_size\":512}",
    }) |json| {
        var p: abi.Parsed = .{};
        const v = parseJson(json, true, &p);
        try testing.expect(v.code == .unsupported and p.private == null);
    }
    var p: abi.Parsed = .{};
    try testing.expectEqual(abi.Verdict.Code.failed, parseJson("{", true, &p).code);
}

test "qwen3 config: the defaults released MoE configs carry are served (empty mlp_only_layers, sparse step 1, all-full layer_types, a null rope_scaling)" {
    const v5 = qwen3_30b_a3b[0 .. qwen3_30b_a3b.len - 1] ++ ",\"layer_types\":[\"full_attention\",\"full_attention\"],\"rope_scaling\":null}";
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(v5, true, &p).isOk());
    defer freeParsed(&p);
    try testing.expect(of(&p).rope == .none and p.caps.moe);
}

test "qwen3 config: the rope scalings mlx-lm builds are served, their K/V under a fresh SSD namespace" {
    inline for (.{
        .{ ",\"rope_parameters\":{\"rope_type\":\"yarn\",\"factor\":4.0,\"original_max_position_embeddings\":32768}}", true },
        .{ ",\"rope_parameters\":{\"type\":\"linear\",\"factor\":2.0}}", true },
        .{ ",\"rope_parameters\":{\"type\":\"dynamic\",\"factor\":2.0}}", false },
    }) |case| {
        inline for (.{ qwen3_8b, qwen3_30b_a3b }) |base| {
            var p: abi.Parsed = .{};
            const cfg = base[0 .. base.len - 1] ++ case[0];
            try testing.expect(parseJson(cfg, true, &p).isOk());
            defer freeParsed(&p);
            try testing.expect(of(&p).rope != .none);
            try testing.expectEqualStrings("scaled-rope-v1", p.cache.layout_namespace.slice());
            // Dynamic NTK ropes each forward at the base its positions reach: no batched rows.
            if (!case[1]) try testing.expect(!p.caps.batches_decode);
        }
    }
}

test "qwen3 config: transformers v5's all-full layer_types and rope_parameters read as the plain rope" {
    const v5 = qwen3_8b[0 .. qwen3_8b.len - 1] ++ ",\"layer_types\":[\"full_attention\"],\"rope_parameters\":{\"rope_type\":\"default\",\"rope_theta\":5000000}}";
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(v5, true, &p).isOk());
    defer freeParsed(&p);
    try testing.expectEqual(@as(f32, 5000000), of(&p).rope_theta);
}
