//! GLM-5.3-Flash (`glm5_next`): KDA linear attention and DeepSeek sparse attention inside DeepSeek-V4's 4-stream
//! Sinkhorn hyper-connections, a 288-expert sigmoid MoE. Its own trunk (`trunk.zig`) and forward
//! (`table_forward.zig`); batched rows advance each slot's state by its own call.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const sdk = @import("../../sdk/root.zig");
const mlx = @import("../../mlx/ffi.zig");
const host = @import("../../sdk/bases/kda_hybrid/host.zig");
const fwd = @import("table_forward.zig");
const head = @import("head.zig");
const fixture = @import("../../sdk/bases/kda_hybrid/fixture.zig");
const trunk = @import("../../sdk/bases/kda_hybrid/trunk.zig");
const moe_fused = @import("moe_fused.zig");
const glm5 = @import("glm5_next.zig");
pub const config = @import("config.zig");

pub const plugin = config.plugin;

pub const table = abi.ModelTable{
    .name = abi.Str.of(plugin.name),
    .claims = config.claims,
    .parse = &config.parse,
    .free_parsed = &config.freeParsed,
    .bill = &bill,
    .load = &load,
    .unload = &host.unload,
    .release_slot = &releaseSlot,
    .forward = &forward,
    .cache = &.{ .layout = &layout },
    .weights = &.{ .resident_bytes = &residentBytes },
    .spec = &.{ .trunk_weight = &trunkWeight, .head = &head.hooks, .native_drafter = &@import("mtp_live.zig").hooks },
    .meters = &host.meters,
    .dist = &.{ .plan = &noPlan, .serve = &noPipeline, .supports_tensor = &supportsTensor },
};

const Verdict = abi.Verdict;
const Array = mlx.mlx_array;

fn releaseSlot(mp: *anyopaque, _: u32) callconv(.c) void {
    const m = host.of(mp);
    if (m.dist == null) return;
    // The last speculative append can still be in flight when the trace samples layer 45.
    if (m.pair_state.ahead.ctx != null and @import("../../env.zig").on(.STEP_TRACE))
        _ = mlx.mlx_array_eval(m.pair_state.ahead);
    m.pair_state.deinit();
}

fn noPlan(_: *const abi.Parsed, _: u32, _: [*]abi.LayerSpan, _: u32) callconv(.c) u32 {
    return 0;
}

fn noPipeline(_: *anyopaque, _: *const abi.Forward, _: *abi.ForwardOut) callconv(.c) Verdict {
    return Verdict.refuse(.unsupported, "glm5_next does not support pipeline parallelism");
}

fn supportsTensor(p: *const abi.Parsed, hosts: u32) callconv(.c) bool {
    if (p.private == null or hosts != 2) return false;
    const c = config.of(p);
    const pack = @import("rank_pack.zig");
    const widths = pack.Widths.init(c, .{ .rank = 0, .size = hosts }) catch return false;
    pack.releaseGeometry(c, widths) catch return false;
    return c.dsa_index_topk == 2048 and c.swiglu_limit == 10 and c.moe_route_norm and
        c.moe_n_group == 1 and c.moe_topk_group == 1 and c.router_scaling_factor == 2.5;
}

/// KDA layers keep a recurrent state; every fourth layer caches one latent row `k` and the indexer's key and pool
/// gate `v` per token, unrotated.
pub fn layout(p: *const abi.Parsed, span: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
    const c = config.of(p);
    const first: u32 = if (span) |s| s.first else 0;
    const n = @min(if (span) |s| s.count else c.num_hidden_layers, cap);
    for (out[0..n], first..) |*l, li| l.* = if (c.isLinearLayer(@intCast(li)))
        .{ .kind = .linear }
    else
        .{ .kind = .full, .nope = true, .kv_heads = 1, .k_dim = c.dsa_kv_lora_rank, .v_dim = 2 * c.dsa_index_head_dim };
    return n;
}

/// Dense bf16 bytes per token (one latent row plus the indexer's key and gate per sparse layer) and the checkpoint.
/// The prefill bill stays the engine's `glm5PrefillMemoryNeeded` until `Bill.prefill_bytes` carries its terms.
fn bill(p: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
    const c = config.of(p);
    out.* = .{
        .kv_per_token = @as(u64, c.attnLayerCount()) * (c.dsa_kv_lora_rank + 2 * c.dsa_index_head_dim) * 2,
        .ssm_checkpoint = if (c.glm_fp8) c.ssmCheckpointBytes(4) / 2 else c.ssmCheckpointBytes(4),
        .flags = .{ .decode_room = if (c.streamed_bank) .billed else .by_name },
    };
}

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    if (config.of(ctx.parsed).glm_fp8) return @import("rank_weights.zig").bind(ctx) catch |err| {
        out.* = Verdict.named(.failed, @errorName(err));
        return null;
    };
    return host.load(plugin.name, ctx, .{ .fused_decode = .{ .rows = glm5.MOE_DECODE_MAX_ROWS, .run = &moe_fused.fusedDecode } }, out);
}

/// The pack as stored (a streaming pack's bank is its outside plugin's bill), plus a streaming pack's draft readout
/// (`draftReadoutBytes`).
fn residentBytes(p: *const abi.Parsed, _: abi.Str, _: abi.Str, shards: u64, out: *u64) callconv(.c) Verdict {
    out.* = shards + draftReadoutBytes(config.of(p));
    return .ok;
}

/// The MTP drafts' readout a GLM streaming pack lends (`trunk.draftReadout`, at `trunk.readoutBits`), as
/// bailing_hybrid bills its own. An upper bound: the load builds it only when the outside plugin runs the head.
pub fn draftReadoutBytes(c: *const config.Config) u64 {
    if (!c.streamed_bank or !c.isGlm5()) return 0;
    return trunk.draftReadoutBytes(c.vocab_size, c.hidden_size, trunk.readoutBits(c));
}

fn trunkWeight(mp: *anyopaque, which: abi.TrunkWeight, out: *@import("../../abi/quant.zig").Weight) callconv(.c) Verdict {
    if (host.of(mp).c.glm_fp8) return Verdict.refuse(.unsupported, "a tensor rank cannot lend the full vocabulary head");
    return host.trunkWeight(mp, which, out);
}

pub fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m = host.of(mp);
    if (m.c.glm_fp8) {
        if (m.dist == null) return Verdict.refuse(.unsupported, "GLM FP8 forward requires both tensor ranks");
        @import("pair.zig").forward(m, f, out) catch |err| return Verdict.named(.failed, @errorName(err));
        return .ok;
    }
    if (!abi.declaresMode(m.caps, f.mode)) return Verdict.refuse(.unsupported, "glm5_next: forward mode not declared");
    const ops = f.cache_ops orelse return Verdict.refuse(.unsupported, "glm5_next: a forward without cache_ops");
    trunk.bankPhase(m, if (f.mode == .batched_rows) @min(f.caches.len, fwd.MOE_DECODE_BATCH_MAX) else f.rows) catch |e| return Verdict.named(.failed, @errorName(e));
    if (f.mode == .batched_rows) {
        if (f.rows != 1 or f.tokens.len != f.caches.len or f.positions.len != f.caches.len) return Verdict.refuse(.unsupported, "glm5_next: batched rows take one host token per slot");
        if (f.capture_layers.len > 0 or f.media.ctx != null) return Verdict.refuse(.unsupported, "glm5_next: no captures or media on batched rows");
        batched(m, ops, f, out) catch |e| {
            host.clear(out, 0);
            return Verdict.named(.failed, @errorName(e));
        };
        return host.settleBank(m, f, out);
    }
    const v = host.forwardOne(plugin.name, fwd, m, ops, f, out);
    return if (v.isOk()) host.settleBank(m, f, out) else v;
}

/// N slots' next tokens in as few trunk forwards as the MoE row limit allows, each slot's token a row of one window:
/// logits `[N, V]` and, when asked, the final-normed hidden `[N, H]`.
fn batched(m: *host.Model, ops: *const abi.CacheOps, f: *const abi.Forward, out: *abi.ForwardOut) !void {
    const n = f.caches.len;
    const groups = (n + fwd.MOE_DECODE_BATCH_MAX - 1) / fwd.MOE_DECODE_BATCH_MAX;
    const parts = try std.heap.c_allocator.alloc([2]Array, groups);
    defer std.heap.c_allocator.free(parts);
    var made: usize = 0;
    defer for (parts[0..made]) |p| for (p) |a| {
        _ = mlx.mlx_array_free(a);
    };
    var start: usize = 0;
    while (start < n) : (start += fwd.MOE_DECODE_BATCH_MAX) {
        const end = @min(n, start + fwd.MOE_DECODE_BATCH_MAX);
        const ids = try host.hostIds(f.tokens.slice()[start..end]);
        defer _ = mlx.mlx_array_free(ids);
        const st: fwd.Step = .{
            .slots = .{ .ops = ops, .caches = f.caches.slice()[start..end], .positions = f.positions.slice()[start..end] },
            .batched = true,
        };
        const hidden = try fwd.hidden(m, &st, ids);
        defer _ = mlx.mlx_array_free(hidden);
        const logits = try m.lmHead(hidden);
        defer _ = mlx.mlx_array_free(logits);
        parts[made] = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
        made += 1;
        try rows2d(m, logits, &parts[made - 1][0]);
        try rows2d(m, hidden, &parts[made - 1][1]);
        // Streamed experts: the next group's fetches rewrite the slot rows this group's last MoE layer reads.
        if ((m.experts != null or m.bank != null) and end < n) try evalParts(&parts[made - 1]);
    }
    out.logits = .{ .ctx = (try joinRows(m, parts[0..made], 0)).ctx };
    if (f.want_hidden) out.hidden = .{ .ctx = (try joinRows(m, parts[0..made], 1)).ctx };
}

fn evalParts(p: *const [2]Array) !void {
    const vec = mlx.mlx_vector_array_new_data(p, 2);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_eval(vec));
}

/// `[1, R, W]` as `[R, W]`.
fn rows2d(m: *host.Model, x: Array, dst: *Array) !void {
    const sh = mlx.getShape(x);
    try mlx.check(mlx.mlx_reshape(dst, x, &[_]c_int{ sh[1], sh[2] }, 2, m.s));
}

/// The groups' rows `which` (0 logits, 1 hidden) stacked in slot order, a new reference.
fn joinRows(m: *host.Model, parts: []const [2]Array, which: usize) !Array {
    var all = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(all);
    if (parts.len == 1) {
        _ = mlx.mlx_array_set(&all, parts[0][which]);
        return all;
    }
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    for (parts) |p| _ = mlx.mlx_vector_array_append_value(vec, p[which]);
    try mlx.check(mlx.mlx_concatenate_axis(&all, vec, 0, m.s));
    return all;
}

/// The tiny pack the conformance suite runs: every arm of the trunk (dense and MoE MLPs, KDA, sparse attention).
pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    return .{ .files = try fixture.glmFiles(a, 7) };
}

// ── tests ──

test "glm5_next resident bill: a GLM streaming pack bills its 8-bit draft readout, 643 MiB at GLM-5.3-Flash's head" {
    var c: config.Config = .{ .model_type = "glm5_next", .vocab_size = 154880, .hidden_size = 4096, .streamed_bank = true };
    try std.testing.expectEqual(@as(u64, 674_037_760), draftReadoutBytes(&c));
    c.streamed_bank = false;
    try std.testing.expectEqual(@as(u64, 0), draftReadoutBytes(&c));
}

test "glm5_next bill: a streaming pack bills its own decode room, a resident one leaves it to the host's rule" {
    var c: config.Config = .{ .model_type = "glm5_next", .streamed_bank = true };
    const p: abi.Parsed = .{ .private = &c };
    var b: abi.Bill = .{};
    bill(&p, &.{}, &b);
    try std.testing.expect(b.billFlags().?.decode_room == .billed);
    c.streamed_bank = false;
    bill(&p, &.{}, &b);
    try std.testing.expect(b.billFlags().?.decode_room == .by_name);
}

test {
    _ = @import("dsa_cache.zig");
    _ = config;
    _ = fixture;
}

test "glm5_next pair: only the FP8 release can request tensor parallelism and use the split drafter" {
    const t = std.testing;
    const json =
        \\{"model_type":"glm5_next","text_config":{"vocab_size":154880,"hidden_size":4096,
        \\"num_hidden_layers":45,"num_attention_heads":64,"n_routed_experts":288,"num_experts_per_tok":8,
        \\"index_n_heads":32,"index_head_dim":128,"index_topk":2048,"index_kpool":4,"kv_lora_rank":512,
        \\"q_lora_rank":1536,"qk_nope_head_dim":256,"moe_intermediate_size":2048,"intermediate_size":12288,
        \\"n_shared_experts":1,"first_k_dense_replace":3,"routed_scaling_factor":2.5,"swiglu_limit":10,
        \\"linear_attn_config":{"num_heads":64,"head_dim":128,"short_conv_kernel_size":4}},
        \\"quantization_config":{"quant_method":"fp8","fmt":"e4m3","activation_scheme":"dynamic","weight_block_size":[128,128]}}
    ;
    var p: abi.Parsed = .{};
    try t.expect(config.parseJson(json, true, &p).isOk());
    defer config.freeParsed(&p);
    const dist = table.dist orelse return error.MissingTensorHooks;
    try t.expect(dist.supportsTensor(&p, 2));
    try t.expect(!dist.supportsTensor(&p, 1) and !dist.supportsTensor(&p, 4));
    try t.expect(!p.caps.images and !p.caps.batches_decode and !p.caps.dflash_capture and p.spec.mtp_layout == .none);
    try t.expectEqual(1, p.spec.native_stages);
    try t.expectEqual(4, p.spec.native_block);
    try t.expect(!table.spec.?.native_drafter.?.every_round);
    const c = @constCast(config.of(&p));
    c.num_attention_heads = 32;
    try t.expect(!dist.supportsTensor(&p, 2));
    c.num_attention_heads = 64;
    c.glm_fp8 = false;
    try t.expect(!dist.supportsTensor(&p, 2));
}

test "glm5_next pair: a diagnostic load with no collective group cannot run a partial forward" {
    const c: config.Config = .{ .glm_fp8 = true };
    var m: trunk.Model = undefined;
    m.c = &c;
    m.dist = null;
    var out: abi.ForwardOut = .{};
    const v = forward(&m, &.{ .mode = .decode, .rows = 1, .tokens = .of(&.{1}) }, &out);
    try std.testing.expectEqualStrings("GLM FP8 forward requires both tensor ranks", v.why.slice());
}
