//! The cached decoder's attention is `DecoderAttention(.{})` (llama, qwen3; batched rows too); here are the other two
//! in the legacy forwards' exact op order: `HybridAttention` the hybrid stacks' (LFM2, Nemotron-H), causal over the
//! slot's KV cache, and `BidirAttention` the encoder's (BERT). copied_from: sdk/blocks/attention/hybrid_attn.zig.

const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const block = @import("../block.zig");
const kv = @import("../kv.zig");
const linear = @import("linear.zig");
const row_exact = @import("row_exact.zig");
const da = @import("decoder_attention.zig");
const attn256 = @import("../../blocks/attention/attn256.zig");
const sdpa = @import("../../blocks/attention/sdpa.zig");
const FUSED_ROWS_MAX_M = @import("../../blocks/linear/fused_rows.zig").FUSED_ROWS_MAX_M;

const Array = ops.Array;
const Ctx = block.Ctx;
const Linear = linear.Linear;
const Joined = linear.Joined;
const rope = da.ropeAt;
const sdpaRaw = da.sdpaRaw;
const own = da.own;

const perm = [_]c_int{ 0, 2, 1, 3 };

pub const Geo = da.Geo;
/// The dense decoder's attention.
pub const Attention = da.DecoderAttention(.{});

/// The hybrid stacks' attention (LFM2 with q/k norms, Nemotron-H NoPE): unit-free causal reads, the cache keeping
/// `keep` rows of view.
pub const HybridAttention = struct {
    pub const kind: block.Kind = .mixer;
    pub const supports_batched_rows = true;
    pub const Weights = struct {
        q: Linear,
        k: Linear,
        v: Linear,
        o: Linear,
        q_norm: Array = .{},
        k_norm: Array = .{},
        qkv: Joined = .{},
        geo: Geo,
        /// The view's tail span on every append (the legacy passes `max_position_embeddings`).
        keep: u32 = 0,
        /// Attention heads are tensor-sharded across `Ctx.tp` (`geo.heads`/`geo.kv_heads` hold local counts).
        tp_sharded: bool = false,
    };

    pub fn forward(w: *const Weights, c: *Ctx, x: Array) !Array {
        const g = c.g;
        const geo = &w.geo;
        const b = c.slots;
        const s = c.rows;
        const fused_rows = w.qkv.built() and b * s <= FUSED_ROWS_MAX_M;
        const lane = c.row_exact;
        const all: Array = if (fused_rows) try row_exact.linear(lane, g, &w.qkv.lin, x) else .{};
        const q_raw = if (fused_rows) try w.qkv.part(g, all, 0) else try row_exact.linear(lane, g, &w.q, x);
        const k_raw = if (fused_rows) try w.qkv.part(g, all, 1) else try row_exact.linear(lane, g, &w.k, x);
        const v_raw = if (fused_rows) try w.qkv.part(g, all, 2) else try row_exact.linear(lane, g, &w.v, x);
        var q = try g.reshape(q_raw, &.{ b, s, geo.heads, geo.head_dim });
        var k = try g.reshape(k_raw, &.{ b, s, geo.kv_heads, geo.head_dim });
        const v = try g.reshape(v_raw, &.{ b, s, geo.kv_heads, geo.head_dim });
        if (w.q_norm.ctx != null) {
            q = try g.rmsNorm(q, w.q_norm, c.shared.eps);
            k = try g.rmsNorm(k, w.k_norm, c.shared.eps);
        }
        const qt = try g.transpose(q, &perm);
        const kt = try g.transpose(k, &perm);
        const vt = try g.transpose(v, &perm);
        const packed_rows = c.packed_spans.len > 0;
        if (b == 1 and !packed_rows) return project(w, c, try attend(w, c, qt, kt, vt));

        // Positions and cache lengths belong to each slot. Only the projections share a batch.
        var parts: [@import("../run.zig").MAX_BATCH_ROWS]Array = undefined;
        if (c.caches.len > parts.len) return error.TooManySlots;
        const axis: usize = if (packed_rows) 2 else 0;
        var start: c_int = 0;
        for (0..c.caches.len) |i| {
            var slot = c.forSlot(i);
            const end = start + if (packed_rows) slot.rows else 1;
            parts[i] = try attend(w, &slot, try g.sliceAxis(qt, axis, start, end), try g.sliceAxis(kt, axis, start, end), try g.sliceAxis(vt, axis, start, end));
            start = end;
        }
        return project(w, c, try g.concat(parts[0..c.caches.len], if (packed_rows) 1 else 0));
    }

    fn project(w: *const Weights, c: *Ctx, out: Array) !Array {
        const y = try row_exact.linear(c.row_exact, c.g, &w.o, out);
        return if (w.tp_sharded and c.tp.active()) c.tp.allSum(c.g, y) else y;
    }

    fn attend(w: *const Weights, c: *Ctx, q: Array, k: Array, v_t: Array) !Array {
        const g = c.g;
        const geo = &w.geo;
        const offset: c_int = @intCast(c.offset());
        const q_t = try rope(g, q, geo, offset);
        const k_t = try rope(g, k, geo, offset);
        var view = try kv.append(c, k_t, v_t, w.keep);
        defer kv.release(c, &view);
        const none = Array{};
        const out = if (try row_exact.attend(c.row_exact, g, q_t, mxa(view.k), mxa(view.v), geo.scale, c.rows)) |rows|
            rows
        else if (c.wide())
            (try own(g, try attn256.fusedSdpa256Prefill(g.s, q_t, mxa(view.k), mxa(view.v), geo.scale, 0))) orelse
                try sdpaRaw(g, q_t, mxa(view.k), mxa(view.v), geo.scale, "causal", none, sdpa.sdpaForceFused(q_t, mxa(view.k)))
        else
            try sdpaRaw(g, q_t, mxa(view.k), mxa(view.v), geo.scale, "", none, false);
        return g.mergeHeads(out);
    }
};

/// Bidirectional attention with additive projection biases and no cache (BERT); `Ctx.mask` masks padded keys.
/// copied_from: plugins/bert/forward.zig (`forwardBertWith`'s attention).
pub const BidirAttention = struct {
    pub const kind: block.Kind = .mixer;
    pub const supports_batched_rows = false;
    pub const Weights = struct {
        q: Linear,
        k: Linear,
        v: Linear,
        o: Linear,
        heads: c_int,
        head_dim: c_int,
    };

    pub fn forward(w: *const Weights, c: *Ctx, x: Array) !Array {
        const g = c.g;
        const q = try g.splitHeads(try w.q.forward(g, x), w.heads, w.head_dim);
        const k = try g.splitHeads(try w.k.forward(g, x), w.heads, w.head_dim);
        const v = try g.splitHeads(try w.v.forward(g, x), w.heads, w.head_dim);
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(w.head_dim)));
        const mode: [*:0]const u8 = if (c.mask.ctx != null) "array" else "";
        return w.o.forward(g, try g.mergeHeads(try sdpaRaw(g, q, k, v, scale, mode, c.mask, false)));
    }
};

fn mxa(a: @import("../../../abi/plugin.zig").Array) Array {
    return .{ .ctx = a.ctx };
}

test "recurrent batch: GB10 attention ignores a spare allocator page after a slot's KV" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    if (!mlx.cudaAvailable() or mlx.cudaComputeCapability(.major) != 12 or mlx.cudaComputeCapability(.minor) != 1) return error.SkipZigTest;
    var g = ops.Graph.init(@import("std").testing.allocator, mlx.gpuStream());
    defer g.deinit();
    const key = try g.call(mlx.mlx_random_key, .{@as(u64, 82)});
    const q = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 1, 32, 1, 128 }, 4, mlx.mlx_dtype.bfloat16, @as(f32, 0), @as(f32, 1), key });
    const shape = [_]c_int{ 1, 2, 512, 128 };
    try mlx.check(mlx.mlx_clear_cache());
    const exact = try g.call(mlx.mlx_random_normal, .{ &shape, 4, mlx.mlx_dtype.bfloat16, @as(f32, 0), @as(f32, 1), key });
    const flat = try g.concat(&.{ try g.reshape(exact, &.{-1}), try g.zeros(&.{8192}, .bfloat16) }, 0);
    const spare = try g.reshape(try g.sliceAxis(flat, 0, 0, 2 * 512 * 128), &shape);
    for ([_]c_int{ 255, 256, 426, 512 }) |length| {
        const a = try g.sliceAxis(exact, 2, 0, length);
        const b = try g.sliceAxis(spare, 2, 0, length);
        const scale: f32 = 1.0 / @sqrt(128.0);
        try ops.expectBitEqual(try g.sdpa(q, a, a, scale, .none), try g.sdpa(q, b, b, scale, .none));
    }
}
