//! GLM-5.3-Flash's MTP head (`mtp.0`) behind `SpecHooks.head`. Row p pairs the trunk's final-normed hidden at p
//! (`Forward.hidden_in`) with token p+1 (`Forward.ids`): `eh_proj(cat[enorm(embed(x)), hnorm(h)])` through one plain
//! DSA + MoE block appended to the head's one-layer cache at its own length, and the last row's `norm` is the output
//! (the next depth's hidden, which the engine projects through the trunk head). The weights load with the trunk
//! (`trunk.zig`); `load` makes them resident.
//! copied_from: plugins/glm5_next/mtp.zig (`Head.rows`, `Head.forward`), the cache read through `Slots`.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const host = @import("../../sdk/bases/kda_hybrid/host.zig");
const trunk = @import("../../sdk/bases/kda_hybrid/trunk.zig");
const table_forward = @import("table_forward.zig");
const glm_moe = @import("../../sdk/bases/kda_hybrid/moe.zig");
const pair = @import("pair.zig");
const Slots = @import("../../sdk/bases/kda_hybrid/slots.zig").Slots;

const Array = mlx.mlx_array;
const Verdict = abi.Verdict;

fn load(mp: *anyopaque, _: *const abi.LoadCtx) callconv(.c) Verdict {
    const m = host.of(mp);
    if (m.c.glm_fp8) return Verdict.refuse(.unsupported, "MTP is disabled for GLM FP8 tensor ranks");
    if (m.mtp == null) return Verdict.refuse(.unsupported, "the pack ships no MTP head");
    trunk.readyHead(m) catch |e| return Verdict.named(.failed, @errorName(e));
    return .ok;
}

fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m = host.of(mp);
    if (m.c.glm_fp8) return Verdict.refuse(.unsupported, "MTP is disabled for GLM FP8 tensor ranks");
    if (!m.mtp_ready) return Verdict.refuse(.failed, "MTP head not loaded");
    const h = &m.mtp.?;
    const ops = f.cache_ops orelse return Verdict.refuse(.unsupported, "a head forward without cache_ops");
    if (f.caches.len != 1 or f.hidden_in.ctx == null or f.head != 0) return Verdict.refuse(.unsupported, "one head, one cache, the trunk's hidden");
    const normed = step(m, h, ops, f) catch |e| return Verdict.named(.failed, @errorName(e));
    if (f.want_hidden) out.hidden = .{ .ctx = normed.ctx } else _ = mlx.mlx_array_free(normed);
    return .ok;
}

/// The block over the forward's rows, appended to the head's cache; the last row's normed output.
fn step(m: *host.Model, h: *const trunk.Head, ops: *const abi.CacheOps, f: *const abi.Forward) !Array {
    const ids = try host.tokenIds(f);
    defer _ = mlx.mlx_array_free(ids);
    // The legacy head attends at its cache's own length, never the trunk's position.
    const pos = [_]u32{@intCast(ops.len(f.caches.slice()[0], 0))};
    const sl: Slots = .{ .ops = ops, .caches = f.caches.slice(), .positions = &pos };

    return block(m, h, sl, ids, .{ .ctx = f.hidden_in.ctx });
}

pub fn project(m: *host.Model, h: *const trunk.Head, ids: Array, hidden: Array) !Array {
    const s = m.s;
    const emb = try m.embedding(ids);
    defer _ = mlx.mlx_array_free(emb);
    const en = try m.rmsNorm(emb, h.enorm);
    defer _ = mlx.mlx_array_free(en);
    var hid = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(hid);
    try mlx.check(mlx.mlx_astype(&hid, hidden, mlx.mlx_array_dtype(emb), s));
    const hn = try m.rmsNorm(hid, h.hnorm);
    defer _ = mlx.mlx_array_free(hn);
    var cat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cat);
    {
        const vec = mlx.mlx_vector_array_new_data(&[_]Array{ en, hn }, 2);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 2, s));
    }
    if (m.pair_options.verifying) {
        if (h.eh_proj.s.ctx == null) return @import("bf16_rows.zig").matmul(m, cat, h.eh_proj.w);
        return pair.dsaInput(m, &h.eh_proj, cat);
    }
    return m.mm(&h.eh_proj, cat);
}

/// A null cache evaluates every row of one independent teacher-forced depth.
pub fn block(m: *host.Model, h: *const trunk.Head, sl: ?Slots, ids: Array, hidden: Array) !Array {
    const s = m.s;
    const n = mlx.getShape(ids)[1];
    const x = try project(m, h, ids, hidden);
    defer _ = mlx.mlx_array_free(x);
    const a_in = try m.rmsNorm(x, h.input_norm);
    defer _ = mlx.mlx_array_free(a_in);
    const part = try table_forward.dsaAttn(m, sl, 0, a_in, &h.dsa, 0, 1, n);
    defer _ = mlx.mlx_array_free(part);
    var g = @import("../../mlx/ops.zig").Graph.init(std.heap.c_allocator, s);
    defer g.deinit();
    const li = m.layers.len;
    const attn = if (m.dist != null) try residual(&g, try pair.attention(m, part, li)) else part;
    var x1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x1);
    try mlx.check(mlx.mlx_add(&x1, x, attn, s));
    const m_in = try m.rmsNorm(x1, h.post_norm);
    defer _ = mlx.mlx_array_free(m_in);
    const mlp = if (m.dist != null)
        try residual(&g, try pair.ffn(m, &.{ .moe = h.moe }, m_in, li, null))
    else
        try g.adopt(try glm_moe.forward(&h.moe, s, m_in));
    var y = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_add(&y, x1, mlp, s));
    if (sl == null or m.pair_options.verifying) return m.rmsNorm(y, h.norm);
    var last = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(last);
    const sh = mlx.getShape(y);
    try mlx.check(mlx.mlx_slice(&last, y, &[_]c_int{ 0, sh[1] - 1, 0 }, 3, &[_]c_int{ 1, sh[1], sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    return m.rmsNorm(last, h.norm);
}

// Wide F32 sums normally round in mHC. The plain head has only a residual add.
fn residual(g: *@import("../../mlx/ops.zig").Graph, sum: Array) !Array {
    const value = try g.adopt(sum);
    return if (mlx.mlx_array_dtype(value) == .bfloat16) value else g.astype(value, .bfloat16);
}

fn noop(_: *anyopaque, _: u32) callconv(.c) Verdict {
    return .ok;
}
fn release(_: *anyopaque, _: u32) callconv(.c) void {}
fn truncate(_: *anyopaque, _: u32, _: u64) callconv(.c) void {}
fn adopt(_: *anyopaque, _: u32, _: abi.Handle) callconv(.c) Verdict {
    return .ok;
}
fn select(_: *anyopaque, _: abi.Array, _: *abi.Array) callconv(.c) Verdict {
    return Verdict.refuse(.unsupported, "the engine selects drafts");
}
/// The head's tensors ride the trunk's shards, billed with them.
fn bill(_: *const abi.Parsed) callconv(.c) u64 {
    return 0;
}

pub const hooks: abi.HeadHooks = .{ .load = &load, .activate = &noop, .release = &release, .forward = &forward, .truncate = &truncate, .adopt = &adopt, .mark = &release, .draft_select = &select, .bill = &bill };
