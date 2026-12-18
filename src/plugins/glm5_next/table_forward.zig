//! GLM-5.3-Flash's forward behind the model table: the [B, S, hc, D] hyper-connection stream through KDA and DSA
//! sublayers and the MoE, every slot's KV and recurrent state through `CacheOps`. Prefill, decode, verify (rows
//! capture their KDA states) and batched rows (each slot's state advanced by its own call, the MLP shared).
//! copied_from: plugins/glm5_next/forward.zig (`forwardGlm5With`, `glmSublayer`, `glmBranch`, `glmBranchSlots`,
//! `glmKdaSlots`, `glmDsaAttn`, `forwardGlmBatchedDecode`), the ForwardCtx reads replaced by `Slots`.

const std = @import("std");
const Logits = @import("../../abi/plugin.zig").Logits;
const mlx = @import("../../mlx/ffi.zig");
const pair = @import("pair.zig");
const glm5 = @import("glm5_next.zig");
const slots_mod = @import("../../sdk/bases/kda_hybrid/slots.zig");
const trunk = @import("../../sdk/bases/kda_hybrid/trunk.zig");
const kda = @import("../../sdk/bases/kda_hybrid/kda.zig");
const kda_recurrence = @import("../../sdk/blocks/kda/recurrence.zig");
const spliceVisionRows = @import("../../sdk/vision/splice.zig").spliceVisionRows;
const axisView = @import("../../mlx/array.zig").axisView;
const concatAxis1 = @import("../../mlx/array.zig").concatAxis1;
const glm_moe = @import("../../sdk/bases/kda_hybrid/moe.zig");

const Array = mlx.mlx_array;
const max_rows = @import("../../sdk/bases/kda_hybrid/pair_state.zig").max_rows;
const Slots = slots_mod.Slots;
const Model = trunk.Model;
const Layer = trunk.Layer;

/// Per-head projection over `q` `[H, out, in]`: `x @ w^T` when `transpose`, else `x @ w`.
fn headMm(m: *const Model, x: Array, q: *const trunk.Linear, transpose: bool) !Array {
    const s = m.s;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    if (q.s.ctx == null) {
        if (transpose) {
            var wt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wt);
            try mlx.check(mlx.mlx_swapaxes(&wt, q.w, -1, -2, s));
            try mlx.check(mlx.mlx_matmul(&out, x, wt, s));
        } else try mlx.check(mlx.mlx_matmul(&out, x, q.w, s));
        return out;
    }
    if (transpose and q.mode == .affine) if (try glm5.headQmv(s, x, q.w, q.s, q.b, q.bits, q.group_size, 1.0)) |y| {
        _ = mlx.mlx_array_free(out);
        return y;
    };
    try mlx.check(mlx.mlx_quantized_matmul(&out, x, q.w, q.s, q.b, transpose, mlx.mlx_optional_int.some(@intCast(q.group_size)), mlx.mlx_optional_int.some(@intCast(q.bits)), q.mode.cstr(), s));
    return out;
}

/// The rows a batched tick carries per trunk forward (the MoE decode kernels' row limit).
pub const MOE_DECODE_BATCH_MAX = 8;

/// One forward's inputs beyond the token ids.
pub const Step = struct {
    slots: Slots,
    routes: ?*@import("mtp_probe.zig").Routes = null,
    /// A batched tick: `ids` holds one next token per slot as rows of one window.
    batched: bool = false,
    /// Per-row KDA state capture (a speculative verify).
    capture: bool = false,
    /// Layers whose stream mean is published (DFlash), and where.
    capture_ids: []const u32 = &.{},
    capture_out: []Array = &.{},
    /// Media rows spliced at the image placeholders of a prompt chunk, from row `media_offset`.
    media: Array = .{ .ctx = null },
    media_offset: usize = 0,
    /// Evaluate the stream (and the recurrent states) every this many layers of a wide forward; 0 = never.
    eval_every: u32 = 0,
    lift: ?*LiftCache = null,
    keep: ?kda.Keep = null,
};

pub threadlocal var last_fault: enum { none, previous, omit_state } = .none;

const Checkpoint = struct {
    arrays: mlx.mlx_vector_array,

    fn init(m: *const Model, sl: Slots, first: usize, end: usize, stream: Array, tail: Array, no_output: bool) !Checkpoint {
        const v = mlx.mlx_vector_array_new();
        errdefer _ = mlx.mlx_vector_array_free(v);
        for ([_]Array{ stream, tail }) |x| if (x.ctx != null) try mlx.check(mlx.mlx_vector_array_append_value(v, x));
        // The spans share a slot. Each window retains only its own state.
        for (first..end) |li| {
            const layer: u32 = @intCast(li);
            if (m.layers[li].mixer == .kda) {
                if (@import("builtin").is_test and last_fault == .omit_state and li + 1 == m.c.num_hidden_layers) continue;
                for ([_]Array{ sl.state(0, layer, .conv), sl.state(0, layer, .ssm) }) |state| {
                    if (state.ctx != null) try mlx.check(mlx.mlx_vector_array_append_value(v, state));
                }
            } else if (no_output) {
                var kv = try sl.view(0, layer, m.s);
                defer kv.deinit();
                try mlx.check(mlx.mlx_vector_array_append_value(v, kv.k));
                try mlx.check(mlx.mlx_vector_array_append_value(v, kv.v));
            }
        }
        return .{ .arrays = v };
    }

    fn submit(c: Checkpoint, first_span: ?Array) !void {
        errdefer _ = mlx.mlx_vector_array_free(c.arrays);
        // MLX can schedule independent outputs of one eval in reverse order.
        if (first_span) |first| try @import("../../mlx/ops.zig").asyncMany(&.{first});
        errdefer if (first_span) |first| {
            _ = mlx.mlx_array_eval(first);
        };
        try mlx.check(mlx.mlx_async_eval(c.arrays));
    }

    fn wait(c: Checkpoint) !void {
        defer _ = mlx.mlx_vector_array_free(c.arrays);
        try mlx.check(mlx.mlx_eval(c.arrays));
        if (mlx.errorPending()) try mlx.checkError();
    }
};

fn Checkpoints(comptime Batch: type) type {
    return struct {
        pending: ?Batch = null,
        ordered: bool = false,

        fn push(q: *@This(), next: Batch, last: bool, first_span: ?Array) !void {
            // Waiting for the second sum here would block the first span's next sublayer in the same queue.
            if (!q.ordered or last) try next.submit(if (q.ordered) first_span else null);
            // The caller must still settle the new batch if waiting for its predecessor fails.
            const previous = q.pending;
            q.pending = next;
            if (previous) |batch| try batch.wait();
        }

        fn finish(q: *@This()) !void {
            const batch = q.pending orelse return;
            q.pending = null;
            try batch.wait();
        }
    };
}

/// The final-normed hidden `[1, S, H]`; the head is the caller's.
pub fn hidden(m: *Model, st: *const Step, token_ids: Array) !Array {
    return (try hiddenRows(m, st, token_ids, null)).?;
}

/// Only an overlapped tensor prompt can request the pipelined schedule and trim its output.
pub fn hiddenRows(m: *Model, st: *const Step, token_ids: Array, prompt: ?Logits) !?Array {
    const cfg = m.c;
    const s = m.s;

    var emb = try m.embedding(token_ids);
    {
        errdefer _ = mlx.mlx_array_free(emb);
        // Prompt rows only; the splice frees the embedding it replaces.
        if (st.media.ctx != null and mlx.getShape(emb)[1] > 1 and cfg.image_token_id != 0)
            emb = try spliceVisionRows(emb, token_ids, st.media, cfg.image_token_id, 0, 0, st.media_offset, s);
    }
    defer _ = mlx.mlx_array_free(emb);
    const x_shape = mlx.getShape(emb);
    const batch: c_int = x_shape[0];
    const seq_len: c_int = x_shape[1];
    const is_prefill = seq_len > 1 and !st.batched;
    var stream = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(stream);
    {
        var e4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(e4);
        try mlx.check(mlx.mlx_expand_dims(&e4, emb, 2, m.s));
        try mlx.check(mlx.mlx_broadcast_to(&stream, e4, &[_]c_int{ batch, seq_len, glm5.HC, x_shape[2] }, 4, m.s));
    }

    if (m.profile) |p| try p.mark(.embedding, &.{stream});
    const early = if (m.dist != null) m.pair_options.earlySubmit(@intCast(seq_len)) else null;
    const split: c_int = if (m.dist != null) @intCast(m.pair_options.split(@intCast(seq_len))) else 0;
    var tail: Array = .{};
    defer if (tail.ctx != null) {
        _ = mlx.mlx_array_free(tail);
    };
    if (split != 0) {
        var g = @import("../../mlx/ops.zig").Graph.init(std.heap.c_allocator, s);
        defer g.deinit();
        tail = try rowsFrom(stream, 1, split, s);
        const first = try g.sliceAxis(stream, 1, 0, split);
        _ = mlx.mlx_array_free(stream);
        stream = g.escape(first);
    }
    const keep_lift = split != 0 and st.slots.positions[0] == 0 and
        m.pair_options.liftPrefix(@intCast(seq_len), cfg.dsa_index_topk, cfg.dsa_index_kpool) != 0 and
        @import("../../mlx/device.zig").naxAvailable();
    const n_layers = cfg.num_hidden_layers;
    const last_rows = m.pair_options.lastRows(@intCast(seq_len), prompt, m.layers[n_layers - 1].mixer == .kda);
    var ready: [2]Ready = @splat(.{});
    defer for (&ready) |*r| {
        if (r.mix) |a| _ = mlx.mlx_array_free(a);
        if (r.normed) |*v| v.deinit();
    };
    var deferred: ?glm5.Deferred = null;
    defer if (deferred) |*df| df.deinit();
    var checkpoints: Checkpoints(Checkpoint) = .{ .ordered = m.pair_options.checkpoint_order };
    errdefer checkpoints.finish() catch {};
    var window_start: usize = 0;
    for (m.layers[0..n_layers], 0..) |*lw, li| {
        const trim = li + 1 == n_layers and last_rows != .all;
        for ([_]bool{ true, false }) |attn| {
            if (trim and !attn and last_rows == .none) break;
            var lift: LiftCache = .{};
            defer lift.deinit();
            var first = st.*;
            if (keep_lift and attn and lw.mixer == .dsa) first.lift = &lift;
            if (trim and attn) first.keep = if (split != 0 or last_rows == .none) .none else keepRow(seq_len);
            if (!trim or attn or split == 0)
                try sublayer(m, &first, &stream, &deferred, &ready[0], lw, attn, li, batch, mlx.getShape(stream)[1], is_prefill);
            if (split != 0) {
                var second = first;
                const positions = [_]u32{st.slots.positions[0] + @as(u32, @intCast(split))};
                second.slots.positions = &positions;
                if (trim and attn and last_rows == .last) second.keep = keepRow(seq_len - split);
                try sublayer(m, &second, &tail, &deferred, &ready[1], lw, attn, li, batch, mlx.getShape(tail)[1], true);
                m.pair_calls.kept_lifts += @intFromBool(lift.reused);
            }
        }
        // DFlash taps the MEAN of the layer's hyper-connection streams (SGLang's `hc_contract`).
        for (st.capture_ids, st.capture_out) |cid, *slot| if (cid == li) {
            if (deferred) |*df| {
                _ = mlx.mlx_array_free(stream);
                stream = try df.materialize(m.s);
                df.deinit();
                deferred = null;
            }
            var mean = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(mean);
            try mlx.check(mlx.mlx_mean_axis(&mean, stream, 2, false, m.s));
            _ = mlx.mlx_array_set(slot, mean);
        };
        const cadence = st.eval_every > 0 and (li + 1) % st.eval_every == 0;
        if (prompt != null) {
            const last = li + 1 == n_layers;
            if (cadence or last) {
                const a: Array = if (trim and (split != 0 or last_rows == .none)) .{} else stream;
                const b: Array = if (trim and last_rows == .none) .{} else tail;
                const checkpoint = try Checkpoint.init(m, st.slots, window_start, li + 1, a, b, prompt == .none);
                try checkpoints.push(checkpoint, last, if (split != 0 and !trim) stream else null);
                window_start = li + 1;
            }
        } else if (early) |every| {
            if (li % every == 0) try submit(m, st.slots, stream, deferred, li);
        } else if (is_prefill and st.eval_every > 0 and (cadence or li + 1 == n_layers)) {
            try st.slots.evalWith(stream, @intCast(li + 1));
            if (split != 0) try mlx.check(mlx.mlx_array_eval(tail));
            if (m.profile) |p| try p.mark(.eval, &.{});
        }
    }
    try checkpoints.finish();
    if (prompt == .none) return null;
    if (deferred) |*df| {
        _ = mlx.mlx_array_free(stream);
        stream = try df.materialize(m.s);
    }
    return try finalHidden(m, stream, tail, prompt == .last_row);
}

fn finalHidden(m: *const Model, stream: Array, tail: Array, last: bool) !Array {
    const end = if (tail.ctx != null) tail else stream;
    const rows = if (last)
        try axisView(m.s, end, 1, @intCast(mlx.getShape(end)[1] - 1))
    else if (tail.ctx != null)
        try concatAxis1(m.s, &.{ stream, tail })
    else
        stream;
    defer if (last or tail.ctx != null) {
        _ = mlx.mlx_array_free(rows);
    };
    var mean = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mean);
    try mlx.check(mlx.mlx_mean_axis(&mean, rows, 2, false, m.s));
    return m.rmsNorm(mean, m.final_norm);
}

fn keepRow(rows: c_int) kda.Keep {
    return .{ .row = rows - if (@import("builtin").is_test and last_fault == .previous) @as(c_int, 2) else 1 };
}

const Ready = struct { mix: ?Array = null, normed: ?glm5.Collapsed = null };

var submit_engaged = false;

// Only the new layers need roots. A deferred expand leaves the ordinary stream stale.
fn submit(m: *const Model, sl: Slots, stream: Array, deferred: ?glm5.Deferred, li: usize) !void {
    const max = @import("../../sdk/bases/kda_hybrid/pair_prefill.zig").Options.max_submit;
    var roots: [4 + 2 * max]Array = undefined;
    var count: usize = 0;
    if (deferred) |d| {
        roots[0..4].* = .{ d.y, d.post, d.comb, d.h };
        count = 4;
    } else {
        roots[0] = stream;
        count = 1;
    }
    var views: [max]slots_mod.View = undefined;
    var held: usize = 0;
    defer for (views[0..held]) |*v| v.deinit();
    const start = if (li == 0) 0 else li + 1 - m.pair_options.submit;
    for (start..li + 1) |i| {
        const layer: u32 = @intCast(i);
        if (m.layers[i].mixer == .kda) {
            roots[count] = sl.state(0, layer, .conv);
            roots[count + 1] = sl.state(0, layer, .ssm);
        } else {
            views[held] = try sl.view(0, layer, m.s);
            roots[count] = views[held].k;
            roots[count + 1] = views[held].v;
            held += 1;
        }
        if (roots[count].ctx == null or roots[count + 1].ctx == null) return error.MissingLayerState;
        count += 2;
    }
    try @import("../../mlx/ops.zig").asyncMany(roots[0..count]);
    if (!submit_engaged) {
        submit_engaged = true;
        @import("../../sdk/util/log.zig").info("[glm5-decode] early submit engaged every={d}\n", .{m.pair_options.submit});
    }
    pair.Trace.note(m, li, .submit);
}

/// One sublayer (attention when `attn`, else the MLP) inside its hyper-connection. For one token the expand stays
/// in `deferred` (then `stream` is stale until the forward materializes it).
fn sublayer(m: *Model, st: *const Step, stream: *Array, deferred: *?glm5.Deferred, ready: *Ready, lw: *const Layer, attn: bool, li: usize, batch: c_int, seq_len: c_int, is_prefill: bool) !void {
    const cfg = m.c;
    const w = if (attn) lw.attn_hc.? else lw.ffn_hc.?;
    const norm_w = if (attn) lw.input_norm else lw.post_norm;
    const one = glm5.hcRowsServes(m.s, mlx.getShape(stream.*), mlx.mlx_array_dtype(stream.*), w.fn_rows, norm_w);
    if (!one) if (deferred.*) |*df| {
        _ = mlx.mlx_array_free(stream.*);
        stream.* = try df.materialize(m.s);
        df.deinit();
        deferred.* = null;
    };
    if (one) {
        var pre = try glm5.hcPre(m.s, if (deferred.* == null) stream.* else null, if (deferred.*) |*df| df else null, w.fn_rows, w.scale, w.base, norm_w, cfg.dsv4_hc_sinkhorn_iters, cfg.dsv4_hc_eps, cfg.rms_norm_eps, cfg.rms_norm_eps);
        defer pre.deinit();
        if (m.profile) |p| try p.mark(.mhc, &.{pre.normed});
        const out = try branch(m, st, pre.normed, lw, attn, li, batch, seq_len, is_prefill);
        defer _ = mlx.mlx_array_free(out);
        if (deferred.*) |*df| {
            _ = mlx.mlx_array_set(stream, pre.h);
            df.deinit();
        }
        deferred.* = pre.defer_(out, stream.*);
        return;
    }
    const prepared = ready.normed != null;
    var c = if (ready.normed) |v| blk: {
        ready.normed = null;
        break :blk v;
    } else if (ready.mix) |mix| blk: {
        defer _ = mlx.mlx_array_free(mix);
        ready.mix = null;
        break :blk try glm5.collapseMixed(m.s, stream.*, mix, w.scale, w.base, cfg.dsv4_hc_sinkhorn_iters, cfg.dsv4_hc_eps);
    } else try glm5.collapse(m.s, stream.*, w.fn_rows, w.scale, w.base, cfg.dsv4_hc_sinkhorn_iters, cfg.dsv4_hc_eps, cfg.rms_norm_eps, m.dist != null);
    defer c.deinit();
    const normed = if (prepared) c.x else try m.rmsNorm(c.x, norm_w);
    defer if (!prepared) {
        _ = mlx.mlx_array_free(normed);
    };
    if (m.profile) |p| try p.mark(.mhc, &.{ normed, c.post, c.comb });
    if (st.keep) |keep| {
        var entry = slots_mod.entryOf(st.slots, 0, @intCast(li));
        errdefer entry.deinit();
        const part = try kda.promptTail(m, normed, &lw.mixer.kda, &entry, keep);
        defer if (part.ctx != null) {
            _ = mlx.mlx_array_free(part);
        };
        try slots_mod.putEntry(st.slots, 0, @intCast(li), &entry);
        if (keep == .none) return;
        const full = try pair.attention(m, part, li);
        defer _ = mlx.mlx_array_free(full);
        for ([_]*Array{ stream, &c.post, &c.comb }) |a| try kda.repeatRow(m.s, a, keep.row);
        const res = try glm5.expandPair(m.s, full, stream.*, &c);
        _ = mlx.mlx_array_free(stream.*);
        stream.* = res;
        return;
    }
    const out = try branch(m, st, normed, lw, attn, li, batch, seq_len, is_prefill);
    defer _ = mlx.mlx_array_free(out);
    const last = !attn and li + 1 == cfg.num_hidden_layers;
    const one_launch = m.pair_options.oneMhc(@intCast(seq_len), cfg.hidden_size, last);
    const res = if (m.dist == null)
        try glm5.expand(m.s, out, stream.*, &c)
    else if (!last and (one_launch or m.pair_options.fuseMhc(@intCast(seq_len), cfg.hidden_size)) and mlx.streamIsGpu(m.s)) blk: {
        const next = if (attn) lw.ffn_hc.? else m.layers[li + 1].attn_hc.?;
        const nw = if (attn) lw.post_norm else m.layers[li + 1].input_norm;
        if (one_launch and mlx.mlx_array_dtype(nw) == .bfloat16 and mlx.mlx_array_dtype(stream.*) == .bfloat16) {
            const expanded = try glm5.expandNorm(m.s, out, stream.*, &c, next.pair_fn orelse return error.GlmDtype, cfg.rms_norm_eps, .{
                .scale = next.scale,
                .base = next.base,
                .nw = nw,
                .iters = cfg.dsv4_hc_sinkhorn_iters,
                .hc_eps = cfg.dsv4_hc_eps,
                .next = &ready.normed,
            });
            m.pair_calls.mhc_one += 1;
            break :blk expanded;
        }
        if (m.pair_options.fuseMhc(@intCast(seq_len), cfg.hidden_size))
            break :blk try glm5.expandMixes(m.s, out, stream.*, &c, next.fn_rows, cfg.rms_norm_eps, &ready.mix);
        break :blk try glm5.expandPair(m.s, out, stream.*, &c);
    } else try glm5.expandPair(m.s, out, stream.*, &c);
    _ = mlx.mlx_array_free(stream.*);
    stream.* = res;
    if (m.profile) |p| try p.mark(.mhc, &.{res});
}

fn branch(m: *Model, st: *const Step, normed: Array, lw: *const Layer, attn: bool, li: usize, batch: c_int, seq_len: c_int, is_prefill: bool) !Array {
    if (st.batched) return branchSlots(m, st.slots, normed, lw, attn, li);
    if (!attn) {
        if (m.dist != null) return pair.ffn(m, &lw.mlp, normed, li, st.routes);
        return switch (lw.mlp) {
            .moe => |*mw| try glm_moe.forward(mw, m.s, normed),
            .dense => |*dw| try m.denseMlp(dw, normed),
        };
    }
    const part = switch (lw.mixer) {
        .kda => |*la| blk: {
            if (m.pair_options.verifying and seq_len > 1)
                break :blk try verifyKda(m, st.slots, normed, la, @intCast(li), @intCast(seq_len));
            if (m.dist != null and m.pair_options.kda_tail and batch == 1 and seq_len == 1 and !is_prefill and !st.capture) {
                if (try @import("kda_tail.zig").step(m, st.slots, @intCast(li), normed, la)) |y| break :blk y;
            }
            break :blk try slots_mod.kda(m, st.slots, 0, normed, la, @intCast(li), batch, seq_len, is_prefill, st.capture);
        },
        .dsa => |*d| try dsaSpan(m, st.slots, 0, normed, d, @intCast(li), batch, seq_len, st.lift),
        .mla => return error.GlmLayerIsMla,
    };
    if (m.dist == null) return part;
    defer _ = mlx.mlx_array_free(part);
    if (m.profile) |p| try p.mark(if (lw.mixer == .kda) .kda_output else .dsa_output, &.{part});
    return pair.attention(m, part, li);
}

/// One batched tick's branch: `normed` `[1, N, H]` holds N slots' next-token rows. The MLP and the projections read
/// their weights once for all N rows; a slot's own state (its KDA recurrence, its DSA cache) is advanced by its call.
fn branchSlots(m: *Model, sl: Slots, normed: Array, lw: *const Layer, attn: bool, li: usize) !Array {
    if (!attn) return switch (lw.mlp) {
        .moe => |*mw| try glm_moe.forward(mw, m.s, normed),
        .dense => |*dw| try m.denseMlp(dw, normed),
    };
    switch (lw.mixer) {
        .kda => |*la| return kdaSlots(m, sl, normed, la, @intCast(li)),
        .mla => return error.GlmLayerIsMla,
        .dsa => |*d| {
            var rows: [MOE_DECODE_BATCH_MAX]Array = undefined;
            var built: usize = 0;
            defer for (rows[0..built]) |r| {
                _ = mlx.mlx_array_free(r);
            };
            for (0..sl.len()) |i| {
                const row = try axisView(m.s, normed, 1, i);
                defer _ = mlx.mlx_array_free(row);
                rows[i] = try dsaAttn(m, sl, i, row, d, @intCast(li), 1, 1);
                built += 1;
            }
            return concatAxis1(m.s, rows[0..sl.len()]);
        },
    }
}

/// KDA over N slots' rows: one joined input projection and one output projection, the fused one-token step per
/// slot against that slot's own conv and recurrent state. A layer whose projection is not joined runs per slot.
fn kdaSlots(m: *Model, sl: Slots, x: Array, la: *const trunk.Kda, layer: u32) !Array {
    const cfg = m.c;
    const heads: c_int = @intCast(cfg.linear_num_value_heads);
    var rows: [MOE_DECODE_BATCH_MAX]Array = undefined;
    var built: usize = 0;
    defer for (rows[0..built]) |r| {
        _ = mlx.mlx_array_free(r);
    };
    const joined = la.in.built() and la.a_log_h.ctx != null and la.a2.w.ctx != null and la.z2.w.ctx != null;
    // A GPU that cannot launch the fused step declines at the first slot, and a slot with no state yet steps from
    // zeros: the per-slot path below serves both.
    if (joined) joined_path: {
        for (0..sl.len()) |i| {
            if (sl.state(i, layer, .ssm).ctx == null or sl.state(i, layer, .conv).ctx == null) break :joined_path;
        }
        const all = try m.mm(&la.in.lin, x);
        defer _ = mlx.mlx_array_free(all);
        const w = la.in.widths;
        const fb = kda.low(m, &la.a2);
        const gb = kda.low(m, &la.z2);
        for (0..sl.len()) |i| {
            const proj = try axisView(m.s, all, 1, i);
            defer _ = mlx.mlx_array_free(proj);
            const r = (try kda_recurrence.decodeStep(m.s, proj, w[0], w[0] + w[1], w[0] + w[1] + w[2], heads, sl.state(i, layer, .conv), la.conv_w, la.a_log_h, la.dt_f32, sl.state(i, layer, .ssm), la.norm_w, fb, gb, cfg.kda_gate_lower_bound, cfg.rms_norm_eps, false)) orelse if (i == 0) break :joined_path else return error.GlmBatchedKdaDeclined;
            defer _ = mlx.mlx_array_free(r.conv_state);
            defer _ = mlx.mlx_array_free(r.state);
            try sl.setState(i, layer, .conv, r.conv_state);
            try sl.setState(i, layer, .ssm, r.state);
            rows[i] = r.y;
            built += 1;
        }
        const y = try concatAxis1(m.s, rows[0..sl.len()]);
        defer _ = mlx.mlx_array_free(y);
        return m.mm(&la.out, y);
    }
    for (0..sl.len()) |i| {
        const row = try axisView(m.s, x, 1, i);
        defer _ = mlx.mlx_array_free(row);
        rows[i] = try slots_mod.kda(m, sl, i, row, la, layer, 1, 1, false, false);
        built += 1;
    }
    return concatAxis1(m.s, rows[0..sl.len()]);
}

const Graph = @import("../../mlx/ops.zig").Graph;
const exact = @import("bf16_rows.zig");
const joint = @import("joined_rows.zig");

fn project(m: *const Model, l: *const trunk.Linear, x: Array) !Array {
    if (m.pair_options.verifying and l.s.ctx == null) return exact.matmul(m, x, l.w);
    return pair.dsaInput(m, l, x);
}

fn verifyKda(m: *Model, sl: Slots, x: Array, la: *const trunk.Kda, layer: u32, rows: usize) !Array {
    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    var all: kda.Pre = undefined;
    all.qkv = try g.adopt(try project(m, &la.qkv, x));
    if (try joint.gates(&g, m, x, la)) |zab| {
        all.z, all.a, all.b = zab;
    } else {
        inline for (.{ "z", "a", "b" }) |key| @field(all, key) = try g.adopt(try project(m, &@field(la, key), x));
    }
    if (m.pair_options.kda_rows) {
        if (try @import("kda_tail.zig").projected(m, sl, layer, x, la, all)) |y|
            return project(m, &la.out, try g.adopt(y));
    }
    var outputs: [max_rows]Array = undefined;
    for (0..rows) |i| {
        const r: c_int = @intCast(i);
        var row: kda.Pre = undefined;
        inline for (.{ "qkv", "z", "a", "b" }) |key| @field(row, key) = try g.sliceAxis(@field(all, key), 1, r, r + 1);
        const input = try g.sliceAxis(x, 1, r, r + 1);
        const fused = if (m.pair_options.kda_tail) try @import("kda_tail.zig").projected(m, sl, layer, input, la, row) else null;
        outputs[i] = try g.adopt(fused orelse blk: {
            var e = slots_mod.entryOf(sl, 0, layer);
            defer e.deinit();
            const y = try kda.forwardWith(m, input, la, &e, 1, 1, false, false, row, null);
            errdefer _ = mlx.mlx_array_free(y);
            try sl.setState(0, layer, .conv, e.conv_state);
            try sl.setState(0, layer, .ssm, e.ssm_state);
            break :blk y;
        });
        m.pair_state.saved[layer][i] = slots_mod.entryOf(sl, 0, layer);
    }
    return project(m, &la.out, try g.concat(outputs[0..rows], 1));
}

/// Layer 45 history needs the latent, indexer key and pool gate only.
pub fn history(m: *Model, sl: Slots, x: Array, d: *const trunk.Dsa) !Array {
    const kv_a = try pair.dsaInput(m, &d.kv_a, x);
    defer _ = mlx.mlx_array_free(kv_a);
    return dsaProjected(m, sl, 0, x, d, 0, 1, mlx.getShape(x)[1], kv_a, .{}, .{}, .history, null, .{}, null);
}

fn projectHeads(g: *Graph, m: *const Model, x: Array, l: *const trunk.Linear, rows: c_int) !Array {
    const k = mlx.getShape(l.w)[2];
    const input = try g.reshape(x, &.{ rows, 32, k });
    if (m.pair_options.join_proj) {
        const y = try joint.heads(g, input, l.w);
        joint.note(m, .join_heads);
        return y;
    }
    var parts: [max_rows]Array = undefined;
    const span = parts[0..@intCast(rows)];
    for (span, 0..) |*part, i| {
        const r: c_int = @intCast(i);
        const row = try g.reshape(try g.sliceAxis(input, 0, r, r + 1), &.{ 1, 32, 1, k });
        part.* = try g.adopt(try headMm(m, row, l, true));
    }
    return g.concat(span, 0);
}

fn indexer(m: *const Model) glm5.Indexer {
    return .{
        .topk = @intCast(m.c.dsa_index_topk),
        .kpool = @intCast(m.c.dsa_index_kpool),
        .heads = @intCast(m.c.dsa_index_heads),
        .head_dim = @intCast(m.c.dsa_index_head_dim),
        .top2 = m.pair_options.dsa_top2,
    };
}

fn indexInputs(g: *Graph, m: *const Model, d: *const trunk.Dsa, x: Array, qr: Array, v: Array) !struct { q: Array, w: Array, cache: Array } {
    const ix = indexer(m);
    const sh = mlx.getShape(qr);
    const q = try g.adopt(try m.mm(&d.idx_wq_b, qr));
    const wp = try g.adopt(try m.mm(&d.idx_wproj, x));
    return .{
        .q = try g.reshape(q, &.{ sh[0], sh[1], ix.heads, ix.head_dim }),
        .w = try g.mulScalar(try g.astype(wp, .float32), 1.0 / @sqrt(@as(f32, @floatFromInt(ix.heads)))),
        .cache = try g.reshape(v, &.{ sh[0], mlx.getShape(v)[2], 2 * ix.head_dim }),
    };
}

// Project each sparse row at decode width, then schedule all scores before either selection stage.
fn selectWindow(g: *Graph, m: *const Model, d: *const trunk.Dsa, x: Array, qr: Array, v: Array, pos: u32, out: []Array) !usize {
    const ix = indexer(m);
    var inputs: [max_rows]glm5.DecodeQuery = undefined;
    var n: usize = 0;
    for (0..out.len) |i| {
        const r: c_int = @intCast(i);
        const end: c_int = @intCast(pos + i + 1);
        if (glm5.selectsAll(end, ix)) continue;
        const a = try indexInputs(g, m, d, try g.sliceAxis(x, 1, r, r + 1), try g.sliceAxis(qr, 1, r, r + 1), try g.sliceAxis(v, 2, 0, end));
        if (!glm5.decodeRowsServe(m.s, a.q, a.cache, ix)) return 0;
        inputs[n] = .{ .q = a.q, .ws = try g.mulScalar(a.w, 1.0 / @sqrt(@as(f32, @floatFromInt(ix.head_dim)))), .cache = a.cache, .pos = end - 1 };
        n += 1;
    }
    try glm5.decodeQueries(g, inputs[0..n], ix, out[out.len - n ..]);
    return n;
}

/// DeepSeek sparse attention on slot `i`. The cache holds, per token, the latent (`k`) and the indexer's key and
/// pool gate (`v`). Queries attend in the latent (absorbed MLA) over the tokens the indexer picks; when every query
/// picks every earlier token the attention is plain causal and prefill runs it on lifted keys.
pub fn dsaAttn(m: *Model, sl: ?Slots, slot: usize, x: Array, d: *const trunk.Dsa, layer: u32, batch: c_int, seq_len: c_int) !Array {
    return dsaSpan(m, sl, slot, x, d, layer, batch, seq_len, null);
}

const Lift = struct { keys: Array, values: Array };
const LiftCache = struct {
    prefix: ?Lift = null,
    reused: bool = false,

    fn deinit(c: *LiftCache) void {
        if (c.prefix) |p| {
            _ = mlx.mlx_array_free(p.keys);
            _ = mlx.mlx_array_free(p.values);
        }
    }
};

fn liftEnd(offset: c_int, rows: c_int, reuse: bool) c_int {
    // MLX takes GEMV at one row and wide GEMV through 15 for a transposed BF16 weight.
    // Span B has at least 17 rows. Trim any extra lifts before causal attention.
    return offset + if (reuse) @max(16, rows) else rows;
}

fn denseAttention(g: *@import("../../mlx/ops.zig").Graph, m: *const Model, d: *const trunk.Dsa, kv: Array, qh: Array, offset: c_int, rows: c_int, scale: f32, cache: ?*LiftCache) !struct { keys: Array, values: Array, out: Array } {
    const prefix = if (cache) |c| c.prefix else null;
    const kv_rows = try g.sliceAxis(kv, 2, if (prefix != null) offset else 0, liftEnd(offset, rows, prefix != null));
    var keys = try g.adopt(try headMm(m, kv_rows, &d.embed_q, false));
    var values = try g.adopt(try headMm(m, kv_rows, &d.unembed, true));
    if (prefix) |p| {
        if (rows < 16) {
            keys = try g.sliceAxis(keys, 2, 0, rows);
            values = try g.sliceAxis(values, 2, 0, rows);
        }
        keys = try g.concat(&.{ p.keys, keys }, 2);
        values = try g.concat(&.{ p.values, values }, 2);
        cache.?.reused = true;
    } else if (cache) |c| {
        if (offset == 0) c.prefix = .{ .keys = g.escape(keys), .values = g.escape(values) };
    }
    const q_rows = try g.sliceAxis(qh, 2, 0, rows);
    return .{ .keys = keys, .values = values, .out = try g.sdpa(q_rows, keys, values, scale, .causal) };
}

fn dsaSpan(m: *Model, sl: ?Slots, slot: usize, x: Array, d: *const trunk.Dsa, layer: u32, batch: c_int, seq_len: c_int, lift: ?*LiftCache) !Array {
    const q_a = try project(m, &d.q_a, x);
    defer _ = mlx.mlx_array_free(q_a);
    const kv_a = try project(m, &d.kv_a, x);
    defer _ = mlx.mlx_array_free(kv_a);
    const q_resid = try m.rmsNorm(q_a, d.q_a_norm);
    defer _ = mlx.mlx_array_free(q_resid);
    const q_flat = try project(m, &d.q_b, q_resid);
    defer _ = mlx.mlx_array_free(q_flat);
    if (!m.pair_options.verifying or seq_len == 1)
        return dsaProjected(m, sl, slot, x, d, layer, batch, seq_len, kv_a, q_resid, q_flat, .full, null, .{}, lift);

    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    const cache = sl.?;
    const pos = cache.positions[slot];
    const opts = m.pair_options;
    const supported = (opts.join_attn or opts.join_proj or opts.sparse_rows) and mlx.streamIsGpu(m.s) and
        batch == 1 and m.c.num_attention_heads == 32 and m.c.dsa_head_dim == 256 and m.c.dsa_kv_lora_rank == 512 and
        mlx.mlx_array_dtype(q_flat) == .bfloat16 and mlx.mlx_array_dtype(kv_a) == .bfloat16 and
        joint.dense(&d.embed_q, &.{ 32, 512, 256 }) and joint.dense(&d.unembed, &.{ 32, 256, 512 });
    const project_all = supported and opts.join_proj;
    const attend_all = supported and opts.join_attn and joint.samePath(pos, seq_len) and
        m.c.dsa_index_topk >= pos + @as(u32, @intCast(seq_len)) and @import("../../mlx/device.zig").naxAvailable();
    const ix = indexer(m);
    const sparse = supported and opts.sparse_rows and ix.topk == 2048 and ix.kpool == 4 and @import("../../mlx/device.zig").naxAvailable();
    const select_all = (opts.dsa_top2 or sparse) and mlx.streamIsGpu(m.s) and !glm5.selectsAll(@as(c_int, @intCast(pos)) + seq_len, ix);
    const window = if (opts.dsa_rows or attend_all or select_all) try appendDsa(&g, m, cache, slot, x, d, layer, kv_a, null, true) else null;
    const queries = if (project_all or attend_all)
        try g.reshape(try projectHeads(&g, m, q_flat, &d.embed_q, seq_len), &.{ seq_len, 32, 1, 512 })
    else
        null;
    if (attend_all) {
        const keys = try g.reshape(window.?.k, &.{ 1, -1, 512 });
        const lat = try joint.attend(&g, queries.?, keys);
        joint.note(m, .join_attn);
        const out = try projectHeads(&g, m, lat, &d.unembed, seq_len);
        const flat = try g.reshape(out, &.{ 1, seq_len, -1 });
        return pair.dsaOut(m, &d.o, try g.adopt(try glm5.withDependency(flat, window.?.v)));
    }
    const rows: usize = @intCast(seq_len);
    var selected: [max_rows]Array = @splat(.{});
    const n = if (select_all) try selectWindow(&g, m, d, x, q_resid, window.?.v, pos, selected[0..rows]) else 0;
    const staged = sparse and n > 0 and mlx.mlx_array_dtype(window.?.k) == .bfloat16;
    const first = if (staged) rows - n else rows;
    var parts: [max_rows]Array = undefined;
    for (parts[0..first], 0..) |*part, i| {
        const r: c_int = @intCast(i);
        var row = cache;
        const at = pos + @as(u32, @intCast(i));
        row.positions = &.{at};
        const end: c_int = @intCast(at + 1);
        const prefix: ?DsaView = if (window) |view| .{
            .k = try g.sliceAxis(view.k, 2, 0, end),
            .v = try g.sliceAxis(view.v, 2, 0, end),
        } else null;
        part.* = try g.adopt(try dsaProjected(
            m,
            row,
            0,
            try g.sliceAxis(x, 1, r, r + 1),
            d,
            layer,
            1,
            1,
            if (window == null) try g.sliceAxis(kv_a, 1, r, r + 1) else .{},
            try g.sliceAxis(q_resid, 1, r, r + 1),
            if (project_all) .{} else try g.sliceAxis(q_flat, 1, r, r + 1),
            if (queries) |q| .{ .latent = try g.sliceAxis(q, 0, r, r + 1) } else .partial,
            prefix,
            selected[i],
            null,
        ));
    }
    if (staged) {
        const ids = try g.reshape(try g.concat(selected[first..rows], 1), &.{ -1, 2051 });
        const start: c_int = @intCast(first);
        const count: c_int = @intCast(n);
        const q = if (queries) |all|
            try g.sliceAxis(all, 0, start, seq_len)
        else
            try projectHeads(&g, m, try g.sliceAxis(q_flat, 1, start, seq_len), &d.embed_q, count);
        const lat = try @import("sparse_rows.zig").attend(&g, q, window.?.k, ids);
        parts[first] = if (project_all) lat else try g.reshape(try projectHeads(&g, m, lat, &d.unembed, count), &.{ 1, count, -1 });
        joint.note(m, .sparse_rows);
    }
    const out = if (first == 0) parts[0] else try g.concat(parts[0 .. first + @intFromBool(staged)], if (project_all) 0 else 1);
    if (!project_all) return pair.dsaOut(m, &d.o, out);
    const y = try projectHeads(&g, m, out, &d.unembed, seq_len);
    return pair.dsaOut(m, &d.o, try g.reshape(y, &.{ 1, seq_len, -1 }));
}

const dsa_cache = @import("dsa_cache.zig");
const DsaView = dsa_cache.View;
pub var test_window_appends: usize = 0;
var window_logged = false;

fn dsaKeys(g: *Graph, m: *const Model, d: *const trunk.Dsa, x: Array, kv_a: Array, qh: ?Array) !DsaView {
    const lat = try g.adopt(try m.rmsNorm(kv_a, d.kv_a_norm));
    if (qh) |q| if (m.profile) |p| try p.mark(.dsa_projection, &.{ q, lat });
    const ik = try g.adopt(try m.mm(&d.idx_wk, x));
    const key = try g.layerNorm(ik, d.idx_k_norm_w, d.idx_k_norm_b, 1e-6);
    const gate = try g.matmul(try g.astype(x, .float32), d.idx_gate_t);
    return .{ .k = lat, .v = try g.concat(&.{ key, try g.astype(gate, mlx.mlx_array_dtype(key)) }, -1) };
}

fn appendDsa(g: *Graph, m: *const Model, sl: ?Slots, slot: usize, x: Array, d: *const trunk.Dsa, layer: u32, kv_a: Array, qh: ?Array, window: bool) !DsaView {
    const keys = if (!window) try dsaKeys(g, m, d, x, kv_a, qh) else blk: {
        // Keep the indexer projections at one row. A completed pool can read its whole tail before any append.
        var lat: [max_rows]Array = undefined;
        var idx: [max_rows]Array = undefined;
        const n: usize = @intCast(mlx.getShape(x)[1]);
        for (0..n) |i| {
            const r: c_int = @intCast(i);
            const row = try dsaKeys(g, m, d, try g.sliceAxis(x, 1, r, r + 1), try g.sliceAxis(kv_a, 1, r, r + 1), null);
            lat[i] = row.k;
            idx[i] = row.v;
        }
        break :blk DsaView{ .k = try g.concat(lat[0..n], 1), .v = try g.concat(idx[0..n], 1) };
    };
    const stored = try dsa_cache.append(g, sl, slot, layer, keys, d.idx_ape, indexer(m), m.pair_options.dsa_tail, if (m.dist != null and @import("../../env.zig").on(.STEP_TRACE)) m.dist.?.rank else null);
    if (window) {
        if (@import("builtin").is_test) test_window_appends += 1;
        if (!window_logged) {
            window_logged = true;
            @import("../../sdk/util/log.zig").info("[glm5-decode] rank={d} dsa_rows engaged\n", .{m.dist.?.rank});
        }
    }
    return stored;
}

const DsaOutput = union(enum) { full, history, partial, latent: Array };

fn dsaProjected(m: *Model, sl: ?Slots, slot: usize, x: Array, d: *const trunk.Dsa, layer: u32, batch: c_int, seq_len: c_int, kv_a: Array, q_resid: Array, q_flat: Array, output: DsaOutput, prepared: ?DsaView, selection: Array, lift: ?*LiftCache) !Array {
    const cfg = m.c;
    const s = m.s;
    const offset: usize = if (sl) |cache| cache.positions[slot] else 0;
    const heads: c_int = @intCast(cfg.num_attention_heads);
    const hd: c_int = @intCast(cfg.dsa_head_dim);
    const r: c_int = @intCast(cfg.dsa_kv_lora_rank);

    var qh = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qh);
    if (output != .history and output != .latent) {
        var q4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q4);
        try mlx.check(mlx.mlx_reshape(&q4, q_flat, &[_]c_int{ batch, seq_len, heads, hd }, 4, s));
        try mlx.check(mlx.mlx_transpose_axes(&qh, q4, &[_]c_int{ 0, 2, 1, 3 }, 4, s));
    }

    var g = Graph.init(std.heap.c_allocator, s);
    defer g.deinit();
    const view = prepared orelse try appendDsa(&g, m, sl, slot, x, d, layer, kv_a, if (output == .history) null else if (output == .latent) output.latent else qh, false);
    if (output == .history) return glm5.withDependency(view.k, view.v);
    if (m.profile) |p| try p.mark(.dsa_indexer, &.{ view.k, view.v });
    const t: c_int = @intCast(offset + @as(usize, @intCast(seq_len)));
    const ix = indexer(m);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const none = Array{ .ctx = null };

    // A row at a position below `dense_end` reads every earlier token (all its pools fit the budget): plain causal
    // attention. Prefill runs those rows on lifted keys and the rest through the indexer; decode and verify rows
    // stay in the latent.
    const dense_end: c_int = (@divTrunc(ix.topk, ix.kpool) + 1) * ix.kpool - 1;
    const dense_rows: c_int = std.math.clamp(dense_end - @as(c_int, @intCast(offset)), 0, seq_len);
    var parts: [2]Array = .{ .{ .ctx = null }, .{ .ctx = null } };
    defer for (parts) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };
    if (seq_len > glm5.HC_PRE_MAX_ROWS and dense_rows > 0) {
        const reuse = lift != null and !view.quantized and d.embed_q.s.ctx == null and d.unembed.s.ctx == null and
            mlx.mlx_array_dtype(view.k) == .bfloat16 and mlx.mlx_array_dtype(d.embed_q.w) == .bfloat16 and mlx.mlx_array_dtype(d.unembed.w) == .bfloat16;
        const dense = try denseAttention(&g, m, d, view.k, qh, @intCast(offset), dense_rows, scale, if (reuse) lift else null);
        parts[0] = g.escape(dense.out);
        if (m.profile) |p| try p.mark(.dsa_attention, &.{parts[0]});
    }
    const sparse_from: c_int = if (seq_len > glm5.HC_PRE_MAX_ROWS) dense_rows else 0;
    if (sparse_from < seq_len) {
        const rows = seq_len - sparse_from;
        // One query: the per-head kernel applies the attention scale as it rounds.
        var q_scale: ?f32 = scale;
        const q_abs = blk: {
            if (output == .latent) break :blk g.escape(output.latent);
            const qh_s = try rowsFrom(qh, 2, sparse_from, s);
            defer _ = mlx.mlx_array_free(qh_s);
            if (rows == 1 and d.embed_q.s.ctx != null) {
                if (d.embed_q.mode == .affine) if (try glm5.headQmv(s, qh_s, d.embed_q.w, d.embed_q.s, d.embed_q.b, d.embed_q.bits, d.embed_q.group_size, scale)) |y| {
                    q_scale = null;
                    break :blk y;
                };
            }
            break :blk try headMm(m, qh_s, &d.embed_q, true);
        };
        defer _ = mlx.mlx_array_free(q_abs);
        if (m.profile) |p| try p.mark(.dsa_projection, &.{q_abs});
        var o_lat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(o_lat);
        if (glm5.selectsAll(t, ix) and rows <= glm5.HC_PRE_MAX_ROWS and batch == 1) {
            var keys = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(keys);
            try mlx.check(mlx.mlx_reshape(&keys, view.k, &[_]c_int{ 1, t, r }, 3, s));
            _ = mlx.mlx_array_free(o_lat);
            if (rows == 1) {
                o_lat = try glm5.latentAttendFolded(s, q_abs, keys, null, q_scale);
            } else {
                // A verify window folds its rows into the head axis under a per-row causal mask: MLX's sdpa
                // declines the 64:1 GQA factor and reads the keys per head.
                var qf = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(qf);
                try mlx.check(mlx.mlx_reshape(&qf, q_abs, &[_]c_int{ 1, heads * rows, 1, r }, 4, s));
                const valid = try glm5.latentCausalMask(s, heads, rows, t);
                defer _ = mlx.mlx_array_free(valid);
                const of = try glm5.latentAttendFolded(s, qf, keys, valid, q_scale);
                if (output == .partial) return of;
                defer _ = mlx.mlx_array_free(of);
                o_lat = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_reshape(&o_lat, of, &[_]c_int{ 1, heads, rows, r }, 4, s));
            }
        } else if (glm5.selectsAll(t, ix)) {
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&o_lat, q_abs, view.k, view.k, q_scale orelse 1.0, if (rows > 1) "causal" else "", none, none, false, s));
        } else {
            const sel = if (selection.ctx != null) selection else blk: {
                const pools = @divTrunc(t, ix.kpool);
                // Gate on pools already complete when this span starts. Transport must fit the new pools too.
                const split = if (m.pair_options.index_split and m.dist != null and batch == 1)
                    @import("index_split.zig").Slice.index(rows, @intCast(offset / cfg.dsa_index_kpool), m.dist.?.rank)
                else
                    null;
                const start = if (split) |a| sparse_from + a.start else sparse_from;
                const count = if (split) |a| a.h else rows;
                if (split != null) try @import("../../mlx/ops.zig").asyncMany(&.{ q_abs, view.k, view.v });
                const qr_s = try g.sliceAxis(q_resid, 1, start, start + count);
                const x_s = try g.sliceAxis(x, 1, start, start + count);
                const inputs = try indexInputs(&g, m, d, x_s, qr_s, view.v);
                const calls = if (m.pair_options.dsa_select) &m.pair_calls.dsa_select else null;
                if (split) |a| {
                    const local = try g.adopt(try glm5.selectChunks(s, inputs.q, inputs.w, inputs.cache, ix, m.profile, calls, .{ .n = rows, .start = a.start }));
                    const ids = try a.gatherPools(&g, &m.dist.?, local, pools);
                    m.pair_calls.index_split += 1;
                    break :blk try g.adopt(try glm5.expandSelection(s, ids, t - rows, pools, ix));
                }
                break :blk try g.adopt(try glm5.selectTokensTimed(s, inputs.q, inputs.w, inputs.cache, ix, m.profile, calls));
            };
            if (m.profile) |p| try p.mark(.dsa_selection, &.{sel});
            const nax = if (rows > 8) try glm5.sparseLatentNax(s, q_abs, view.k, sel, q_scale orelse 1.0, m.pair_lossy.one_p and rows > 16) else null;
            const lat_out = nax orelse try glm5.sparseLatentAttention(s, q_abs, view.k, sel, q_scale, 64);
            _ = mlx.mlx_array_free(o_lat);
            o_lat = lat_out;
        }
        if (m.profile) |p| try p.mark(.dsa_attention, &.{o_lat});
        if (output == .latent) return glm5.withDependency(o_lat, view.v);
        parts[1] = try headMm(m, o_lat, &d.unembed, true);
    }
    var o = mlx.mlx_array_new(); // [B, H, S, hd]
    defer _ = mlx.mlx_array_free(o);
    if (parts[0].ctx != null and parts[1].ctx != null) {
        const vec = mlx.mlx_vector_array_new_data(&parts, 2);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_concatenate_axis(&o, vec, 2, s));
    } else {
        try mlx.check(mlx.mlx_array_set(&o, if (parts[0].ctx != null) parts[0] else parts[1]));
    }
    var ot = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ot);
    try mlx.check(mlx.mlx_transpose_axes(&ot, o, &[_]c_int{ 0, 2, 1, 3 }, 4, s));
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, ot, &[_]c_int{ batch, seq_len, heads * hd }, 3, s));
    const of = try glm5.withDependency(flat, view.v);
    if (output == .partial) return of;
    defer _ = mlx.mlx_array_free(of);
    if (m.dist != null) return pair.dsaOut(m, &d.o, of);
    return m.mm(&d.o, of);
}

/// `a` from index `from` on along `axis`, a new reference.
fn rowsFrom(a: Array, axis: usize, from: c_int, s: mlx.mlx_stream) !Array {
    const sh = mlx.getShape(a);
    var lo: [4]c_int = @splat(0);
    var hi: [4]c_int = undefined;
    for (sh, 0..) |v, i| hi[i] = v;
    lo[axis] = from;
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(&out, a, &lo, sh.len, &hi, sh.len, &[_]c_int{ 1, 1, 1, 1 }, sh.len, s));
    return out;
}

test "glm5_next pair: no drain waits exactly one checkpoint behind and finishes before returning" {
    const Probe = struct {
        scheduled: u32 = 0,
        waited: u32 = 0,
        fail_at: u32 = 0,
        const Self = @This();
        const Batch = struct {
            p: *Self,
            id: u32,

            fn submit(b: @This(), first_span: ?Array) !void {
                try std.testing.expect(first_span == null);
                b.p.scheduled += 1;
                try std.testing.expectEqual(b.id, b.p.scheduled);
            }

            fn wait(b: @This()) !void {
                b.p.waited += 1;
                if (b.id != b.p.waited) return error.WrongCheckpoint;
                if (b.id == b.p.fail_at) return error.GlmCollectiveFailed;
            }
        };

        fn run(p: *@This(), drain_current: bool) !void {
            var queue: Checkpoints(Batch) = .{};
            errdefer queue.finish() catch {};
            for (1..13) |i| {
                try queue.push(.{ .p = p, .id = @intCast(i) }, i == 12, null);
                if (drain_current) try queue.finish();
                if (p.waited != p.scheduled - 1) return error.WrongCheckpoint;
            }
            try queue.finish();
        }
    };
    var good: Probe = .{};
    try good.run(false);
    try std.testing.expectEqual(12, good.waited);
    var wrong: Probe = .{};
    try std.testing.expectError(error.WrongCheckpoint, wrong.run(true));
    for ([_]u32{ 2, 12 }) |id| {
        var fail: Probe = .{ .fail_at = id };
        try std.testing.expectError(error.GlmCollectiveFailed, fail.run(false));
        try std.testing.expectEqual(fail.scheduled, fail.waited);
    }
}

test "glm5_next pair: no drain checkpoint order leaves the first span next in the queue" {
    const Event = enum { first_sum, second_sum, first_stream, checkpoint, wait };
    const Batch = struct {
        events: *std.ArrayList(Event),

        fn submit(b: @This(), first_span: ?Array) !void {
            if (first_span != null) try b.events.append(std.testing.allocator, .first_stream);
            try b.events.append(std.testing.allocator, .checkpoint);
        }

        fn wait(b: @This()) !void {
            try b.events.append(std.testing.allocator, .wait);
        }

        fn run(b: @This(), ordered: bool) !void {
            var queue: Checkpoints(@This()) = .{ .ordered = ordered };
            for (0..3) |i| {
                // The next layer's attention sums consume the two streams in span order.
                try b.events.appendSlice(std.testing.allocator, &.{ .first_sum, .second_sum });
                try queue.push(b, i == 2, .{ .ctx = b.events });
            }
            try queue.finish();
        }
    };
    var events: std.ArrayList(Event) = .empty;
    defer events.deinit(std.testing.allocator);
    const batch: Batch = .{ .events = &events };
    try batch.run(true);
    const sums = [_]Event{ .first_sum, .second_sum };
    const expected = sums ++ sums ++ [_]Event{.wait} ++ sums ++ [_]Event{ .first_stream, .checkpoint, .wait, .wait };
    try std.testing.expectEqualSlices(Event, &expected, events.items);
    events.clearRetainingCapacity();
    try batch.run(false);
    try std.testing.expectEqual(Event.checkpoint, events.items[2]);
}

test "glm5_next pair: no drain normalizes exactly the last row at release width" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const ops = @import("../../mlx/ops.zig");
    const random = @import("../../sdk/testing/parity.zig").testRandUniformBf16;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var prng = std.Random.DefaultPrng.init(493);
    var m: Model = undefined;
    m.s = s;
    m.c = &.{ .hidden_size = 4096 };
    m.final_norm = try random(prng.random(), &.{4096}, 0.5, 1.5, s);
    defer _ = mlx.mlx_array_free(m.final_norm);
    for ([_]c_int{ 17, 35, 2048, 2049, 4096 }) |n| {
        var g = ops.Graph.init(std.testing.allocator, s);
        defer g.deinit();
        const split = if (n >= 34) @divTrunc(n, 2) else n;
        const first = try g.adopt(try random(prng.random(), &.{ 1, split, 4, 4096 }, -2, 2, s));
        const tail: Array = if (split == n) .{} else try g.adopt(try random(prng.random(), &.{ 1, n - split, 4, 4096 }, -2, 2, s));
        const all = try g.adopt(try finalHidden(&m, first, tail, false));
        const last = try g.adopt(try finalHidden(&m, first, tail, true));
        try ops.expectBitEqual(last, try g.sliceAxis(all, 1, n - 1, n));
        const previous = try g.sliceAxis(all, 1, n - 2, n - 1);
        try std.testing.expect(!try @import("../../sdk/testing/parity.zig").bf16BitsEqual(last, previous));
    }
}

test "glm5_next pair: short dense tails stay on GEMM without moving the attention boundary" {
    for (2052..4102) |n| {
        const first: c_int = @intCast(n / 2);
        const rows = 2051 - first;
        const end = liftEnd(first, rows, true);
        try std.testing.expectEqual(first + @max(rows, 16), end);
        try std.testing.expect(end <= n);
        try std.testing.expectEqual(2051, liftEnd(first, rows, false));
    }
}

test "glm5_next pair: retained DSA keys, values and causal attention match a full lift" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !@import("../../mlx/device.zig").naxAvailable()) return error.SkipZigTest;
    const pending = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(pending);
    const ops = @import("../../mlx/ops.zig");
    const parity = @import("../../sdk/testing/parity.zig");
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var prng = std.Random.DefaultPrng.init(963);
    var weights = ops.Graph.init(std.testing.allocator, s);
    defer weights.deinit();
    var m: Model = undefined;
    m.s = s;
    m.pair_options = .{ .overlap = true, .keep_lift = true };
    var d: trunk.Dsa = undefined;
    d.embed_q = .{ .w = try weights.adopt(try parity.testRandUniformBf16(prng.random(), &.{ 32, 512, 256 }, -0.1, 0.1, s)) };
    d.unembed = .{ .w = try weights.adopt(try parity.testRandUniformBf16(prng.random(), &.{ 32, 256, 512 }, -0.1, 0.1, s)) };
    for ([_]c_int{ 2052, 3000, 3927, 4096, 4101, 4102 }) |n| {
        var g = weights.scope();
        defer g.deinit();
        const first = @divTrunc(n, 2);
        const dense = 2051 - first;
        const kv = try g.adopt(try parity.testRandUniformBf16(prng.random(), &.{ 1, 1, n, 512 }, -1, 1, s));
        const q = try g.adopt(try parity.testRandUniformBf16(prng.random(), &.{ 1, n - first, 32, 256 }, -1, 1, s));
        const qh = try g.transpose(q, &.{ 0, 2, 1, 3 });
        var cache: LiftCache = .{};
        defer cache.deinit();
        const keep = m.pair_options.liftPrefix(@intCast(n), 2048, 4) != 0;
        const a = try denseAttention(&g, &m, &d, try g.sliceAxis(kv, 2, 0, first), qh, 0, first, 1.0 / 16.0, if (keep) &cache else null);
        try ops.eval(a.out);
        if (dense == 0) {
            try std.testing.expect(cache.prefix == null);
            continue;
        }
        const old = try denseAttention(&g, &m, &d, kv, qh, first, dense, 1.0 / 16.0, null);
        const got = try denseAttention(&g, &m, &d, kv, qh, first, dense, 1.0 / 16.0, &cache);
        try std.testing.expect(cache.reused);
        try ops.expectBitEqual(got.keys, old.keys);
        try ops.expectBitEqual(got.values, old.values);
        try ops.expectBitEqual(got.out, old.out);
        if (n == 4096) {
            const neighbor = try g.sliceAxis(got.values, 2, first - 1, first);
            const wrong = try g.sliceUpdate(got.values, neighbor, &.{ 0, 0, first, 0 }, &.{ 1, 32, first + 1, 256 });
            const bad = try g.sdpa(try g.sliceAxis(qh, 2, 0, dense), got.keys, wrong, 1.0 / 16.0, .causal);
            try std.testing.expect(!try parity.bf16BitsEqual(old.values, wrong));
            try std.testing.expect(!try parity.bf16BitsEqual(old.out, bad));
        }
    }
}
