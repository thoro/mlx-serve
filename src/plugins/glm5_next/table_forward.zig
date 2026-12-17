//! GLM-5.3-Flash's forward behind the model table: the [B, S, hc, D] hyper-connection stream through KDA and DSA
//! sublayers and the MoE, every slot's KV and recurrent state through `CacheOps`. Prefill, decode, verify (rows
//! capture their KDA states) and batched rows (each slot's state advanced by its own call, the MLP shared).
//! copied_from: plugins/glm5_next/forward.zig (`forwardGlm5With`, `glmSublayer`, `glmBranch`, `glmBranchSlots`,
//! `glmKdaSlots`, `glmDsaAttn`, `forwardGlmBatchedDecode`), the ForwardCtx reads replaced by `Slots`.

const std = @import("std");
const Logits = @import("../../abi/plugin.zig").Logits;
const mlx = @import("../../mlx/ffi.zig");
const pair = @import("pair.zig");
const rs = @import("row_split.zig");
const prefill = @import("../../sdk/bases/kda_hybrid/pair_prefill.zig");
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
    const row_mode = m.pair_options.rowMode(@intCast(seq_len), prompt);
    if (row_mode != .off) return splitPrompt(m, st, &stream, &tail, row_mode, last_rows, prompt.?, keep_lift);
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

const Span = struct {
    stream: *Array,
    slice: rs.Slice,
    g: @import("../../mlx/ops.zig").Graph,
    ready: Ready = .{},
    gates: ?glm5.Collapsed = null,
    input: rs.Input = undefined,
    part: Array = .{},
    sum: Array = .{},

    fn deinit(a: *Span) void {
        if (a.ready.mix) |mix| _ = mlx.mlx_array_free(mix);
        if (a.ready.normed) |*c| c.deinit();
        if (a.gates) |*c| c.deinit();
        a.g.deinit();
    }
};

const Pipeline = struct {
    m: *Model,
    st: *const Step,
    mode: prefill.RowSplit,
    last_rows: prefill.Options.LastRows,
    no_output: bool,
    keep_lift: bool,
    lift: LiftCache = .{},
    spans: [2]Span,
    count: usize,
    checkpoints: Checkpoints(Checkpoint) = .{ .ordered = true },
    window: usize = 0,

    fn trimmed(p: *Pipeline, i: usize) bool {
        return p.last_rows != .all and i + 1 == p.count;
    }

    fn keep(p: *Pipeline, j: usize, i: usize) ?kda.Keep {
        if (!p.trimmed(i)) return null;
        return if (j == 0 or p.no_output) .none else keepRow(p.spans[j].slice.n);
    }

    fn checkpoint(p: *Pipeline, i: usize) !void {
        const last = i == p.count;
        const end = if (last) p.m.layers.len else i / 2;
        if (!last and (i == 0 or i % 2 != 0 or p.st.eval_every == 0 or end % p.st.eval_every != 0)) return;
        const trim = last and p.last_rows != .all;
        const a: Array = if (trim) .{} else p.spans[0].stream.*;
        const b: Array = if (trim and p.no_output) .{} else p.spans[1].stream.*;
        const batch = try Checkpoint.init(p.m, p.st.slots, p.window, end, a, b, p.no_output);
        try p.checkpoints.push(batch, last, if (trim) null else a);
        p.window = end;
    }

    fn finishTail(p: *Pipeline, a: *Span, li: usize) !void {
        const m = p.m;
        const c = &a.gates.?;
        var row = a.slice.n - 1;
        if (p.mode == .split) {
            const last = try rs.last(&a.g, &m.dist.?, a.stream.*, c);
            try mlx.check(mlx.mlx_array_set(a.stream, last));
            row = 0;
        }
        try expandTail(m, a.stream, c, a.sum, row);
        var deferred: ?glm5.Deferred = null;
        try sublayer(m, p.st, a.stream, &deferred, &a.ready, &m.layers[li], false, li, 1, kda.copies, true);
    }

    // Consume this span's preceding sum only after the other span has submitted independent work.
    pub fn rows(p: *Pipeline, j: usize, i: usize) !void {
        const a = &p.spans[j];
        const m = p.m;
        if (i != 0) {
            const li = (i - 1) / 2;
            if (p.trimmed(i - 1)) {
                if (j == 1 and !p.no_output) try p.finishTail(a, li);
            } else {
                try expandRows(m, a.stream, &a.ready, &m.layers[li], i % 2 == 1, li, a.sum, &a.gates.?);
            }
            a.gates.?.deinit();
            a.gates = null;
            a.g.deinit();
            a.g = .init(std.heap.c_allocator, m.s);
        }
        if (j == 1) try p.checkpoint(i);
        if (i == p.count) return;
        const lw = &m.layers[i / 2];
        a.gates = try prepareRows(m, a.stream.*, &a.ready, lw, i % 2 == 0);
        a.input = try rs.prepare(&a.g, m, a.slice, lw, i % 2 == 0, a.gates.?.x, p.mode);
    }

    // Build the whole lazy branch. Only the projections or gate/up are submitted here.
    pub fn first(p: *Pipeline, j: usize, i: usize, previous: Array) !void {
        const m = p.m;
        const a = &p.spans[j];
        const lw = &m.layers[i / 2];
        const input = try a.input.ready(&a.g, a.slice, p.mode, previous);
        if (previous.ctx != null) m.pair_calls.holds += 1;
        if (i % 2 != 0) {
            var g = a.g.scope();
            defer g.deinit();
            a.part = try a.g.adopt(g.escape(try rs.experts(&g, m, lw, input)));
            return;
        }
        var sl = p.st.slots;
        const position = [_]u32{sl.positions[0] + if (j == 1) @as(u32, @intCast(p.spans[0].slice.n)) else 0};
        sl.positions = &position;
        const part = switch (lw.mixer) {
            .kda => try promptKda(m, sl, input.x, lw, i / 2, p.keep(j, i), true),
            .dsa => |*d| try dsaSpan(m, sl, 0, input.x, d, @intCast(i / 2), 1, a.slice.n, if (p.keep_lift) &p.lift else null, true, selectCalls(m)),
            .mla => return error.GlmLayerIsMla,
        };
        a.part = if (part.ctx != null) try a.g.adopt(part) else .{};
        if (j == 1 and lw.mixer == .dsa) {
            m.pair_calls.kept_lifts += @intFromBool(p.lift.reused);
            p.lift.deinit();
            p.lift = .{};
        }
    }

    pub fn second(p: *Pipeline, j: usize, i: usize) !Array {
        const a = &p.spans[j];
        const asyncMany = @import("../../mlx/ops.zig").asyncMany;
        if (a.part.ctx == null) {
            const sl = p.st.slots;
            const li: u32 = @intCast(i / 2);
            try asyncMany(&.{ sl.state(0, li, .conv), sl.state(0, li, .ssm) });
        } else try asyncMany(&.{a.part});
        return a.part;
    }

    pub fn reduce(p: *Pipeline, j: usize, i: usize) !void {
        const a = &p.spans[j];
        if (a.part.ctx == null) return;
        a.sum = if (p.trimmed(i))
            try pair.sum(&a.g, p.m, a.part, kda.copies)
        else
            try a.slice.sum(&a.g, p.m, a.part, p.mode);
    }
};

fn splitPrompt(m: *Model, st: *const Step, stream: *Array, tail: *Array, mode: prefill.RowSplit, last_rows: prefill.Options.LastRows, prompt: Logits, keep_lift: bool) !?Array {
    var p = Pipeline{
        .m = m,
        .st = st,
        .mode = mode,
        .last_rows = last_rows,
        .no_output = prompt == .none,
        .keep_lift = keep_lift,
        .count = 2 * m.layers.len - @as(usize, @intFromBool(last_rows != .all)),
        .spans = undefined,
    };
    defer p.lift.deinit();
    var initialized: usize = 0;
    defer for (p.spans[0..initialized]) |*a| a.deinit();
    for (&p.spans, [_]*Array{ stream, tail }) |*a, src| {
        a.* = .{ .stream = src, .slice = rs.Slice.init(mlx.getShape(src.*)[1], m.dist.?.rank), .g = .init(std.heap.c_allocator, m.s) };
        initialized += 1;
        if (mode == .split) {
            const local = try a.slice.own(&a.g, src.*, 1);
            try mlx.check(mlx.mlx_array_set(src, local));
        }
    }
    errdefer p.checkpoints.finish() catch {};
    try rs.drive(&p, p.count, m.pair_options.hold);
    try p.checkpoints.finish();
    if (prompt == .none) return null;
    const end = if (mode == .split and last_rows == .all) try rs.last(&p.spans[1].g, &m.dist.?, tail.*, null) else tail.*;
    return try finalHidden(m, stream.*, end, true);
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

fn promptKda(m: *Model, slots: Slots, x: Array, lw: *const Layer, li: usize, keep: ?kda.Keep, ordered: bool) !Array {
    var entry = slots_mod.entryOf(slots, 0, @intCast(li));
    errdefer entry.deinit();
    const part = try kda.prompt(m, x, &lw.mixer.kda, &entry, keep, ordered);
    errdefer if (part.ctx != null) {
        _ = mlx.mlx_array_free(part);
    };
    try slots_mod.putEntry(slots, 0, @intCast(li), &entry);
    return part;
}

fn prepareRows(m: *Model, stream: Array, ready: *Ready, lw: *const Layer, attn: bool) !glm5.Collapsed {
    const cfg = m.c;
    const w = if (attn) lw.attn_hc.? else lw.ffn_hc.?;
    const norm_w = if (attn) lw.input_norm else lw.post_norm;
    const prepared = ready.normed != null;
    var c = if (ready.normed) |v| blk: {
        ready.normed = null;
        break :blk v;
    } else if (ready.mix) |mix| blk: {
        defer _ = mlx.mlx_array_free(mix);
        ready.mix = null;
        break :blk try glm5.collapseMixed(m.s, stream, mix, w.scale, w.base, cfg.dsv4_hc_sinkhorn_iters, cfg.dsv4_hc_eps);
    } else try glm5.collapse(m.s, stream, w.fn_rows, w.scale, w.base, cfg.dsv4_hc_sinkhorn_iters, cfg.dsv4_hc_eps, cfg.rms_norm_eps, m.dist != null);
    errdefer c.deinit();
    if (!prepared) {
        const normed = try m.rmsNorm(c.x, norm_w);
        _ = mlx.mlx_array_free(c.x);
        c.x = normed;
    }
    return c;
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
    var c = try prepareRows(m, stream.*, ready, lw, attn);
    defer c.deinit();
    const normed = c.x;
    if (m.profile) |p| try p.mark(.mhc, &.{ normed, c.post, c.comb });
    if (st.keep) |keep| {
        const part = try promptKda(m, st.slots, normed, lw, li, keep, false);
        defer if (part.ctx != null) {
            _ = mlx.mlx_array_free(part);
        };
        if (keep == .none) return;
        const full = try pair.attention(m, part);
        defer _ = mlx.mlx_array_free(full);
        return expandTail(m, stream, &c, full, keep.row);
    }
    const out = try branch(m, st, normed, lw, attn, li, batch, seq_len, is_prefill);
    defer _ = mlx.mlx_array_free(out);
    try expandRows(m, stream, ready, lw, attn, li, out, &c);
}

fn expandTail(m: *Model, stream: *Array, c: *glm5.Collapsed, full: Array, row: c_int) !void {
    for ([_]*Array{ stream, &c.post, &c.comb }) |a| try kda.repeatRow(m.s, a, row);
    const res = try glm5.expandPair(m.s, full, stream.*, c);
    _ = mlx.mlx_array_free(stream.*);
    stream.* = res;
}

fn expandRows(m: *Model, stream: *Array, ready: *Ready, lw: *const Layer, attn: bool, li: usize, out: Array, c: *const glm5.Collapsed) !void {
    const cfg = m.c;
    const seq_len = mlx.getShape(stream.*)[1];
    const last = !attn and li + 1 == cfg.num_hidden_layers;
    const one_launch = m.pair_options.oneMhc(@intCast(seq_len), cfg.hidden_size, last);
    const res = if (m.dist == null)
        try glm5.expand(m.s, out, stream.*, c)
    else if (!last and (one_launch or m.pair_options.fuseMhc(@intCast(seq_len), cfg.hidden_size)) and mlx.streamIsGpu(m.s)) blk: {
        const next = if (attn) lw.ffn_hc.? else m.layers[li + 1].attn_hc.?;
        const nw = if (attn) lw.post_norm else m.layers[li + 1].input_norm;
        if (one_launch and mlx.mlx_array_dtype(nw) == .bfloat16 and mlx.mlx_array_dtype(stream.*) == .bfloat16) {
            const expanded = try glm5.expandNorm(m.s, out, stream.*, c, next.pair_fn orelse return error.GlmDtype, cfg.rms_norm_eps, .{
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
            break :blk try glm5.expandMixes(m.s, out, stream.*, c, next.fn_rows, cfg.rms_norm_eps, &ready.mix);
        break :blk try glm5.expandPair(m.s, out, stream.*, c);
    } else try glm5.expandPair(m.s, out, stream.*, c);
    _ = mlx.mlx_array_free(stream.*);
    stream.* = res;
    if (m.profile) |p| try p.mark(.mhc, &.{res});
}

fn branch(m: *Model, st: *const Step, normed: Array, lw: *const Layer, attn: bool, li: usize, batch: c_int, seq_len: c_int, is_prefill: bool) !Array {
    if (st.batched) return branchSlots(m, st.slots, normed, lw, attn, li);
    if (!attn) {
        if (m.dist != null) return pair.ffn(m, lw, normed);
        return switch (lw.mlp) {
            .moe => |*mw| try glm_moe.forward(mw, m.s, normed),
            .dense => |*dw| try m.denseMlp(dw, normed),
        };
    }
    const part = switch (lw.mixer) {
        .kda => |*la| try slots_mod.kda(m, st.slots, 0, normed, la, @intCast(li), batch, seq_len, is_prefill, st.capture),
        .dsa => |*d| try dsaSpan(m, st.slots, 0, normed, d, @intCast(li), batch, seq_len, st.lift, false, selectCalls(m)),
        .mla => return error.GlmLayerIsMla,
    };
    if (m.dist == null) return part;
    defer _ = mlx.mlx_array_free(part);
    if (m.profile) |p| try p.mark(if (lw.mixer == .kda) .kda_output else .dsa_output, &.{part});
    return pair.attention(m, part);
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

/// DeepSeek sparse attention on slot `i`. The cache holds, per token, the latent (`k`) and the indexer's key and
/// pool gate (`v`). Queries attend in the latent (absorbed MLA) over the tokens the indexer picks; when every query
/// picks every earlier token the attention is plain causal and prefill runs it on lifted keys.
pub fn dsaAttn(m: *const Model, sl: Slots, slot: usize, x: Array, d: *const trunk.Dsa, layer: u32, batch: c_int, seq_len: c_int) !Array {
    return dsaSpan(m, sl, slot, x, d, layer, batch, seq_len, null, false, null);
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

fn selectCalls(m: *Model) ?*u32 {
    return if (m.pair_options.dsa_select) &m.pair_calls.dsa_select else null;
}

fn dsaSpan(m: *const Model, sl: Slots, slot: usize, x: Array, d: *const trunk.Dsa, layer: u32, batch: c_int, seq_len: c_int, lift: ?*LiftCache, ordered: bool, select_calls: ?*u32) !Array {
    const cfg = m.c;
    const s = m.s;
    const offset: usize = sl.positions[slot];
    const heads: c_int = @intCast(cfg.num_attention_heads);
    const hd: c_int = @intCast(cfg.dsa_head_dim);
    const r: c_int = @intCast(cfg.dsa_kv_lora_rank);
    const ihd: c_int = @intCast(cfg.dsa_index_head_dim);
    const ih: c_int = @intCast(cfg.dsa_index_heads);

    const q_a = try m.mm(&d.q_a, x);
    defer _ = mlx.mlx_array_free(q_a);
    const kv_a = try m.mm(&d.kv_a, x);
    defer _ = mlx.mlx_array_free(kv_a);
    const q_resid = try m.rmsNorm(q_a, d.q_a_norm);
    defer _ = mlx.mlx_array_free(q_resid);
    const q_flat = try m.mm(&d.q_b, q_resid);
    defer _ = mlx.mlx_array_free(q_flat);
    var q4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q4);
    try mlx.check(mlx.mlx_reshape(&q4, q_flat, &[_]c_int{ batch, seq_len, heads, hd }, 4, s));
    var qh = mlx.mlx_array_new(); // [B, H, S, hd]
    defer _ = mlx.mlx_array_free(qh);
    try mlx.check(mlx.mlx_transpose_axes(&qh, q4, &[_]c_int{ 0, 2, 1, 3 }, 4, s));

    const lat = try m.rmsNorm(kv_a, d.kv_a_norm);
    defer _ = mlx.mlx_array_free(lat);
    var lat4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lat4);
    try mlx.check(mlx.mlx_reshape(&lat4, lat, &[_]c_int{ batch, 1, seq_len, r }, 4, s));

    if (m.profile) |p| try p.mark(.dsa_projection, &.{ qh, lat4 });
    // Indexer key (LayerNorm) and pool gate (f32 projection, stored in the key's dtype).
    const ik = try m.mm(&d.idx_wk, x);
    defer _ = mlx.mlx_array_free(ik);
    var ikn = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ikn);
    try mlx.check(mlx.mlx_fast_layer_norm(&ikn, ik, d.idx_k_norm_w, d.idx_k_norm_b, 1e-6, s));
    var xf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xf);
    try mlx.check(mlx.mlx_astype(&xf, x, .float32, s));
    var gate = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate);
    try mlx.check(mlx.mlx_matmul(&gate, xf, d.idx_gate_t, s));
    var gate_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_c);
    try mlx.check(mlx.mlx_astype(&gate_c, gate, mlx.mlx_array_dtype(ikn), s));
    var idx_new = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(idx_new);
    {
        const parts = [_]Array{ ikn, gate_c };
        const vec = mlx.mlx_vector_array_new_data(&parts, 2);
        defer _ = mlx.mlx_vector_array_free(vec);
        var cat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cat);
        try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, -1, s));
        try mlx.check(mlx.mlx_reshape(&idx_new, cat, &[_]c_int{ batch, 1, seq_len, 2 * ihd }, 4, s));
    }

    // A row that completes a pool stores the pool's key (`glm5.withPooledKeys`).
    const idx_rows = blk: {
        var rows3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rows3);
        try mlx.check(mlx.mlx_reshape(&rows3, idx_new, &[_]c_int{ batch, seq_len, 2 * ihd }, 3, s));
        const kpool: c_int = @intCast(cfg.dsa_index_kpool);
        const n_prev: c_int = @min(@as(c_int, @intCast(offset)), kpool - 1);
        var prev = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(prev);
        if (n_prev > 0) {
            var cached = try sl.view(slot, layer, s);
            defer cached.deinit();
            const vsh = mlx.getShape(cached.v);
            var tail = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(tail);
            try mlx.check(mlx.mlx_slice(&tail, cached.v, &[_]c_int{ 0, 0, vsh[2] - n_prev, 0 }, 4, &[_]c_int{ vsh[0], vsh[1], vsh[2], vsh[3] }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
            try mlx.check(mlx.mlx_reshape(&prev, tail, &[_]c_int{ batch, n_prev, 2 * ihd }, 3, s));
        } else _ = mlx.mlx_array_set(&prev, rows3);
        const pooled = try glm5.withPooledKeys(s, prev, rows3, d.idx_ape, @intCast(offset), .{ .topk = @intCast(cfg.dsa_index_topk), .kpool = kpool, .heads = ih, .head_dim = ihd });
        defer _ = mlx.mlx_array_free(pooled);
        var r4 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&r4, pooled, &[_]c_int{ batch, 1, seq_len, 2 * ihd }, 4, s));
        break :blk r4;
    };
    defer _ = mlx.mlx_array_free(idx_rows);
    var view = try sl.append(slot, layer, lat4, idx_rows, s);
    defer view.deinit();
    if (m.profile) |p| try p.mark(.dsa_indexer, &.{ view.k, view.v });
    const t: c_int = @intCast(offset + @as(usize, @intCast(seq_len)));
    const ix = glm5.Indexer{ .topk = @intCast(cfg.dsa_index_topk), .kpool = @intCast(cfg.dsa_index_kpool), .heads = ih, .head_dim = ihd };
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
        var g = @import("../../mlx/ops.zig").Graph.init(std.heap.c_allocator, s);
        defer g.deinit();
        const reuse = lift != null and view.raw.bits == 0 and d.embed_q.s.ctx == null and d.unembed.s.ctx == null and
            mlx.mlx_array_dtype(view.k) == .bfloat16 and mlx.mlx_array_dtype(d.embed_q.w) == .bfloat16 and mlx.mlx_array_dtype(d.unembed.w) == .bfloat16;
        const dense = try denseAttention(&g, m, d, view.k, qh, @intCast(offset), dense_rows, scale, if (reuse) lift else null);
        if (ordered) try @import("../../mlx/ops.zig").asyncMany(&.{ qh, view.k, view.v, dense.keys, dense.values });
        parts[0] = g.escape(dense.out);
        if (m.profile) |p| try p.mark(.dsa_attention, &.{parts[0]});
    }
    const sparse_from: c_int = if (seq_len > glm5.HC_PRE_MAX_ROWS) dense_rows else 0;
    if (sparse_from < seq_len) {
        const rows = seq_len - sparse_from;
        const qh_s = try rowsFrom(qh, 2, sparse_from, s);
        defer _ = mlx.mlx_array_free(qh_s);
        // One query: the per-head kernel applies the attention scale as it rounds.
        var q_scale: ?f32 = scale;
        const q_abs = blk: {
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
                defer _ = mlx.mlx_array_free(of);
                o_lat = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_reshape(&o_lat, of, &[_]c_int{ 1, heads, rows, r }, 4, s));
            }
        } else if (glm5.selectsAll(t, ix)) {
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&o_lat, q_abs, view.k, view.k, q_scale orelse 1.0, if (rows > 1) "causal" else "", none, none, false, s));
        } else {
            const qr_s = try rowsFrom(q_resid, 1, sparse_from, s);
            defer _ = mlx.mlx_array_free(qr_s);
            const q_idx_flat = try m.mm(&d.idx_wq_b, qr_s);
            defer _ = mlx.mlx_array_free(q_idx_flat);
            var q_idx = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_idx);
            try mlx.check(mlx.mlx_reshape(&q_idx, q_idx_flat, &[_]c_int{ batch, rows, ih, ihd }, 4, s));
            const x_s = try rowsFrom(x, 1, sparse_from, s);
            defer _ = mlx.mlx_array_free(x_s);
            const wp = try m.mm(&d.idx_wproj, x_s);
            defer _ = mlx.mlx_array_free(wp);
            var wpf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wpf);
            try mlx.check(mlx.mlx_astype(&wpf, wp, .float32, s));
            const hscale = mlx.mlx_array_new_float(1.0 / @sqrt(@as(f32, @floatFromInt(ih))));
            defer _ = mlx.mlx_array_free(hscale);
            var wts = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wts);
            try mlx.check(mlx.mlx_multiply(&wts, wpf, hscale, s));
            var idx_cache = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(idx_cache);
            try mlx.check(mlx.mlx_reshape(&idx_cache, view.v, &[_]c_int{ batch, t, 2 * ihd }, 3, s));
            const sel = try glm5.selectTokensTimed(s, q_idx, wts, idx_cache, ix, m.profile, select_calls);
            defer _ = mlx.mlx_array_free(sel);
            if (ordered) try @import("../../mlx/ops.zig").asyncMany(&.{ q_abs, view.k, view.v, sel });
            if (m.profile) |p| try p.mark(.dsa_selection, &.{sel});
            const nax = if (rows > 8) try glm5.sparseLatentNax(s, q_abs, view.k, sel, q_scale orelse 1.0) else null;
            const lat_out = nax orelse try glm5.sparseLatentAttention(s, q_abs, view.k, sel, q_scale, 64);
            _ = mlx.mlx_array_free(o_lat);
            o_lat = lat_out;
        }
        if (m.profile) |p| try p.mark(.dsa_attention, &.{o_lat});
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
