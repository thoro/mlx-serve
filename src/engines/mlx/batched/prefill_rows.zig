//! Prompts admitted together share one trunk or plugin forward. Each slot's
//! prefill runs as usual until its chunk loop, where it arrives here and the scheduler prefills the next slot; the last
//! arrival runs the joint forwards (chunk spans, each checkpoint, tail spans), and every prefill then reads its own
//! rows (`Row.take`) and checkpoint (`Row.takeCheckpoint`) in place of forwarding. Until it runs, a request that
//! arrived meanwhile joins it from `pending` (the scheduler's `BatchRun.recruit`).

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../../sdk/util/log.zig");
const modules = @import("../modules/call.zig");
const intree = @import("../plugin/intree.zig");
const plugin_driver = @import("../plugin/driver.zig");
const plugin_config = @import("../plugin/config.zig");
const abi = @import("../../../abi/plugin.zig");
const checkpoint = @import("../ssm/checkpoint.zig");
const ForwardCtx = @import("../forward_ctx.zig").ForwardCtx;
const Transformer = @import("../transformer.zig").Transformer;
const MAX_BATCH_ROWS = @import("layered.zig").MAX_BATCH_ROWS;
const Slot = @import("../slot.zig").Slot;
const slotUncachedTail = @import("server_root").mlx_scheduler.interleave.slotUncachedTail;

/// Text pairs benefit from letting the first decode during the second prefill.
pub const GROUP_MIN_ROWS: usize = 3;
pub const GROUP_MAX_TAIL: usize = 2048;
pub const GROUP_MAX_TOKENS: usize = 8192;

/// A recurrent group holds one scan per slot. Each member still has to fit a single admitted chunk.
pub const RECURRENT_ROWS = @import("../../../sdk/util/state_rows.zig").MAX_ROWS;
const RECURRENT_TOKENS = @import("../generate.zig").WIDE_PREFILL_CHUNK;
const AUDIO_MAX_TAIL: usize = 4096;

pub const Fact = struct {
    model: usize,
    eligible: bool,
    tail: usize = 0,
    recurrent: bool = false,

    pub fn fits(f: Fact, rows: usize, tokens: usize) bool {
        if (f.recurrent) return rows < RECURRENT_ROWS and tokens + f.tail <= RECURRENT_TOKENS;
        return rows < MAX_BATCH_ROWS and (rows < GROUP_MIN_ROWS or tokens + f.tail <= GROUP_MAX_TOKENS);
    }
};

/// Recurrent audio plugins splice each slot's own media in the group. The trunk path takes text only.
pub fn factOf(slot: *Slot, no_batched_decode: bool) Fact {
    const xfm = slot.model.transformer orelse return .{ .model = 0, .eligible = false };
    const tail = slotUncachedTail(slot);
    const plugin = pluginBatchesPrefill(xfm);
    const recurrent = plugin and xfm.config.plugin.?.parsed.caps.merged_state;
    const audio = recurrent and xfm.config.plugin.?.parsed.caps.audio and slot.vision_embeddings != null;
    // Pieces decoded together must keep the file's solo prefill reductions.
    const eligible = !no_batched_decode and !slot.preserve_prefill_width and (intree.inner(xfm) != null or plugin) and !slot.warm and
        (audio or (slot.vision_embeddings == null and slot.media.len == 0)) and slot.mrope_pos == null and
        !slot.prompt_logprobs and slot.speech == null and slot.dflash == null and
        !(slot.enable_drafter and slot.drafter != null) and tail <= (if (audio) AUDIO_MAX_TAIL else GROUP_MAX_TAIL);
    return .{ .model = @intFromPtr(slot.model), .eligible = eligible, .tail = tail, .recurrent = recurrent };
}

/// Whether `xfm` serves several slots' prompt spans as one forward: a plugin that declares it
/// (`Caps.batches_prefill`) and provides the call (`ModelTable.forward_group`).
fn pluginBatchesPrefill(xfm: *Transformer) bool {
    const pb = xfm.config.plugin orelse return false;
    if (!pb.parsed.caps.batches_prefill) return false;
    // A distributed peer's forwards go through the dist paths, never the group call.
    if (xfm.plugin) |b| if (b.dist_peer != null) return false;
    // A folds_prompt_tail plugin forwards the last chunk and final span in one call, which
    // the joint row spans cannot represent (Row.take would reject the merged span).
    if (xfm.foldsPromptTail()) return false;
    return pb.table.forwardGroupOf() != null;
}

/// Which machinery a joint forward uses for `xfm`: the plugin's `forward_group`, the in-tree
/// trunk's rows forward, or neither (the group must not have formed). Factored out so the
/// dispatch itself is unit-testable — an adapted built-in binding (qwen4_exp's shape: plugin
/// config set, no group hook) must land on trunk, never on the plugin path.
const GroupKind = enum { plugin, trunk, unsupported };

fn groupKind(xfm: *Transformer) GroupKind {
    if (pluginBatchesPrefill(xfm)) return .plugin;
    if (intree.inner(xfm) != null) return .trunk;
    return .unsupported;
}

/// Keep the first eligible model's group in front and both partitions in arrival order.
/// A lone eligible slot can still pick up new arrivals.
pub fn groupOrder(facts: []const Fact, order: []usize) usize {
    for (order[0..facts.len], 0..) |*o, i| o.* = i;
    const lead = for (facts) |f| {
        if (f.eligible) break f.model;
    } else return 0;
    var n: usize = 0;
    var tokens: usize = 0;
    for (facts, 0..) |f, i| if (f.eligible and f.model == lead and f.fits(n, tokens)) {
        order[n] = i;
        n += 1;
        tokens += f.tail;
    };
    var k = n;
    for (facts, 0..) |_, i| if (std.mem.indexOfScalar(usize, order[0..n], i) == null) {
        order[k] = i;
        k += 1;
    };
    return n;
}

const Span = struct {
    len: usize = 0,
    logits: mlx.mlx_array = .{ .ctx = null },
    last: mlx.mlx_array = .{ .ctx = null },
    all: mlx.mlx_array = .{ .ctx = null },

    fn deinit(s: *Span) void {
        inline for (.{ s.logits, s.last, s.all }) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        s.* = .{};
    }
};

/// One slot's prompt in the group: what it asked for and, after the joint forwards, what they produced.
pub const Row = struct {
    ctx: *ForwardCtx,
    allocator: std.mem.Allocator,
    chunk: []const i32,
    tail: []const i32,
    cp_pos: ?usize,
    spans: [2]Span = .{ .{}, .{} },
    n_spans: usize = 0,
    next: usize = 0,
    checkpoint: ?checkpoint.SSMCheckpoint = null,

    /// The forward `forwardWith` was asked for, read from the joint forward's rows.
    pub fn take(row: *Row, ctx: *ForwardCtx, token_ids: mlx.mlx_array) !mlx.mlx_array {
        if (row.next >= row.n_spans) return error.PrefilledSpanMismatch;
        const span = &row.spans[row.next];
        if (@as(usize, @intCast(mlx.getShape(token_ids)[1])) != span.len) return error.PrefilledSpanMismatch;
        row.next += 1;
        if (row.next == row.n_spans) ctx.prefilled = null;
        if (ctx.capture_hidden) |t| _ = mlx.mlx_array_set(t, span.last);
        if (ctx.capture_hidden_all) |t| _ = mlx.mlx_array_set(t, span.all);
        var out = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&out, span.logits));
        return out;
    }

    /// The checkpoint taken between the joint forwards, if it is the one asked for.
    pub fn takeCheckpoint(row: *Row, pos: usize) ?checkpoint.SSMCheckpoint {
        const cp = row.checkpoint orelse return null;
        if (cp.pos != pos) return null;
        row.checkpoint = null;
        return cp;
    }

    fn deinit(row: *Row) void {
        for (&row.spans) |*s| s.deinit();
        if (row.checkpoint) |*cp| cp.deinit(row.allocator);
        row.checkpoint = null;
    }
};

/// The group the scheduler is prefilling now (inference thread only).
pub var active: ?*Group = null;

/// The group `slot` prefills in, if any.
pub fn forSlot(slot: *Slot) ?*Group {
    const g = active orelse return null;
    return if (g.member(slot)) g else null;
}

pub const Group = struct {
    members: []const *Slot,
    /// Prefills the slots after the one arriving (the scheduler's chain).
    rest: *const fn (*anyopaque) void,
    rest_ctx: *anyopaque,
    xfm: *Transformer = undefined,
    rows: [MAX_BATCH_ROWS]Row = undefined,
    n: usize = 0,
    done: bool = false,
    failed: ?anyerror = null,

    pub fn member(g: *const Group, slot: *Slot) bool {
        return std.mem.indexOfScalar(*Slot, g.members, slot) != null;
    }

    /// A prefill whose chunk loop is one chunk (`chunk`, may be empty) and its tail: the remaining slots prefill now,
    /// then `ctx.prefilled` holds this row's forwards (unless it ended up alone).
    pub fn arrive(g: *Group, xfm: *Transformer, allocator: std.mem.Allocator, ctx: *ForwardCtx, chunk: []const i32, tail: []const i32, cp_pos: ?usize) !void {
        if (g.done or g.n == MAX_BATCH_ROWS) return;
        g.xfm = xfm;
        const row = &g.rows[g.n];
        row.* = .{ .ctx = ctx, .allocator = allocator, .chunk = chunk, .tail = tail, .cp_pos = cp_pos };
        g.n += 1;
        g.rest(g.rest_ctx);
        if (!g.done) g.flush();
        if (g.failed) |e| return e;
        if (row.n_spans > 0) ctx.prefilled = row;
    }

    fn flush(g: *Group) void {
        g.done = true;
        if (g.n < 2) return;
        g.joint() catch |e| {
            g.failed = e;
            for (g.rows[0..g.n]) |*row| row.deinit();
        };
    }

    fn joint(g: *Group) !void {
        if (groupKind(g.xfm) == .unsupported) return error.PrefillRowsUnsupported;
        for (g.rows[0..g.n]) |*row| try g.xfm.ssmGroupRelease(row.ctx);
        const chunk_tokens = try g.forwardSpans(.chunk);
        // Materialize every row's chunk KV + SSM state in one sync before snapshots and tails.
        if (chunk_tokens > 0) {
            const vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(vec);
            for (g.rows[0..g.n]) |*row| {
                for (row.ctx.cache.entries) |*entry| {
                    if (!entry.initialized) continue;
                    _ = mlx.mlx_vector_array_append_value(vec, entry.keys);
                    _ = mlx.mlx_vector_array_append_value(vec, entry.values);
                }
                if (row.cp_pos != null) if (row.ctx.ssm_entries) |entries| for (entries) |*e| {
                    if (e.conv_state.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, e.conv_state);
                    if (e.ssm_state.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, e.ssm_state);
                };
            }
            try mlx.check(mlx.mlx_eval(vec));
        }
        for (g.rows[0..g.n]) |*row| if (row.cp_pos) |pos| if (row.ctx.ssm_entries) |entries| {
            row.checkpoint = try checkpoint.captureSsmCheckpoint(row.allocator, entries, pos, g.xfm.s);
        };
        const tail_tokens = try g.forwardSpans(.tail);
        if (tail_tokens > 0) {
            // Materialize all rows' final logits and outputs together so unwinding slots do not sync serially.
            const tvec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(tvec);
            for (g.rows[0..g.n]) |*row| {
                if (row.n_spans == 0) continue;
                const sp = &row.spans[row.n_spans - 1];
                if (sp.logits.ctx != null) _ = mlx.mlx_vector_array_append_value(tvec, sp.logits);
                if (sp.last.ctx != null) _ = mlx.mlx_vector_array_append_value(tvec, sp.last);
                if (sp.all.ctx != null) _ = mlx.mlx_vector_array_append_value(tvec, sp.all);
            }
            try mlx.check(mlx.mlx_eval(tvec));
        }
        const Once = struct {
            var logged = false;
        };
        const level_info = !Once.logged;
        Once.logged = true;
        if (level_info) log.info("[batched-prefill] engaged (rows={d} tokens={d})\n", .{ g.n, chunk_tokens + tail_tokens }) else log.debug("[batched-prefill] engaged (rows={d} tokens={d})\n", .{ g.n, chunk_tokens + tail_tokens });
    }

    /// One joint forward over every row's chunk (or tail) span; returns the tokens it forwarded.
    fn forwardSpans(g: *Group, which: enum { chunk, tail }) !usize {
        var tokens: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
        var ctxs: [MAX_BATCH_ROWS]*ForwardCtx = undefined;
        var spans: [MAX_BATCH_ROWS]*Span = undefined;
        var m: usize = 0;
        var total: usize = 0;
        defer for (tokens[0..m], ctxs[0..m]) |a, ctx| {
            _ = mlx.mlx_array_free(a);
            ctx.capture_hidden = null;
            ctx.capture_hidden_all = null;
        };
        for (g.rows[0..g.n]) |*row| {
            const ids = if (which == .chunk) row.chunk else row.tail;
            if (ids.len == 0) continue;
            const span = &row.spans[row.n_spans];
            span.* = .{ .len = ids.len, .last = mlx.mlx_array_new(), .all = mlx.mlx_array_new() };
            row.n_spans += 1;
            tokens[m] = mlx.mlx_array_new_data(@ptrCast(ids.ptr), &[_]c_int{ 1, @intCast(ids.len) }, 2, .int32);
            ctxs[m] = row.ctx;
            spans[m] = span;
            row.ctx.capture_hidden = &span.last;
            row.ctx.capture_hidden_all = &span.all;
            m += 1;
            total += ids.len;
        }
        if (m == 0) return 0;
        var out: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
        switch (groupKind(g.xfm)) {
            .plugin => {
                const cfg = &g.xfm.config;
                if (which == .tail) for (g.rows[0..g.n]) |*row| {
                    if (row.ctx.vision_embeddings != null) row.ctx.vision_splice_offset += @import("../generate.zig").countSpliceRows(
                        row.chunk,
                        cfg.image_token_id,
                        cfg.audio_token_id,
                        cfg.video_token_id,
                    );
                };
                // Draft history consumes the hidden rows. A chunk's vocabulary projection would be discarded.
                var skip: [MAX_BATCH_ROWS]bool = undefined;
                for (ctxs[0..m], 0..) |ctx, i| {
                    skip[i] = ctx.skip_lm_head;
                    if (which == .chunk) ctx.skip_lm_head = true;
                }
                defer for (ctxs[0..m], 0..) |ctx, i| {
                    ctx.skip_lm_head = skip[i];
                };
                try plugin_driver.forwardPrefillGroup(g.xfm, ctxs[0..m], tokens[0..m], out[0..m]);
            },
            .trunk => {
                const t = intree.inner(g.xfm) orelse return error.PrefillRowsUnsupported;
                try modules.call("qwen4_prefill_rows", .{ t, tokens[0..m], ctxs[0..m], out[0..m] });
            },
            .unsupported => return error.PrefillRowsUnsupported,
        }
        for (spans[0..m], out[0..m]) |span, logits| span.logits = logits;
        return total;
    }

    pub fn deinit(g: *Group) void {
        for (g.rows[0..g.n]) |*row| row.deinit();
    }
};

// ── tests ──

const testing = std.testing;

test "recurrent prefill: pluginBatchesPrefill: cap and hook together, neither alone (the qwen4_exp routing regression)" {
    const dummy = struct {
        fn group(_: *anyopaque, _: [*]const abi.Forward, _: [*]abi.ForwardOut, _: u32) callconv(.c) abi.Verdict {
            return abi.Verdict.refuse(.unsupported, "unused");
        }
    };
    var xfm: Transformer = undefined;
    xfm.plugin = null;
    var with_group: abi.ModelTable = undefined;
    with_group.size = @sizeOf(abi.ModelTable);
    with_group.name = abi.Str.of("toy");
    with_group.forward_group = &dummy.group;
    var without_group: abi.ModelTable = undefined;
    without_group.size = @sizeOf(abi.ModelTable);
    without_group.name = abi.Str.of("toy");
    without_group.forward_group = null;
    var binding: plugin_config.Binding = .{ .table = &with_group, .parsed = .{} };
    xfm.config = .{ .plugin = &binding };
    // Hook without the cap: no.
    try testing.expect(!pluginBatchesPrefill(&xfm));
    binding.parsed.caps.batches_prefill = true;
    try testing.expect(pluginBatchesPrefill(&xfm));
    var lm: @import("../../../host/registry/registry.zig").LoadedModel = undefined;
    lm.transformer = &xfm;
    var clip: Slot = undefined;
    clip.model = &lm;
    clip.full_prompt = &.{};
    clip.skip_prefix_cache = true;
    clip.vision_embeddings = .{};
    clip.media = &.{};
    clip.mrope_pos = null;
    clip.prompt_logprobs = false;
    clip.speech = null;
    clip.dflash = null;
    clip.enable_drafter = false;
    clip.warm = false;
    clip.preserve_prefill_width = false;
    try testing.expect(!factOf(&clip, false).eligible);
    binding.parsed.caps.audio = true;
    binding.parsed.caps.merged_state = true;
    var prompt: [426]u32 = undefined;
    clip.full_prompt = &prompt;
    const fact = factOf(&clip, false);
    try testing.expect(fact.eligible);
    var order: [33]usize = undefined;
    const clips: [33]Fact = @splat(fact);
    try testing.expectEqual(32, groupOrder(&clips, &order));
    clip.preserve_prefill_width = true;
    try testing.expect(!factOf(&clip, false).eligible);
    clip.preserve_prefill_width = false;
    try testing.expect(!factOf(&clip, true).eligible);
    clip.mrope_pos = &.{};
    try testing.expect(!factOf(&clip, false).eligible);
    // Cap without the hook (an adapted built-in table, qwen4_exp's shape): no — its rows must
    // take the in-tree trunk path in forwardSpans, never forwardPrefillGroup.
    binding.table = &without_group;
    try testing.expect(!pluginBatchesPrefill(&xfm));
    binding.table = &with_group;
    // folds_prompt_tail never groups when the device can fold (servedCaps needs the bound
    // plugin set; foldsPromptTail also gates on NAX verify availability, so pin the wiring
    // conditionally rather than assuming this host folds).
    var bound2: plugin_driver.Bound = undefined;
    bound2.table = &with_group;
    bound2.dist_peer = null;
    xfm.plugin = &bound2;
    try testing.expectEqual(!xfm.foldsPromptTail(), pluginBatchesPrefill(&xfm));
    binding.parsed.caps.folds_prompt_tail = true;
    try testing.expectEqual(!xfm.foldsPromptTail(), pluginBatchesPrefill(&xfm));
    binding.parsed.caps.folds_prompt_tail = false;
    binding.parsed.caps.batches_prefill = false;
    try testing.expect(!pluginBatchesPrefill(&xfm));
}

test "groupKind: an adapted binding without the hook is never dispatched to the plugin path" {
    const dummy = struct {
        fn group(_: *anyopaque, _: [*]const abi.Forward, _: [*]abi.ForwardOut, _: u32) callconv(.c) abi.Verdict {
            return abi.Verdict.refuse(.unsupported, "unused");
        }
    };
    var xfm: Transformer = undefined;
    xfm.plugin = null;
    var with_group: abi.ModelTable = undefined;
    with_group.size = @sizeOf(abi.ModelTable);
    with_group.name = abi.Str.of("toy");
    with_group.forward_group = &dummy.group;
    var without_group: abi.ModelTable = undefined;
    without_group.size = @sizeOf(abi.ModelTable);
    without_group.name = abi.Str.of("toy");
    without_group.forward_group = null;
    var binding: plugin_config.Binding = .{ .table = &without_group, .parsed = .{} };
    xfm.config = .{ .plugin = &binding };
    // qwen4_exp's shape on a transformer with no in-tree trunk wired in this fixture:
    // dispatch must not choose the plugin path (and with no trunk it is unsupported, loudly).
    try testing.expectEqual(GroupKind.unsupported, groupKind(&xfm));
    try testing.expect(!pluginBatchesPrefill(&xfm));
    binding.table = &with_group;
    binding.parsed.caps.batches_prefill = true;
    try testing.expectEqual(GroupKind.plugin, groupKind(&xfm));
    // A distributed peer never groups, hook and cap notwithstanding.
    var bound: plugin_driver.Bound = undefined;
    bound.table = &with_group;
    bound.dist_peer = @ptrFromInt(16);
    xfm.plugin = &bound;
    try testing.expectEqual(GroupKind.unsupported, groupKind(&xfm));
    try testing.expect(!pluginBatchesPrefill(&xfm));
}

test "groupOrder: the first eligible slot's model leads, others keep their order, a lone eligible slot leads alone" {
    var order: [6]usize = undefined;
    const mixed = [_]Fact{
        .{ .model = 1, .eligible = false },
        .{ .model = 2, .eligible = true },
        .{ .model = 3, .eligible = true },
        .{ .model = 2, .eligible = true },
        .{ .model = 2, .eligible = false },
        .{ .model = 2, .eligible = true },
    };
    try testing.expectEqual(@as(usize, 3), groupOrder(&mixed, &order));
    try testing.expectEqualSlices(usize, &.{ 1, 3, 5, 0, 2, 4 }, &order);
    const lone = [_]Fact{ .{ .model = 1, .eligible = true }, .{ .model = 2, .eligible = true }, .{ .model = 3, .eligible = false } };
    try testing.expectEqual(@as(usize, 1), groupOrder(&lone, order[0..3]));
    try testing.expectEqualSlices(usize, &.{ 0, 1, 2 }, order[0..3]);
    const late = [_]Fact{ .{ .model = 1, .eligible = false }, .{ .model = 2, .eligible = true } };
    try testing.expectEqual(@as(usize, 1), groupOrder(&late, order[0..2]));
    try testing.expectEqualSlices(usize, &.{ 1, 0 }, order[0..2]);
    const none = [_]Fact{.{ .model = 1, .eligible = false }};
    try testing.expectEqual(@as(usize, 0), groupOrder(&none, order[0..1]));
    var many: [MAX_BATCH_ROWS + 2]Fact = @splat(.{ .model = 7, .eligible = true });
    var wide: [MAX_BATCH_ROWS + 2]usize = undefined;
    try testing.expectEqual(@as(usize, MAX_BATCH_ROWS), groupOrder(&many, &wide));
    for (wide, 0..) |o, i| try testing.expectEqual(i, o);
    many[0].eligible = false;
    try testing.expectEqual(@as(usize, MAX_BATCH_ROWS), groupOrder(&many, &wide));
    try testing.expectEqual(@as(usize, 0), wide[MAX_BATCH_ROWS]);

    // Total token budget bounds long-tail groups while letting up to MAX_BATCH_ROWS short suffixes join.
    var long_tails: [8]Fact = @splat(.{ .model = 9, .eligible = true, .tail = GROUP_MAX_TAIL });
    var long_ord: [8]usize = undefined;
    try testing.expectEqual(@as(usize, GROUP_MAX_TOKENS / GROUP_MAX_TAIL), groupOrder(&long_tails, &long_ord));
    var short_tails: [MAX_BATCH_ROWS]Fact = @splat(.{ .model = 9, .eligible = true, .tail = 64 });
    var short_ord: [MAX_BATCH_ROWS]usize = undefined;
    try testing.expectEqual(@as(usize, MAX_BATCH_ROWS), groupOrder(&short_tails, &short_ord));
}

test "Row.take: spans in order, captures filled, a wrong width refused, the ctx released after the last" {
    var ctx: ForwardCtx = .{ .cache = undefined, .moe_seq_offset = undefined, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    var row: Row = .{ .ctx = &ctx, .allocator = testing.allocator, .chunk = &.{}, .tail = &.{}, .cp_pos = null };
    defer row.deinit();
    const vals = [_]f32{ 1, 2, 3 };
    for (&row.spans, [_]usize{ 5, 2 }) |*span, len| {
        span.* = .{
            .len = len,
            .logits = mlx.mlx_array_new_data(@ptrCast(&vals), &[_]c_int{ 1, 1, 3 }, 3, .float32),
            .last = mlx.mlx_array_new_data(@ptrCast(&vals), &[_]c_int{ 1, 1, 3 }, 3, .float32),
            .all = mlx.mlx_array_new_data(@ptrCast(&vals), &[_]c_int{ 1, 1, 3 }, 3, .float32),
        };
    }
    row.n_spans = 2;
    ctx.prefilled = &row;
    var ids5: [5]i32 = @splat(1);
    const a5 = mlx.mlx_array_new_data(@ptrCast(&ids5), &[_]c_int{ 1, 5 }, 2, .int32);
    defer _ = mlx.mlx_array_free(a5);
    const a2 = mlx.mlx_array_new_data(@ptrCast(&ids5), &[_]c_int{ 1, 2 }, 2, .int32);
    defer _ = mlx.mlx_array_free(a2);
    try testing.expectError(error.PrefilledSpanMismatch, row.take(&ctx, a2));
    var all = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(all);
    ctx.capture_hidden_all = &all;
    const l0 = try row.take(&ctx, a5);
    _ = mlx.mlx_array_free(l0);
    try testing.expect(all.ctx != null and mlx.mlx_array_size(all) == 3);
    try testing.expect(ctx.prefilled != null);
    ctx.capture_hidden_all = null;
    const l1 = try row.take(&ctx, a2);
    _ = mlx.mlx_array_free(l1);
    try testing.expect(ctx.prefilled == null);
    try testing.expectError(error.PrefilledSpanMismatch, row.take(&ctx, a2));
}
