//! Greedy tensor rounds. Only the next header tells the worker how many verify rows survived.
const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const Graph = ops.Graph;
const Array = mlx.mlx_array;
const host = @import("../../sdk/bases/kda_hybrid/host.zig");
const trunk = @import("../../sdk/bases/kda_hybrid/trunk.zig");
const slots = @import("../../sdk/bases/kda_hybrid/slots.zig");
const kv = @import("../../sdk/kv/cache_ops.zig");
const Cache = kv.For(kv.Entry);
const head = @import("head.zig");
const pair = @import("pair.zig");
const fwd = @import("table_forward.zig");
const alloc = std.heap.c_allocator;
const State = @import("../../sdk/bases/kda_hybrid/pair_state.zig").State;
const max_rows = @import("../../sdk/bases/kda_hybrid/pair_state.zig").max_rows;

pub fn decide(pos: u32, token: u32, local: []const u32, remote: []const u32, picks: []const u32, stops: []const u32) !abi.Round {
    if (!std.mem.eql(u32, local, remote)) return error.GlmPairIdMismatch;
    var r: abi.Round = .{ .n = 1, .rows = @intCast(picks.len) };
    r.tokens[0] = token;
    for (picks) |best| {
        r.next_token = best;
        if (r.n == r.rows or best != local[r.n - 1] or std.mem.indexOfScalar(u32, stops, best) != null) break;
        r.tokens[r.n] = best;
        r.n += 1;
    }
    r.accepted = r.n - 1;
    r.position = pos + r.n;
    return r;
}

fn append(g: *Graph, m: *trunk.Model, ids: Array, hidden: Array, draft: bool) !Array {
    const h = &m.mtp.?;
    var slot: Cache.Slot = .{ .kv = &m.pair_state.history.? };
    const pos: u32 = @intCast(slot.kv.seqLen(0));
    const sl: slots.Slots = .{ .ops = &Cache.ops, .caches = &.{slot.handle()}, .positions = &.{pos} };
    if (draft) return g.adopt(try head.block(m, h, sl, ids, hidden));
    const x = try g.adopt(try head.project(m, h, ids, hidden));
    const input = try g.adopt(try m.rmsNorm(x, h.input_norm));
    return g.adopt(try fwd.history(m, sl, input, &h.dsa));
}

pub fn prefill(g: *Graph, m: *trunk.Model, pos: u32, ids: Array, h: Array) !void {
    const state = &m.pair_state;
    if (pos == 0) state.history = try @import("../../sdk/kv/cache.zig").KVCache.init(alloc, 1);
    const n = mlx.getShape(ids)[1];
    const cache = if (state.history) |*v| v else return error.GlmPairHistory;
    if (cache.seqLen(0) != pos -| 1 or (pos > 0 and state.hidden.ctx == null)) return error.GlmPairHistory;
    if (pos > 0 or n > 1) {
        const prev = if (n == 1) state.hidden else blk: {
            const prefix = try g.sliceAxis(h, 1, 0, n - 1);
            break :blk if (pos == 0) prefix else try g.concat(&.{ state.hidden, prefix }, 1);
        };
        const shifted = if (pos == 0) try g.sliceAxis(ids, 1, 1, n) else ids;
        try ops.asyncMany(&.{try append(g, m, shifted, prev, false)});
    }
    state.clearInputs();
    state.hidden = g.escape(try g.sliceAxis(h, 1, n - 1, n));
}

// A copy has no head entries. A layer-45 chain has one valid entry (t1) and speculative ones.
// The next header tells both ranks which shifted (token, trunk hidden) pairs to append.
fn source(g: *Graph, m: *trunk.Model, pos: u32) !?Array {
    const state = &m.pair_state;
    const cache = if (state.history) |*v| v else return null;
    if (state.hidden.ctx == null or pos == 0) return null;
    if (state.ids.ctx == null) return if (cache.seqLen(0) == pos - 1) state.hidden else null;
    const first: c_int = @intFromBool(!state.copied);
    const start = if (state.copied) state.base - 1 else state.base;
    if (pos <= state.base or cache.seqLen(0) < start) return null;
    const keep: c_int = @intCast(pos - state.base);
    const count = keep - first;
    if (count >= mlx.getShape(state.hidden)[1]) return null;
    try cache.truncate(start, m.s);
    if (count > 0) {
        const updated = try append(g, m, try g.sliceAxis(state.ids, 1, first, keep), try g.sliceAxis(state.hidden, 1, 0, count), false);
        if (state.copied) try ops.asyncMany(&.{updated});
    }
    if (cache.seqLen(0) != pos - 1) return error.GlmPairHistory;
    return try g.sliceAxis(state.hidden, 1, count, count + 1);
}

const Ready = struct { hidden: Array, id: ?Array };

// Both ranks know the raw picks. If rank zero suppressed one, rebuild only that shifted entry.
fn resumeAhead(g: *Graph, state: *State, pos: u32, token: u32) !Ready {
    const cache = if (state.history) |*v| v else return error.GlmPairHistory;
    const keep = pos -| state.base;
    if (keep == 0 or keep > mlx.getShape(state.ahead)[1] or cache.seqLen(0) < pos) return error.GlmPairHistory;
    const end: c_int = @intCast(keep);
    const hit = state.picks[keep - 1] == token;
    try cache.truncate(pos - @as(u32, @intFromBool(!hit)), g.s);
    return .{
        .hidden = try g.sliceAxis(if (hit) state.ahead_hidden else state.hidden, 1, end - 1, end),
        .id = if (hit) try g.sliceAxis(state.ahead, 1, end - 1, end) else null,
    };
}

var draft4_logged = false;

fn draftLogits(g: *Graph, m: *const trunk.Model, h: Array) !Array {
    if (!m.pair_options.draft4) return pair.head(g, m, h);
    const rows = mlx.getShape(h)[1];
    const local = try draftLocal(g, m, h);
    if (!draft4_logged) {
        draft4_logged = true;
        @import("../../sdk/util/log.zig").info("[glm5-mtp] rank={d} draft4 engaged\n", .{m.dist.?.rank});
    }
    return pair.gatherHead(g, m, rows, local);
}

pub const draft_source = @import("../../mlx/kernels.zig").source("plugins/glm5_next/kernels/draft4.metal");
pub const draft_header = @import("../../mlx/kernels.zig").source("kernels/kda/qmv_header.metal");
pub const draft_inputs: []const [*:0]const u8 = &.{ "x", "w", "scales", "biases" };
var draft_kernel: ?mlx.mlx_fast_metal_kernel = null;
var draft_launchable: [3]?bool = @splat(null);
var draft_launches: usize = 0;

pub fn draftLocal(g: *Graph, m: *const trunk.Model, h: Array) !Array {
    const w = &m.draft_head;
    if (w.w.ctx == null or w.bits != 4) return error.NoMtpHead;
    const sh = mlx.getShape(h);
    if (sh.len != 3 or sh[0] != 1 or sh[1] < 1 or sh[1] > max_rows) return error.GlmPairRows;
    const rows = sh[1];
    if (rows == 1) return g.qmm(h, w.w, w.s, w.b, @intCast(w.group_size), 4);
    const k = sh[2];
    const n = mlx.getShape(w.w)[0];
    const tile = @min(rows, 4);
    const ok = &draft_launchable[@intCast(tile - 2)];
    // At two rows MLX can switch from qmv_fast to qmv_wide, changing the draft winner.
    if (ok.* != false and mlx.streamIsGpu(g.s) and @rem(k, 512) == 0 and @rem(n, 8) == 0 and
        w.group_size == 64 and mlx.mlx_array_dtype(h) == .bfloat16)
    fast: {
        const metal = @import("../../sdk/quant/fp8_block128.zig");
        const kernel = try metal.kernel(&draft_kernel, "glm5_draft4", draft_inputs, "out", draft_source, draft_header);
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, @divExact(n, 4), @divTrunc(rows + 3, 4)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 2, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "R", tile));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{ rows, n }, 2, .bfloat16));
        const x = try g.reshape(h, &.{ rows, k });
        const y = try g.adopt(try metal.applyKernel(kernel, cfg, &.{ x, w.w, w.s, w.b }, g.s));
        // M1/M2 cap threadgroups by register use. Check each specialization once.
        if (ok.* == null) {
            if (@import("../../mlx/device.zig").deviceGeneration().gen < 15) {
                mlx.check(mlx.mlx_array_eval(y)) catch |err| {
                    if (err != error.MlxError or !mlx.takeErrorIf("Thread group size")) return err;
                    ok.* = false;
                    break :fast;
                };
            }
            ok.* = true;
        }
        if (@import("builtin").is_test) draft_launches += 1;
        return g.reshape(y, &.{ 1, rows, n });
    }
    var parts: [max_rows]Array = undefined;
    const span = parts[0..@intCast(rows)];
    for (span, 0..) |*part, i| {
        const r: c_int = @intCast(i);
        part.* = try g.qmm(try g.sliceAxis(h, 1, r, r + 1), w.w, w.s, w.b, @intCast(w.group_size), 4);
    }
    return g.concat(span, 1);
}

fn draftIds(g: *Graph, m: *const trunk.Model, h: Array) !Array {
    const best = try g.argmax(try draftLogits(g, m, h), -1, true);
    return g.astype(if (mlx.getShape(h)[1] == 1) best else try g.reshape(best, &.{ 1, -1 }), .int32);
}

var ahead_logged = false;
var reuse_logged = false;

fn queueAhead(g: *Graph, m: *trunk.Model, pos: u32, raw: Array, h: Array) !void {
    const state = &m.pair_state;
    try state.history.?.truncate(pos, m.s);
    m.pair_options.verifying = true;
    defer m.pair_options.verifying = false;
    const shifted = try g.astype(try g.reshape(raw, &.{ 1, -1 }), .int32);
    const hidden = try append(g, m, shifted, h, true);
    const drafts = try draftIds(g, m, hidden);
    try ops.asyncMany(&.{drafts});
    state.ahead = g.escape(drafts);
    state.ahead_hidden = g.escape(hidden);
    if (!ahead_logged) {
        ahead_logged = true;
        @import("../../sdk/util/log.zig").info("[glm5-mtp] rank={d} draft_ahead engaged\n", .{m.dist.?.rank});
    }
}

fn active(mp: *anyopaque) callconv(.c) bool {
    const m = host.of(mp);
    return m.dist != null and m.mtp_ready and m.pair_options.mtp_depth > 0;
}

fn step(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    if (!active(mp) or f.mode != .verify or f.tokens.len != 1 or f.caches.len != 1 or f.positions.len != 1)
        return .named(.failed, "GlmPairRound");
    out.round = run(host.of(mp), f) catch |err| return .named(.failed, @errorName(err));
    return .ok;
}

pub const hooks: abi.NativeDrafter = .{ .step = &step, .active = &active };

pub fn verify(g: *Graph, m: *trunk.Model, sl: slots.Slots, ids: Array) !struct { Array, Array } {
    const rows: u32 = @intCast(mlx.getShape(ids)[1]);
    if (rows == 0 or rows > max_rows) return error.GlmPairRows;
    if (rows > 1) try m.pair_state.begin(m.layers.len, sl.positions[0], rows);
    m.pair_options.verifying = true;
    defer m.pair_options.verifying = false;
    const h = try g.adopt(try fwd.hidden(m, &.{ .slots = sl }, ids));
    return .{ h, try pair.head(g, m, h) };
}

fn replayIds(buf: []u8, rank: u32, ids: []const u32, picks: []const u32) ?[]const u8 {
    if (rank != 0 or !std.mem.eql(u8, @import("../../env.zig").span(.STEP_TRACE) orelse "", "ids")) return null;
    var w = std.Io.Writer.fixed(buf);
    std.json.Stringify.value(.{ .input = ids, .picks = picks }, .{}, &w) catch return null;
    return w.buffered();
}

fn run(m: *trunk.Model, f: *const abi.Forward) !abi.Round {
    const trace = @import("../../env.zig").on(.STEP_TRACE);
    const clock = if (trace) @import("../../sdk/util/io_util.zig").Stopwatch.init(std.Io.Threaded.global_single_threaded.io()) else undefined;
    var g = Graph.init(alloc, m.s);
    defer g.deinit();
    const sl: slots.Slots = .{ .ops = f.cache_ops orelse return error.GlmPairCache, .caches = f.caches.slice(), .positions = f.positions.slice() };
    const state = &m.pair_state;
    const pos = sl.positions[0];
    try state.settle(sl);
    const copy = f.draft_ids.slice();
    const copied = copy.len != 0;
    if (copied and (!m.pair_options.copy_enabled or copy.len >= max_rows or copy.len != f.accept_cap or f.rows != 1 + copy.len))
        return error.GlmPairRows;
    const depth: u8 = if (copied) @intCast(copy.len) else @min(f.accept_cap, m.pair_options.mtp_depth);
    const need_history = depth > 0 or state.copied;
    const ready = if (need_history and state.ahead.ctx != null and pos <= state.ahead_through)
        try resumeAhead(&g, state, pos, f.tokens.slice()[0])
    else
        null;
    const first = if (ready) |r| r.hidden else if (need_history) try source(&g, m, pos) else null;
    const predicted = if (ready) |r| r.id else null;
    if (m.pair_options.copy_enabled and need_history and first == null) return error.GlmPairHistory;
    const d = if (first != null) depth else 0;
    if (d != 0 and state.ids.ctx == null)
        @import("../../sdk/util/log.zig").info("[glm5-mtp] rank={d} engaged depth={d} pos={d} copied={d}\n", .{ m.dist.?.rank, m.pair_options.mtp_depth, pos, copy.len });
    const ahead = d != 0 and m.pair_options.draft_ahead;
    var draft_steps: u32 = 0;
    const ids = if (copied) blk: {
        if (ahead and predicted == null) {
            const anchor = try g.adopt(try host.hostIds(f.tokens.slice()));
            _ = try append(&g, m, anchor, first.?, false);
        }
        var tokens: [max_rows]u32 = undefined;
        tokens[0] = f.tokens.slice()[0];
        @memcpy(tokens[1 .. d + 1], copy);
        break :blk try g.adopt(try host.hostIds(tokens[0 .. d + 1]));
    } else blk: {
        var inputs: [1 + @import("../../sdk/bases/kda_hybrid/pair_prefill.zig").Options.max_depth]Array = undefined;
        inputs[0] = try g.adopt(try host.hostIds(f.tokens.slice()));
        if (first) |prev| {
            var h = prev;
            for (0..d) |i| {
                if (i == 0 and predicted != null) {
                    if (!reuse_logged) {
                        reuse_logged = true;
                        @import("../../sdk/util/log.zig").info("[glm5-mtp] rank={d} draft_ahead reused\n", .{m.dist.?.rank});
                    }
                    inputs[1] = predicted.?;
                    continue;
                }
                h = try append(&g, m, inputs[i], h, true);
                inputs[i + 1] = try draftIds(&g, m, h);
                draft_steps += 1;
            }
        }
        break :blk if (d == 0) inputs[0] else try g.concat(inputs[0 .. d + 1], 1);
    };
    const h, const logits = try verify(&g, m, sl, ids);
    const saved = if (copied and !ahead) try g.concat(&.{ first.?, h }, 1) else h;
    state.clearInputs();
    if (d != 0) {
        state.hidden = g.escape(saved);
        state.ids = g.escape(ids);
        state.copied = copied and !ahead;
    }
    // Both ranks check raw argmaxes. Rank zero alone owns the request's reserved-token mask.
    const raw = try g.argmax(logits, -1, false);
    const votes = try g.concat(&.{ try g.astype(try g.reshape(ids, &.{-1}), .uint32), raw }, 0);
    const both = try pair.collective(&g, &m.dist.?, votes, true);
    const masked = if (f.suppress_mask.ctx != null)
        try g.argmax(try g.where(.{ .ctx = f.suppress_mask.ctx }, try g.scalar(-std.math.inf(f32), .float32), logits), -1, false)
    else
        raw;
    // Submit before timing the final wait. Earlier collectives can already be in flight.
    if (trace or ahead) try ops.asyncMany(&.{ both, masked });
    if (ahead) try queueAhead(&g, m, pos, raw, h);
    const built = if (trace) clock.read() else 0;
    try ops.evalMany(&.{ both, masked });
    const waited = if (trace) clock.read() - built else 0;
    const data = mlx.mlx_array_data_uint32(both) orelse return error.NoData;
    const picks = mlx.mlx_array_data_uint32(masked) orelse return error.NoData;
    const n: usize = 2 * (d + 1);
    if (ahead) state.rememberPicks(data[0 .. d + 1], data[d + 1 .. n]);
    if (data[0] != data[n]) return error.GlmPairIdMismatch;
    const result = try decide(pos, f.tokens.slice()[0], data[1..n], data[n + 1 .. 2 * n], picks[0 .. d + 1], f.stop_ids.slice());
    if (trace) {
        const log = @import("../../sdk/util/log.zig");
        log.info("[glm5-mtp] rank={d} pos={d} rows={d} copied={d} build_ns={d} wait_ns={d} draft_steps={d}\n", .{ m.dist.?.rank, pos, result.rows, copy.len, built, waited, draft_steps });
        var buf: [512]u8 = undefined;
        if (replayIds(&buf, m.dist.?.rank, data[0 .. d + 1], picks[0 .. d + 1])) |payload|
            log.info("[glm5-mtp] replay pos={d} copied={d} ids={s}\n", .{ pos, copy.len, payload });
    }
    if (copied and (!state.copy_logged or trace)) {
        @import("../../sdk/util/log.zig").info("[glm5-mtp] rank={d} copy engaged pos={d} rows={d} copied={d}\n", .{ m.dist.?.rank, pos, result.rows, d });
        state.copy_logged = true;
    }
    return result;
}

test "glm5_next pair: copy rounds refuse short layer 45 history before any collective" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var m: trunk.Model = undefined;
    m.s = s;
    m.pair_options = .{ .mtp_depth = 2, .copy_enabled = true };
    m.pair_state = .{ .base = 10, .copied = true, .history = try @import("../../sdk/kv/cache.zig").KVCache.init(t.allocator, 1) };
    defer m.pair_state.deinit();
    m.pair_state.ids = try host.hostIds(&.{ 2, 3 });
    m.pair_state.hidden = try host.hostIds(&.{ 1, 2, 3 });
    var slot: Cache.Slot = .{ .kv = &m.pair_state.history.? };
    var f: abi.Forward = .{
        .mode = .verify,
        .tokens = .of(&.{5}),
        .rows = 3,
        .accept_cap = 2,
        .caches = .of(&.{slot.handle()}),
        .cache_ops = &Cache.ops,
        .positions = .of(&.{12}),
    };
    try t.expectError(error.GlmPairHistory, run(&m, &f));
    f.draft_ids = .of(&.{ 6, 7 });
    try t.expectError(error.GlmPairHistory, run(&m, &f));
    f.accept_cap = 1;
    try t.expectError(error.GlmPairRows, run(&m, &f));
    f.accept_cap = 2;
    m.pair_options.copy_enabled = false;
    try t.expectError(error.GlmPairRows, run(&m, &f));
}

test "glm5_next pair: ahead selects the last kept row and discards a masked prediction on both ranks" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(t.allocator, s);
    defer g.deinit();
    for (1..4) |keep| for ([_]bool{ true, false }) |hit| {
        var state = State{ .base = 4, .history = try @import("../../sdk/kv/cache.zig").KVCache.init(t.allocator, 1) };
        defer state.deinit();
        const keys = try g.zeros(&.{ 1, 1, 7, 4 }, .bfloat16);
        _ = try state.history.?.update(0, keys, keys, s, 0);
        state.hidden = try host.hostIds(&.{ 11, 12, 13 });
        state.ahead_hidden = try host.hostIds(&.{ 21, 22, 23 });
        state.ahead = try host.hostIds(&.{ 31, 32, 33 });
        state.picks[0..3].* = .{ 41, 42, 43 };
        const pos: u32 = @intCast(4 + keep);
        const row = try resumeAhead(&g, &state, pos, if (hit) state.picks[keep - 1] else 99);
        try t.expectEqual(pos - @as(u32, @intFromBool(!hit)), state.history.?.seqLen(0));
        try t.expectEqual(hit, row.id != null);
        var value: i32 = undefined;
        try mlx.check(mlx.mlx_array_item_int32(&value, row.hidden));
        try t.expectEqual(@as(i32, @intCast((if (hit) @as(usize, 20) else 10) + keep)), value);
        if (row.id) |id| {
            try mlx.check(mlx.mlx_array_item_int32(&value, id));
            try t.expectEqual(@as(i32, @intCast(30 + keep)), value);
            if (keep > 1) {
                const late = try g.sliceAxis(state.ahead, 1, @intCast(keep - 2), @intCast(keep - 1));
                var wrong: i32 = undefined;
                try mlx.check(mlx.mlx_array_item_int32(&wrong, late));
                try t.expect(value != wrong);
            }
        }
    };
}

test "glm5_next pair: a masked pick inside a retained prefix invalidates later drafts" {
    var state = State{ .base = 10 };
    const ids = [_]u32{ 1, 2, 3 };
    state.rememberPicks(&ids, &.{ 2, 9, 4 });
    try std.testing.expectEqual(12, state.ahead_through);
    state.rememberPicks(&ids, &.{ 2, 3, 4 });
    try std.testing.expectEqual(13, state.ahead_through);
}

test "glm5_next pair: 4-bit draft rows match serial words and fail as a verify head" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const t = std.testing;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(t.allocator, s);
    defer g.deinit();
    var m: trunk.Model = undefined;
    m.s = s;
    m.owned = .empty;
    defer {
        for (m.owned.items) |x| _ = mlx.mlx_array_free(x);
        m.owned.deinit(alloc);
    }
    const cfg: @import("../../sdk/bases/kda_hybrid/config.zig").Config = .{ .hidden_size = 4096 };
    m.c = &cfg;
    var prng = std.Random.DefaultPrng.init(77);
    const data = try t.allocator.alloc(f32, 512 * 4096);
    defer t.allocator.free(data);
    for (data) |*x| x.* = prng.random().floatNorm(f32);
    m.head = .{ .w = try g.astype(try g.adopt(mlx.mlx_array_new_data(data.ptr, &.{ 512, 4096 }, 2, .float32)), .bfloat16) };
    try trunk.quantizeDraftHead(&m, m.head.w, 4);
    const x = try g.expandDims(try g.sliceAxis(m.head.w, 0, 0, 16), 0);
    var serial: [16]Array = undefined;
    for (&serial, 0..) |*row, i| {
        const r: c_int = @intCast(i);
        const w = m.draft_head;
        row.* = try g.qmm(try g.sliceAxis(x, 1, r, r + 1), w.w, w.s, w.b, 64, 4);
    }
    const joined = try g.concat(&serial, 1);
    const dense = try g.adopt(try m.lmHead(x));
    try ops.evalMany(&.{ joined, dense });
    const ref = mlx.mlx_array_data_bfloat16(joined) orelse return error.NoData;
    const wrong = mlx.mlx_array_data_bfloat16(dense) orelse return error.NoData;
    try t.expect(!std.mem.eql(u16, ref[0 .. 16 * 512], wrong[0 .. 16 * 512]));
    for (1..17) |rows| {
        const got = try draftLocal(&g, &m, try g.sliceAxis(x, 1, 0, @intCast(rows)));
        try mlx.check(mlx.mlx_array_eval(got));
        try @import("../../sdk/testing/kernel_contract/root.zig").metal.latched();
        try t.expectEqualSlices(c_int, &.{ 1, @intCast(rows), 512 }, mlx.getShape(got));
        const raw = mlx.mlx_array_data_bfloat16(got) orelse return error.NoData;
        try t.expectEqualSlices(u16, ref[0 .. rows * 512], raw[0 .. rows * 512]);
    }
    // A declined four-row pipeline must keep the same words through a partial tile.
    const saved = draft_launchable;
    defer draft_launchable = saved;
    draft_launchable[2] = false;
    const before = draft_launches;
    const fallback = try draftLocal(&g, &m, try g.sliceAxis(x, 1, 0, 7));
    try mlx.check(mlx.mlx_array_eval(fallback));
    try t.expectEqual(before, draft_launches);
    try t.expectEqualSlices(u16, ref[0 .. 7 * 512], mlx.mlx_array_data_bfloat16(fallback).?[0 .. 7 * 512]);
}

test "glm5_next pair: 4-bit draft at rank size keeps the serial winner through cancellation" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const t = std.testing;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(t.allocator, s);
    defer g.deinit();
    const n = 77440;
    const k = 4096;
    // Factoring the bias gives 1. Dequantizing first loses the 2 between +2^26 and -2^26.
    const x = try g.astype(try g.fromSlice(f32, &.{ 0x1p26, 1, -0x1p26 }, &.{ 1, 1, 3 }), .bfloat16);
    const input = try g.contiguous(try g.broadcast(try g.padAxis(x, 2, 0, k - 3), &.{ 1, 16, k }));
    const codes = try g.fromSlice(u32, &.{ 0x10, 0x10 }, &.{ 2, 1 });
    const scales = try g.astype(try g.fromSlice(f32, &.{ 1, 0.5 }, &.{ 2, 1 }), .bfloat16);
    const biases = try g.astype(try g.fromSlice(f32, &.{ 1, 0 }, &.{ 2, 1 }), .bfloat16);
    var m: trunk.Model = undefined;
    m.s = s;
    m.draft_head = .{
        .w = try g.padAxis(try g.padAxis(codes, 1, 0, k / 8 - 1), 0, 0, n - 2),
        .s = try g.padAxis(try g.padAxis(scales, 1, 0, k / 64 - 1), 0, 0, n - 2),
        .b = try g.padAxis(try g.padAxis(biases, 1, 0, k / 64 - 1), 0, 0, n - 2),
        .bits = 4,
        .group_size = 64,
        .mode = .affine,
    };
    for (1..17) |r| {
        var scope = g.scope();
        defer scope.deinit();
        const rows: c_int = @intCast(r);
        const before = draft_launches;
        const y = try draftLocal(&scope, &m, try scope.sliceAxis(input, 1, 0, rows));
        try t.expectEqual(@as(usize, @intFromBool(r > 1)), draft_launches - before);
        const ids = try scope.argmax(y, -1, false);
        try ops.evalMany(&.{ y, ids });
        try @import("../../sdk/testing/kernel_contract/root.zig").metal.latched();
        try t.expectEqualSlices(c_int, &.{ 1, rows, n }, mlx.getShape(y));
        const words = mlx.mlx_array_data_bfloat16(y) orelse return error.NoData;
        const best = mlx.mlx_array_data_uint32(ids) orelse return error.NoData;
        for (0..r) |i| {
            try t.expectEqualSlices(u16, &.{ 0x3f80, 0x3f00 }, words[i * n ..][0..2]);
            try t.expectEqual(0, best[i]);
        }
    }
}

test "glm5_next pair: replay records proposals and verifier picks only on explicit rank zero ID traces" {
    const env = @import("../../env.zig");
    const ids = [_]u32{ 42, 11, 12 };
    const picks = [_]u32{ 11, 13, 14 };
    var buf: [512]u8 = undefined;
    const plain = env.override(.MLX_SERVE_DIAG, "step-trace");
    defer plain.restore();
    try std.testing.expectEqual(null, replayIds(&buf, 0, &ids, &picks));
    const detail = env.override(.MLX_SERVE_DIAG, "step-trace=ids");
    defer detail.restore();
    try std.testing.expectEqual(null, replayIds(&buf, 1, &ids, &picks));
    try std.testing.expectEqualStrings(
        \\{"input":[42,11,12],"picks":[11,13,14]}
    , replayIds(&buf, 0, &ids, &picks) orelse return error.MissingReplay);
}
