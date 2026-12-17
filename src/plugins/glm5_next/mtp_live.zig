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
    const first = if (need_history) try source(&g, m, pos) else null;
    if (m.pair_options.copy_enabled and need_history and first == null) return error.GlmPairHistory;
    const d = if (first != null) depth else 0;
    if (d != 0 and state.ids.ctx == null)
        @import("../../sdk/util/log.zig").info("[glm5-mtp] rank={d} engaged depth={d} pos={d} copied={d}\n", .{ m.dist.?.rank, m.pair_options.mtp_depth, pos, copy.len });
    const ids = if (copied) blk: {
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
                h = try append(&g, m, inputs[i], h, true);
                inputs[i + 1] = try g.astype(try g.argmax(try pair.head(&g, m, h), -1, true), .int32);
            }
        }
        break :blk if (d == 0) inputs[0] else try g.concat(inputs[0 .. d + 1], 1);
    };
    const h, const logits = try verify(&g, m, sl, ids);
    const saved = if (copied) try g.concat(&.{ first.?, h }, 1) else h;
    state.clearInputs();
    if (d != 0) {
        state.hidden = g.escape(saved);
        state.ids = g.escape(ids);
        state.copied = copied;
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
    if (trace) try ops.asyncMany(&.{ both, masked });
    const built = if (trace) clock.read() else 0;
    try ops.evalMany(&.{ both, masked });
    const waited = if (trace) clock.read() - built else 0;
    const data = mlx.mlx_array_data_uint32(both) orelse return error.NoData;
    const picks = mlx.mlx_array_data_uint32(masked) orelse return error.NoData;
    const n: usize = 2 * (d + 1);
    if (data[0] != data[n]) return error.GlmPairIdMismatch;
    const result = try decide(pos, f.tokens.slice()[0], data[1..n], data[n + 1 .. 2 * n], picks[0 .. d + 1], f.stop_ids.slice());
    if (trace) @import("../../sdk/util/log.zig").info("[glm5-mtp] rank={d} pos={d} rows={d} copied={d} build_ns={d} wait_ns={d}\n", .{ m.dist.?.rank, pos, result.rows, copy.len, built, waited });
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
