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

// Only the first draft's cache entry used the trunk hidden. Replace all later inputs with verified rows.
fn source(g: *Graph, m: *trunk.Model, pos: u32) !?Array {
    const state = &m.pair_state;
    const cache = if (state.history) |*v| v else return null;
    if (state.hidden.ctx == null or pos == 0) return null;
    if (state.ids.ctx == null) return if (cache.seqLen(0) == pos - 1) state.hidden else null;
    if (pos <= state.base or cache.seqLen(0) < state.base) return null;
    const accepted: c_int = @intCast(pos - state.base - 1);
    if (accepted >= mlx.getShape(state.hidden)[1]) return null;
    try cache.truncate(state.base, m.s);
    if (accepted > 0) _ = try append(g, m, try g.sliceAxis(state.ids, 1, 1, accepted + 1), try g.sliceAxis(state.hidden, 1, 0, accepted), false);
    return try g.sliceAxis(state.hidden, 1, accepted, accepted + 1);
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

pub const hooks: abi.NativeDrafter = .{ .step = &step, .active = &active, .every_round = true };

pub fn verify(g: *Graph, m: *trunk.Model, sl: slots.Slots, ids: Array) !struct { Array, Array } {
    const rows: u32 = @intCast(mlx.getShape(ids)[1]);
    if (rows == 0 or rows > 4) return error.GlmPairRows;
    if (rows > 1) try m.pair_state.begin(m.layers.len, sl.positions[0], rows);
    m.pair_options.verifying = true;
    defer m.pair_options.verifying = false;
    const h = try g.adopt(try fwd.hidden(m, &.{ .slots = sl }, ids));
    return .{ h, try pair.head(g, m, h) };
}

fn run(m: *trunk.Model, f: *const abi.Forward) !abi.Round {
    var g = Graph.init(alloc, m.s);
    defer g.deinit();
    const sl: slots.Slots = .{ .ops = f.cache_ops orelse return error.GlmPairCache, .caches = f.caches.slice(), .positions = f.positions.slice() };
    const state = &m.pair_state;
    const pos = sl.positions[0];
    try state.settle(sl);
    const depth = @min(f.accept_cap, m.pair_options.mtp_depth);
    const first = if (depth > 0) try source(&g, m, pos) else null;
    const d = if (first != null) depth else 0;
    if (d != 0 and state.ids.ctx == null)
        @import("../../sdk/util/log.zig").info("[glm5-mtp] rank={d} engaged depth={d} pos={d}\n", .{ m.dist.?.rank, d, pos });
    var inputs: [3]Array = undefined;
    inputs[0] = try g.adopt(try host.hostIds(f.tokens.slice()));
    if (first) |prev| {
        var h = prev;
        for (0..d) |i| {
            h = try append(&g, m, inputs[i], h, true);
            inputs[i + 1] = try g.astype(try g.argmax(try pair.head(&g, m, h), -1, true), .int32);
        }
    }
    const ids = if (d == 0) inputs[0] else try g.concat(inputs[0 .. d + 1], 1);
    const h, const logits = try verify(&g, m, sl, ids);
    state.clearInputs();
    if (d != 0) {
        state.hidden = g.escape(h);
        state.ids = g.escape(ids);
    }
    // Both ranks check raw argmaxes. Rank zero alone owns the request's reserved-token mask.
    const raw = try g.argmax(logits, -1, false);
    const votes = if (d == 0) raw else try g.concat(&.{
        try g.astype(try g.sliceAxis(try g.reshape(ids, &.{-1}), 0, 1, d + 1), .uint32), raw,
    }, 0);
    const both = try pair.collective(&g, &m.dist.?, votes, true);
    const masked = if (f.suppress_mask.ctx != null)
        try g.argmax(try g.where(.{ .ctx = f.suppress_mask.ctx }, try g.scalar(-std.math.inf(f32), .float32), logits), -1, false)
    else
        raw;
    try ops.evalMany(&.{ both, masked });
    const data = mlx.mlx_array_data_uint32(both) orelse return error.NoData;
    const picks = mlx.mlx_array_data_uint32(masked) orelse return error.NoData;
    const n: usize = 2 * d + 1;
    return decide(pos, f.tokens.slice()[0], data[0..n], data[n .. 2 * n], picks[0 .. d + 1], f.stop_ids.slice());
}
