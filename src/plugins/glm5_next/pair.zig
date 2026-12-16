//! One GLM FP8 tensor rank. The two branches rejoin before either mHC expansion.
const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const Graph = @import("../../mlx/ops.zig").Graph;
const host = @import("../../sdk/bases/kda_hybrid/host.zig");
const trunk = @import("../../sdk/bases/kda_hybrid/trunk.zig");
const fp = @import("../../sdk/quant/fp8_dynamic.zig");
const fwd = @import("table_forward.zig");
const Array = mlx.mlx_array;

fn collective(g: *Graph, dist: *const abi.DistOps, x: Array, comptime gather: bool) !Array {
    var out: abi.Array = .{};
    const op = if (gather) dist.all_gather else dist.all_sum;
    const v = op(dist.ctx, .{ .ctx = x.ctx }, &out);
    if (!v.isOk() or out.ctx == null) return error.GlmCollectiveFailed;
    return g.adopt(.{ .ctx = out.ctx });
}

fn sum(g: *Graph, dist: *const abi.DistOps, part: Array) !Array {
    const full = try collective(g, dist, try g.astype(part, .float32), false);
    return g.astype(full, .bfloat16);
}

fn weight(l: anytype) fp.Weight {
    return .{ .codes = l.w, .grid = l.s };
}

/// The absorbed DSA output is column split. Leave the down projection unrounded.
pub fn dsaOut(m: *const trunk.Model, o: *const trunk.Linear, x: Array) !Array {
    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    const row = try g.reshape(x, &.{ 1, -1 });
    const q = try g.adopt(try fp.quantize(row, false, m.s));
    const part = try g.adopt(try fp.project(q, weight(o), null, null, 0, .float32, m.s));
    return g.escape(try g.reshape(part, &.{ 1, 1, -1 }));
}

pub fn attention(m: *const trunk.Model, part: Array) !Array {
    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    return g.escape(try sum(&g, &m.dist.?, part));
}

fn partials(g: *Graph, row: Array, ids: ?Array, w: anytype) !Array {
    return g.adopt(try @import("moe_fused.zig").fp8Partials(g.s, row, ids, weight(w.gate), weight(w.up), weight(w.down)));
}

pub fn ffn(m: *const trunk.Model, lw: *const trunk.Layer, x: Array) !Array {
    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    const row = try g.reshape(x, &.{ 1, -1 });
    const y = switch (lw.mlp) {
        .dense => |*w| try sum(&g, &m.dist.?, try partials(&g, row, null, w)),
        .moe => |*w| blk: {
            const route = w.route.sigmoid_bias;
            const logits = try g.matmul(try g.astype(row, .float32), w.router.w);
            const scores = try g.sigmoid(logits);
            // Stable descending selection keeps lower ids first at ties. Bias never enters the weights.
            const order = try g.argsort(try g.neg(try g.add(scores, route.expert_bias)), -1);
            const k: c_int = @intCast(w.top_k);
            const ids = try g.sliceAxis(order, 1, 0, k);
            const picked = try g.takeAlong(scores, ids, -1);
            const denom = try g.addScalar(try g.sum(picked, -1, true), 1e-20);
            const weights = try g.mulScalar(try g.div(picked, denom), route.scale);

            const routed = try partials(&g, row, ids, w);
            const shared = try partials(&g, row, null, &w.shared.?);
            const down = try sum(&g, &m.dist.?, try g.concat(&.{ routed, shared }, 0));
            const slots = try g.astype(try g.sliceAxis(down, 0, 0, k), .float32);
            const weighted = try g.mul(slots, try g.reshape(weights, &.{ k, 1 }));
            const total = try g.astype(try g.sum(weighted, 0, true), .bfloat16);
            break :blk try g.add(total, try g.sliceAxis(down, 0, k, k + 1));
        },
    };
    return g.escape(try g.reshape(y, mlx.getShape(x)));
}

fn head(m: *const trunk.Model, h: Array) !Array {
    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    const local = try g.adopt(try m.lmHead(h));
    const vocab = try collective(&g, &m.dist.?, local, true);
    return g.escape(try g.reshape(vocab, &.{ 1, @intCast(m.c.vocab_size) }));
}

/// Drain each row before the next row's first sum. Independent last-layer readouts otherwise
/// need not be scheduled in the same order as the next row's cache reads.
pub fn forward(m: *trunk.Model, f: *const abi.Forward, out: *abi.ForwardOut) !void {
    if (f.mode != .decode and f.mode != .prefill) return error.GlmPairMode;
    if (f.media.ctx != null or f.embeds.ctx != null or f.capture_layers.len != 0) return error.GlmPairTextOnly;
    if (f.caches.len != 1 or f.positions.len != 1 or f.rows == 0 or f.tokens.len != f.rows) return error.GlmPairRows;
    const ops = f.cache_ops orelse return error.GlmPairCache;
    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    const a = std.heap.c_allocator;
    const hidden = try a.alloc(Array, if (f.want_hidden) f.rows else 0);
    defer a.free(hidden);
    const logits = try a.alloc(Array, switch (f.logits) {
        .none => 0,
        .last_row => 1,
        .all_rows => f.rows,
    });
    defer a.free(logits);
    for (f.tokens.slice(), 0..) |token, i| {
        const pos = [_]u32{f.positions.slice()[0] + @as(u32, @intCast(i))};
        const st: fwd.Step = .{ .slots = .{ .ops = ops, .caches = f.caches.slice(), .positions = &pos } };
        const ids = try host.hostIds(&.{token});
        defer _ = mlx.mlx_array_free(ids);
        const h = try fwd.hidden(m, &st, ids);
        defer _ = mlx.mlx_array_free(h);
        if (f.want_hidden) hidden[i] = try g.keep(h);
        const project = i >= f.rows - logits.len;
        const y = if (project) try g.adopt(try head(m, h)) else h;
        if (project) logits[i + logits.len - f.rows] = y;
        if (i + 1 < f.rows or (logits.len == 0 and !f.want_hidden)) try mlx.check(mlx.mlx_array_eval(y));
    }
    const l = if (logits.len > 1) try g.concat(logits, 0) else if (logits.len > 0) logits[0] else null;
    const h = if (hidden.len > 1) try g.concat(hidden, 1) else if (hidden.len > 0) hidden[0] else null;
    if (l) |v| out.logits = .{ .ctx = g.escape(v).ctx };
    if (h) |v| out.hidden = .{ .ctx = g.escape(v).ctx };
}
