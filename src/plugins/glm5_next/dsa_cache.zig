//! DSA latent and pooled index rows shared by the trunk and the draft layer.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const slots = @import("../../sdk/bases/kda_hybrid/slots.zig");
const glm = @import("glm5_next.zig");
const kv = @import("../../sdk/kv/cache.zig");
const adapter = @import("../../sdk/kv/cache_ops.zig");
const Cache = adapter.For(adapter.Entry);
const abi = @import("../../abi/plugin.zig");
const Array = mlx.mlx_array;
const Graph = ops.Graph;
pub const View = struct { k: Array, v: Array, quantized: bool = false };

pub fn append(g: *Graph, sl: ?slots.Slots, slot: usize, layer: u32, keys: View, ape: Array, ix: glm.Indexer, enabled: bool, trace_rank: ?u32) !View {
    const cache_entry: ?*kv.KVCacheEntry = blk: {
        if ((!enabled and trace_rank == null) or sl == null or !sl.?.ops.sdkSlots() or mlx.getShape(keys.v)[1] > glm.HC_PRE_MAX_ROWS) break :blk null;
        const handle: *Cache.Slot = @ptrCast(@alignCast(sl.?.caches[slot].?));
        if (handle.kv.config.scheme != .off) break :blk null;
        if (trace_rank) |rank| try handle.kv.traceAppend(layer, rank, if (handle.kv.entries.len == 1) "layer45" else "main");
        break :blk if (enabled) &handle.kv.entries[layer] else null;
    };
    const offset: c_int = if (sl) |cache| @intCast(cache.positions[slot]) else 0;
    const n_prev = @min(offset, ix.kpool - 1);
    const prev = if (n_prev == 0) keys.v else blk: {
        if (cache_entry) |e| {
            const start: usize = @intCast(offset - n_prev);
            if (e.value_tail.ctx != null and e.offset == offset and e.tail_start <= start) {
                const end: c_int = @intCast(e.offset - e.tail_start);
                if (end <= mlx.getShape(e.value_tail)[1])
                    break :blk try g.sliceAxis(e.value_tail, 1, end - n_prev, end);
            }
        }
        var cached = try sl.?.view(slot, layer, g.s);
        defer cached.deinit();
        const end = mlx.getShape(cached.v)[2];
        const tail = try g.sliceAxis(cached.v, 2, end - n_prev, end);
        break :blk try g.reshape(tail, &.{ mlx.getShape(keys.v)[0], n_prev, -1 });
    };
    const pooled = try g.adopt(try glm.withPooledKeys(g.s, prev, keys.v, ape, offset, ix));
    const k = try g.expandDims(keys.k, 1);
    // Keep the entire verify window so a rejected suffix can be overwritten at any row.
    const retained = if (cache_entry == null) null else if (n_prev == 0) pooled else try g.concat(&.{ prev, pooled }, 1);
    const v = try g.expandDims(if (retained) |r| try g.adopt(try glm.withDependency(pooled, r)) else pooled, 1);
    const cache = sl orelse return .{ .k = k, .v = v };
    var stored = try cache.append(slot, layer, k, v, g.s);
    defer stored.deinit();
    if (cache_entry) |e| {
        e.value_tail = g.escape(retained.?);
        e.tail_start = @intCast(offset - n_prev);
    }
    return .{ .k = try g.keep(stored.k), .v = try g.keep(stored.v), .quantized = stored.raw.bits != 0 };
}

const t = std.testing;
const Check = struct {
    s: mlx.mlx_stream,
    kvs: [2]kv.KVCache,

    fn init(s: mlx.mlx_stream) !Check {
        return .{ .s = s, .kvs = .{ try .init(t.allocator, 1), try .init(t.allocator, 1) } };
    }
    fn deinit(c: *Check) void {
        for (&c.kvs) |*cache| cache.deinit();
    }
    fn rewind(c: *Check, n: usize) !void {
        for (&c.kvs) |*cache| try cache.truncate(n, c.s);
    }
    fn addresses(e: kv.KVCacheEntry) [2]usize {
        return .{ @intFromPtr(mlx.mlx_array_data_bfloat16(e.keys)), @intFromPtr(mlx.mlx_array_data_bfloat16(e.values)) };
    }
    fn push(c: *Check, n: c_int, seed: usize, hit: bool) !bool {
        const pos: u32 = @intCast(c.kvs[0].seqLen(0));
        var g = Graph.init(t.allocator, c.s);
        defer g.deinit();
        const ix = glm.Indexer{ .topk = 2048, .kpool = 4, .heads = 32, .head_dim = 128 };
        const ape = try g.zeros(&.{ 4, 128 }, .float32);
        var prng = std.Random.DefaultPrng.init(seed);
        var buf: [256 * 256]f32 = undefined;
        const data = buf[0..@intCast(n * 256)];
        for (data) |*x| x.* = prng.random().float(f32) * 2 - 1;
        const v = try g.astype(try g.fromSlice(f32, data, &.{ 1, n, 256 }), .bfloat16);
        const keys = View{ .k = try g.concat(&.{ v, v }, 2), .v = v };
        const prior = if (hit) addresses(c.kvs[1].entries[0]) else undefined;
        var views: [2]View = undefined;
        for (&c.kvs, &views, 0..) |*cache, *view, i| {
            var slot: Cache.Slot = .{ .kv = cache };
            var table = Cache.ops;
            if (hit and i == 1) table.view = struct {
                fn forbidden(_: abi.Handle, _: u32, _: abi.Stream, _: *abi.KvView) callconv(.c) abi.Verdict {
                    return .named(.failed, "read the full index cache");
                }
            }.forbidden;
            const sl = slots.Slots{ .ops = &table, .caches = &.{slot.handle()}, .positions = &.{pos} };
            view.* = try append(&g, sl, 0, 0, keys, ape, ix, i == 1, null);
            try ops.evalMany(&.{ view.k, view.v });
        }
        if (hit) try t.expectEqual(prior, addresses(c.kvs[1].entries[0]));
        inline for (.{ "k", "v" }) |field| {
            const x = @field(views[0], field);
            const y = @field(views[1], field);
            const words = mlx.mlx_array_size(x);
            const stored = if (field[0] == 'k') c.kvs[1].entries[0].keys else c.kvs[1].entries[0].values;
            const want = mlx.mlx_array_data_bfloat16(x).?[0..words];
            if (!std.mem.eql(u16, want, mlx.mlx_array_data_bfloat16(y).?[0..words]) or
                !std.mem.eql(u16, want, mlx.mlx_array_data_bfloat16(stored).?[0..words])) return false;
        }
        return true;
    }
};

test "glm5_next pair: DSA tail skips the cache read and reuses both evaluated buffers" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var c = try Check.init(s);
    defer c.deinit();
    try t.expect(try c.push(7, 42, false));
    try t.expect(try c.push(1, 21, true));
}

fn windows(s: mlx.mlx_stream) !void {
    var c = try Check.init(s);
    defer c.deinit();
    for (0..4) |alignment| {
        try c.rewind(0);
        const start = 8 + alignment;
        try t.expect(try c.push(@intCast(start), start, false));
        for (1..17) |width| for (0..width + 1) |keep| {
            // Refill the last three rows before the window after rewinding past the retained span.
            try c.rewind(start - 3);
            try t.expect(try c.push(3, 5, false));
            try t.expect(try c.push(@intCast(width), 11 + keep, true));
            try c.rewind(start + keep);
            for (0..4) |i| try t.expect(try c.push(1, 200 + i, true));
        };
    }
}

test "glm5_next pair: DSA tail matches every pool alignment, width and surviving prefix on CPU" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    try windows(s);
}

test "glm5_next pair: DSA Metal tail matches every surviving prefix and donates K and V" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    try windows(s);
}

test "glm5_next pair: DSA tail invalidation, growth and planted stale and shifted rows" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var c = try Check.init(s);
    defer c.deinit();
    const e = &c.kvs[1].entries[0];
    try t.expect(try c.push(7, 42, false));
    const old = e.value_tail;
    e.value_tail = .{};
    var snapshot = try c.kvs[0].snapshot();
    defer snapshot.deinit();
    try c.rewind(0);
    try t.expect(try c.push(7, 33, false));
    _ = mlx.mlx_array_free(e.value_tail);
    e.value_tail = old;
    try t.expect(!try c.push(1, 55, true));

    try c.rewind(0);
    try t.expect(e.value_tail.ctx == null);
    try t.expect(try c.push(7, 33, false));
    try t.expect(try c.push(1, 55, true));
    try c.rewind(7);
    for (&c.kvs) |*cache| try cache.restore(&snapshot);
    try t.expect(e.value_tail.ctx == null);
    try t.expect(try c.push(1, 55, false));
    try t.expect(try c.push(3, 56, true));
    e.tail_start += 1;
    try t.expect(!try c.push(1, 57, true));

    try c.rewind(0);
    try t.expect(try c.push(7, 14, false));
    try t.expect(try c.push(247, 15, false));
    try t.expect(e.value_tail.ctx == null);
    try t.expect(try c.push(1, 16, false));
    const before = kv.KVCache.bufferCapacity(e.values);
    try t.expect(try c.push(9, 17, false));
    try t.expect(kv.KVCache.bufferCapacity(e.values) > before);
    try t.expect(try c.push(1, 18, true));
    try c.rewind(12);
    try t.expect(e.value_tail.ctx == null);
    try t.expect(try c.push(4, 19, false));
    try t.expect(try c.push(1, 20, true));
}

test "glm5_next pair: DSA move counts separate the first append from later growth" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var c = try Check.init(s);
    defer c.deinit();
    try t.expect(try c.push(254, 1, false));
    const cache = &c.kvs[1];
    try cache.traceAppend(0, 1, "layer45");
    try t.expect(try c.push(1, 2, false));
    try cache.traceAppend(0, 1, "layer45");
    try t.expect(try c.push(2, 3, false));
    try cache.traceAppend(0, 1, "layer45");
    try t.expectEqual(2, cache.moves.checked);
    try t.expectEqual(1, cache.moves.k - cache.moves.first_k);
    try t.expectEqual(1, cache.moves.v - cache.moves.first_v);
    try t.expect(try c.push(1, 4, true));
}
