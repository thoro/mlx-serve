//! Each rank scores one end of the sparse queries. Equal transfer sizes may duplicate up to 127 rows.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const Graph = ops.Graph;
const Array = mlx.mlx_array;
const abi = @import("../../abi/plugin.zig");
const glm = @import("glm5_next.zig");

const min_pools = 16_384;
pub threadlocal var test_min_pools: ?c_int = null;

pub const Slice = struct {
    n: c_int,
    start: c_int,
    h: c_int,

    pub fn index(n: c_int, prior_pools: c_int, rank: u32) ?Slice {
        const limit = if (@import("builtin").is_test) test_min_pools orelse min_pools else min_pools;
        if (n < 1024 or prior_pools < limit) return null;
        return aligned(n, rank);
    }

    fn aligned(n: c_int, rank: u32) Slice {
        const h = @divTrunc(n + 127, 128) * 64;
        return .{ .n = n, .start = if (rank == 0) 0 else n - h, .h = h };
    }

    fn overlap(r: Slice) c_int {
        return 2 * r.h - r.n;
    }

    fn join(r: Slice, g: *Graph, all: Array) !Array {
        if (r.overlap() == 0) return all;
        return g.concat(&.{ try g.sliceAxis(all, 0, 0, r.h), try g.sliceAxis(all, 0, r.h + r.overlap(), 2 * r.h) }, 0);
    }

    fn packPools(r: Slice, g: *Graph, ids: Array, pools: c_int) !Array {
        return g.astype(try g.reshape(ids, &.{ r.h, -1 }), poolDtype(pools));
    }

    pub fn gatherPools(r: Slice, g: *Graph, d: *const abi.DistOps, ids: Array, pools: c_int) !Array {
        const input = try g.contiguous(try r.packPools(g, ids, pools));
        try ops.asyncMany(&.{input});
        const all = try @import("pair.zig").collective(g, d, input, true);
        try ops.asyncMany(&.{all});
        const joined = try r.join(g, all);
        return g.reshape(try g.astype(joined, .int32), &.{ 1, r.n, -1 });
    }
};

fn poolDtype(pools: c_int) mlx.mlx_dtype {
    return if (pools <= 65536) .uint16 else .uint32;
}

test "glm5_next pair: index split covers each sparse query and skips short spans" {
    const t = std.testing;
    try t.expect(Slice.index(1023, 65536, 0) == null);
    try t.expect(Slice.index(8192, 16383, 1) == null);
    for (1024..8193) |n| {
        const a = Slice.index(@intCast(n), 16384, 0).?;
        const b = Slice.index(@intCast(n), 16384, 1).?;
        try t.expectEqual(0, a.start);
        try t.expectEqual(a.h, b.h);
        try t.expectEqual(0, @rem(a.h, 64));
        try t.expectEqual(a.n, b.start + b.h);
        try t.expect(a.overlap() >= 0 and a.overlap() < 128);
        try t.expectEqual(a.h, b.start + a.overlap());
    }
    try t.expectEqual(mlx.mlx_dtype.uint16, poolDtype(65536));
    try t.expectEqual(mlx.mlx_dtype.uint32, poolDtype(65537));
}

test "glm5_next pair: index split matches full pool and token IDs through 65536 pools and beyond" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    for ([_]c_int{ 1024, 1025, 2048, 4095, 8192, 4097, 1025 }, [_]c_int{ 2048, 8190, 16384, 8190, 2048, 65536, 65537 }) |n, pools| {
        try expectIndexIds(s, n, pools, if (pools == 65536 and nax()) 32 else 1, true);
    }
}

test "glm5_next pair: index split selection matches full rows at every query and pool width" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    if (!nax()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    for ([_]c_int{ 2048, 8190, 16384, 65536 }) |pools| {
        for ([_]c_int{ 1024, 1025, 4095, 4096, 8191, 8192 }) |n| {
            for ([_]bool{ false, true }) |radix| try expectIndexIds(s, n, pools, 32, radix);
        }
    }
    // At 65,536 pools the score blocks hold 2,048 queries. Exercise both ends of the decode tail.
    try expectIndexIds(s, 4097, 65536, 32, false);
    for ([_]bool{ false, true }) |radix| try expectIndexIds(s, 4112, 65536, 32, radix);
}

test "glm5_next pair: index split CPU selection keeps causal positions and overlapping rows" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    for ([_]c_int{ 1024, 1025 }) |n| try expectIndexIds(s, n, 544, 1, false);
}

test "glm5_next pair: index split join keeps the highest ID and discards rank one's overlap" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(std.testing.allocator, s);
    defer g.deinit();
    const Peer = struct {
        graph: *Graph,
        right: Array,

        fn gather(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
            const peer: *@This() = @ptrCast(@alignCast(ctx orelse return .{ .code = .failed }));
            const left = Array{ .ctx = x.ctx };
            if (ops.dtype(left) != ops.dtype(peer.right)) return .{ .code = .failed };
            const both = peer.graph.concat(&.{ left, peer.right }, 0) catch return .{ .code = .failed };
            out.* = .{ .ctx = peer.graph.escape(both).ctx };
            return .ok;
        }
    };
    const a = Slice.aligned(1025, 0);
    const b = Slice.aligned(1025, 1);
    for ([_]c_int{ 65536, 65537 }) |pools| {
        var ids: [1025]i32 = undefined;
        for (&ids, 0..) |*v, i| v.* = @intCast(i);
        ids[1024] = pools - 1;
        const want = try g.fromSlice(i32, &ids, &.{ 1, 1025, 1 });
        const left = try g.sliceAxis(want, 1, 0, a.h);
        @memset(ids[@intCast(b.start)..@intCast(a.h)], 7);
        const right = try b.packPools(&g, try g.fromSlice(i32, ids[@intCast(b.start)..], &.{ 1, b.h, 1 }), pools);
        var peer = Peer{ .graph = &g, .right = right };
        var d = abi.DistOps{ .world_size = 2, .ctx = &peer, .all_sum = undefined, .all_gather = &Peer.gather };
        try ops.expectBitEqual(try a.gatherPools(&g, &d, left, pools), want);
        d.ctx = null;
        try std.testing.expectError(error.GlmCollectiveFailed, a.gatherPools(&g, &d, left, pools));
    }
}

const nax = @import("../../sdk/blocks/linear/verify_qmm_nax.zig").verifyQmmNaxAvailable;

fn expectIndexIds(s: mlx.mlx_stream, n: c_int, pools: c_int, heads: c_int, radix: bool) !void {
    const t = std.testing;
    const random = @import("../../sdk/testing/parity.zig").testRandWeightBf16;
    var prng = std.Random.DefaultPrng.init(151);
    var g = Graph.init(t.allocator, s);
    defer g.deinit();
    const ix = glm.Indexer{ .heads = heads, .head_dim = 128, .topk = 2048, .kpool = 4 };
    const tokens = pools * ix.kpool;
    // Ties every fifth row and a winning last pool visible only to the last query.
    const mask = try t.allocator.alloc(f32, @intCast(n - 2));
    defer t.allocator.free(mask);
    for (mask, 0..) |*v, i| v.* = if (i % 5 == 0) 0 else 1;
    const tied = try g.astype(try g.fromSlice(f32, mask, &.{ 1, n - 2, 1, 1 }), .bfloat16);
    const q = try g.concat(&.{
        try g.mul(try g.adopt(try random(prng.random(), &.{ 1, n - 2, heads, 128 }, s)), tied),
        try g.ones(&.{ 1, 2, heads, 128 }, .bfloat16),
    }, 1);
    const cache = try g.concat(&.{
        try g.adopt(try random(prng.random(), &.{ 1, tokens - 1, 256 }, s)),
        try g.ones(&.{ 1, 1, 256 }, .bfloat16),
    }, 1);
    const w = try g.concat(&.{
        try g.astype(try g.adopt(try random(prng.random(), &.{ 1, n - 2, heads }, s)), .float32),
        try g.ones(&.{ 1, 2, heads }, .float32),
    }, 1);
    var calls: u32 = 0;
    const counter = if (radix) &calls else null;
    const full = try g.adopt(try glm.selectChunks(s, q, w, cache, ix, null, counter, .{ .n = n, .start = 0 }));
    try ops.eval(full);
    try t.expectEqual(radix, calls != 0);
    const a = Slice.aligned(n, 0);
    const b = Slice.aligned(n, 1);
    var halves: [2]Array = undefined;
    for ([_]Slice{ a, b }, &halves) |r, *half| {
        calls = 0;
        const ql = try g.sliceAxis(q, 1, r.start, r.start + r.h);
        const wl = try g.sliceAxis(w, 1, r.start, r.start + r.h);
        const ids = try g.adopt(try glm.selectChunks(s, ql, wl, cache, ix, null, counter, .{ .n = n, .start = r.start }));
        try t.expectEqual(radix, calls != 0);
        try ops.expectBitEqual(ids, try g.sliceAxis(full, 1, r.start, r.start + r.h));
        half.* = try r.packPools(&g, ids, pools);
        try t.expectEqualSlices(c_int, &.{ r.h, 512 }, mlx.getShape(half.*));
        try t.expectEqual(if (pools <= 65536) mlx.mlx_dtype.uint16 else mlx.mlx_dtype.uint32, mlx.mlx_array_dtype(half.*));
    }
    const joined = try a.join(&g, try g.concat(&halves, 0));
    const ids = try g.reshape(try g.astype(joined, .int32), &.{ 1, n, 512 });
    try ops.expectBitEqual(ids, full);
    try ops.eval(ids);
    const data = mlx.mlx_array_data_int32(ids) orelse return error.NoData;
    try t.expectEqual(pools - 1, data[mlx.mlx_array_size(ids) - 1]);
    const expanded = try g.adopt(try glm.expandSelection(s, ids, tokens - n, pools, ix));
    const baseline = try g.adopt(try glm.selectTokensTimed(s, q, w, cache, ix, null, counter));
    try ops.expectBitEqual(expanded, baseline);
    if (n == 1024) {
        const ql = try g.sliceAxis(q, 1, b.start, n);
        const wl = try g.sliceAxis(w, 1, b.start, n);
        const late = try g.adopt(try glm.selectChunks(s, ql, wl, cache, ix, null, counter, .{ .n = n, .start = b.start + 1 }));
        try ops.eval(late);
        const wrong = mlx.mlx_array_data_int32(late) orelse return error.NoData;
        const penultimate = mlx.mlx_array_size(late) - 513;
        try t.expectEqual(pools - 1, wrong[penultimate]);
        try t.expect(data[mlx.mlx_array_size(ids) - 513] != wrong[penultimate]);
    }
}
