//! Teacher-forced GLM tensor head. Each depth has its own causal history inside the prompt chunk.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const trunk = @import("../../sdk/bases/kda_hybrid/trunk.zig");
const Options = @import("../../sdk/bases/kda_hybrid/pair_prefill.zig").Options;
const pair = @import("pair.zig");
const head = @import("head.zig");
const Array = mlx.mlx_array;
const Graph = ops.Graph;
const alloc = std.heap.c_allocator;

pub const Routes = struct {
    g: *Graph,
    spans: std.ArrayList(Array) = .empty,

    pub fn record(r: *Routes, ids: Array) !void {
        // argsort's top-k slice can still have the full expert stride.
        try r.spans.append(alloc, try r.g.contiguous(ids));
    }

    pub fn deinit(r: *Routes) void {
        r.spans.deinit(alloc);
    }

    fn copy(r: *Routes, rows: usize, k: usize, dst: []u32) !void {
        try ops.evalMany(r.spans.items);
        var offset: usize = 0;
        for (r.spans.items) |x| {
            const n = mlx.mlx_array_size(x);
            if (n > dst.len - offset or n % k != 0 or offset % (rows * k) + n > rows * k) return error.GlmProbeRoutes;
            const data = mlx.mlx_array_data_uint32(x) orelse return error.NoData;
            @memcpy(dst[offset..][0..n], data[0..n]);
            offset += n;
        }
        if (offset != dst.len) return error.GlmProbeRoutes;
    }
};

fn inputs(g: *Graph, ids: Array, hidden: Array, depth: c_int) !struct { Array, Array } {
    const n = mlx.getShape(ids)[1];
    return .{ try g.sliceAxis(hidden, 1, 0, n - depth), try g.sliceAxis(ids, 1, depth, n) };
}

fn project(m: *trunk.Model, hidden: Array, depth: usize, predictions: ?[][4]u32) !void {
    const n = mlx.getShape(hidden)[1];
    var start: c_int = 0;
    while (start < n) : (start += 256) {
        var g = Graph.init(alloc, m.s);
        defer g.deinit();
        const end = @min(start + 256, n);
        const logits = try pair.head(&g, m, try g.sliceAxis(hidden, 1, start, end));
        const best = try g.argmax(logits, -1, false);
        try ops.eval(best);
        if (predictions) |rows| {
            const data = mlx.mlx_array_data_uint32(best) orelse return error.NoData;
            for (rows[@intCast(start)..@intCast(end)], 0..) |*row, i| row[depth] = data[i];
        }
    }
}

pub fn run(m: *trunk.Model, ids: Array, h: Array, pos: u32, routes: *Routes) !void {
    const n: usize = @intCast(mlx.getShape(ids)[1]);
    const layers = m.layers.len - m.c.first_k_dense_replace;
    const k = m.c.num_experts_per_tok;
    const leader = m.dist.?.rank == 0;
    const words = if (leader) try alloc.alloc(u32, 4 + n * (4 + layers * k)) else null;
    defer if (words) |w| alloc.free(w);
    const predictions: ?[][4]u32 = if (words) |w| std.mem.bytesAsSlice([4]u32, std.mem.sliceAsBytes(w[4..][0 .. n * 4])) else null;
    if (predictions) |p| @memset(p, @splat(std.math.maxInt(u32)));

    var g = Graph.init(alloc, m.s);
    defer g.deinit();
    var hidden = h;
    try project(m, hidden, 0, predictions);
    for (1..@min(n, 4)) |depth| {
        const prev, const next = try inputs(&g, ids, hidden, @intCast(depth));
        hidden = try g.adopt(try head.block(m, &m.mtp.?, null, next, prev));
        try project(m, hidden, depth, predictions);
    }
    if (words) |w| {
        // Little-endian u32: header, [row, trunk/d1/d2/d3], then [layer, row, expert slot].
        w[0..4].* = .{ @intCast(n), pos, @intCast(layers), k };
        try routes.copy(n, k, w[4 + n * 4 ..]);
        const path = Options.probePath() orelse return error.GlmProbePath;
        if (path.len >= @import("../../env.zig").diag_value_max) return error.GlmProbePath;
        const io = std.Io.Threaded.global_single_threaded.io();
        const file = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = false });
        defer file.close(io);
        try file.writePositionalAll(io, std.mem.sliceAsBytes(w), try file.length(io));
    }
}

test "glm5_next pair: MTP depth one needs hidden p and token p+1" {
    const tokens = [_]u32{ 2, 5, 6, 11, 13, 17, 19 };
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(std.testing.allocator, s);
    defer g.deinit();
    const ids = try g.fromSlice(u32, &tokens, &.{ 1, tokens.len });
    const hidden = try g.reshape(ids, &.{ 1, tokens.len, 1 });
    const prev, const next = try inputs(&g, ids, hidden, 1);
    try ops.evalMany(&.{ prev, next });
    const h = mlx.mlx_array_data_uint32(prev) orelse return error.NoData;
    const id = mlx.mlx_array_data_uint32(next) orelse return error.NoData;
    try std.testing.expectEqual(tokens.len - 1, mlx.mlx_array_size(prev));
    try std.testing.expectEqual(tokens.len - 1, mlx.mlx_array_size(next));
    var accepted = [_]usize{ 0, 0, 0 };
    for (1..tokens.len - 1) |p| {
        const want = tokens[p] * 32 + tokens[p + 1];
        for ([_]u32{ h[p] * 32 + id[p], h[p] * 32 + id[p - 1], h[p - 1] * 32 + id[p] }, &accepted) |got, *count|
            count.* += @intFromBool(got == want);
    }
    try std.testing.expectEqual([_]usize{ tokens.len - 2, 0, 0 }, accepted);
}
