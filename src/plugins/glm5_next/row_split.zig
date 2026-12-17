//! Two-span GLM prompt scheduling and row transfers. All exchanges are ordered on the CPU stream.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const Graph = ops.Graph;
const Array = mlx.mlx_array;
const pair = @import("pair.zig");
const trunk = @import("../../sdk/bases/kda_hybrid/trunk.zig");
const prefill = @import("../../sdk/bases/kda_hybrid/pair_prefill.zig");
const Mode = prefill.RowSplit;
const Hold = prefill.Hold;
const fp = @import("../../sdk/quant/fp8_dynamic.zig");

const abi = @import("../../abi/plugin.zig");
const glm = @import("glm5_next.zig");
const moe = @import("moe_fused.zig");

pub fn drive(p: anytype, count: usize, hold: Hold) !void {
    var previous: Array = .{};
    try p.rows(0, 0);
    for (0..count) |i| {
        // Only complete layers after layer zero. A trimmed tail ends with attention alone.
        const wait = i >= 2 and i / 2 < count / 2 and (hold == .all or (hold == .attention and i % 2 == 0));
        try p.first(0, i, if (wait) previous else .{});
        try p.rows(1, i);
        previous = try p.second(0, i);
        try p.reduce(0, i);
        try p.first(1, i, if (wait) previous else .{});
        try p.rows(0, i + 1);
        previous = try p.second(1, i);
        try p.reduce(1, i);
    }
    try p.rows(1, count);
}

pub const Slice = struct {
    n: c_int,
    start: c_int,
    h: c_int,

    pub fn init(n: c_int, rank: u32) Slice {
        const h = @divTrunc(n + 1, 2);
        return .{ .n = n, .start = if (rank == 0) 0 else n - h, .h = h };
    }

    pub fn own(r: Slice, g: *Graph, x: Array, axis: usize) !Array {
        return g.sliceAxis(x, axis, r.start, r.start + r.h);
    }

    pub fn padded(r: Slice, g: *Graph, x: Array) !Array {
        if (r.h * 2 == r.n) return x;
        return g.concat(&.{ try g.sliceAxis(x, 0, 0, r.h), try g.sliceAxis(x, 0, r.h - 1, r.n) }, 0);
    }

    fn gather(r: Slice, g: *Graph, d: *const abi.DistOps, x: Array) !Array {
        const local = if (mlx.getShape(x)[0] == r.h) x else try r.own(g, x, 0);
        return transfer(g, d, try g.contiguous(local), false);
    }

    fn unpad(r: Slice, g: *Graph, all: Array) !Array {
        if (r.h * 2 == r.n) return all;
        return g.concat(&.{ try g.sliceAxis(all, 0, 0, r.h), try g.sliceAxis(all, 0, r.h + 1, 2 * r.h) }, 0);
    }

    pub fn sum(r: Slice, g: *Graph, m: *trunk.Model, part: Array, mode: Mode) !Array {
        const input = try g.reshape(try g.astype(part, pair.transport(m.pair_options, r.n)), &.{ r.n, -1 });
        const full = if (mode == .split)
            try transfer(g, &m.dist.?, try r.padded(g, input), true)
        else
            try pair.sum(g, m, input, r.n);
        return g.reshape(full, &.{ 1, -1, @intCast(m.c.hidden_size) });
    }
};

fn transfer(g: *Graph, d: *const abi.DistOps, input: Array, comptime scatter: bool) !Array {
    const op = if (scatter) d.sum_scatter orelse return error.GlmCollectiveFailed else d.all_gather;
    var out: abi.Array = .{};
    try ops.asyncMany(&.{input});
    const v = op(d.ctx, .{ .ctx = input.ctx }, &out);
    if (!v.isOk() or out.ctx == null) return error.GlmCollectiveFailed;
    const result = try g.adopt(.{ .ctx = out.ctx });
    try ops.asyncMany(&.{result});
    return result;
}

fn view(g: *Graph, x: Array, dtype: mlx.mlx_dtype) !Array {
    return g.call(mlx.mlx_view, .{ x, dtype });
}

fn columns(g: *Graph, x: Array, lo: c_int, hi: c_int) !Array {
    return g.contiguous(try g.sliceAxis(x, 1, lo, hi));
}

// Direct kernels store all code rows before all scales. Only the wire uses one record per row.
fn records(g: *Graph, q: Array, n: c_int, blocks: c_int) !Array {
    if (mlx.getShape(q).len == 3) return g.reshape(q, &.{ n, -1 });
    const flat = try g.reshape(q, &.{-1});
    const end = n * blocks * 32;
    return g.concat(&.{
        try g.reshape(try g.sliceAxis(flat, 0, 0, end), &.{ n, -1 }),
        try g.reshape(try g.sliceAxis(flat, 0, end, end + n * blocks), &.{ n, -1 }),
    }, 1);
}

fn planes(g: *Graph, data: Array, n: c_int, blocks: c_int, direct: bool) !Array {
    if (!direct) return g.reshape(try columns(g, data, 0, blocks * 33), &.{ n, blocks, 33 });
    const codes = try g.reshape(try g.sliceAxis(data, 1, 0, blocks * 32), &.{-1});
    const scales = try g.reshape(try g.sliceAxis(data, 1, blocks * 32, blocks * 33), &.{-1});
    return g.reshape(try g.concat(&.{ codes, scales }, 0), &.{ n, -1 });
}

pub const Input = struct {
    x: Array,
    ids: ?Array = null,
    weights: Array = .{},
    gemm: fp.Gemm = .baseline,
    blocks: c_int = 0,
    top_k: c_int = 0,

    pub fn ready(in: Input, g: *Graph, r: Slice, mode: Mode, previous: Array) !Input {
        var input = in;
        if (previous.ctx != null) {
            const dep = try readOne(g, previous);
            input.x = try g.adopt(try glm.withDependency(in.x, dep));
            if (in.ids) |ids| input.ids = try g.adopt(try glm.withDependency(ids, dep));
        }
        if (mode == .order) return input;
        const all = try r.unpad(g, input.x);
        if (in.blocks == 0) return .{ .x = try g.reshape(all, &.{ 1, r.n, -1 }) };
        input.x = try planes(g, all, r.n, in.blocks, in.gemm.planes());
        if (in.top_k != 0) {
            const off = in.blocks * 33;
            input.ids = try columns(g, all, off, off + in.top_k);
            input.weights = try view(g, try columns(g, all, off + in.top_k, off + 2 * in.top_k), .float32);
        }
        return input;
    }
};

// A slice or mlx_copy can alias the source. Take dispatches a gather, and depends puts
// it before the projections in the same async eval even when MLX reverses its tape.
pub fn readOne(g: *Graph, previous: Array) !Array {
    const zero = try g.adopt(mlx.mlx_array_new_int(0));
    return g.call(mlx.mlx_take, .{ previous, zero });
}

pub fn prepare(g: *Graph, m: *trunk.Model, r: Slice, lw: *const trunk.Layer, attn: bool, x: Array, mode: Mode) !Input {
    const n = mlx.getShape(x)[1];
    const row = try g.reshape(x, &.{ n, -1 });
    const dist = &m.dist.?;
    if (attn) {
        if (mode == .order) {
            try ops.asyncMany(&.{x});
            return .{ .x = x };
        }
        return .{ .x = try r.gather(g, dist, row) };
    }
    const gemm = m.pair_options.gemm(@intCast(r.n), @import("../../mlx/device.zig").naxAvailable());
    const routed = lw.mlp == .moe;
    const picked = if (routed) try pair.select(g, m, lw, row, gemm) else null;
    const q = try g.adopt(try fp.quantizeGrouped(row, routed, if (routed) gemm else gemm.dense(), m.wide_quant, m.s));
    if (mode == .order) {
        if (picked) |sel| {
            try ops.asyncMany(&.{ q, sel.ids, sel.weights });
            return .{ .x = q, .ids = sel.ids, .weights = sel.weights, .gemm = gemm };
        }
        try ops.asyncMany(&.{q});
        return .{ .x = q, .gemm = gemm };
    }
    const blocks = @divExact(mlx.getShape(row)[1], 128);
    const record = try records(g, q, n, blocks);
    const data = if (picked) |sel| try g.concat(&.{ record, sel.ids, try view(g, sel.weights, .uint32) }, 1) else record;
    return .{
        .x = try r.gather(g, dist, data),
        .gemm = gemm,
        .blocks = blocks,
        .top_k = if (picked) |sel| mlx.getShape(sel.ids)[1] else 0,
    };
}

pub fn experts(g: *Graph, m: *trunk.Model, lw: *const trunk.Layer, input: Input) !Array {
    const q = input.x;
    const rows = mlx.getShape(q)[0];
    const mode = input.gemm;
    const dt = pair.transport(m.pair_options, rows);
    const dense = moe.Prompt{ .mode = mode.dense(), .quant = q, .wide_quant = m.wide_quant, .dtype = dt, .submit_gate = true };
    switch (lw.mlp) {
        .dense => |*w| return pair.partials(g, q, null, w, dense),
        .moe => |*w| {
            const shared = try pair.partials(g, q, null, &w.shared.?, .{ .mode = mode.dense(), .quant = q, .wide_quant = m.wide_quant });
            const routed = try pair.partials(g, q, input.ids.?, w, .{
                .mode = mode,
                .quant = q,
                .paired_down = m.pair_options.pairedDown(mode),
                .wide_quant = m.wide_quant,
                .submit_gate = true,
                .shared = shared,
            });
            return if (m.pair_options.combine(@intCast(rows)))
                g.adopt(try moe.combine(m.s, routed, input.weights, shared, dt))
            else
                moe.combineOps(g, routed, input.weights, shared);
        },
    }
}

// Rank 1 owns the last row. Pack its stream and both FP32 gates in one gather.
pub fn last(g: *Graph, d: *const abi.DistOps, stream: Array, gates: ?*glm.Collapsed) !Array {
    const shape = mlx.getShape(stream);
    const n = shape[1];
    const row = try g.sliceAxis(stream, 1, n - 1, n);
    const words = try g.reshape(try view(g, row, .uint32), &.{ 1, -1 });
    const w = mlx.getShape(words)[1];
    const data = if (gates) |c| try g.concat(&.{
        words,
        try view(g, try g.reshape(try g.sliceAxis(c.post, 1, n - 1, n), &.{ 1, -1 }), .uint32),
        try view(g, try g.reshape(try g.sliceAxis(c.comb, 1, n - 1, n), &.{ 1, -1 }), .uint32),
    }, 1) else words;
    const both = try transfer(g, d, data, false);
    const end = try g.sliceAxis(both, 0, 1, 2);
    if (gates) |c| {
        const post = try view(g, try columns(g, end, w, w + glm.HC), .float32);
        const comb = try view(g, try columns(g, end, w + glm.HC, w + glm.HC + glm.HC * glm.HC), .float32);
        try mlx.check(mlx.mlx_array_set(&c.post, try g.reshape(post, &.{ 1, 1, glm.HC })));
        try mlx.check(mlx.mlx_array_set(&c.comb, try g.reshape(comb, &.{ 1, 1, glm.HC, glm.HC })));
    }
    return g.reshape(try view(g, try columns(g, end, 0, w), .bfloat16), &.{ 1, 1, glm.HC, shape[3] });
}

test "glm5_next pair: three sublayers interleave row work and exchanges between branch halves" {
    const Probe = struct {
        events: [128]u8 = undefined,
        n: usize = 0,
        fn event(p: *@This(), span: usize, i: usize, what: u8) void {
            p.events[p.n..][0..3].* = .{ "AB"[span], '0' + @as(u8, @intCast(i)), what };
            p.n += 3;
        }
        pub fn rows(p: *@This(), span: usize, i: usize) !void {
            p.event(span, i, 'r');
            if (i < 3) p.event(span, i, 'g');
        }
        pub fn first(p: *@This(), span: usize, i: usize, _: Array) !void {
            p.event(span, i, 'f');
        }
        pub fn second(p: *@This(), span: usize, i: usize) !Array {
            p.event(span, i, 's');
            return .{};
        }
        pub fn reduce(p: *@This(), span: usize, i: usize) !void {
            p.event(span, i, 'x');
        }
    };
    var p: Probe = .{};
    try drive(&p, 3, .off);
    const expected = "A0rA0g" ++
        "A0fB0rB0gA0sA0xB0fA1rA1gB0sB0x" ++
        "A1fB1rB1gA1sA1xB1fA2rA2gB1sB1x" ++
        "A2fB2rB2gA2sA2xB2fA3rB2sB2xB3r";
    try std.testing.expectEqualStrings(expected, p.events[0..p.n]);
}

test "glm5_next pair: odd splits duplicate exactly the middle row" {
    for ([_]c_int{ 35, 2048, 2049, 4096, 8191, 8192 }) |n| {
        const a = Slice.init(n, 0);
        const b = Slice.init(n, 1);
        try std.testing.expectEqual(a.h, b.h);
        try std.testing.expectEqual(0, a.start);
        try std.testing.expectEqual(n, b.start + b.h);
        try std.testing.expectEqual(@rem(n, 2), a.h - b.start);
    }
}

test "glm5_next pair: release expert records keep 1024 code words and 32 scales ahead of the route" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(std.testing.allocator, s);
    defer g.deinit();
    const n = 35;
    var flat: [n * 1056]u32 = undefined;
    var expected: [n][1072]u32 = undefined;
    for (&flat, 0..) |*x, i| x.* = @intCast(i + 1);
    for (&expected, 0..) |*row, i| {
        row[0..1024].* = flat[i * 1024 ..][0..1024].*;
        row[1024..1056].* = flat[n * 1024 + i * 32 ..][0..32].*;
        row[1056..].* = @splat(0);
    }
    const q = try g.adopt(mlx.mlx_array_new_data(&flat, &.{ n, 1056 }, 2, .uint32));
    const want = try g.adopt(mlx.mlx_array_new_data(&expected, &.{ n, 1072 }, 2, .uint32));
    const data = try g.concat(&.{ try records(&g, q, n, 32), try g.zeros(&.{ n, 16 }, .uint32) }, 1);
    try ops.expectBitEqual(data, want);
    try ops.expectBitEqual(try planes(&g, data, n, 32, true), q);
}

test "glm5_next pair: hold reads the preceding second half across spans, except layer zero and the trimmed tail" {
    const Probe = struct {
        outputs: [14]u8 = undefined,
        inputs: [14]Array = @splat(.{}),
        pub fn rows(_: *@This(), _: usize, _: usize) !void {}
        pub fn first(p: *@This(), j: usize, i: usize, previous: Array) !void {
            p.inputs[2 * i + j] = previous;
        }
        pub fn second(p: *@This(), j: usize, i: usize) !Array {
            return .{ .ctx = &p.outputs[2 * i + j] };
        }
        pub fn reduce(_: *@This(), _: usize, _: usize) !void {}

        fn matches(p: *@This(), hold: Hold) bool {
            for (p.inputs, 0..) |input, k| {
                const expected: ?*anyopaque = switch (k) {
                    4, 5, 8, 9 => if (hold != .off) &p.outputs[k - 1] else null,
                    6, 7, 10, 11 => if (hold == .all) &p.outputs[k - 1] else null,
                    else => null,
                };
                if (input.ctx != expected) return false;
            }
            return true;
        }
    };
    var p: Probe = .{};
    for (std.enums.values(Hold)) |hold| {
        try drive(&p, 7, hold);
        try std.testing.expect(p.matches(hold));
        p.inputs[4].ctx = &p.outputs[2];
        try std.testing.expect(!p.matches(hold));
    }
}

test "glm5_next pair: evaluating either first half input reads the held part and leaves an unrelated part lazy" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    for ([_]bool{ false, true }) |route| {
        var g = Graph.init(std.testing.allocator, s);
        defer g.deinit();
        const x = try g.zeros(&.{ 17, 33 }, .uint32);
        const ids = try g.zeros(&.{ 17, 8 }, .uint32);
        const input = Input{ .x = x, .ids = ids };
        const other = try g.zeros(&.{ 1, 17, 128 }, .bfloat16);
        const unrelated = try g.zeros(&.{ 1, 17, 128 }, .bfloat16);
        const held = try input.ready(&g, Slice.init(17, 0), .order, other);
        const result = if (route) held.ids.? else held.x;
        try std.testing.expect(!mlx.arrayIsAvailable(other));
        try ops.asyncMany(&.{result});
        try ops.eval(result);
        try std.testing.expect(mlx.arrayIsAvailable(other));
        try std.testing.expect(!mlx.arrayIsAvailable(unrelated));
        try ops.expectBitEqual(result, if (route) ids else x);
        const copy = try readOne(&g, other);
        try ops.eval(copy);
        try std.testing.expectEqual(1, mlx.mlx_array_size(copy));
        const value = mlx.mlx_array_data_bfloat16(copy) orelse return error.NoData;
        try std.testing.expect(value != mlx.mlx_array_data_bfloat16(other).?);
    }
}
