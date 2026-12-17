//! The selection uses MLX as its byte oracle. Integer stages use a stable bucket sort on the host.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const Graph = @import("../../mlx/ops.zig").Graph;
const kc = @import("../../sdk/testing/kernel_contract/root.zig");
const spec = kc.spec;
const metal = kc.metal;
const router = @import("router.zig");
const Array = mlx.mlx_array;

fn launch(comptime stage: router.Stage, bytes: u32) metal.Launch {
    return .{ .name = stage.name, .inputs = stage.inputs, .outputs = stage.outputs, .source = stage.body, .header = stage.header, .tg_bytes = bytes, .offline = false, .min_gen = 17 };
}

const select_launch = launch(router.route, 16 * 288 * 4);
const table_launch = launch(router.table, 288 * 4);
const place_launch = launch(router.place, 0);

fn slots(z: spec.Shape) usize {
    return z.rows * 8;
}

fn masks(z: spec.Shape) usize {
    return z.rows * 9;
}

const Select = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &select_launch,
    wrong_tie: bool,
    z: spec.Shape = undefined,
    args: [4]Array = undefined,

    pub fn deinit(c: *Select) void {
        c.rig.deinit();
    }
    pub fn geometry(c: *const Select, z: spec.Shape) ?metal.Geometry {
        const n: c_int = @intCast(z.rows);
        var g = metal.Geometry{ .grid = .{ @divTrunc(n + 15, 16) * 288, 1, 1 }, .tg = .{ 288, 1, 1 } };
        g.out(&.{ n, 8 }, .uint32);
        g.out(&.{ n, 8 }, .float32);
        g.out(&.{ 9, n }, .uint32);
        g.flag("WRONG_TIE", c.wrong_tie);
        return g;
    }
    pub fn prepare(c: *Select, z: spec.Shape, fill: spec.Fill, seed: u64) !bool {
        c.rig.reset();
        c.z = z;
        const x = try c.rig.a.alloc(u16, z.rows * 4096);
        defer c.rig.a.free(x);
        const w = try c.rig.a.alloc(u16, 288 * 4096);
        defer c.rig.a.free(w);
        var bias: [288]f32 = @splat(0);
        if (fill == .stress) {
            @memset(x, spec.toBf16(1));
            @memset(w, 0);
            w[0] = spec.toBf16(4096);
            w[1] = spec.toBf16(1);
            w[2] = spec.toBf16(-4096);
        } else {
            var prng = std.Random.DefaultPrng.init(seed);
            const r = prng.random();
            for (x) |*v| v.* = spec.toBf16(r.floatNorm(f32));
            for (w) |*v| v.* = spec.toBf16(r.floatNorm(f32) / 64);
            @memset(x[0..4096], 0);
            if (fill == .nonfinite) {
                x[4096] = spec.toBf16(std.math.nan(f32));
                x[8192] = spec.toBf16(std.math.inf(f32));
                x[12288] = spec.toBf16(-std.math.inf(f32));
                bias[0] = std.math.nan(f32);
                bias[1] = -std.math.inf(f32);
            }
        }
        c.args = .{
            try c.rig.inputRaw(.bfloat16, &.{ @intCast(z.rows), 4096 }, std.mem.sliceAsBytes(x)),
            try c.rig.inputRaw(.bfloat16, &.{ 288, 4096 }, std.mem.sliceAsBytes(w)),
            try c.rig.inputRaw(.float32, &.{288}, std.mem.asBytes(&bias)),
            try c.rig.input(.float32, &.{2}, &.{ 2.5, router.eps }),
        };
        return true;
    }
    pub fn run(c: *Select) !void {
        try c.rig.launch(c.launch, c.geometry(c.z).?, &c.args);
    }
    pub fn count(c: *const Select) usize {
        return 25 * c.z.rows;
    }
    pub fn replaced(c: *Select) ![]const u8 {
        var g = Graph.init(c.rig.a, c.rig.stream());
        defer g.deinit();
        const wide = try g.transpose(try g.astype(c.args[1], .float32), &.{ 1, 0 });
        const r = try router.stock(&g, c.args[0], wide, c.args[2], 8, 2.5);
        const ids = try g.contiguous(r.ids);
        try mlx.check(mlx.mlx_array_eval(ids));
        const values = mlx.mlx_array_data_uint32(ids) orelse return error.NoData;
        const mask = try c.rig.a.alloc(u32, c.z.rows * 9);
        defer c.rig.a.free(mask);
        @memset(mask, 0);
        for (values[0..slots(c.z)], 0..) |e, i| mask[(e / 32) * c.z.rows + i / 8] |= @as(u32, 1) << @truncate(e);
        const bits = try g.adopt(mlx.mlx_array_new_data(mask.ptr, &.{ 9, @intCast(c.z.rows) }, 2, .uint32));
        return c.rig.bytesOf(&.{ ids, r.weights, bits });
    }
    pub fn check(c: *Select, _: spec.Gate) !?[]const u8 {
        if (!std.mem.eql(u8, c.rig.outputBytes(), try c.replaced())) return "NaN selection, weights or masks differ from MLX";
        return null;
    }
    pub fn reference(c: *Select, want: []f64, mag: []f64) !void {
        @memset(mag, 0);
        try c.simulate(.none, .sequential, want);
    }
    // Only the first dot is nonzero. Its cancellation changes the first weight at lower precision.
    pub fn simulate(c: *Select, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        var terms: [4096]f64 = @splat(0);
        terms[0..3].* = .{ 4096, 1, -4096 };
        const score = 1 / (1 + @exp(-spec.sumIn(acc, order, &terms)));
        const n = slots(c.z);
        for (0..n) |i| {
            out[i] = @floatFromInt(i % 8);
            out[n + i] = (if (i % 8 == 0) score else 0.5) / (score + 3.5) * 2.5;
        }
        @memset(out[2 * n ..], 0);
        @memset(out[2 * n ..][0..c.z.rows], 255);
    }
};

const Buckets = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    z: spec.Shape = undefined,
    args: [4]Array = undefined,
    expected: []u32 = &.{},

    pub fn deinit(c: *Buckets) void {
        c.rig.a.free(c.expected);
        c.rig.deinit();
    }
    pub fn geometry(c: *const Buckets, z: spec.Shape) ?metal.Geometry {
        const n: c_int = @intCast(z.rows);
        if (c.launch == &place_launch) {
            var g = metal.Geometry{ .grid = .{ n * 8, 1, 1 }, .tg = .{ 128, 1, 1 } };
            g.out(&.{n * 8}, .uint32);
            return g;
        }
        var g = metal.Geometry{ .grid = .{ 288, 1, 1 }, .tg = .{ 288, 1, 1 } };
        for (0..2) |_| g.out(&.{ 288, @divTrunc(n + 31, 32) }, .uint32);
        for (0..3) |_| g.out(&.{289}, .int32);
        g.int("TILE", z.k);
        return g;
    }
    pub fn prepare(c: *Buckets, z: spec.Shape, _: spec.Fill, seed: u64) !bool {
        c.rig.reset();
        c.z = z;
        const n = z.rows;
        const nb = (n + 31) / 32;
        var arena = std.heap.ArenaAllocator.init(c.rig.a);
        defer arena.deinit();
        const a = arena.allocator();
        const ids = try a.alloc(u32, n * 8);
        const mask = try a.alloc(u32, 9 * n);
        @memset(mask, 0);
        const data = try a.alloc(u32, 2 * nb * 288 + 3 * 289);
        @memset(data, 0);
        const bits = data[0 .. 288 * nb];
        const before = data[bits.len..][0..bits.len];
        const offs = data[2 * bits.len ..][0..289];
        const tiles = data[2 * bits.len + 289 ..][0..289];
        const pairs = data[2 * bits.len + 578 ..];
        var prng = std.Random.DefaultPrng.init(seed);
        for (0..n) |r| {
            const start = prng.random().uintLessThan(u32, 287);
            for (0..8) |j| {
                const e = if (j == 0) 287 else (start + @as(u32, @intCast(j))) % 287;
                ids[r * 8 + j] = e;
                mask[e / 32 * n + r] |= @as(u32, 1) << @truncate(e);
                bits[e * nb + r / 32] |= @as(u32, 1) << @truncate(r);
                offs[e + 1] += 1;
            }
        }
        for (0..288) |e| {
            var total: u32 = 0;
            for (0..nb) |b| {
                before[e * nb + b] = total;
                total += @popCount(bits[e * nb + b]);
            }
            const len = offs[e + 1];
            tiles[e + 1] = tiles[e] + @as(u32, @intCast((len + z.k - 1) / z.k));
            pairs[e + 1] = pairs[e] + (len + 63) / 64;
            offs[e + 1] += offs[e];
        }
        c.rig.a.free(c.expected);
        c.expected = &.{};
        if (c.launch == &table_launch) {
            c.args[0] = try c.rig.inputRaw(.uint32, &.{ 9, @intCast(n) }, std.mem.sliceAsBytes(mask));
            c.expected = try c.rig.a.dupe(u32, data);
        } else {
            const shape = [_]c_int{ 288, @intCast(nb) };
            c.args = .{
                try c.rig.inputRaw(.uint32, &.{ @intCast(n), 8 }, std.mem.sliceAsBytes(ids)),
                try c.rig.inputRaw(.uint32, &shape, std.mem.sliceAsBytes(bits)),
                try c.rig.inputRaw(.uint32, &shape, std.mem.sliceAsBytes(before)),
                try c.rig.inputRaw(.int32, &.{289}, std.mem.sliceAsBytes(offs)),
            };
            c.expected = try c.rig.a.alloc(u32, ids.len);
            for (ids, 0..) |e, slot| {
                c.expected[offs[e]] = @intCast(slot);
                offs[e] += 1;
            }
        }
        return true;
    }
    pub fn run(c: *Buckets) !void {
        try c.rig.launch(c.launch, c.geometry(c.z).?, c.args[0..c.launch.inputs.len]);
    }
    pub fn count(c: *const Buckets) usize {
        return c.expected.len;
    }
    pub fn reference(c: *Buckets, want: []f64, mag: []f64) !void {
        for (want, c.expected) |*v, e| v.* = @floatFromInt(e);
        @memset(mag, 0);
    }
    pub fn check(c: *Buckets, _: spec.Gate) !?[]const u8 {
        if (!std.mem.eql(u8, c.rig.outputBytes(), std.mem.sliceAsBytes(c.expected))) return "stable expert buckets differ";
        return null;
    }
};

fn depth(z: spec.Shape) usize {
    return z.k + 8;
}

pub fn register(set: *kc.Set) !void {
    inline for (.{ false, true }) |wrong| {
        try set.add(Select, .{ .rig = metal.Rig.init(set.a), .wrong_tie = wrong }, .{
            .name = "glm5_next pair: route selection" ++ if (wrong) " upper lane" else "",
            .nax = true,
            .accum = .f32,
            .ops = 16,
            .depth = depth,
            .out = .u32,
            .outs = &.{ .{ .elem = .u32, .count = slots }, .{ .elem = .f32, .count = slots }, .{ .elem = .u32, .count = masks } },
            .nan = .{ .stated = "NaNs sort after all numeric keys, with equal keys in expert order" },
            .replaces = "MLX sigmoid, biased argsort and normalization",
            .tiles = .{ .{ .size = 16 }, .{}, .{} },
            .served = &.{ .{ .rows = 17, .n = 288, .k = 4096 }, .{ .rows = 35, .n = 288, .k = 4096 } },
        }, if (wrong) .shapes else null);
    }
    inline for (.{ &table_launch, &place_launch }) |l| {
        try set.add(Buckets, .{ .rig = metal.Rig.init(set.a), .launch = l }, .{
            .name = "glm5_next pair: " ++ l.name,
            .nax = true,
            .accum = .none,
            .depth = depth,
            .out = .u32,
            .nan = .{ .stated = "integer masks and slot indices" },
            .tiles = .{ .{ .size = 32 }, .{}, .{} },
            .served = &.{ .{ .rows = 35, .n = 288, .k = 16 }, .{ .rows = 2049, .n = 288, .k = 32 }, .{ .rows = 8192, .n = 288, .k = 64 } },
        }, null);
    }
}
