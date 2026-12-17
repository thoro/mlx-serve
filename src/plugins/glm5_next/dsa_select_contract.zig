//! A row's sorted pool IDs must agree with the stable partition of negated scores.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const kc = @import("../../sdk/testing/kernel_contract/root.zig");
const spec = kc.spec;
const metal = kc.metal;
const glm = @import("glm5_next.zig");

fn fillScores(scores: []f32, pools: usize, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    prng.random().bytes(std.mem.sliceAsBytes(scores));
    for (0..scores.len / pools) |r| {
        const row = scores[r * pools ..][0..pools];
        for (row, 0..) |*x, i| {
            const random: f32 = @floatFromInt(@as(i32, @bitCast(x.*)) >> 8);
            x.* = switch (r) {
                0 => if (i == pools - 1) 2 else 1,
                1 => if (i == pools - 1) @bitCast(@as(u32, 0x3f800001)) else 1,
                2 => if (i == 0) std.math.nan(f32) else if (i == 1) -std.math.inf(f32) else random,
                3 => if (i < 9) std.math.inf(f32) else if (i % 2 == 0) std.math.nan(f32) else -std.math.nan(f32),
                4 => 7,
                5...9 => if (i < ([_]usize{ 0, 1, 511, 512, 513 })[r - 5]) random else -1e30,
                10 => if (i % 2 == 0) -0.0 else 0.0,
                11 => random,
                else => if (i % 10 == 0) 0 else random,
            };
        }
    }
}

const launch = metal.Launch{
    .name = "glm5_dsa_select",
    .inputs = &.{ "scores", "dims" },
    .outputs = &.{"out"},
    .source = glm.select_source,
    .header = glm.select_header,
    .tg_bytes = (256 + 3 + 8 + 8) * 4,
    .m1 = 256,
    .m2 = 256,
};

const Select = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &launch,
    plant: enum { none, extra_tie, skip_byte },
    z: spec.Shape = undefined,
    args: [2]mlx.mlx_array = undefined,
    scores: []f32 = &.{},

    pub fn deinit(c: *Select) void {
        c.rig.a.free(c.scores);
        c.rig.deinit();
    }
    pub fn geometry(c: *const Select, z: spec.Shape) ?metal.Geometry {
        if (z.rows == 0 or z.k != 512 or z.n <= z.k) return null;
        const rows: c_int = @intCast(z.rows);
        var g = metal.Geometry{ .grid = .{ rows * 256, 1, 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{ 1, rows, 512 }, .int32);
        g.flag("EXTRA_TIE", c.plant == .extra_tie);
        g.int("PASSES", if (c.plant == .skip_byte) @as(u32, 3) else 4);
        return g;
    }
    pub fn prepare(c: *Select, z: spec.Shape, _: spec.Fill, seed: u64) !bool {
        if (c.geometry(z) == null) return false;
        c.rig.reset();
        c.z = z;
        c.rig.a.free(c.scores);
        c.scores = &.{};
        c.scores = try c.rig.a.alloc(f32, z.rows * z.n);
        fillScores(c.scores, z.n, seed);
        c.args = .{
            try c.rig.inputRaw(.float32, &.{ 1, @intCast(z.rows), @intCast(z.n) }, std.mem.sliceAsBytes(c.scores)),
            try c.rig.input(.int32, &.{1}, &.{@floatFromInt(z.n)}),
        };
        return true;
    }
    pub fn count(c: *const Select) usize {
        return c.z.rows * 512;
    }
    pub fn run(c: *Select) !void {
        try c.rig.launch(c.launch, c.geometry(c.z).?, &c.args);
    }
    pub fn replaced(c: *Select) ![]const u8 {
        const ids = try glm.sortPools(c.rig.stream(), c.args[0], 512);
        defer _ = mlx.mlx_array_free(ids);
        return c.rig.bytesOf(&.{ids});
    }
    fn higher(row: []const f32, a: u32, b: u32) bool {
        const x: f64 = row[a];
        const y: f64 = row[b];
        if (std.math.isNan(x)) return std.math.isNan(y) and a < b;
        return std.math.isNan(y) or x > y or (x == y and a < b);
    }
    pub fn reference(c: *Select, want: []f64, mag: []f64) !void {
        const ids = try c.rig.a.alloc(u32, c.z.n);
        defer c.rig.a.free(ids);
        @memset(mag, 0);
        for (0..c.z.rows) |r| {
            for (ids, 0..) |*id, i| id.* = @intCast(i);
            std.mem.sortUnstable(u32, ids, c.scores[r * ids.len ..], higher);
            std.mem.sortUnstable(u32, ids[0..512], {}, std.sort.asc(u32));
            for (ids[0..512], want[r * 512 ..][0..512]) |id, *v| v.* = @floatFromInt(id);
        }
    }
    pub fn check(c: *Select, _: spec.Gate) !?[]const u8 {
        const buf = try c.rig.a.alloc(f64, 2 * c.count());
        defer c.rig.a.free(buf);
        try c.reference(buf[0..c.count()], buf[c.count()..]);
        for (buf[0..c.count()], 0..) |v, i| {
            if (v != spec.read(.u32, c.rig.outputBytes(), i)) return "pool order differs from score descending, NaNs last, lower ID first";
        }
        return null;
    }
};

fn depth(_: spec.Shape) usize {
    return 0;
}

pub fn register(set: *kc.Set) !void {
    inline for (std.enums.values(@FieldType(Select, "plant"))) |plant| {
        try set.add(Select, .{ .rig = metal.Rig.init(set.a), .plant = plant }, .{
            .name = "glm5_next pair: DSA select " ++ @tagName(plant),
            .accum = .none,
            .depth = depth,
            .out = .u32,
            .nan = .{ .stated = "NaNs follow all numeric scores, ties use the lower pool ID" },
            .replaces = "negative, argpartition, slice, cast and ID sort",
            .tiles = .{ .{}, .{ .size = 1024, .min = 513 }, .{} },
            .served = &.{ .{ .rows = 17, .n = 513, .k = 512 }, .{ .rows = 35, .n = 2049, .k = 512 } },
        }, if (plant == .none) null else .shapes);
    }
}

test "glm5_next pair: DSA contract permits the eight-row nonfinite check" {
    const t = std.testing;
    const c = Select{ .rig = metal.Rig.init(t.allocator), .plant = .none };
    try t.expect(c.geometry(.{ .rows = 8, .n = 513, .k = 512 }) != null);
    try t.expect(c.geometry(.{ .rows = 17, .n = 512, .k = 512 }) == null);
    var scores: [8 * 513]f32 = undefined;
    fillScores(&scores, 513, 7);
    try t.expect(std.math.isNan(scores[2 * 513]));
    try t.expectEqual(-std.math.inf(f32), scores[2 * 513 + 1]);
    try t.expectEqual(std.math.inf(f32), scores[3 * 513]);
}

test "glm5_next pair: DSA selector catches an extra tie and a missing histogram pass" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const t = std.testing;
    var set = kc.Set.init(t.allocator);
    defer set.deinit();
    try register(&set);
    var tally: kc.gates.Tally = .{};
    try kc.gates.runAll(t.allocator, set.kernels.items, 53, &tally);
    try t.expectEqual(1, tally.passed);
    try t.expectEqual(2, tally.caught);
    for (set.kernels.items) |k| {
        if (k.control != null) continue;
        const c: *Select = @ptrCast(@alignCast(k.ctx));
        for (k.spec.served) |z| {
            try t.expect(try c.prepare(z, .random, 7));
            try c.run();
            const out = try glm.selectPools(c.rig.stream(), c.args[0]);
            defer _ = mlx.mlx_array_free(out);
            try t.expectEqualSlices(u8, c.rig.outputBytes(), try c.rig.bytesOf(&.{out}));
        }
    }
}

test "glm5_next pair: DSA selection matches partition bytes at every pool and query width" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const pending = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(pending);
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    for ([_]usize{ 513, 1024, 2047, 2048, 2049, 8190, 16384, 65536 }) |pools| {
        for ([_]usize{ 17, 35, 2048 }) |rows| {
            var g = ops.Graph.init(std.testing.allocator, s);
            defer g.deinit();
            const scores = try std.testing.allocator.alloc(f32, rows * pools);
            defer std.testing.allocator.free(scores);
            fillScores(scores, pools, 53);
            const x = try g.fromSlice(f32, scores, &.{ 1, @intCast(rows), @intCast(pools) });
            const want = try g.adopt(try glm.sortPools(s, x, 512));
            const got = try g.adopt(try glm.selectPools(s, x));
            try ops.expectBitEqual(got, want);
        }
    }
}
