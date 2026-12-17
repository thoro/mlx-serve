//! One-row radix selection, including the chronological expansion and unfinished pool.
const std = @import("std");
const t = std.testing;
const mlx = @import("../../mlx/ffi.zig");
const kc = @import("../../sdk/testing/kernel_contract/root.zig");
const spec = kc.spec;
const metal = kc.metal;
const glm = @import("glm5_next.zig");

fn pipeline(comptime name: [:0]const u8, comptime flags: []const u8) metal.Launch {
    return .{
        .name = name,
        .inputs = &.{ "scores", "dims" },
        .outputs = &.{"out"},
        .source = glm.TOPK_EXPAND_SOURCE,
        .header = flags ++ glm.TOPK_EXPAND_HEADER,
        .tg_bytes = (256 + 3 + 64) * 4,
        .m1 = 1024,
        .m2 = 1024,
    };
}
const scan = pipeline("glm5_dsa_topk_expand", "");
const serial = pipeline("glm5_serial_bins", "#define GLM_SERIAL_SCAN\n");
const broken = pipeline("glm5_missing_groups", "#define GLM_OMIT_TOTALS\n");

const Order = struct {
    scores: []const f32,
    fn key(x: f32) u32 {
        const bits: u32 = @bitCast(x);
        return if (bits >> 31 != 0) ~bits else bits | 0x80000000;
    }
    fn before(o: Order, i: u32, j: u32) bool {
        const x = key(o.scores[i]);
        const y = key(o.scores[j]);
        return if (x != y) x > y else i < j;
    }
};

const Pools = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    z: spec.Shape = undefined,
    args: [2]mlx.mlx_array = undefined,
    want: []i32 = &.{},

    pub fn deinit(c: *Pools) void {
        c.rig.a.free(c.want);
        c.rig.deinit();
    }
    pub fn geometry(_: *const Pools, z: spec.Shape) ?metal.Geometry {
        if (z.k == 0 or z.k > z.n) return null;
        const top: c_int = @intCast(z.k * 4);
        var g = metal.Geometry{ .grid = .{ 1024, 1, 1 }, .tg = .{ 1024, 1, 1 }, .poison = -2 };
        g.out(&.{ 1, 1, top + 3 }, .int32);
        g.int("SEL_K", z.k);
        g.int("KPOOL", 4);
        g.int("TOPK_W", top);
        g.int("TAIL_W", 3);
        g.int("OUT_W", top + 3);
        return g;
    }
    pub fn prepare(c: *Pools, z: spec.Shape, fill: spec.Fill, seed: u64) !bool {
        if (c.geometry(z) == null) return false;
        const scores = try c.rig.a.alloc(f32, z.n);
        defer c.rig.a.free(scores);
        var prng = std.Random.DefaultPrng.init(seed);
        for (scores) |*s| s.* = prng.random().floatNorm(f32);
        if (fill == .nonfinite) {
            scores[0] = std.math.nan(f32);
            scores[1] = std.math.inf(f32);
            scores[2] = -std.math.inf(f32);
        } else if (c.launch == &broken) {
            // One bin in each of two groups, only the lower bin can reach k on its own.
            @memset(scores, -1);
            @memset(scores[z.n - 64 ..], 1);
        }
        try c.bind(scores, z.k, @intCast(z.n * 4 + 1));
        return true;
    }
    fn bind(c: *Pools, scores: []const f32, k: usize, pos: i32) !void {
        c.rig.reset();
        c.z = .{ .rows = 1, .n = scores.len, .k = k };
        const p: i32 = @intCast(scores.len);
        c.args = .{
            try c.rig.inputRaw(.float32, &.{p}, std.mem.sliceAsBytes(scores)),
            try c.rig.inputRaw(.int32, &.{2}, std.mem.asBytes(&[_]i32{ pos, p })),
        };
        const ids = try c.rig.a.alloc(u32, scores.len);
        defer c.rig.a.free(ids);
        for (ids, 0..) |*id, i| id.* = @intCast(i);
        std.mem.sort(u32, ids, Order{ .scores = scores }, Order.before);
        std.mem.sort(u32, ids[0..k], {}, std.sort.asc(u32));
        c.rig.a.free(c.want);
        c.want = &.{};
        c.want = try c.rig.a.alloc(i32, k * 4 + 3);
        @memset(c.want, -1);
        for (ids[0..k], 0..) |id, i| {
            const start: i32 = @intCast(4 * id);
            if (start + 3 <= pos) for (0..4) |j| {
                c.want[4 * i + j] = start + @as(i32, @intCast(j));
            };
        }
        const tail = @mod(pos + 1, 4);
        for (0..@intCast(tail)) |j| c.want[4 * k + j] = pos + 1 - tail + @as(i32, @intCast(j));
    }
    pub fn run(c: *Pools) !void {
        try c.rig.launch(c.launch, c.geometry(c.z).?, &c.args);
    }
    pub fn count(c: *const Pools) usize {
        return c.want.len;
    }
    pub fn reference(c: *Pools, want: []f64, mag: []f64) !void {
        @memset(mag, 0);
        for (want, c.want) |*w, v| w.* = @floatFromInt(@as(u32, @bitCast(v)));
    }
    pub fn check(c: *Pools, _: spec.Gate) !?[]const u8 {
        if (!std.mem.eql(u8, c.rig.outputBytes(), std.mem.sliceAsBytes(c.want))) return "expanded pools differ from the host sort";
        return null;
    }
};

fn depth(_: spec.Shape) usize {
    return 0;
}

pub fn register(set: *kc.Set) !void {
    inline for (.{ false, true }) |control| {
        try set.add(Pools, .{ .rig = metal.Rig.init(set.a), .launch = if (control) &broken else &scan }, .{
            .name = "glm5_next pair: top-k scan" ++ if (control) " without group totals" else "",
            .accum = .none,
            .depth = depth,
            .out = .u32,
            .nan = .{ .stated = "float bit keys in descending radix order" },
            .served = &.{ .{ .rows = 1, .n = 856, .k = 128 }, .{ .rows = 1, .n = 513, .k = 512 }, .{ .rows = 1, .n = 262144, .k = 512 } },
        }, if (control) .shapes else null);
    }
}

test "glm5_next pair: top-k scan matches serial bins and a host sort, missing group totals fail" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var set = kc.Set.init(t.allocator);
    defer set.deinit();
    try register(&set);
    var tally: kc.gates.Tally = .{};
    try kc.gates.runAll(t.allocator, set.kernels.items, 47, &tally);
    try t.expectEqual(1, tally.passed);
    try t.expectEqual(1, tally.caught);
    var c = Pools{ .rig = metal.Rig.init(t.allocator), .launch = &scan };
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(424242);
    for ([_]usize{ 128, 129, 513, 856, 4096, 16384, 262144 }) |p| {
        const scores = try t.allocator.alloc(f32, p);
        defer t.allocator.free(scores);
        for ([_]usize{ 128, 512 }) |k| {
            if (k > p) continue;
            const ix = glm.Indexer{ .topk = @intCast(4 * k), .kpool = 4, .heads = 32, .head_dim = 128 };
            for (0..4) |fill| {
                for (scores) |*s| s.* = switch (fill) {
                    0 => prng.random().floatNorm(f32),
                    1 => @floatFromInt(prng.random().uintLessThan(u32, 7)),
                    2 => 1,
                    else => -std.math.floatMax(f32),
                };
                const pos: i32 = @intCast(p * 4 + fill - 1);
                try c.bind(scores, k, pos);
                try c.rig.launch(&serial, c.geometry(c.z).?, &c.args);
                const want = std.mem.sliceAsBytes(c.want);
                try t.expectEqualSlices(u8, want, c.rig.outputBytes());
                const got = try glm.topkExpand(c.rig.stream(), c.args[0], ix, pos, @intCast(p), @intCast(k));
                defer _ = mlx.mlx_array_free(got);
                try t.expectEqualSlices(u8, want, try c.rig.bytesOf(&.{got}));
            }
        }
    }
}
