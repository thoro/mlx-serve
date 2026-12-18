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

const local = pipeline("glm5_dsa_local_best", "#define GLM_LOCAL\n");
const final = blk: {
    var l = pipeline("glm5_dsa_final_best", "#define GLM_FINAL\n");
    l.inputs = &.{ "scores", "dims", "cand" };
    break :blk l;
};

const score4 = metal.Launch{
    .name = "glm5_dsa_decode_scores4",
    .inputs = &.{ "cache", "q", "w", "dims" },
    .outputs = &.{"out"},
    .source = glm.SCORE4_SOURCE,
    .tg_bytes = 32 * 128 * 4 + 8 * 128 * 8,
    .m1 = 256,
    .m2 = 256,
};

const Scores = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &score4,
    z: spec.Shape = undefined,
    args: [4]mlx.mlx_array = undefined,
    values: []f64 = &.{},
    pos: i32 = 0,

    pub fn deinit(c: *Scores) void {
        c.rig.a.free(c.values);
        c.rig.deinit();
    }
    pub fn geometry(_: *const Scores, z: spec.Shape) ?metal.Geometry {
        if (z.k != 128 or z.n < 2) return null;
        var g = metal.Geometry{ .grid = .{ 256, @intCast((z.n + 31) / 32), 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{@intCast(z.n)}, .float32);
        g.dtype("T", .bfloat16);
        g.int("DH", 128);
        g.int("KPOOL", 4);
        g.int("SGS", 8);
        g.int("PPS", 4);
        return g;
    }
    pub fn prepare(c: *Scores, z: spec.Shape, fill: spec.Fill, seed: u64) !bool {
        if (c.geometry(z) == null) return false;
        c.rig.reset();
        c.z = z;
        c.rig.a.free(c.values);
        c.values = &.{};
        c.values = try c.rig.a.alloc(f64, 32 + 4096 + 1024 * z.n);
        const w = c.values[0..32];
        const q = c.values[32..][0..4096];
        const cache = c.values[4128..];
        const p: i32 = @intCast(z.n);
        c.pos = 4 * p - 1;
        switch (fill) {
            .random => {
                var rng = std.Random.DefaultPrng.init(seed);
                for (c.values) |*x| x.* = spec.roundTo(.bf16, rng.random().floatNorm(f32));
            },
            .stress => {
                @memset(w, 0);
                w[0] = 1;
                @memset(q, 0);
                q[0] = 4096;
                q[1] = 1;
                @memset(cache, 1);
            },
            .nonfinite => {
                @memset(c.values, 1);
                w[0] = std.math.inf(f64);
                w[1] = -std.math.inf(f64);
                w[2] = std.math.nan(f64);
                c.pos -= 4;
            },
        }
        c.args = .{ try c.rig.input(.bfloat16, &.{ 1, p * 4, 256 }, cache), try c.rig.input(.bfloat16, &.{ 1, 1, 32, 128 }, q), try c.rig.input(.float32, &.{ 1, 1, 32 }, w), try c.rig.inputRaw(.int32, &.{2}, std.mem.asBytes(&[_]i32{ c.pos, p })) };
        return true;
    }
    pub fn run(c: *Scores) !void {
        try c.rig.launch(c.launch, c.geometry(c.z).?, &c.args);
    }
    pub fn count(c: *const Scores) usize {
        return c.z.n;
    }
    pub fn reference(c: *const Scores, want: []f64, mag: []f64) !void {
        for (want, mag, 0..) |*x, *m, p| {
            const key = c.values[4128 + p * 1024 + 896 ..][0..128];
            x.* = 0;
            m.* = 0;
            for (c.values[0..32], 0..) |w, h| {
                var dot: f64 = 0;
                for (c.values[32 + h * 128 ..][0..128], key) |a, b| {
                    dot += a * b;
                    m.* += @abs(w * a * b);
                }
                x.* += w * @max(dot, 0);
            }
            if (p * 4 + 3 > c.pos) x.* = -std.math.floatMax(f32);
        }
    }
    pub fn simulate(_: *const Scores, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        var terms: [128]f64 = @splat(0);
        terms[0] = 4096;
        terms[1] = 1;
        @memset(out, spec.sumIn(acc, order, &terms));
    }
    fn bytes(c: *Scores, ix: glm.Indexer) ![]const u8 {
        const a = try glm.decodeScores(c.rig.stream(), c.args[1], c.args[2], c.args[0], ix, c.pos, @intCast(c.z.n));
        defer _ = mlx.mlx_array_free(a);
        return c.rig.bytesOf(&.{a});
    }
    pub fn replaced(c: *Scores) ![]const u8 {
        var ix = long_ix;
        ix.top2 = false;
        return c.bytes(ix);
    }
};

fn scoreDepth(_: spec.Shape) usize {
    return 128 + 5;
}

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
    args: [3]mlx.mlx_array = undefined,
    want: []i32 = &.{},

    pub fn deinit(c: *Pools) void {
        c.rig.a.free(c.want);
        c.rig.deinit();
    }
    pub fn geometry(c: *const Pools, z: spec.Shape) ?metal.Geometry {
        if (z.k == 0 or z.k > z.n) return null;
        if ((c.launch == &local or c.launch == &final) and (z.k != 512 or z.n <= 8192)) return null;
        const top: c_int = @intCast(z.k * 4);
        var g = metal.Geometry{ .grid = .{ 1024, 1, 1 }, .tg = .{ 1024, 1, 1 }, .poison = -2 };
        if (c.launch == &local) {
            const n = glm.candidateCount(@intCast(z.n));
            g.grid[0] = @divTrunc(n, 512) * 1024;
            g.out(&.{n}, .int32);
        } else g.out(&.{ 1, 1, top + 3 }, .int32);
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
        const n = glm.candidateCount(p);
        c.args = .{
            try c.rig.inputRaw(.float32, &.{p}, std.mem.sliceAsBytes(scores)),
            try c.rig.inputRaw(.int32, &.{3}, std.mem.asBytes(&[_]i32{ pos, p, n })),
            .{},
        };
        const ids = try c.rig.a.alloc(u32, scores.len);
        defer c.rig.a.free(ids);
        if (c.launch == &local or c.launch == &final) {
            const cand = try c.rig.a.alloc(i32, @intCast(n));
            defer c.rig.a.free(cand);
            @memset(cand, -1);
            for (0..cand.len / 512) |span| {
                const start = 4096 * span;
                const part = ids[0..@min(4096, scores.len - start)];
                for (part, 0..) |*id, i| id.* = @intCast(start + i);
                std.mem.sort(u32, part, Order{ .scores = scores }, Order.before);
                const best = part[0..@min(512, part.len)];
                std.mem.sort(u32, best, {}, std.sort.asc(u32));
                for (best, 0..) |id, i| cand[span * 512 + i] = @intCast(id);
            }
            if (c.launch == &local) {
                c.rig.a.free(c.want);
                c.want = &.{};
                c.want = try c.rig.a.dupe(i32, cand);
                return;
            }
            c.args[2] = try c.rig.inputRaw(.int32, &.{n}, std.mem.sliceAsBytes(cand));
        }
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
        try c.rig.launch(c.launch, c.geometry(c.z).?, c.args[0..c.launch.inputs.len]);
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
    try set.add(Scores, .{ .rig = metal.Rig.init(set.a) }, .{
        .name = "glm5_next pair: DSA four pool scores",
        .accum = .f32,
        .depth = scoreDepth,
        .out = .f32,
        .replaces = "single pool scores",
        .served = &.{ .{ .rows = 1, .n = 513, .k = 128 }, .{ .rows = 1, .n = 703, .k = 128 }, .{ .rows = 1, .n = 704, .k = 128 } },
    }, null);
    inline for (.{ &local, &final }) |launch| {
        try set.add(Pools, .{ .rig = metal.Rig.init(set.a), .launch = launch }, .{
            .name = "glm5_next pair: " ++ launch.name,
            .accum = .none,
            .depth = depth,
            .out = .u32,
            .nan = .{ .stated = "float bit keys in descending radix order" },
            .served = &.{ .{ .rows = 1, .n = 8193, .k = 512 }, .{ .rows = 1, .n = 65536, .k = 512 }, .{ .rows = 1, .n = 65836, .k = 512 } },
        }, null);
    }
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
    try t.expectEqual(4, tally.passed);
    var sc = Scores{ .rig = metal.Rig.init(t.allocator) };
    defer sc.deinit();
    try t.expect(try sc.prepare(.{ .rows = 1, .n = 557, .k = 128 }, .random, 47));
    try sc.run();
    try t.expectEqualSlices(u8, sc.rig.outputBytes(), try sc.bytes(long_ix));
    for ([_]*const metal.Launch{ &local, &final }) |launch| {
        var test_case = Pools{ .rig = metal.Rig.init(t.allocator), .launch = launch };
        defer test_case.deinit();
        try t.expect(try test_case.prepare(.{ .rows = 1, .n = 8193, .k = 512 }, .random, 47));
        try test_case.run();
        const actual = if (launch == &local)
            try glm.localBest(test_case.rig.stream(), test_case.args[0], long_ix, 8193 * 4 + 1, 8193)
        else
            try glm.topkExpand(test_case.rig.stream(), test_case.args[0], long_ix, 8193 * 4 + 1, 8193, 512);
        defer _ = mlx.mlx_array_free(actual);
        try t.expectEqualSlices(u8, test_case.rig.outputBytes(), try test_case.rig.bytesOf(&.{actual}));
    }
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
                try c.rig.launch(&serial, c.geometry(c.z).?, c.args[0..2]);
                const want = std.mem.sliceAsBytes(c.want);
                try t.expectEqualSlices(u8, want, c.rig.outputBytes());
                const got = try glm.topkExpand(c.rig.stream(), c.args[0], ix, pos, @intCast(p), @intCast(k));
                defer _ = mlx.mlx_array_free(got);
                try t.expectEqualSlices(u8, want, try c.rig.bytesOf(&.{got}));
            }
        }
    }
}

const long_ix = glm.Indexer{ .topk = 2048, .kpool = 4, .heads = 32, .head_dim = 128, .top2 = true };

test "glm5_next pair: DSA two-stage selection is only for more than 8192 pools" {
    var cold = long_ix;
    cold.top2 = false;
    try t.expect(!glm.twoStages(cold, 65536));
    try t.expect(!glm.twoStages(long_ix, 8192));
    try t.expect(glm.twoStages(long_ix, 8193));
    try t.expectEqual(17 * 512, glm.candidateCount(65836));
}

test "glm5_next pair: DSA long top-k matches all 2051 positions and notices a promoted loser" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var c = Pools{ .rig = metal.Rig.init(t.allocator), .launch = &scan };
    defer c.deinit();
    const s = c.rig.stream();
    try glm.warmSelection(s);
    var prng = std.Random.DefaultPrng.init(308);
    for ([_]c_int{ 8192, 8193, 65536, 65836 }) |n| {
        const scores = try t.allocator.alloc(f32, @intCast(n));
        defer t.allocator.free(scores);
        for (0..6) |fill| {
            const visible = switch (fill) {
                2 => scores.len / 2,
                3 => 100,
                else => scores.len,
            };
            for (scores, 0..) |*x, i| x.* = if (i >= visible) -std.math.floatMax(f32) else switch (fill) {
                0 => @floatFromInt(i % 11),
                1 => 1,
                4 => if (i % 2 == 0) 0.0 else -0.0,
                5 => -prng.random().float(f32),
                else => prng.random().floatNorm(f32),
            };
            const pos: i32 = @intCast(visible * 4 + fill % 4 - 1);
            try c.bind(scores, 512, pos);
            var baseline = long_ix;
            baseline.top2 = false;
            const old = try glm.topkExpand(s, c.args[0], baseline, pos, n, 512);
            defer _ = mlx.mlx_array_free(old);
            const want = std.mem.sliceAsBytes(c.want);
            try t.expectEqualSlices(u8, want, try c.rig.bytesOf(&.{old}));
            const got = try glm.topkExpand(s, c.args[0], long_ix, pos, n, 512);
            defer _ = mlx.mlx_array_free(got);
            try t.expectEqualSlices(u8, want, try c.rig.bytesOf(&.{got}));
            if (fill == 1) {
                try t.expectEqual(null, std.mem.indexOfScalar(i32, c.want, 4 * (n - 1)));
                scores[scores.len - 1] = 2;
                const raised = mlx.mlx_array_new_data(scores.ptr, &.{n}, 1, .float32);
                defer _ = mlx.mlx_array_free(raised);
                const wrong = try glm.topkExpand(s, raised, long_ix, pos, n, 512);
                defer _ = mlx.mlx_array_free(wrong);
                try t.expect(!std.mem.eql(u8, want, try c.rig.bytesOf(&.{wrong})));
            }
        }
    }
}

test "glm5_next pair: DSA score words and independent verify prefixes across the span threshold" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const ops = @import("../../mlx/ops.zig");
    var g = ops.Graph.init(t.allocator, s);
    defer g.deinit();
    var base = long_ix;
    base.top2 = false;
    const len = 4 * 65836 + 3;
    const raw = try t.allocator.alloc(u16, len * 256);
    defer t.allocator.free(raw);
    var rng = std.Random.DefaultPrng.init(514);
    rng.random().bytes(std.mem.sliceAsBytes(raw));
    for (raw) |*x| x.* = (x.* & 0x83ff) | 0x3c00;
    const cache = try g.adopt(mlx.mlx_array_new_data(raw.ptr, &.{ 1, len, 256 }, 3, .bfloat16));
    const q = try g.reshape(try g.sliceAxis(cache, 1, 0, 16), &.{ 1, 1, 32, 128 });
    const w = try g.reshape(try g.astype(try g.sliceAxis(try g.reshape(q, &.{4096}), 0, 0, 32), .float32), &.{ 1, 1, 32 });
    for ([_]c_int{ 513, 703, 8191, 8193, 65535, 65536, 65835 }) |p| {
        const pos = 4 * p - 6;
        const old = try g.adopt(try glm.decodeScores(s, q, w, cache, base, pos, p));
        const new = try g.adopt(try glm.decodeScores(s, q, w, cache, long_ix, pos, p));
        try ops.evalMany(&.{ old, new });
        const n: usize = @intCast(p);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(mlx.mlx_array_data_float32(old).?[0..n]), std.mem.sliceAsBytes(mlx.mlx_array_data_float32(new).?[0..n]));
    }
    for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dtype| {
        const k = try g.astype(try g.sliceAxis(cache, 1, 0, 4 * 8193 + 3), dtype);
        const query = try g.astype(q, dtype);
        const expected = try g.adopt(try glm.selectTokens(s, query, w, k, base));
        const actual = try g.adopt(try glm.selectTokens(s, query, w, k, long_ix));
        try ops.evalMany(&.{ expected, actual });
        try t.expectEqualSlices(i32, mlx.mlx_array_data_int32(expected).?[0..2051], mlx.mlx_array_data_int32(actual).?[0..2051]);
    }
    var queries: [16]glm.DecodeQuery = undefined;
    var got: [16]mlx.mlx_array = undefined;
    for (&queries, 0..) |*row, i| {
        const at: c_int = @intCast(32766 + i);
        const first: c_int = @intCast(i * 16);
        row.* = .{ .q = try g.reshape(try g.sliceAxis(cache, 1, first, first + 16), &.{ 1, 1, 32, 128 }), .ws = w, .cache = try g.sliceAxis(cache, 1, 0, at + 1), .pos = at };
    }
    try glm.decodeQueries(&g, &queries, long_ix, &got);
    try ops.evalMany(&got);
    for (queries, got) |row, out| {
        const old = try g.adopt(try glm.decodeSelect(s, row.q, row.ws, row.cache, base, row.pos, @divTrunc(row.pos + 1, 4), 512, false));
        try ops.eval(old);
        try t.expectEqualSlices(i32, mlx.mlx_array_data_int32(old).?[0..2051], mlx.mlx_array_data_int32(out).?[0..2051]);
    }
}
