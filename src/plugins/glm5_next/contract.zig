//! GLM pair prompt reduction and decode weight reads.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const Graph = @import("../../mlx/ops.zig").Graph;
const kc = @import("../../sdk/testing/kernel_contract/root.zig");
const spec = kc.spec;
const metal = kc.metal;
const moe = @import("moe_fused.zig");
const launch = metal.Launch{
    .name = "glm5_fp8_combine",
    .inputs = moe.combine_inputs,
    .outputs = &.{"out"},
    .source = moe.combine_source,
    .header = "",
    .tg_bytes = 0,
    .m1 = 128,
    .m2 = 128,
};

const Combine = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &launch,
    dt: mlx.mlx_dtype,
    control: bool,
    z: spec.Shape = undefined,
    args: [3]mlx.mlx_array = undefined,
    values: []f64 = &.{},

    pub fn deinit(c: *Combine) void {
        c.rig.a.free(c.values);
        c.rig.deinit();
    }
    pub fn geometry(c: *const Combine, z: spec.Shape) ?metal.Geometry {
        if (z.rows < 2 or z.k < 1 or z.k > 8 or z.n % 4 != 0) return null;
        const rows: c_int = @intCast(z.rows);
        const n: c_int = @intCast(z.n);
        const groups = @divExact(n, 4);
        var g = metal.Geometry{ .grid = .{ groups, rows, 1 }, .tg = .{ @min(groups, 128), 1, 1 } };
        g.out(&.{ rows, n }, c.dt);
        g.int("TOP", z.k);
        g.dtype("T", c.dt);
        return g;
    }
    pub fn prepare(c: *Combine, z: spec.Shape, fill: spec.Fill, seed: u64) !bool {
        if (c.geometry(z) == null) return false;
        c.rig.reset();
        c.z = z;
        c.rig.a.free(c.values);
        c.values = &.{};
        const slots = z.rows * z.k;
        c.values = try c.rig.a.alloc(f64, slots * z.n + slots + c.count());
        const down = c.values[0 .. slots * z.n];
        const weights = c.values[down.len..][0..slots];
        const shared = c.values[down.len + slots ..];
        var prng = std.Random.DefaultPrng.init(seed);
        for (c.values) |*v| v.* = prng.random().floatNorm(f32);
        if (fill == .stress) {
            @memset(weights, 1);
            @memset(shared, -4096);
            @memset(down, 0);
            for (0..z.rows) |r| {
                const row = down[r * z.k * z.n ..];
                @memset(row[0..z.n], 4096);
                @memset(row[z.n..][0..z.n], 1);
            }
        } else if (fill == .nonfinite) {
            down[0] = std.math.nan(f64);
            weights[z.k] = std.math.inf(f64);
            shared[2 * z.n] = -std.math.inf(f64);
        }
        const rows: c_int = @intCast(z.rows);
        const n: c_int = @intCast(z.n);
        const k: c_int = @intCast(z.k);
        c.args = .{
            try c.rig.input(.float32, &.{ rows * k, n }, down),
            try c.rig.input(.float32, &.{ rows, k }, weights),
            try c.rig.input(.float32, &.{ rows, n }, shared),
        };
        return true;
    }
    pub fn run(c: *Combine) !void {
        var args = c.args;
        if (c.control) args[1] = args[2];
        try c.rig.launch(c.launch, c.geometry(c.z).?, &args);
    }
    pub fn count(c: *const Combine) usize {
        return c.z.rows * c.z.n;
    }
    pub fn reference(c: *const Combine, want: []f64, mag: []f64) !void {
        const z = c.z;
        const weights = c.values[c.count() * z.k ..];
        for (want, mag, 0..) |*v, *m, i| {
            v.* = 0;
            m.* = 0;
            for (0..z.k) |j| {
                const slot = i / z.n * z.k + j;
                const p = c.values[slot * z.n + i % z.n] * weights[slot];
                v.* += p;
                m.* += @abs(p);
            }
            const shared = weights[z.rows * z.k + i];
            v.* += shared;
            m.* += @abs(shared);
        }
    }
    pub fn simulate(c: *const Combine, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        const terms = [_]f64{ 4096, 1, 0, 0, 0, 0, 0, 0 };
        @memset(out, spec.sumIn(acc, order, terms[0..c.z.k]) - 4096);
    }
    pub fn replaced(c: *Combine) ![]const u8 {
        var g = Graph.init(c.rig.a, c.rig.stream());
        defer g.deinit();
        const local = try moe.combineOps(&g, c.args[0], c.args[1], c.args[2]);
        return c.rig.bytesOf(&.{try g.astype(local, c.dt)});
    }
};

const prefetch = @import("prefetch.zig");
const read_launch = metal.Launch{
    .name = "glm5_kda_prefetch",
    .inputs = prefetch.inputs,
    .outputs = prefetch.outputs,
    .source = prefetch.source,
    .contiguous = false,
    .tg_bytes = 32,
    .m1 = 256,
    .m2 = 256,
};

const Read = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &read_launch,
    z: spec.Shape = undefined,
    args: [2]mlx.mlx_array = undefined,
    expected: []u32 = &.{},
    control: bool,

    pub fn deinit(c: *Read) void {
        c.rig.a.free(c.expected);
        c.rig.deinit();
    }
    pub fn geometry(_: *const Read, z: spec.Shape) ?metal.Geometry {
        if (z.rows == 0) return null;
        const groups: c_int = @intCast(z.rows);
        var g = metal.Geometry{ .grid = .{ groups * 256, 1, 1 }, .tg = .{ 256, 1, 1 }, .poison = 0 };
        g.out(&.{groups}, .uint32);
        return g;
    }
    pub fn prepare(c: *Read, z: spec.Shape, fill: spec.Fill, seed: u64) !bool {
        if (c.geometry(z) == null) return false;
        c.rig.reset();
        c.z = z;
        c.rig.a.free(c.expected);
        c.expected = &.{};
        c.expected = try c.rig.a.alloc(u32, z.rows);
        const words = try c.rig.a.alloc(u32, z.rows * 16384);
        defer c.rig.a.free(words);
        var rng = std.Random.DefaultPrng.init(seed);
        rng.random().bytes(std.mem.sliceAsBytes(words));
        if (fill == .nonfinite) words[0..2].* = .{ 0x7fc07f80, 0xff807fc1 };
        for (c.expected, 0..) |*sum, i| {
            sum.* = 0;
            for (words[i * 16384 ..][0..16384]) |word| sum.* +%= word;
        }
        if (c.control and fill == .random) words[words.len - 1] ^= 1;
        c.args = .{
            try c.rig.inputRaw(.bfloat16, &.{ @intCast(z.rows * 8), 4096 }, std.mem.sliceAsBytes(words)),
            try c.rig.input(.float32, &.{8}, &@as([8]f64, @splat(1))),
        };
        return true;
    }
    pub fn run(c: *Read) !void {
        try c.rig.launch(c.launch, c.geometry(c.z).?, &c.args);
    }
    pub fn count(c: *const Read) usize {
        return c.expected.len;
    }
    pub fn reference(c: *const Read, want: []f64, mag: []f64) !void {
        for (want, c.expected) |*v, w| v.* = @floatFromInt(w);
        @memset(mag, 0);
    }
    pub fn check(c: *Read, _: spec.Gate) !?[]const u8 {
        return if (std.mem.eql(u8, c.rig.outputBytes(), std.mem.sliceAsBytes(c.expected))) null else "64 KiB checksum differs";
    }
};

fn depth(z: spec.Shape) usize {
    return z.k + 1;
}

pub fn register(set: *kc.Set) !void {
    try @import("dsa_select_contract.zig").register(set);
    try @import("mhc_contract.zig").register(set);
    try @import("router_contract.zig").register(set);
    try registerDraft(set);
    try @import("decode_contract.zig").register(set);
    try @import("kda_tail_contract.zig").register(set);
    try @import("bf16_rows_contract.zig").register(set);
    try @import("joined_contract.zig").register(set);
    try @import("sparse_contract.zig").register(set);
    try @import("topk_contract.zig").register(set);
    try @import("lossy_contract.zig").register(set);
    try registerExact(set);
}

const mtp = @import("mtp_live.zig");
const linear = @import("../../sdk/blocks/linear/contract.zig");
const draft = metal.Launch{
    .name = "glm5_draft4",
    .inputs = mtp.draft_inputs,
    .outputs = &.{"out"},
    .source = mtp.draft_source,
    .header = mtp.draft_header,
    .tg_bytes = 0,
    .adapts = true,
};

fn registerDraft(set: *kc.Set) !void {
    const q = linear.Qmm.tiledRows(set.a, &draft, 4, 64, 4);
    var reg = linear.qmmSpec("glm5_next pair: 4-bit draft rows", q, &.{
        .{ .rows = 2, .n = 512, .k = 4096 },
        .{ .rows = 7, .n = 512, .k = 4096 },
        .{ .rows = 16, .n = 512, .k = 4096 },
    }, "one-row MLX affine qmm");
    reg.tiles[0] = .{ .size = 4, .min = 2 };
    try set.add(linear.Qmm, q, reg, null);
}

fn registerExact(set: *kc.Set) !void {
    inline for (.{ false, true }) |control| {
        try set.add(Read, .{ .rig = metal.Rig.init(set.a), .control = control }, .{
            .name = "glm5_next pair: KDA prefetch" ++ if (control) " altered tail" else "",
            .accum = .none,
            .depth = depth,
            .out = .u32,
            .nan = .{ .stated = "read BF16 payloads as raw words" },
            .served = &.{ .{ .rows = 1, .n = 1, .k = 16384 }, .{ .rows = 384, .n = 1, .k = 16384 }, .{ .rows = 640, .n = 1, .k = 16384 } },
        }, if (control) .shapes else null);
    }
    inline for (.{ mlx.mlx_dtype.bfloat16, mlx.mlx_dtype.float32 }) |dt| {
        inline for (.{ false, true }) |control| {
            try set.add(Combine, .{ .rig = metal.Rig.init(set.a), .dt = dt, .control = control }, .{
                .name = "glm5_next pair: FP8 combine " ++ @tagName(dt) ++ if (control) " wrong weights" else "",
                .accum = .f32,
                .depth = depth,
                .out = if (dt == .float32) .f32 else .bf16,
                .replaces = "weighted sum plus shared and cast",
                .tiles = .{ .{}, .{ .size = 512, .min = 128, .step = 128 }, .{} },
                .served = &.{ .{ .rows = 17, .n = 128, .k = 2 }, .{ .rows = 35, .n = 4096, .k = 8 } },
            }, if (control) .shapes else null);
        }
    }
}

test {
    _ = @import("dsa_select_contract.zig");
}

test "glm5_next pair: FP8 combine and KDA prefetch match contract bytes" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const t = std.testing;
    var set = kc.Set.init(t.allocator);
    defer set.deinit();
    try registerExact(&set);
    var tally: kc.gates.Tally = .{};
    try kc.gates.runAll(t.allocator, set.kernels.items, 47, &tally);
    try t.expectEqual(3, tally.passed);
    try t.expectEqual(3, tally.caught);
    for (set.kernels.items) |k| {
        if (k.control != null) continue;
        if (k.spec.out == .u32) {
            const c: *Read = @ptrCast(@alignCast(k.ctx));
            for (k.spec.served) |z| {
                try t.expect(try c.prepare(z, .random, 7));
                try c.run();
                var g = Graph.init(t.allocator, c.rig.stream());
                defer g.deinit();
                const wt = try g.transpose(c.args[0], &.{ 1, 0 });
                const out = try g.adopt(try prefetch.read(g.s, wt, c.args[1], @intCast(z.rows)));
                try t.expectEqualSlices(u8, c.rig.outputBytes(), try c.rig.bytesOf(&.{out}));
            }
            continue;
        }
        const c: *Combine = @ptrCast(@alignCast(k.ctx));
        for (k.spec.served) |z| {
            try t.expect(try c.prepare(z, .random, 7));
            try c.run();
            const out = try moe.combine(c.rig.stream(), c.args[0], c.args[1], c.args[2], c.dt);
            defer _ = mlx.mlx_array_free(out);
            try t.expectEqualSlices(u8, c.rig.outputBytes(), try c.rig.bytesOf(&.{out}));
        }
    }
}

test "glm5_next pair: fused mHC matches expand and mixes including the stream rounding control" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    try @import("mhc_contract.zig").checkFused();
}

test "glm5_next pair: one-launch mHC matches both directions through the norm and catches unrounded mixes" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    try @import("mhc_contract.zig").checkOne();
}

test "glm5_next pair: route selection, table and place pass the kernel contract and catch reversed ties" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !@import("../../mlx/device.zig").naxAvailable()) return error.SkipZigTest;
    var set = kc.Set.init(std.testing.allocator);
    defer set.deinit();
    try @import("router_contract.zig").register(&set);
    var tally: kc.gates.Tally = .{};
    try kc.gates.runAll(std.testing.allocator, set.kernels.items, 992, &tally);
    try std.testing.expectEqual(3, tally.passed);
    try std.testing.expectEqual(1, tally.caught);
}

test "glm5_next pair: 4-bit draft contract and wrapper bytes" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const t = std.testing;
    var set = kc.Set.init(t.allocator);
    defer set.deinit();
    try registerDraft(&set);
    var tally: kc.gates.Tally = .{};
    try kc.gates.runAll(t.allocator, set.kernels.items, 47, &tally);
    try t.expectEqual(1, tally.passed);
    const q: *linear.Qmm = @ptrCast(@alignCast(set.kernels.items[0].ctx));
    try t.expect(try q.prepare(.{ .rows = 7, .n = 512, .k = 4096 }, .random, 11));
    try q.run();
    var g = Graph.init(t.allocator, q.rig.stream());
    defer g.deinit();
    var m: @import("../../sdk/bases/kda_hybrid/trunk.zig").Model = undefined;
    m.s = g.s;
    m.draft_head = .{ .w = q.args[1], .s = q.args[2], .b = q.args[3], .bits = 4, .group_size = 64, .mode = .affine };
    const y = try mtp.draftLocal(&g, &m, try g.reshape(q.args[0], &.{ 1, 7, 4096 }));
    try t.expectEqualSlices(u8, q.rig.outputBytes(), try q.rig.bytesOf(&.{y}));
}
