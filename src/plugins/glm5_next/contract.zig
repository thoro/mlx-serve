//! GLM pair prompt reduction, including the rounding boundary at the collective.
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

fn depth(z: spec.Shape) usize {
    return z.k + 1;
}

pub fn register(set: *kc.Set) !void {
    try @import("dsa_select_contract.zig").register(set);
    try @import("mhc_contract.zig").register(set);
    try registerCombine(set);
    try @import("router_contract.zig").register(set);
}

fn registerCombine(set: *kc.Set) !void {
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

test "glm5_next pair: FP8 combine matches MLX bytes at both transport widths" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const t = std.testing;
    var set = kc.Set.init(t.allocator);
    defer set.deinit();
    try registerCombine(&set);
    var tally: kc.gates.Tally = .{};
    try kc.gates.runAll(t.allocator, set.kernels.items, 47, &tally);
    try t.expectEqual(2, tally.passed);
    try t.expectEqual(2, tally.caught);
    for (set.kernels.items) |k| {
        if (k.control != null) continue;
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
