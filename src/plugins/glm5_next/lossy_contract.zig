//! GLM pair prompt kernels. Compare to the unquantized projections and causal softmax in f64.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const Graph = @import("../../mlx/ops.zig").Graph;
const kc = @import("../../sdk/testing/kernel_contract/root.zig");
const spec = kc.spec;
const metal = kc.metal;
const kda = @import("kda_int8.zig");
const dsa = @import("dsa_nax.zig");
const Kind = enum { activation, weight, projection, one_p };

const quant = metal.Launch{ .name = "glm5_kda_int8_quant", .inputs = &.{"x"}, .outputs = &.{"y"}, .source = kda.quant_source, .tg_bytes = 32, .min_gen = 17 };
const gemm = metal.Launch{ .name = "glm5_kda_int8", .inputs = &.{ "x", "w" }, .outputs = &.{"y"}, .source = kda.source, .header = kda.header, .tg_bytes = 0, .min_gen = 17, .offline = false };
const one_p = metal.Launch{ .name = "glm5_one_p", .inputs = &.{ "q", "kv", "idx", "params", "scale" }, .outputs = &.{"out"}, .source = dsa.SPARSE_NAX_SOURCE, .header = dsa.SPARSE_NAX_HEADER, .tg_bytes = 10272, .min_gen = 17, .offline = false };

const Probe = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    kind: Kind,
    control: bool,
    z: spec.Shape = undefined,
    args: [5]mlx.mlx_array = undefined,
    values: []f64 = &.{},
    fill: spec.Fill = undefined,

    pub fn deinit(p: *Probe) void {
        p.rig.a.free(p.values);
        p.rig.deinit();
    }

    pub fn geometry(p: *const Probe, z: spec.Shape) ?metal.Geometry {
        const r: c_int = @intCast(z.rows);
        const n: c_int = @intCast(z.n);
        const k: c_int = @intCast(z.k);
        var g: metal.Geometry = undefined;
        switch (p.kind) {
            .weight, .activation => {
                const weight = p.kind == .weight;
                const threads: c_int = if (weight) 256 else 32;
                const blocks = @divExact(k, 128);
                g = .{ .grid = .{ blocks * threads, r, 1 }, .tg = .{ threads, 1, 1 } };
                g.int("WEIGHT", @intFromBool(weight));
                g.out(&.{ r, blocks * @as(c_int, if (weight) 4097 else 33) }, .uint32);
            },
            .projection => {
                g = .{ .grid = .{ 32, @divExact(n, 32), @divTrunc(r + 31, 32) }, .tg = .{ 32, 4, 1 } };
                g.out(&.{ r, n }, .bfloat16);
            },
            .one_p => {
                g = .{ .grid = .{ r * 256, 1, 1 }, .tg = .{ 256, 1, 1 } };
                g.dtype("T", .bfloat16);
                g.out(&.{ 32, r, 512 }, .bfloat16);
            },
        }
        return g;
    }

    fn packInput(p: *Probe, v: []const f64, weight: bool) !mlx.mlx_array {
        const r: c_int = @intCast(v.len / p.z.k);
        const x = try p.rig.input(.bfloat16, &.{ r, @intCast(p.z.k) }, v);
        const q = try kda.quantize(p.rig.stream(), x, weight);
        defer _ = mlx.mlx_array_free(q);
        return p.rig.inputRaw(.uint32, mlx.getShape(q), try p.rig.bytesOf(&.{q}));
    }

    pub fn prepare(p: *Probe, z: spec.Shape, fill: spec.Fill, seed: u64) !bool {
        p.rig.reset();
        p.z = z;
        p.fill = fill;
        p.rig.a.free(p.values);
        p.values = &.{};
        const dsa_case = p.kind == .one_p;
        const x_len = switch (p.kind) {
            .weight => z.rows * 128 * z.k,
            .one_p => 32 * z.rows * 512,
            else => z.rows * z.k,
        };
        p.values = try p.rig.a.alloc(f64, x_len + z.n * z.k);
        const x = p.values[0..x_len];
        const w = p.values[x_len..];
        var rng = std.Random.DefaultPrng.init(seed);
        const rand = rng.random();
        for (p.values) |*v| v.* = spec.roundTo(.bf16, rand.floatNorm(f32));
        const r: c_int = @intCast(z.rows);
        const k: c_int = @intCast(z.k);
        const n: c_int = @intCast(z.n);
        if (p.kind == .activation or p.kind == .weight) {
            const height: usize = if (p.kind == .weight) 128 else 1;
            for (x, 0..) |*v, i| {
                const b = i / z.k / height * (z.k / 128) + i % z.k / 128;
                const scale: f64 = @floatFromInt(b % 2 + 1);
                v.* = if (b == 0) 0 else if (i % 128 == 127) 127 * scale else @as(f64, @floatFromInt(rand.intRangeAtMost(i8, -42, 42))) * scale;
            }
            if (fill == .nonfinite) x[0..3].* = .{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64) };
            p.args[0] = try p.rig.input(.bfloat16, &.{ @intCast(x.len / z.k), k }, x);
            return true;
        }
        if (fill == .stress) {
            @memset(p.values, 0);
            if (dsa_case) {
                for (terms, 0..) |v, i| @memset(w[i * 512 ..][0..512], v);
            } else {
                for (0..z.rows) |i| for (terms, 0..) |v, j| {
                    x[i * z.k + 128 * j] = if (v == 1) 1 else v / 64;
                    x[i * z.k + 128 * j + 1] = 127;
                };
                for (0..z.n) |i| for (terms, 0..) |v, j| {
                    w[i * z.k + 128 * j] = if (v == 1) 1 else 64;
                    w[i * z.k + 128 * j + 2] = 127;
                };
            }
        }
        if (dsa_case) {
            // The last three keys are never selected, including when nonfinite.
            if (fill == .nonfinite) w[w.len - 3 ..][0..3].* = .{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64) };
            const ids = try p.rig.a.alloc(f64, z.rows * z.n);
            defer p.rig.a.free(ids);
            for (ids, 0..) |*v, i| v.* = if (i % z.n >= z.n - 3) -1 else @floatFromInt(i % z.n);
            p.args = .{
                try p.rig.input(.bfloat16, &.{ 32, r, 512 }, x),
                try p.rig.input(.bfloat16, &.{ n, 512 }, w),
                try p.rig.input(.int32, &.{ r, n }, ids),
                try p.rig.input(.int32, &.{4}, &.{ @floatFromInt(r), @floatFromInt(n), @floatFromInt(n), @floatFromInt(n - r) }),
                try p.rig.input(.float32, &.{1}, &.{if (p.control) 0.001 else 0.0625}),
            };
        } else {
            if (fill == .nonfinite) x[0..3].* = .{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64) };
            p.args[0] = try p.packInput(x, false);
            if (p.control) for (w) |*v| {
                v.* *= 0.5;
            };
            p.args[1] = try p.packInput(w, true);
            if (p.control) for (w) |*v| {
                v.* *= 2;
            };
        }
        return true;
    }

    pub fn run(p: *Probe) !void {
        try p.rig.launch(p.launch, p.geometry(p.z).?, p.args[0..p.launch.inputs.len]);
    }

    pub fn count(p: *const Probe) usize {
        const z = p.z;
        return switch (p.kind) {
            .projection => z.rows * z.n,
            .one_p => 32 * z.rows * 512,
            .weight, .activation => p.values.len / 4 + z.rows * (z.k / 128),
        };
    }

    const terms = [_]f64{ 4096, 1, -4096, 0 };

    pub fn simulate(p: *Probe, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        const sum = spec.sumIn(acc, order, &terms);
        for (out, 0..) |*v, i| v.* = sum / p.divisor(i / 512);
    }

    fn divisor(p: *const Probe, row: usize) f64 {
        return if (p.kind == .one_p) @floatFromInt(@min(p.z.n - 3, p.z.n - p.z.rows + row % p.z.rows + 1)) else 1;
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        @memset(mag, 0);
        const z = p.z;
        const w = p.values[p.values.len - z.n * z.k ..];
        for (want, 0..) |*v, i| {
            if (p.fill == .stress) {
                v.* = 1 / p.divisor(i / 512);
            } else if (p.kind == .projection) {
                v.* = dot(p.values[i / z.n * z.k ..][0..z.k], w[i % z.n * z.k ..][0..z.k]);
            } else if (i % 512 == 0) {
                const live: usize = @intFromFloat(p.divisor(i / 512));
                const dst = want[i..][0..512];
                @memset(dst, 0);
                var total: f64 = 0;
                for (0..live) |j| {
                    const kv = w[j * 512 ..][0..512];
                    const prob = @exp(0.0625 * dot(p.values[i..][0..512], kv));
                    total += prob;
                    for (dst, kv) |*y, a| y.* += prob * a;
                }
                for (dst) |*y| y.* /= total;
            }
        }
    }

    fn dot(a: []const f64, b: []const f64) f64 {
        var sum: f64 = 0;
        for (a, b) |x, y| sum += x * y;
        return sum;
    }

    pub fn check(p: *Probe, gate: spec.Gate) !?[]const u8 {
        const bytes = p.rig.outputBytes();
        if (p.kind == .activation or p.kind == .weight) {
            const z = p.z;
            const height: usize = if (p.kind == .weight) 128 else 1;
            for (p.values, 0..) |v, i| {
                const b = i / z.k / height * (z.k / 128) + i % z.k / 128;
                const scale = spec.read(.f32, bytes[p.values.len..], b);
                const code = spec.read(.i8, bytes, i);
                if (b == 0 and gate == .nonfinite) {
                    if (code != 0 or !std.math.isNan(scale)) return "nonfinite block";
                } else if (code * scale != v or (b != 0 and scale != @as(f64, @floatFromInt(b % 2 + 1)))) return "wrong quantized block";
            }
            return null;
        }
        const buf = try p.rig.a.alloc(f64, p.count() * 2);
        defer p.rig.a.free(buf);
        const want = buf[0..p.count()];
        try p.reference(want, buf[p.count()..]);
        var delta: f64 = 0;
        var norm: f64 = 0;
        for (want, 0..) |v, i| {
            const y = spec.read(.bf16, bytes, i);
            if (!std.math.isFinite(v)) {
                if (!std.math.isNan(y)) return "lost nonfinite block";
                continue;
            }
            delta += (y - v) * (y - v);
            norm += v * v;
        }
        const err = @sqrt(delta / norm);
        const bound: f64 = if (p.kind == .one_p) 0.003 else 0.02;
        if (gate == .shapes) std.debug.print("[glm5-lossy] {s} rows={d} control={} relative L2={d:.7}\n", .{ @tagName(p.kind), p.z.rows, p.control, err });
        return if (err <= bound) null else "relative L2 over bound";
    }
};

fn depth(z: spec.Shape) usize {
    return z.k;
}

pub fn register(set: *kc.Set) !void {
    inline for (.{ Kind.activation, Kind.weight, Kind.projection, Kind.one_p }) |kind| {
        const quantizing = kind == .activation or kind == .weight;
        inline for (.{ false, true }) |control| {
            if (control and quantizing) continue;
            const launch = if (quantizing) &quant else if (kind == .projection) &gemm else &one_p;
            try set.add(Probe, .{ .rig = metal.Rig.init(set.a), .kind = kind, .control = control, .launch = launch }, .{
                .name = "glm5_next pair: lossy " ++ @tagName(kind) ++ if (control) " wrong operand" else "",
                .accum = if (quantizing) .none else .f32,
                .depth = depth,
                .out = if (quantizing) .u32 else .bf16,
                .nax = true,
                .tiles = if (kind == .projection) .{ .{ .size = 32, .min = 17 }, .{}, .{} } else .{ .{}, .{}, .{} },
                .served = switch (kind) {
                    .weight => &.{.{ .rows = 2, .n = 0, .k = 256 }},
                    .activation => &.{.{ .rows = 17, .n = 0, .k = 256 }},
                    .projection => &.{ .{ .rows = 17, .n = 256, .k = 512 }, .{ .rows = 35, .n = 128, .k = 1024 } },
                    .one_p => &.{.{ .rows = 17, .n = 145, .k = 512 }},
                },
            }, if (control) .shapes else null);
        }
    }
}

test "glm5_next pair: lossy kernels against F64 and their served wrappers" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !@import("../../mlx/device.zig").naxAvailable()) return error.SkipZigTest;
    const t = std.testing;
    var set = kc.Set.init(t.allocator);
    defer set.deinit();
    try register(&set);
    var tally: kc.gates.Tally = .{};
    try kc.gates.runAll(t.allocator, set.kernels.items, 47, &tally);
    try t.expectEqual(4, tally.passed);
    try t.expectEqual(2, tally.caught);
    for (set.kernels.items) |kernel| {
        if (kernel.control != null) continue;
        const p: *Probe = @ptrCast(@alignCast(kernel.ctx));
        for (kernel.spec.served) |z| {
            try t.expect(try p.prepare(z, .random, 7));
            try p.run();
            var g = Graph.init(t.allocator, p.rig.stream());
            defer g.deinit();
            const r: c_int = @intCast(z.rows);
            const n: c_int = @intCast(z.n);
            const got = switch (p.kind) {
                .activation, .weight => try kda.quantize(g.s, p.args[0], p.kind == .weight),
                .projection => blk: {
                    const x = try p.rig.input(.bfloat16, &.{ 1, r, @intCast(z.k) }, p.values[0 .. z.rows * z.k]);
                    break :blk try kda.project(g.s, x, p.args[1]);
                },
                .one_p => blk: {
                    const q = try g.reshape(p.args[0], &.{ 1, 32, r, 512 });
                    const kv = try g.reshape(p.args[1], &.{ 1, 1, n, 512 });
                    const idx = try g.reshape(p.args[2], &.{ 1, r, n });
                    const two = try g.adopt((try dsa.sparseLatent(g.s, q, kv, idx, 0.0625, false)).?);
                    try t.expect(!std.mem.eql(u8, p.rig.outputBytes(), try p.rig.bytesOf(&.{two})));
                    break :blk (try dsa.sparseLatent(g.s, q, kv, idx, 0.0625, true)).?;
                },
            };
            defer _ = mlx.mlx_array_free(got);
            try t.expectEqualSlices(u8, p.rig.outputBytes(), try p.rig.bytesOf(&.{got}));
        }
    }
}
