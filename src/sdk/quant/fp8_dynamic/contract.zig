//! Contract for packed activation blocks, dense projections, clamped gate pairs and routed partials.
const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const kc = @import("../../testing/kernel_contract/root.zig");
const spec = kc.spec;
const metal = kc.metal;
const fp = @import("../fp8_dynamic.zig");
const ref = @import("../fp8_dynamic_ref.zig");
const t = std.testing;
const ExpertTiles = @import("../fp8_block128_gemv.zig").ExpertTiles;
const Shape = spec.Shape;
const Array = mlx.mlx_array;
const q_launch = metal.Launch{ .name = "fp8_dynamic_quant", .inputs = &.{"x"}, .outputs = &.{"y"}, .source = fp.quant_source, .header = fp.header, .tg_bytes = 0, .m1 = 128, .m2 = 128 };
const p_launch = metal.Launch{ .name = "fp8_dynamic_gemv", .inputs = fp.gemv_inputs, .outputs = &.{"y"}, .source = fp.gemv_source, .header = fp.header, .tg_bytes = fp.max_split_blocks * 16 * 2 * @sizeOf(f32), .m1 = 128, .m2 = 128 };

const g_launch = metal.Launch{ .name = "fp8_dynamic_gemm", .inputs = fp.gemm_inputs, .outputs = &.{"y"}, .source = fp.gemm_source, .header = fp.header, .tg_bytes = 0, .m1 = 128, .m2 = 128 };
const n_launch = metal.Launch{ .name = "fp8_dynamic_gemm_nax", .inputs = fp.gemm_inputs, .outputs = &.{"y"}, .source = fp.gemm_source, .header = fp.nax_header, .tg_bytes = 32 * 33 * 8, .m1 = 128, .m2 = 128, .offline = false, .min_gen = 17 };
const d_launch = metal.Launch{ .name = "fp8_dynamic_direct", .inputs = fp.gemm_inputs, .outputs = &.{"y"}, .source = fp.direct_source, .header = fp.direct_header, .tg_bytes = 0, .m1 = 128, .m2 = 128, .offline = false, .min_gen = 17 };
const split_launch = metal.Launch{ .name = "fp8_dynamic_split", .inputs = fp.gemm_inputs, .outputs = &.{"y"}, .source = fp.split_source, .header = fp.direct_header, .tg_bytes = 16 * 1024, .m1 = 128, .m2 = 128, .offline = false, .min_gen = 17 };
const sort_launch = metal.Launch{ .name = "fp8_dynamic_sort", .inputs = fp.sort_inputs, .outputs = &.{"y"}, .source = fp.sort_source, .header = fp.header, .tg_bytes = 0, .m1 = 128, .m2 = 128 };
const device = @import("../../../mlx/device.zig");

fn pack(x: []const u16, words: []u32) !void {
    for (0..x.len / 128) |b| {
        const block = words[b * 33 ..][0..33];
        var scale: [1]f32 = undefined;
        ref.quantize(x[128 * b ..][0..128], std.mem.sliceAsBytes(block[0..32]), &scale) catch |err| switch (err) {
            error.NonFiniteActivation => {
                @memset(block[0..32], 0);
                scale[0] = std.math.nan(f32);
            },
            else => return err,
        };
        block[32] = @bitCast(scale[0]);
    }
}

// Read the packed oracle in projection order. Each half is the exact E4M3 value divided by 256.
fn expand(words: []const u32, rows: usize, out: []u32) void {
    const blocks = words.len / (33 * rows);
    const h = std.mem.bytesAsSlice(f16, std.mem.sliceAsBytes(out[0 .. rows * blocks * 64]));
    for (0..blocks) |b| for (0..rows) |r| {
        const dst = b * rows + r;
        out[rows * blocks * 64 + dst] = words[(r * blocks + b) * 33 + 32];
        for (0..128) |i| {
            const src = if (std.math.isPowerOfTwo(rows)) r ^ (i * rows / 128) else r;
            const codes = std.mem.sliceAsBytes(words[(src * blocks + b) * 33 ..][0..32]);
            h[dst * 128 + i] = @floatCast(ref.decode(codes[i]) / 256);
        }
    };
}

fn plant(x: []u16, k: usize) void {
    x[0] = 0x7fc0;
    x[k] = 0x7f80;
    x[2 * k] = 0xff80;
    x[3 * k] = 0x7f80;
    x[3 * k + 1] = 0xff80;
}

fn planes(q: []const u32, blocks: usize, order: ?[]const u32, top: usize, out: []u32) void {
    const rows = out.len / (blocks * 33);
    for (0..rows) |j| {
        const row = if (order) |o| o[j] / top else j;
        for (0..blocks) |b| {
            const src = q[(row * blocks + b) * 33 ..][0..33];
            const dst = j * blocks + b;
            @memcpy(out[dst * 32 ..][0..32], src[0..32]);
            out[rows * blocks * 32 + dst] = src[32];
        }
    }
}

const Quant = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &q_launch,
    x: Array = .{},
    words: []u32 = &.{},
    routed: bool = true,
    direct: bool = false,
    order: Array = .{},
    shape: Shape = undefined,

    pub fn deinit(c: *Quant) void {
        c.rig.a.free(c.words);
        c.rig.deinit();
    }
    pub fn geometry(c: *const Quant, z: Shape) ?metal.Geometry {
        if (z.k % 128 != 0 or z.rows > (if (c.routed) 8 * fp.max_rows else fp.max_rows)) return null;
        const blocks: c_int = @intCast(z.k / 128);
        const rows: c_int = @intCast(z.rows);
        if (c.launch == &sort_launch) {
            const l = fp.sortLaunch(rows * 8, blocks);
            var g = metal.Geometry{ .grid = l.grid, .tg = l.tg, .poison = 12345 };
            g.int("ROUTES", 8);
            g.out(&.{ rows * 8, blocks * 33 }, .uint32);
            return g;
        }
        var g = metal.Geometry{ .grid = .{ 32, rows * blocks, 1 }, .tg = .{ 32, 1, 1 }, .poison = 12345 };
        const layout = fp.activation(rows, c.routed, blocks);
        g.int("TILE", layout.tile);
        g.int("PLANES", @intFromBool(c.direct));
        if (c.direct) g.out(&.{ rows, blocks * 33 }, .uint32) else g.out(&.{ rows, blocks, layout.words }, .uint32);
        return g;
    }
    pub fn prepare(c: *Quant, z: Shape, fill: spec.Fill, seed: u64) !bool {
        if (c.geometry(z) == null) return false;
        c.rig.reset();
        c.shape = z;
        const a = c.rig.a;
        const x = try a.alloc(u16, z.rows * z.k);
        defer a.free(x);
        var r = std.Random.DefaultPrng.init(seed);
        for (x) |*v| v.* = spec.toBf16(r.random().floatNorm(f32));
        if (fill == .nonfinite) plant(x, z.k);
        c.rig.a.free(c.words);
        c.words = &.{};
        const layout = fp.activation(@intCast(z.rows), c.routed, @intCast(z.k / 128));
        const blocks = x.len / 128;
        const copies: usize = if (c.launch == &sort_launch) 8 else 1;
        c.words = try a.alloc(u32, blocks * @as(usize, @intCast(layout.words)) * copies);
        if (c.direct or layout.tile != 0) {
            const q = try a.alloc(u32, blocks * 33);
            defer a.free(q);
            try pack(x, q);
            if (c.launch == &sort_launch) {
                const order = try a.alloc(u32, z.rows * 8);
                defer a.free(order);
                for (order, 0..) |*slot, i| slot.* = @intCast(i);
                r.random().shuffle(u32, order);
                const src = try a.alloc(u32, q.len);
                defer a.free(src);
                planes(q, z.k / 128, null, 1, src);
                planes(q, z.k / 128, order, 8, c.words);
                c.x = try c.rig.inputRaw(.uint32, &.{ @intCast(z.rows), @intCast(z.k / 128 * 33) }, std.mem.sliceAsBytes(src));
                c.order = try c.rig.inputRaw(.uint32, &.{@intCast(order.len)}, std.mem.sliceAsBytes(order));
                return true;
            }
            if (c.direct) planes(q, z.k / 128, null, 1, c.words) else expand(q, z.rows, c.words);
        } else try pack(x, c.words);
        c.x = try c.rig.inputRaw(.bfloat16, &.{ @intCast(z.rows), @intCast(z.k) }, std.mem.sliceAsBytes(x));
        return true;
    }
    pub fn run(c: *Quant) !void {
        try c.rig.launch(c.launch, c.geometry(c.shape).?, if (c.launch == &sort_launch) &.{ c.x, c.order } else &.{c.x});
    }
    pub fn count(c: *const Quant) usize {
        return c.words.len;
    }
    pub fn reference(c: *const Quant, want: []f64, mag: []f64) !void {
        for (want, c.words) |*v, w| v.* = @floatFromInt(w);
        @memset(mag, 0);
    }
    pub fn check(c: *Quant, _: spec.Gate) !?[]const u8 {
        return if (std.mem.eql(u8, c.rig.outputBytes(), std.mem.sliceAsBytes(c.words))) null else "activation bytes or F32 scale differ";
    }
    fn wrapper(c: *Quant) !Array {
        if (c.launch == &sort_launch) return fp.sortCodes(c.x, c.order, 8, c.rig.stream());
        return fp.quantizeFor(c.x, c.routed, if (c.direct) .direct else .baseline, c.rig.stream());
    }
};

const Arm = enum { dense, partial, shared, gate, down };
const control_scale: f32 = 0.0014260032;
const Fault = enum { none, axes, early, route, weight_first, swapped, swapped_tiles };
const Case = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &p_launch,
    mode: fp.Gemm = .baseline,
    arena: std.heap.ArenaAllocator,
    arm: Arm,
    fault: Fault,
    tiled: bool = false,
    paired: bool = false,
    plain: [2]Array = undefined,
    shape: Shape = undefined,
    args: [8]Array = undefined,
    q: []u32 = undefined,
    codes: []u8 = undefined,
    scales: []f32 = undefined,
    ids: []u32 = undefined,
    order: ?[]u32 = null,
    original: Array = .{},
    up_factor: f64 = 1,

    pub fn deinit(c: *Case) void {
        c.arena.deinit();
        c.rig.deinit();
    }
    fn top(c: *const Case) usize {
        return if (c.arm == .gate or c.arm == .down) 8 else 1;
    }
    fn routes(c: *const Case) c_int {
        return if (c.top() == 8) 8 else 0;
    }
    fn limit(c: *const Case) c_int {
        return if (c.arm == .gate or c.arm == .shared) 10 else 0;
    }
    fn dtype(c: *const Case) mlx.mlx_dtype {
        return if (c.arm == .partial or c.arm == .down) .float32 else .bfloat16;
    }
    pub fn geometry(c: *const Case, z: Shape) ?metal.Geometry {
        if (z.k % 128 != 0 or z.n % 128 != 0 or z.rows > fp.max_rows) return null;
        if (c.launch == &p_launch and z.rows > 16) return null;
        const jobs: c_int = @intCast(z.rows * c.top());
        const n: c_int = @intCast(z.n);
        if (c.launch != &p_launch) {
            const l = if (c.paired) fp.pairedDownLaunch(jobs, c.routes(), n) else c.mode.launch(jobs, c.routes(), n, c.limit());
            var g = metal.Geometry{ .grid = l.grid, .tg = l.tg };
            g.out(&.{ jobs, n }, c.dtype());
            if (c.mode.planes()) g.int("PLANT", @intFromBool(c.fault == .weight_first)) else g.int("MODE", @backingInt(c.mode));
            if (c.launch == &split_launch) g.int("STAGED", @intFromBool(c.mode == .staged));
            if (c.mode.planes()) g.int("TILED", @intFromBool(c.tiled));
            g.int("ROUTES", c.routes());
            g.int("LIMIT", c.limit());
            g.dtype("T", c.dtype());
            return g;
        }
        const p = fp.projection(@intCast(z.rows), c.routes(), c.limit(), n, @intCast(z.k / 128));
        var g = metal.Geometry{ .grid = p.launch.grid, .tg = p.launch.tg };
        g.out(&.{ jobs, n }, c.dtype());
        g.int("TILE", p.tile);
        g.int("ROUTES", c.routes());
        g.int("LIMIT", c.limit());
        g.int("COLS", p.cols);
        g.int("SPLIT", p.split);
        g.int("TILED", @intFromBool(c.tiled));
        g.dtype("T", c.dtype());
        return g;
    }
    pub fn prepare(c: *Case, z: Shape, fill: spec.Fill, seed: u64) !bool {
        if (c.geometry(z) == null) return false;
        c.rig.reset();
        if (c.mode.planes() and !fp.directAvailable()) return error.NaxOnly;
        _ = c.arena.reset(.free_all);
        const a = c.arena.allocator();
        c.shape = z;
        const rows = if (c.arm == .down) z.rows * c.top() else z.rows;
        const blocks = z.k / 128;
        c.q = try a.alloc(u32, rows * blocks * 33);
        const x = try a.alloc(u16, rows * z.k);
        var r = std.Random.DefaultPrng.init(seed);
        // Exact dyadic dots isolate the nonlinear BF16 boundaries from changes in F32 reduction order.
        const dyadic = !c.mode.planes() and c.limit() != 0 and fill == .random;
        for (x, 0..) |*v, i| {
            const value: f32 = if (!dyadic) r.random().floatNorm(f32) else if (i % 128 == 0) 448 else @floatFromInt(r.random().int(i4));
            v.* = spec.toBf16(value);
        }
        if (fill == .nonfinite) plant(x, z.k);
        if (fill == .stress) {
            @memset(x, 0);
            for (0..rows) |i| {
                const b = x[i * z.k ..];
                b[0] = spec.toBf16(64);
                b[1] = spec.toBf16(1);
                b[2] = spec.toBf16(448);
                b[127] = spec.toBf16(-64);
            }
        }
        const boundary = c.mode.planes() and c.arm == .gate and fill == .random;
        if (boundary) {
            @memset(x[0..z.k], 0);
            x[0] = spec.toBf16(2);
        }
        try pack(x, c.q);
        const layout = fp.activation(@intCast(rows), c.launch != &p_launch or c.routes() != 0, @intCast(blocks));
        const wide = layout.tile != 0;
        const words = if (wide) try a.alloc(u32, rows * blocks * 65) else c.q;
        if (wide) expand(c.q, rows, words);
        c.args[0] = try c.rig.inputRaw(.uint32, &.{ @intCast(rows), @intCast(blocks), layout.words }, std.mem.sliceAsBytes(words));
        c.original = c.args[0];
        const experts = c.top();
        c.codes = try a.alloc(u8, experts * z.n * z.k);
        c.scales = try a.alloc(f32, experts * (z.n / 128) * blocks);
        for (c.codes, 0..) |*v, i| {
            if (dyadic) {
                v.* = if (i % 128 == 0) 0 else ref.encode(@floatFromInt(r.random().int(i4)));
                continue;
            }
            v.* = if (fill == .stress) switch (i % z.k) {
                0, 127 => ref.encode(64),
                1 => ref.encode(1),
                else => 0,
            } else r.random().uintLessThan(u8, 127) | (r.random().int(u8) & 128);
        }
        for (c.scales) |*v| {
            v.* = if (fill == .stress) 1 else if (dyadic)
                @as(f32, @floatFromInt(r.random().uintLessThan(u8, 8) + 1)) / 512
            else
                (0.001 + r.random().float(f32) * 0.01) * (if (c.mode.planes()) @as(f32, 0.025) else 1);
        }
        // The first dot lands just above a BF16 midpoint, exactly on it with the scales reversed.
        if (boundary) {
            c.codes[0] = ref.encode(352);
            c.scales[0] = control_scale;
        }
        const sw = try a.dupe(f32, c.scales);
        switch (c.fault) {
            .axes => std.mem.swap(f32, &sw[1], &sw[2]),
            .early => for (sw) |*v| {
                v.* = ref.bf(v.*);
            },
            else => {},
        }
        const dims = [_]c_int{ @intCast(experts), @intCast(z.n), @intCast(z.k) };
        const grid = [_]c_int{ dims[0], @intCast(z.n / 128), @intCast(blocks) };
        const start: usize = if (experts == 1) 1 else 0;
        c.args[1] = try c.rig.inputRaw(.uint8, dims[start..], c.codes);
        c.args[2] = try c.rig.inputRaw(.float32, grid[start..], std.mem.sliceAsBytes(sw));
        c.args[3] = c.args[1];
        c.args[4] = c.args[2];
        const distinct = dyadic or (c.launch == &split_launch and c.limit() != 0 and fill == .random and c.fault != .weight_first);
        c.up_factor = if (distinct) -0.5 else 1;
        if (distinct) {
            const up = try a.dupe(u8, c.codes);
            for (up) |*v| v.* ^= 0x80;
            for (sw) |*v| v.* *= 0.5;
            c.args[3] = try c.rig.inputRaw(.uint8, dims[start..], up);
            c.args[4] = try c.rig.inputRaw(.float32, grid[start..], std.mem.sliceAsBytes(sw));
        }
        if (c.tiled) {
            c.plain = .{ c.args[1], c.args[3] };
            const sh = try ExpertTiles.shape(dims[0], dims[1], dims[2]);
            const buf = try a.alloc(u8, c.codes.len);
            try ExpertTiles.pack(buf, c.codes, z.k);
            if (c.fault == .swapped_tiles and fill == .random)
                std.mem.swap([4096]u8, buf[0..4096], buf[4096..8192]);
            c.args[1] = try c.rig.inputRaw(.uint8, &sh, buf);
            if (distinct) for (buf) |*v| {
                v.* ^= 0x80;
            };
            c.args[3] = try c.rig.inputRaw(.uint8, &sh, buf);
        }
        c.ids = try a.alloc(u32, z.rows * experts);
        if (experts == 1) {
            if (c.mode.planes()) c.args[0] = try c.directInput(null);
            @memset(c.ids, 0);
            @memset(c.args[5..], c.args[0]);
            return true;
        }
        // Independent run table, including an empty expert and ragged tiles.
        for (c.ids, 0..) |*v, i| {
            const id = (i + i / experts) % experts;
            v.* = @intCast(if (c.launch != &p_launch and id == 7) i % 3 else id);
        }
        const ids = try a.dupe(u32, c.ids);
        if (c.fault == .route) std.mem.swap(u32, &ids[0], &ids[1]);
        const order = try a.alloc(u32, ids.len);
        c.order = order;
        var starts: [9]i32 = @splat(0);
        var tiles: [9]i32 = @splat(0);
        var at: usize = 0;
        for (0..experts) |e| {
            for (ids, 0..) |id, i| if (id == e) {
                order[at] = @intCast(i);
                at += 1;
            };
            starts[e + 1] = @intCast(at);
            const per = if (c.paired) 64 else c.mode.tile();
            tiles[e + 1] = tiles[e] + @divTrunc(starts[e + 1] - starts[e] + per - 1, per);
        }
        if (c.mode.planes()) c.args[0] = try c.directInput(order);
        const sh = [_]c_int{@intCast(ids.len)};
        const sorted = try c.rig.inputRaw(.uint32, &sh, std.mem.sliceAsBytes(order));
        if (c.launch == &p_launch) {
            c.args[5] = try c.rig.inputRaw(.uint32, &sh, std.mem.sliceAsBytes(ids));
            c.args[6] = sorted;
        } else {
            c.args[5] = sorted;
            c.args[6] = try c.rig.inputRaw(.int32, &.{9}, std.mem.asBytes(&starts));
            c.args[7] = try c.rig.inputRaw(.int32, &.{9}, std.mem.asBytes(&tiles));
        }
        return true;
    }
    fn directInput(c: *Case, order: ?[]const u32) !Array {
        const blocks = c.shape.k / 128;
        const rows = if (order) |o| o.len else c.q.len / (33 * blocks);
        const buf = try c.arena.allocator().alloc(u32, rows * blocks * 33);
        planes(c.q, blocks, order, if (c.arm == .gate) c.top() else 1, buf);
        return c.rig.inputRaw(.uint32, &.{ @intCast(rows), @intCast(blocks * 33) }, std.mem.sliceAsBytes(buf));
    }
    pub fn run(c: *Case) !void {
        var args = c.args;
        if (c.fault == .swapped) {
            std.mem.swap(Array, &args[1], &args[3]);
            std.mem.swap(Array, &args[2], &args[4]);
        }
        try c.rig.launch(c.launch, c.geometry(c.shape).?, args[0..c.launch.inputs.len]);
    }
    pub fn count(c: *const Case) usize {
        return c.shape.n * c.ids.len;
    }

    fn finish(c: *const Case, v: f64) f64 {
        if (c.limit() == 0 or !std.math.isFinite(v)) return v;
        const g = @min(spec.roundTo(.bf16, v), 10);
        const u = c.up_factor * v;
        return spec.roundTo(.bf16, g / (1 + @exp(-g))) * std.math.clamp(spec.roundTo(.bf16, u), -10, 10);
    }

    pub fn reference(c: *const Case, want: []f64, mag: []f64) !void {
        const z = c.shape;
        const blocks = z.k / 128;
        for (want, mag, 0..) |*y, *m, i| {
            const slot = if (c.mode.planes() and c.arm == .gate) c.order.?[i / z.n] else i / z.n;
            const row = c.ids[slot] * z.n + i % z.n;
            const xr = if (c.arm == .gate) slot / c.top() else slot;
            var sum: f64 = 0;
            m.* = 0;
            for (0..blocks) |b| {
                const words = c.q[(xr * blocks + b) * 33 ..][0..33];
                const sx: f32 = @bitCast(words[32]);
                const d = ref.dot64(std.mem.sliceAsBytes(words[0..32]), c.codes[row * z.k + b * 128 ..][0..128], &.{sx}, &.{c.scales[row / 128 * blocks + b]});
                sum += d.sum;
                m.* += d.mag;
            }
            y.* = c.finish(sum);
        }
    }

    pub fn simulate(c: *const Case, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        // The only nonzero stress block is 4096 + 1 - 4096. All slots and columns have the same dot.
        var terms: [128]f64 = @splat(0);
        const q = std.mem.sliceAsBytes(c.q[0..32]);
        for (&terms, q, c.codes[0..128]) |*v, x, w| v.* = @as(f64, ref.decode(x)) * ref.decode(w);
        @memset(out, c.finish(spec.sumIn(acc, order, &terms)));
    }
    pub fn replaced(c: *Case) ![]const u8 {
        if (c.tiled) {
            const plain = try c.project(c.mode, true);
            defer _ = mlx.mlx_array_free(plain);
            return c.rig.bytesOf(&.{plain});
        }
        const y = try c.project(.baseline, false);
        defer _ = mlx.mlx_array_free(y);
        const bytes = try c.rig.bytesOf(&.{y});
        if (!c.mode.planes() or c.arm != .gate) return bytes;
        const sorted = try c.arena.allocator().alloc(u8, bytes.len);
        const stride = c.shape.n * 2;
        for (c.order.?, 0..) |slot, i| @memcpy(sorted[i * stride ..][0..stride], bytes[slot * stride ..][0..stride]);
        return sorted;
    }

    fn wrapper(c: *Case) !Array {
        return c.project(c.mode, false);
    }

    fn project(c: *Case, mode: fp.Gemm, plain: bool) !Array {
        const routes_opt: ?fp.Routes = if (c.routes() == 0) null else blk: {
            const ids = mlx.mlx_array_new_data(c.ids.ptr, &.{ @intCast(c.shape.rows), c.routes() }, 2, .uint32);
            defer _ = mlx.mlx_array_free(ids);
            break :blk try fp.Routes.initPrompt(ids, c.routes(), mode, c.paired and !plain, c.rig.stream());
        };
        defer if (routes_opt) |r| r.deinit();
        const clean = c.fault == .axes or c.fault == .early;
        const shape = mlx.getShape(c.args[2]);
        const grid = if (clean) mlx.mlx_array_new_data(c.scales.ptr, shape.ptr, @intCast(shape.len), .float32) else c.args[2];
        defer if (clean) {
            _ = mlx.mlx_array_free(grid);
        };
        const w = fp.Weight{ .codes = if (plain) c.plain[0] else c.args[1], .grid = grid };
        const up = fp.Weight{ .codes = if (plain) c.plain[1] else c.args[3], .grid = c.args[4] };
        const x = if (!mode.planes()) c.original else if (c.arm == .gate) try c.directInput(null) else c.args[0];
        return fp.projectFor(x, w, if (c.limit() == 0) null else up, routes_opt, c.limit(), c.dtype(), mode, c.rig.stream());
    }
};

fn depth(z: Shape) usize {
    return 3 + 5 + 2 + z.k / 128;
}
const served = &[_]Shape{
    .{ .rows = 5, .n = 256, .k = 256 },  .{ .rows = 16, .n = 128, .k = 512 },
    .{ .rows = 1, .n = 128, .k = 4096 }, .{ .rows = 8, .n = 128, .k = 13 * 128 },
    .{ .rows = 2, .n = 128, .k = 1536 }, .{ .rows = 8, .n = 128, .k = 17 * 128 },
};
const gemm_served = &[_]Shape{
    .{ .rows = 17, .n = 256, .k = 256 }, .{ .rows = 33, .n = 128, .k = 512 },
    .{ .rows = 79, .n = 256, .k = 256 },
};
const dense_served = served ++ [_]Shape{
    .{ .rows = 8, .n = 4096, .k = 2048 }, .{ .rows = 8, .n = 8192, .k = 128 },
};
const edges = [3]spec.Tile{ .{ .size = 4 }, .{ .size = 128, .min = 128, .step = 128 }, .{ .size = 128, .min = 128, .step = 128 } };

fn serves(mode: fp.Gemm, arm: Arm) bool {
    return switch (mode) {
        .half, .reuse, .staged => arm == .gate or arm == .down,
        .split => arm == .gate or arm == .shared,
        else => true,
    };
}

fn controlFor(mode: fp.Gemm, arm: Arm, fault: Fault, tiled: bool) bool {
    if (tiled) return fault == .none or fault == .swapped_tiles;
    return switch (fault) {
        .none => true,
        .axes, .early => arm == .partial,
        .route => arm == .down and mode != .staged,
        .weight_first => mode.planes() and (arm == .gate or arm == .partial or arm == .down and mode == .staged),
        .swapped_tiles => false,
        .swapped => (mode == .split or mode == .staged) and arm != .down,
    };
}

pub fn register(set: *kc.Set) !void {
    inline for (.{ true, false }) |routed| try set.add(Quant, .{ .rig = metal.Rig.init(set.a), .routed = routed }, .{
        .name = if (routed) "fp8 dynamic quant" else "fp8 dynamic dense quant",
        .accum = .none,
        .depth = depth,
        .out = .u32,
        .tiles = edges,
        .served = served ++ gemm_served,
        .nan = .{ .stated = "nonfinite BF16 poisons its 128-column block with zero codes and a NaN scale" },
    }, null);
    inline for (.{ &q_launch, &sort_launch }) |launch| try set.add(Quant, .{ .rig = metal.Rig.init(set.a), .direct = true, .launch = launch }, .{
        .name = if (launch == &q_launch) "fp8 dynamic plane quant" else "fp8 dynamic sorted planes",
        .accum = .none,
        .depth = depth,
        .out = .u32,
        .tiles = .{ .{ .size = 32, .min = 17 }, edges[1], edges[2] },
        .served = gemm_served,
        .nan = .{ .stated = "zero codes and a NaN scale stay together in each plane" },
    }, null);
    inline for (.{
        .{ &p_launch, fp.Gemm.baseline, .plain },  .{ &g_launch, fp.Gemm.baseline, .plain },
        .{ &n_launch, fp.Gemm.baseline, .plain },  .{ &n_launch, fp.Gemm.half, .plain },
        .{ &n_launch, fp.Gemm.reuse, .plain },     .{ &d_launch, fp.Gemm.direct, .plain },
        .{ &split_launch, fp.Gemm.split, .plain }, .{ &split_launch, fp.Gemm.staged, .plain },
        .{ &p_launch, fp.Gemm.baseline, .tiled },  .{ &split_launch, fp.Gemm.split, .tiled },
        .{ &d_launch, fp.Gemm.direct, .tiled },    .{ &d_launch, fp.Gemm.direct, .paired },
    }) |variant| {
        const launch, const mode, const layout = variant;
        const tiled = layout != .plain;
        const paired = layout == .paired;
        inline for (.{ Arm.dense, Arm.partial, Arm.shared, Arm.gate, Arm.down }) |arm| {
            if (comptime !serves(mode, arm)) continue;
            if (tiled and arm != .down and (arm != .gate or mode == .direct)) continue;
            inline for (std.enums.values(Fault)) |fault| {
                if (comptime !controlFor(mode, arm, fault, tiled)) continue;
                const c = Case{ .launch = launch, .mode = mode, .rig = metal.Rig.init(set.a), .arena = std.heap.ArenaAllocator.init(set.a), .arm = arm, .fault = fault, .tiled = tiled, .paired = paired };
                try set.add(Case, c, .{
                    .name = "fp8 dynamic " ++ (if (paired) "paired " else "") ++ (if (tiled) "tiled " else "") ++ (if (launch == &p_launch) "" else if (launch == &g_launch) "gemm " else "nax ") ++ (if (mode == .baseline) "" else @tagName(mode) ++ " ") ++ @tagName(arm) ++ if (fault == .none) "" else " control " ++ @tagName(fault),
                    .accum = .f32,
                    .depth = depth,
                    .out = if (c.dtype() == .float32) .f32 else .bf16,
                    .tiles = if (launch == &p_launch) edges else .{ .{ .size = if (mode == .staged or paired) 64 else 32, .min = 17 }, edges[1], edges[2] },
                    .nax = launch == &n_launch or mode.planes(),
                    .replaces = if (tiled) launch.name else if (mode.planes()) n_launch.name else null,
                    .served = if (launch != &p_launch) gemm_served else if (c.routes() == 0) dense_served else served,
                    .ops = if (c.limit() != 0) 4 else 0,
                    .mids = if (c.limit() != 0) 1 else 0,
                }, if (fault == .none) null else .shapes);
            }
        }
    }
}

test "fp8 dynamic: contract gate controls and shipped wrappers" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = t.allocator;
    var set = kc.Set.init(a);
    defer set.deinit();
    try register(&set);
    var tally: kc.gates.Tally = .{};
    try kc.gates.runAll(a, set.kernels.items, 0xc0de, &tally);
    try t.expectEqual(@as(usize, if (fp.directAvailable()) 37 else if (device.naxAvailable()) 25 else 16), tally.passed);
    try t.expectEqual(@as(usize, if (fp.directAvailable()) 27 else if (device.naxAvailable()) 13 else 8), tally.caught);
    for (set.kernels.items) |k| {
        if (k.control != null or (k.spec.nax and !device.naxAvailable())) continue;
        if (k.spec.out == .u32) try drift(Quant, k) else try drift(Case, k);
    }
}
fn drift(comptime C: type, k: kc.gates.Kernel) !void {
    const c: *C = @ptrCast(@alignCast(k.ctx));
    // Drift checks the wrapper selected on this device. Both implementations still run the gates.
    if (c.launch == &g_launch and device.naxAvailable()) return;
    if ((c.launch == &d_launch or c.launch == &split_launch) and !fp.directAvailable()) return;
    for (k.spec.served) |z| {
        try t.expect(try c.prepare(z, .random, 7));
        try c.run();
        const y = try c.wrapper();
        defer _ = mlx.mlx_array_free(y);
        try t.expectEqualSlices(u8, c.rig.outputBytes(), try c.rig.bytesOf(&.{y}));
        if (C == Case and (c.tiled or c.mode != .baseline)) try t.expectEqualSlices(u8, c.rig.outputBytes(), try c.replaced());
    }
}

test "fp8 dynamic: every served dispatch fits M1 through M5" {
    const a = t.allocator;
    var errors: std.ArrayList(u8) = .empty;
    defer errors.deinit(a);
    for ([_]*const metal.Launch{ &g_launch, &n_launch, &n_launch, &n_launch, &d_launch, &split_launch, &split_launch }, [_]fp.Gemm{ .baseline, .baseline, .half, .reuse, .direct, .split, .staged }) |launch, mode| {
        for ([_]usize{ 17, 31, 32, 33, 512, 2048, 4096, 8192, 16384 }) |rows| {
            const z = Shape{ .rows = rows, .n = 4096, .k = 8192 };
            for (std.enums.values(Arm)) |arm| {
                if (!serves(mode, arm)) continue;
                const c = Case{ .launch = launch, .mode = mode, .rig = metal.Rig.init(a), .arena = std.heap.ArenaAllocator.init(a), .arm = arm, .fault = .none };
                try limits(launch, z, c.geometry(z).?, &errors);
            }
        }
    }
    for (dense_served) |z| {
        for ([_]bool{ true, false }) |routed| {
            const q = Quant{ .rig = metal.Rig.init(a), .routed = routed };
            try limits(q.launch, z, q.geometry(z).?, &errors);
        }
        inline for (.{ Arm.dense, Arm.partial, Arm.shared, Arm.gate, Arm.down }) |arm| {
            const c = Case{ .rig = metal.Rig.init(a), .arena = std.heap.ArenaAllocator.init(a), .arm = arm, .fault = .none };
            try limits(c.launch, z, c.geometry(z).?, &errors);
        }
    }
}

test "fp8 dynamic: dense jobs share weights across all rows and split long reductions" {
    for (1..17) |rows| {
        const m: c_int = @intCast(rows);
        for ([_]c_int{ 0, 10 }) |limit| {
            const p = fp.projection(m, 0, limit, 4096, 64);
            try t.expectEqual(m, p.tile);
            try t.expectEqual(1, p.launch.grid[2]);
            try t.expectEqual(64, p.split);
            try t.expectEqual(4096 * 4, p.launch.grid[1] * p.cols);
        }
        const bank = fp.projection(m, 8, 10, 1024, 32);
        try t.expectEqual(1, bank.tile);
        try t.expectEqual(8 * m, bank.launch.grid[2]);
    }
    try t.expectEqual(0, fp.projection(16, 0, 10, 4096, 65).split);
}

test "fp8 dynamic: short wide projections fold locally and long rank projections split K" {
    for (1..17) |rows| {
        const m: c_int = @intCast(rows);
        const q = fp.projection(m, 0, 0, 8192, 12);
        try t.expectEqual(0, q.split);
        try t.expectEqual(8192, q.launch.grid[1] * q.cols);
        try t.expectEqual(1, q.launch.grid[2]);
        try t.expectEqual(m, q.tile);
        try t.expectEqual(32, fp.projection(m, 0, 10, 6144, 32).split);
        try t.expectEqual(48, fp.projection(m, 0, 0, 4096, 48).split);
    }
    try t.expectEqual(12, fp.projection(1, 8, 10, 8192, 12).split);
}

test "fp8 dynamic: only split dense projections predecode a single row" {
    for ([_]bool{ false, true }) |routed| {
        const q = Quant{ .rig = metal.Rig.init(t.allocator), .routed = routed };
        for ([_]usize{ 8, 12, 15, 16, 32, 48, 64, 65 }) |blocks| {
            const z = Shape{ .rows = 1, .n = 4096, .k = blocks * 128 };
            const words = q.geometry(z).?.outs[0].shape[2];
            const wide = !routed and blocks >= 16 and blocks <= 64;
            try t.expectEqual(@as(c_int, if (wide) 65 else 33), words);
        }
    }
}

test "fp8 dynamic: eight rows share four outputs on wide projections within the scratch budget" {
    for ([_]c_int{ 0, 10 }) |limit| {
        const pair: c_int = if (limit == 0) 1 else 2;
        for ([_]c_int{ 32, 48, 64 }) |blocks| {
            const p = fp.projection(8, 0, limit, 4096, blocks);
            try t.expectEqual(4, p.cols * pair);
            try t.expectEqual(4096 * 4, p.launch.grid[1] * p.cols);
            try t.expect(p.split * p.tile * p.cols * pair * @sizeOf(f32) <= p_launch.tg_bytes);
        }
        try t.expectEqual(2, fp.projection(8, 0, limit, 1024, 32).cols * pair);
        try t.expectEqual(2, fp.projection(16, 0, limit, 4096, 64).cols * pair);
        try t.expectEqual(2, fp.projection(8, 8, limit, 4096, 32).cols * pair);
    }
    try t.expectEqual(4, fp.projection(8, 0, 0, 8192, 12).cols);
    try t.expectEqual(2, fp.projection(8, 0, 0, 4096, 8).cols);
}

fn limits(l: *const metal.Launch, z: Shape, g: metal.Geometry, errors: *std.ArrayList(u8)) !void {
    const a = t.allocator;
    try t.expectEqual(0, try kc.limits.metalAll(&.{l.record(l.name, z, g.threads())}, errors, a));
    try t.expectEqual(0, try l.described(l.name, g, errors, a));
}

test "fp8 dynamic: prompt blocks use packed codes for a whole chunk including every routed down slot" {
    for ([_]c_int{ 17, 33, 512, 2048, 4096, 8192, 16384 }) |rows| {
        try t.expectEqual(0, fp.activation(rows, false, 32).tile);
        try t.expectEqual(33, fp.activation(rows * 8, true, 8).words);
        const q = Quant{ .rig = metal.Rig.init(t.allocator), .routed = true };
        try t.expect(q.geometry(.{ .rows = @intCast(rows * 8), .k = 1024, .n = 4096 }) != null);
    }
}

test "fp8 dynamic: shared weights keep 16-row run boundaries and four complete SIMD groups" {
    for ([_]c_int{ 17, 32, 33, 4096, 16384 }) |rows| {
        try t.expectEqual(@divTrunc(rows + 15, 16), fp.Gemm.baseline.launch(rows, 0, 4096, 0).grid[2]);
        for ([_]c_int{ 0, 10 }) |limit| {
            const l = fp.Gemm.baseline.launch(8 * rows, 288, 1024, limit);
            try t.expectEqual(@divTrunc(8 * rows + 15, 16) + @min(8 * rows, 288), l.grid[2]);
            try t.expectEqual(4, l.tg[1]);
            try t.expectEqual(0, @rem(l.grid[1], l.tg[1]));
        }
    }
}

test "fp8 dynamic: direct uses the same 32-row runs for gate and down with 32 columns per SIMD group" {
    for ([_]c_int{ 17, 32, 33, 35, 79, 2048, 8192, 16384 }) |rows| {
        for ([_]c_int{ 0, 10 }) |limit| {
            const l = fp.Gemm.direct.launch(8 * rows, 288, 1024, limit);
            try t.expectEqual(@divTrunc(8 * rows + 31, 32) + @min(8 * rows, 288), l.grid[2]);
            try t.expectEqual(32, l.grid[1]);
            try t.expectEqual([3]c_int{ 32, 4, 1 }, l.tg);
            try t.expectEqual(@divTrunc(rows + 31, 32), fp.Gemm.direct.launch(rows, 0, 128, limit).grid[2]);
        }
    }
}

test "fp8 dynamic: split banks keep whole threadgroups on one expert" {
    for ([_]c_int{ 17, 33, 64, 65, 1024, 2048, 4096, 8192 }) |rows| {
        for ([_]fp.Gemm{ .split, .staged }) |mode| {
            const per: c_int = if (mode == .staged) 64 else 32;
            try t.expectEqual(per, mode.tile());
            try t.expectEqual(.split, mode.dense());
            try t.expectEqual(.direct, mode.dense().kernel(0));
            for ([_]c_int{ 0, 10 }) |limit| {
                const l = mode.launch(rows * 8, 288, 1024, limit);
                try t.expectEqual(@divTrunc(rows * 8 + per - 1, per) + @min(rows * 8, 288), l.grid[2]);
                if (mode == .split and limit == 0) {
                    try t.expectEqual(fp.Gemm.direct.launch(rows * 8, 288, 1024, 0), l);
                } else {
                    const threads = per * @as(c_int, if (limit == 0) 1 else 2);
                    try t.expectEqual([3]c_int{ threads, 1, 1 }, l.tg);
                    try t.expectEqual(threads, l.grid[0]);
                    try t.expectEqual(32, l.grid[1]);
                }
            }
        }
    }
}

const Graph = @import("../../../mlx/ops.zig").Graph;
const bank_experts = 15;

fn routeIds(ids: []u32) void {
    const rows = ids.len / 8;
    if (rows != 79) {
        for (ids, 0..) |*id, i| id.* = @intCast((i * 7) % bank_experts);
        return;
    }
    const counts = [_]usize{ 0, 1, 15, 16, 17, 31, 32, 33, 64, 65, 79, 79, 79, 79, 42 };
    var j: usize = 0;
    for (counts, 0..) |n, e| {
        for (j..j + n) |i| ids[i % rows * 8 + i / rows] = @intCast(e);
        j += n;
    }
    std.debug.assert(j == ids.len);
}

fn finiteCode(i: usize) u8 {
    return @intCast(i % 254 + @intFromBool(i % 254 >= 127));
}

fn testBank(g: *Graph, k: c_int, rng: std.Random) !fp.Weight {
    const codes = try t.allocator.alloc(u8, @intCast(bank_experts * 128 * k));
    defer t.allocator.free(codes);
    rng.bytes(codes);
    for (codes, 0..) |*v, i| {
        if (v.* & 127 == 127) v.* -= 1;
        if (i % @as(usize, @intCast(128 * k)) < 254) v.* = finiteCode(i);
    }
    var sw: [bank_experts * 64]f32 = undefined;
    for (&sw) |*v| v.* = 0.00002 + 0.0002 * rng.float(f32);
    return .{
        .codes = try g.adopt(mlx.mlx_array_new_data(codes.ptr, &.{ bank_experts, 128, k }, 3, .uint8)),
        .grid = try g.adopt(mlx.mlx_array_new_data(&sw, &.{ bank_experts, 1, @divExact(k, 128) }, 3, .float32)),
    };
}

fn firstWeight(g: *Graph, w: fp.Weight) !fp.Weight {
    return .{ .codes = try g.reshape(try g.sliceAxis(w.codes, 0, 0, 1), &.{ 128, -1 }), .grid = try g.reshape(try g.sliceAxis(w.grid, 0, 0, 1), &.{ 1, -1 }) };
}

fn tileBank(g: *Graph, w: fp.Weight) !fp.Weight {
    const k: usize = @intCast(mlx.getShape(w.codes)[2]);
    const dst = try t.allocator.alloc(u8, mlx.mlx_array_size(w.codes));
    defer t.allocator.free(dst);
    try mlx.check(mlx.mlx_array_eval(w.codes));
    try ExpertTiles.pack(dst, mlx.mlx_array_data_uint8(w.codes).?[0..dst.len], k);
    const shape = try ExpertTiles.shape(bank_experts, 128, @intCast(k));
    return .{ .codes = try g.adopt(mlx.mlx_array_new_data(dst.ptr, &shape, shape.len, .uint8)), .grid = w.grid };
}

fn routedOutputs(g: *Graph, x: Array, ids: Array, w: fp.Weight, up: fp.Weight, mode: fp.Gemm) ![2]Array {
    const s = g.s;
    const k = mlx.getShape(x)[1];
    const runs = try fp.Routes.initMode(ids, bank_experts, mode, s);
    defer runs.deinit();
    const q = try g.adopt(try fp.quantizeFor(x, true, mode, s));
    const gate = try g.adopt(try fp.project(q, w, up, runs, 10, .bfloat16, s));
    // Repeat a narrow gate across K to exercise the served down quantizer without a full model bank.
    const jobs = runs.rows * runs.top;
    const repeated = try g.broadcast(try g.reshape(gate, &.{ jobs, 1, 128 }), &.{ jobs, @divExact(k, 128), 128 });
    const mid = try g.adopt(try fp.quantizeFor(try g.reshape(repeated, &.{ jobs, k }), true, mode, s));
    const down = try g.adopt(try fp.project(mid, w, null, runs, 0, .float32, s));
    const sorted = if (mode.planes() or runs.rows == 1) gate else try g.take(gate, runs.order.?, 0);
    return .{ sorted, down };
}

test "fp8 dynamic: direct and split served projections match NAX bytes at every K and tail including nonfinite blocks" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !fp.directAvailable()) return error.SkipZigTest;
    var rig = metal.Rig.init(t.allocator);
    defer rig.deinit();
    var prng = std.Random.DefaultPrng.init(1753);
    const rng = prng.random();
    for ([_]c_int{ 1024, 1536, 4096, 6144, 8192 }) |k| {
        var bank = Graph.init(t.allocator, rig.stream());
        defer bank.deinit();
        const w = try testBank(&bank, k, rng);
        const up = try testBank(&bank, k, rng);
        const tw = try tileBank(&bank, w);
        const tu = try tileBank(&bank, up);
        const max: c_int = if (k == 1024) 16384 else 8192;
        const x = try t.allocator.alloc(u16, @intCast(max * k));
        defer t.allocator.free(x);
        const ids = try t.allocator.alloc(u32, @intCast(max * 8));
        defer t.allocator.free(ids);
        for (x) |*v| v.* = spec.toBf16(rng.floatNorm(f32));
        // With peak 448 both blocks have unit scale, including signed zeros and subnormals.
        for (0..254) |i| x[i] = spec.toBf16(ref.decode(finiteCode(i)));
        x[@intCast(3 * k - 1)] = 0x7f80;
        for (1..17) |m| {
            const rows: c_int = @intCast(m);
            routeIds(ids[0 .. m * 8]);
            var g = bank.scope();
            defer g.deinit();
            const input = try g.adopt(mlx.mlx_array_new_data(x.ptr, &.{ rows, k }, 2, .bfloat16));
            const routes = try g.adopt(mlx.mlx_array_new_data(ids.ptr, &.{ rows, 8 }, 2, .uint32));
            const plain = try routedOutputs(&g, input, routes, w, up, .baseline);
            const tiled = try routedOutputs(&g, input, routes, tw, tu, .baseline);
            const want = try t.allocator.dupe(u8, try rig.bytesOf(&plain));
            defer t.allocator.free(want);
            try t.expectEqualSlices(u8, want, try rig.bytesOf(&tiled));
        }
        for ([_]c_int{ 17, 32, 33, 35, 79, 256, 512, 1024, 2048, 3071, 3072, 4096, 8192, 16384 }) |rows| {
            if (rows > max) continue;
            routeIds(ids[0..@intCast(rows * 8)]);
            var want: ?[]u8 = null;
            defer if (want) |v| t.allocator.free(v);
            for ([_]fp.Gemm{ .baseline, .direct, .split, .staged }) |mode| {
                var g = bank.scope();
                defer g.deinit();
                const input = try g.adopt(mlx.mlx_array_new_data(x.ptr, &.{ rows, k }, 2, .bfloat16));
                const routes = try g.adopt(mlx.mlx_array_new_data(ids.ptr, &.{ rows, 8 }, 2, .uint32));
                const dense = try firstWeight(&g, w);
                const q = try g.adopt(try fp.quantizeFor(input, true, mode, g.s));
                const routed = try routedOutputs(&g, input, routes, w, up, mode);
                const out = [_]Array{
                    try g.adopt(try fp.linearFor(input, dense.codes, dense.grid, mode, g.s)),
                    try g.adopt(try fp.project(q, dense, null, null, 0, .float32, g.s)),
                    try g.adopt(try fp.projectFor(q, dense, try firstWeight(&g, up), null, 10, .bfloat16, mode.dense(), g.s)),
                } ++ routed;
                const bytes = try rig.bytesOf(&out);
                const linear = mlx.mlx_array_data_float32(out[1]).?;
                try t.expect(std.math.isFinite(linear[0]) and std.math.isNan(linear[2 * 128]));
                if (want) |v| try t.expectEqualSlices(u8, v, bytes) else want = try t.allocator.dupe(u8, bytes);
                if (mode == .split) {
                    const tiled = try routedOutputs(&g, input, routes, tw, tu, mode);
                    const got = try rig.bytesOf(&tiled);
                    try t.expectEqualSlices(u8, want.?[want.?.len - got.len ..], got);
                }
                if (rows == 17 and mode == .baseline) {
                    for ([_]fp.Gemm{ .baseline, .half, .reuse, .staged }) |bad| {
                        try t.expectError(error.InvalidFp8Layout, routedOutputs(&g, input, routes, tw, tu, bad));
                    }
                    try t.expectError(error.InvalidFp8Layout, routedOutputs(&g, input, routes, tw, up, .split));
                }
            }
        }
    }
}

test "fp8 dynamic: direct control crosses a BF16 gate rounding boundary with the weight scale first" {
    const sx: f32 = 2.0 / 448.0;
    const dot: f32 = 448 * 352;
    const good = (dot * sx) * control_scale;
    const bad = (dot * control_scale) * sx;
    try t.expectEqual(@as(f32, 0.7421875), ref.swiglu(good, good, 10));
    try t.expectEqual(@as(f32, 0.73046875), ref.swiglu(bad, bad, 10));
}

test "fp8 dynamic: direct fixture covers the finite alphabet and the ragged expert runs" {
    var x: [256]u16 = @splat(0);
    for (0..254) |i| x[i] = spec.toBf16(ref.decode(finiteCode(i)));
    var q: [256]u8 = undefined;
    var sx: [2]f32 = undefined;
    try ref.quantize(&x, &q, &sx);
    for (0..254) |i| try t.expectEqual(finiteCode(i), q[i]);
    var ids: [79 * 8]u32 = undefined;
    routeIds(&ids);
    var counts: [bank_experts]usize = @splat(0);
    for (ids, 0..) |id, i| {
        try t.expect(std.mem.indexOfScalar(u32, ids[i - i % 8 .. i], id) == null);
        counts[id] += 1;
    }
    try t.expectEqualSlices(usize, &.{ 0, 1, 15, 16, 17, 31, 32, 33, 64, 65 }, counts[0..10]);
}

test "fp8 dynamic: keep each two-by-two down group within one expert" {
    const l = fp.pairedDownLaunch(4096 * 8, 288, 4096);
    try t.expectEqual([3]c_int{ 32, 2, 2 }, l.tg);
    try t.expectEqual([3]c_int{ 32, 128, 2 * (512 + 288) }, l.grid);
    try t.expectEqual([3]c_int{ 32, 4, 1 }, fp.Gemm.direct.launch(4096 * 8, 288, 4096, 0).tg);
}
