//! Read-only microbenchmark of local FP8 projections and routed slots in a cut GLM-5.3-Flash pack.
const std = @import("std");
const t = std.testing;
const Value = std.json.Value;
const Bytes = []const u8;
const mlx = @import("../../mlx/ffi.zig");
const host = @import("../../sdk/host.zig");
const fp = @import("../../sdk/quant/fp8_dynamic.zig");
const ref = @import("../../sdk/quant/fp8_dynamic_ref.zig");
const Stopwatch = @import("../../sdk/util/io_util.zig").Stopwatch;
const Array = mlx.mlx_array;
const Stream = mlx.mlx_stream;
const capacity = 104;
const samples = 24;
const budget = 2_000_000_000;
const widths = [_]usize{ 1, 2, 4, 8, 16 };
const l0 = "model.language_model.layers.0.";
const l3 = "model.language_model.layers.3.";

/// Only touched experts need addresses. Compact in numeric order so the sort sees the same ties.
fn compact(picks: [128]u32) [128]u32 {
    var map: [288]u32 = @splat(0);
    for (picks) |v| map[v] = 1;
    var n: u32 = 0;
    for (&map) |*v| {
        if (v.* == 0) continue;
        v.* = n;
        n += 1;
    }
    var out: [128]u32 = undefined;
    for (&out, picks) |*v, p| v.* = map[p];
    return out;
}

fn relocate(ids: [8]u32) [8]u32 {
    var moved = ids;
    for (&moved, 0..) |*id, i| {
        id.* %= samples;
        while (std.mem.indexOfScalar(u32, &ids, id.*) != null or std.mem.indexOfScalar(u32, moved[0..i], id.*) != null)
            id.* += samples;
    }
    return moved;
}

fn releaseCodes(payload: ?*anyopaque) callconv(.c) void {
    const bytes: *[]u8 = @ptrCast(@alignCast(payload.?));
    std.heap.page_allocator.free(bytes.*);
    std.heap.c_allocator.destroy(bytes);
}

/// Fill independent, full-size expert addresses with a sample of real tensors to bound pack I/O.
fn load(h: Shard, prefix: Bytes, proj: Bytes, n: usize, k: usize, bank: bool) !fp.Weight {
    const count: usize = if (bank) capacity else 1;
    const stride = n * k;
    const tiles = stride / (128 * 128);
    const codes = try std.heap.page_allocator.alloc(u8, count * stride);
    var owned = true;
    defer if (owned) std.heap.page_allocator.free(codes);
    const scales = try t.allocator.alloc(f32, count * tiles);
    defer t.allocator.free(scales);
    for (0..count) |e| {
        const w = codes[e * stride ..][0..stride];
        const sw = scales[e * tiles ..][0..tiles];
        if (e >= samples) {
            @memcpy(w, codes[(e % samples) * stride ..][0..stride]);
            @memcpy(sw, scales[(e % samples) * tiles ..][0..tiles]);
            continue;
        }
        // The release sorts names lexically. Experts 100..123 are all in shard 31.
        var buf: [8]u8 = undefined;
        const id = if (bank) try std.fmt.bufPrint(&buf, "{d}.", .{100 + e}) else "";
        var key: [256]u8 = undefined;
        try h.read(try std.fmt.bufPrint(&key, "{s}{s}{s}.weight", .{ prefix, id, proj }), "F8_E4M3", n, k, w);
        try h.read(try std.fmt.bufPrint(&key, "{s}{s}{s}.weight_scale_inv", .{ prefix, id, proj }), "F32", n / 128, k / 128, std.mem.sliceAsBytes(sw));
        try ref.validate(w, sw);
    }
    const dims = [_]c_int{ @intCast(count), @intCast(n), @intCast(k) };
    const grid = [_]c_int{ dims[0], @intCast(n / 128), @intCast(k / 128) };
    const start: usize = if (bank) 0 else 1;
    const rank: c_int = if (bank) 3 else 2;
    const bytes = try std.heap.c_allocator.create([]u8);
    bytes.* = codes;
    owned = false;
    const w = mlx.mlx_array_new_data_managed_payload(codes.ptr, dims[start..].ptr, rank, .uint8, @ptrCast(bytes), releaseCodes);
    errdefer _ = mlx.mlx_array_free(w);
    if (w.ctx == null or mlx.mlx_array_data_uint8(w) != codes.ptr) return error.Fp8BenchNoCopyRequired;
    const sc = mlx.mlx_array_new_data(scales.ptr, grid[start..].ptr, rank, .float32);
    if (sc.ctx == null) return error.Fp8BenchGrid;
    return .{ .codes = w, .grid = sc };
}

fn activations(m: usize, k: usize) !Array {
    const x = try t.allocator.alloc(u16, m * k);
    defer t.allocator.free(x);
    var prng = std.Random.DefaultPrng.init(53 + m * k);
    for (x) |*v| v.* = @import("../../sdk/quant/fp8_block128_gemv.zig").f32ToBf16(prng.random().floatNorm(f32));
    return mlx.mlx_array_new_data(x.ptr, &.{ @intCast(m), @intCast(k) }, 2, .bfloat16);
}

const Mlp = struct {
    gate: fp.Weight,
    up: fp.Weight,
    down: fp.Weight,
    fn init(h: Shard, prefix: Bytes, n: usize, bank: bool) !Mlp {
        const gate = try load(h, prefix, "gate_proj", n, 4096, bank);
        errdefer gate.deinit();
        const up = try load(h, prefix, "up_proj", n, 4096, bank);
        errdefer up.deinit();
        return .{ .gate = gate, .up = up, .down = try load(h, prefix, "down_proj", 4096, n, bank) };
    }
    fn deinit(p: Mlp) void {
        p.gate.deinit();
        p.up.deinit();
        p.down.deinit();
    }
};

const Call = union(enum) {
    quant: struct { x: Array, routed: bool = false },
    matmul: struct { x: Array, wt: Array },
    projection: struct { x: Array, w: fp.Weight, up: ?fp.Weight = null, routes: ?fp.Routes = null, dt: mlx.mlx_dtype },
    chain: struct { x: Array, p: Mlp, ids: ?Array },

    fn run(c: Call, s: Stream) !Array {
        switch (c) {
            .quant => |q| return fp.quantize(q.x, q.routed, s),
            .matmul => |p| {
                var y = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(y);
                try mlx.check(mlx.mlx_matmul(&y, p.x, p.wt, s));
                return y;
            },
            .projection => |p| return fp.project(p.x, p.w, p.up, p.routes, if (p.up != null) 10 else 0, p.dt, s),
            .chain => |p| return @import("moe_fused.zig").fp8Partials(s, p.x, p.ids, p.p.gate, p.p.up, p.p.down),
        }
    }

    fn measure(c: Call, s: Stream, label: Bytes, m: usize, pool: usize, used: usize, bytes: usize) !void {
        const warm = try c.run(s);
        defer _ = mlx.mlx_array_free(warm);
        try mlx.check(mlx.mlx_array_eval(warm));
        try finite(warm);
        try c.time(s, label, m, pool, used, bytes, 4, "");

        // MLX counts whole banks towards its split limit even when only eight experts are read.
        const h = try host.Host.process();
        const limits = h.commandBufferLimits() orelse return error.NoBufferLimits;
        var split = host.BufferSplit.of(h.t, 4096);
        split.target_ops = 512;
        split.follow(true);
        defer split.follow(false);
        var ops: i32 = 0;
        var mb: i32 = 0;
        if (!limits(h.gpu().ctx, 0, 0, &ops, &mb).isOk() or ops < split.target_ops or mb < split.target_mb)
            return error.Fp8BenchBufferLimits;
        try c.time(s, label, m, pool, used, bytes, 1, ".single");
        try c.time(s, label, m, pool, used, bytes, 16, ".batch16");
    }

    fn time(c: Call, s: Stream, label: Bytes, m: usize, pool: usize, used: usize, bytes: usize, comptime batch: usize, suffix: Bytes) !void {
        var dispatch: [5]u64 = undefined;
        var elapsed: [5]u64 = undefined;
        for (&dispatch, &elapsed) |*d, *ns| {
            var ys: [batch]Array = @splat(.{});
            defer for (ys) |y| {
                if (y.ctx != null) _ = mlx.mlx_array_free(y);
            };
            const sw = Stopwatch.init(t.io);
            for (&ys) |*y| y.* = try c.run(s);
            const outputs = mlx.mlx_vector_array_new_data(&ys, batch);
            defer _ = mlx.mlx_vector_array_free(outputs);
            try mlx.check(mlx.mlx_async_eval(outputs));
            d.* = sw.read();
            // The original record includes a stream sync. Wait on the submitted event for the one-buffer runs.
            try mlx.check(if (batch == 4) mlx.mlx_synchronize(s) else mlx.mlx_eval(outputs));
            ns.* = sw.read();
        }
        std.mem.sort(u64, &dispatch, {}, std.sort.asc(u64));
        std.mem.sort(u64, &elapsed, {}, std.sort.asc(u64));
        const total: f64 = @as(f64, @floatFromInt(elapsed[2])) / batch;
        const submit: f64 = @as(f64, @floatFromInt(dispatch[2])) / batch;
        std.debug.print("[fp8-bench] {s}{s} rows={d} pool={d} U={d} bytes={d} submit_us={d:.3} ms/call={d:.6} useful_GB/s={d:.2}\n", .{ label, suffix, m, pool, used, bytes, submit / 1e3, total / 1e6, @as(f64, @floatFromInt(bytes)) / total });
    }
};

fn finite(y: Array) !void {
    const len = mlx.mlx_array_size(y);
    switch (mlx.mlx_array_dtype(y)) {
        .bfloat16 => for (mlx.mlx_array_data_bfloat16(y).?[0..len]) |v| {
            if (v & 0x7f80 == 0x7f80) return error.NonFiniteOutput;
        },
        .float32 => for (mlx.mlx_array_data_float32(y).?[0..len]) |v| {
            if (!std.math.isFinite(v)) return error.NonFiniteOutput;
        },
        .uint32 => try finiteScales(mlx.mlx_array_data_uint32(y).?[0..len], @intCast(mlx.getShape(y)[2])),
        else => return error.UnexpectedDtype,
    }
}

fn finiteScales(words: []const u32, stride: usize) !void {
    const blocks = @divExact(words.len, stride);
    for (0..blocks) |i| {
        const index = if (stride == 33) 33 * i + 32 else 64 * blocks + i;
        if (!std.math.isFinite(@as(f32, @bitCast(words[index])))) return error.NonFiniteOutput;
    }
}

fn weightBytes(n: usize, k: usize) usize {
    return n * k + 4 * (n / 128) * (k / 128);
}

fn peakRss() !usize {
    var rss: std.c.rusage = undefined;
    if (std.c.getrusage(std.c.rusage.SELF, &rss) != 0) return error.NoPeakRss;
    return @intCast(rss.maxrss);
}

fn checkBudget(rss: usize) !void {
    // Reserve room for the routed pipelines and intermediate arrays before allocating the three banks.
    if (rss + 3 * capacity * weightBytes(1024, 4096) + (256 << 20) >= budget) return error.Fp8BenchMemory;
}

fn mlpBench(h: Shard, s: Stream, comptime label: Bytes, comptime prefix: Bytes, n: usize, bank: bool) !void {
    const p = try Mlp.init(h, prefix, n, bank);
    defer p.deinit();
    const pools: []const usize = if (bank) &.{ 288, 144 } else &.{0};
    for (pools) |pool| {
        const picks = if (bank) compact(draw(pool)) else @as([128]u32, @splat(0));
        if (std.mem.max(u32, &picks) >= capacity) return error.Fp8BenchCapacity;
        for (widths) |m| {
            const ids = if (bank) mlx.mlx_array_new_data(&picks, &.{ @intCast(m), 8 }, 2, .uint32) else null;
            defer if (ids) |v| {
                _ = mlx.mlx_array_free(v);
            };
            const routes = if (ids) |v| try fp.Routes.init(v, s) else null;
            defer if (routes) |r| r.deinit();
            const used = distinct(picks[0 .. 8 * m]);
            const bytes = used * weightBytes(n, 4096);
            const x = try activations(m, 4096);
            defer _ = mlx.mlx_array_free(x);
            const q = try fp.quantize(x, bank, s);
            defer _ = mlx.mlx_array_free(q);
            const gate = Call{ .projection = .{ .x = q, .w = p.gate, .up = p.up, .routes = routes, .dt = .bfloat16 } };
            try gate.measure(s, label ++ ".gate_up", m, pool, used, bytes * 2);
            const mid = try gate.run(s);
            defer _ = mlx.mlx_array_free(mid);
            try (Call{ .quant = .{ .x = mid, .routed = bank } }).measure(s, label ++ ".quant_down", m, pool, used, mlx.mlx_array_size(mid) * 2);
            const hidden = try fp.quantize(mid, bank, s);
            defer _ = mlx.mlx_array_free(hidden);
            try (Call{ .projection = .{ .x = hidden, .w = p.down, .routes = routes, .dt = .float32 } }).measure(s, label ++ ".down", m, pool, used, bytes);
            try (Call{ .chain = .{ .x = x, .p = p, .ids = ids } }).measure(s, label ++ ".chain", m, pool, used, bytes * 3);
        }
    }
    if (bank) try replay(p, s);
}

// Reverse the pool order after both runs. Move identical payloads between the two original-address trials.
fn replay(p: Mlp, s: Stream) !void {
    const x = try activations(1, 4096);
    defer _ = mlx.mlx_array_free(x);
    for ([_]usize{ 144, 288 }) |pool| {
        const picks = compact(draw(pool))[0..8].*;
        const moved = relocate(picks);
        if (std.mem.max(u32, &moved) >= capacity) return error.Fp8BenchCapacity;
        std.debug.print("[fp8-bench] pool={d} slots={any} moved={any}\n", .{ pool, picks, moved });
        for ([_]Bytes{ "routed.chain.replay", "routed.chain.moved", "routed.chain.back" }, [_][8]u32{ picks, moved, picks }) |name, row| {
            const ids = mlx.mlx_array_new_data(&row, &.{ 1, 8 }, 2, .uint32);
            defer _ = mlx.mlx_array_free(ids);
            try (Call{ .chain = .{ .x = x, .p = p, .ids = ids } }).measure(s, name, 1, pool, 8, 8 * 3 * weightBytes(1024, 4096));
        }
    }
}

fn denseBench(h: Shard, s: Stream) !void {
    const w = try t.allocator.alloc(u16, 4096 * 4096);
    defer t.allocator.free(w);
    try h.read(l0 ++ "self_attn.q_proj.weight", "BF16", 4096, 4096, std.mem.sliceAsBytes(w));
    const a = mlx.mlx_array_new_data(w.ptr, &.{ 4096, 4096 }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(a);
    var wt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wt);
    try mlx.check(mlx.mlx_transpose(&wt, a, s));
    for (widths) |m| {
        const x = try activations(m, 4096);
        defer _ = mlx.mlx_array_free(x);
        try (Call{ .matmul = .{ .x = x, .wt = wt } }).measure(s, "kda.bf16", m, 0, 1, w.len * 2);
    }
}

fn benchmark(path: Bytes) !void {
    const dir = try std.Io.Dir.cwd().openDir(t.io, path, .{});
    defer dir.close(t.io);
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    var rank: ?u8 = null;
    const dense = try Shard.open(dir, "model-00002-of-00062.safetensors", arena.allocator(), &rank);
    defer dense.file.close(t.io);
    const moe = try Shard.open(dir, "model-00031-of-00062.safetensors", arena.allocator(), &rank);
    defer moe.file.close(t.io);
    const dsa = try Shard.open(dir, "model-00032-of-00062.safetensors", arena.allocator(), &rank);
    defer dsa.file.close(t.io);
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var old: usize = 0;
    try mlx.check(mlx.mlx_set_cache_limit(&old, 16 << 20));
    defer _ = mlx.mlx_set_cache_limit(&old, old);
    try mlx.check(mlx.mlx_clear_cache());
    try mlx.check(mlx.mlx_reset_peak_memory());
    std.debug.print("[fp8-bench] rank={d} layer=3 samples={d} slots={d} repeated payloads, median of 5, original x4, .single x1 and .batch16 x16 in one buffer\n", .{ rank.?, samples, capacity });
    try denseBench(dense, s);
    for ([_]struct { Bytes, usize, usize, mlx.mlx_dtype }{
        .{ "q_a_proj", 1536, 4096, .bfloat16 }, .{ "kv_a_proj_with_mqa", 512, 4096, .bfloat16 }, .{ "q_b_proj", 8192, 1536, .bfloat16 }, .{ "o_proj", 4096, 8192, .float32 },
    }) |site| {
        const name, const n, const k, const dt = site;
        var buf: [64]u8 = undefined;
        const label = try std.fmt.bufPrint(&buf, "{s}.quant", .{name});
        const w = try load(dsa, l3 ++ "self_attn.", name, n, k, false);
        defer w.deinit();
        for (widths) |m| {
            const x = try activations(m, k);
            defer _ = mlx.mlx_array_free(x);
            try (Call{ .quant = .{ .x = x } }).measure(s, label, m, 0, 1, m * k * 2);
            const q = try fp.quantize(x, false, s);
            defer _ = mlx.mlx_array_free(q);
            try (Call{ .projection = .{ .x = q, .w = w, .dt = dt } }).measure(s, name, m, 0, 1, weightBytes(n, k));
        }
    }
    try mlpBench(dense, s, "dense", l0 ++ "mlp.", 6144, false);
    try mlpBench(dsa, s, "shared", l3 ++ "mlp.shared_experts.", 1024, false);
    try mlx.check(mlx.mlx_clear_cache());
    try checkBudget(try peakRss());
    try mlpBench(moe, s, "routed", l3 ++ "mlp.experts.", 1024, true);
    var peak: usize = 0;
    try mlx.check(mlx.mlx_get_peak_memory(&peak));
    const rss = try peakRss();
    std.debug.print("[fp8-bench] mlx_peak_bytes={d} maxrss_bytes={d}\n", .{ peak, rss });
    if (peak >= budget or rss >= budget) return error.Fp8BenchMemory;
}

fn field(obj: Value, key: Bytes) Value {
    return if (obj == .object) obj.object.get(key) orelse .null else .null;
}
fn string(obj: Value, key: Bytes) Bytes {
    const v = field(obj, key);
    return if (v == .string) v.string else "";
}

const Shard = struct {
    file: std.Io.File,
    header: Value,
    base: u64,
    size: u64,

    fn open(dir: std.Io.Dir, file: Bytes, a: std.mem.Allocator, rank: *?u8) !Shard {
        const f = try dir.openFile(t.io, file, .{});
        errdefer f.close(t.io);
        if (comptime @import("builtin").os.tag.isDarwin()) {
            _ = std.c.fcntl(f.handle, std.c.F.RDAHEAD, @as(c_int, 0));
            _ = std.c.fcntl(f.handle, std.c.F.NOCACHE, @as(c_int, 1));
        }
        const size = try f.length(t.io);
        var prefix: [8]u8 = undefined;
        if (try f.readPositionalAll(t.io, &prefix, 0) != 8) return error.ShortHeader;
        const len = std.mem.readInt(u64, &prefix, .little);
        if (len > 4 << 20 or len > size - 8) return error.HeaderLength;
        const raw = try a.alloc(u8, @intCast(len));
        if (try f.readPositionalAll(t.io, raw, 8) != len) return error.ShortHeader;
        const header = try std.json.parseFromSliceLeaky(Value, a, raw, .{});
        const part = string(field(header, "__metadata__"), "mlx_serve.tensor_part");
        if (!std.mem.eql(u8, part, "0/2") and !std.mem.eql(u8, part, "1/2")) return error.RankPackRequired;
        const r = part[0] - '0';
        if (rank.* != null and rank.*.? != r) return error.MixedRank;
        rank.* = r;
        return .{ .file = f, .header = header, .base = len + 8, .size = size };
    }

    fn read(h: Shard, name: Bytes, dtype: Bytes, n: usize, k: usize, dst: []u8) !void {
        const item = field(h.header, name);
        const dims = field(item, "shape");
        if (!std.mem.eql(u8, string(item, "dtype"), dtype) or dims != .array or dims.array.items.len != 2) return error.TensorShape;
        for (dims.array.items, [_]usize{ n, k }) |v, d| if (v != .integer or v.integer != d) return error.TensorShape;
        const offsets = field(item, "data_offsets");
        if (offsets != .array or offsets.array.items.len != 2) return error.TensorRange;
        const lo = offsets.array.items[0];
        const hi = offsets.array.items[1];
        if (lo != .integer or hi != .integer or lo.integer < 0 or hi.integer < lo.integer or hi.integer - lo.integer != dst.len or hi.integer > h.size - h.base) return error.TensorRange;
        if (try h.file.readPositionalAll(t.io, dst, h.base + @as(u64, @intCast(lo.integer))) != dst.len) return error.ShortTensor;
    }
};

fn draw(pool: usize) [128]u32 {
    var ids: [128]u32 = undefined;
    drawInto(&ids, pool);
    return ids;
}

fn drawInto(ids: []u32, pool: usize) void {
    var r = std.Random.DefaultPrng.init(53);
    for (ids, 0..) |*id, i| {
        const row = ids[i / 8 * 8 .. i];
        while (true) {
            id.* = r.random().uintLessThan(u32, @intCast(pool));
            if (std.mem.indexOfScalar(u32, row, id.*) == null) break;
        }
    }
}

fn distinct(ids: []const u32) usize {
    var seen: std.StaticBitSet(288) = .empty;
    for (ids) |v| seen.set(v);
    return seen.count();
}

fn promptRate(m: u64, n: u64, k: u64, ns: u64) f64 {
    return @as(f64, @floatFromInt(2 * m * n * k)) / @as(f64, @floatFromInt(1000 * ns));
}

test "fp8 dynamic: prompt GEMM vs MLX BF16 and DeepSeek V4.1 MPP router" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    if (!@import("../../env.zig").on(.GLM5_TP_PROFILE) or !@import("../../mlx/device.zig").naxAvailable()) return error.SkipZigTest;
    const ops = @import("../../mlx/ops.zig");
    const gate = @import("../deepseek_v41/prompt/gate_gemm.zig");
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const k = 4096;
    const n = 1024;
    const Arm = enum { fp8, mlx_bf16, dsv41_router };
    for ([_]u32{ 2048, 4096, 16384 }) |m| {
        var g = ops.Graph.init(t.allocator, s);
        defer g.deinit();
        const x = try g.adopt(try activations(m, k));
        const q = try g.adopt(try fp.quantize(x, false, s));
        const w = try g.contiguous(try g.ones(&.{ n, k }, .bfloat16));
        const wt = try g.transpose(w, &.{ 1, 0 });
        const codes = try g.contiguous(try g.full(&.{ n, k }, try g.scalar(0x38, .uint8), .uint8));
        const grid = try g.contiguous(try g.ones(&.{ n / 128, k / 128 }, .float32));
        try ops.evalMany(&.{ x, q, w, wt, codes, grid });
        for (std.enums.values(Arm)) |arm| {
            var ns: [5]u64 = undefined;
            for (0..ns.len + 1) |i| {
                var call = ops.Graph.init(t.allocator, s);
                defer call.deinit();
                const sw = Stopwatch.init(t.io);
                const y = switch (arm) {
                    .fp8 => try call.adopt(try fp.project(q, .{ .codes = codes, .grid = grid }, null, null, 0, .float32, s)),
                    .mlx_bf16 => try call.matmul(x, wt),
                    .dsv41_router => try call.adopt((try gate.router(s, x, w, true)) orelse return error.RouterDeclined),
                };
                try ops.eval(y);
                try mlx.check(mlx.mlx_synchronize(s));
                if (i == 0) try finite(y) else ns[i - 1] = sw.read();
            }
            std.mem.sort(u64, &ns, {}, std.sort.asc(u64));
            std.debug.print("[glm5-gemm] arm={s} tile={d} rows={d} n={d} k={d} ns={d} TFLOP/s={d:.2}\n", .{ @tagName(arm), fp.prompt_tile, m, n, k, ns[2], promptRate(m, n, k, ns[2]) });
        }
    }
}

fn tileCounts(ids: []const u32, mode: fp.Gemm) struct { tiles: usize, loads: usize } {
    var counts: [288]usize = @splat(0);
    for (ids) |id| counts[id] += 1;
    var tiles: usize = 0;
    var loads: usize = 0;
    const tile: usize = @intCast(mode.tile());
    for (counts) |count| {
        const n = (count + tile - 1) / tile;
        tiles += n;
        loads += if (mode == .reuse) n / 4 + n % 4 else n;
    }
    return .{ .tiles = tiles, .loads = loads };
}

// Scale both the bank and the number of rows by eight to keep the release's mean run lengths.
test "fp8 dynamic: routed prompt GEMMs at the 4K and 16K overlap run lengths" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    if (!@import("../../env.zig").on(.GLM5_TP_PROFILE) or !@import("../../mlx/device.zig").naxAvailable()) return error.SkipZigTest;
    const ops = @import("../../mlx/ops.zig");
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const experts = 36;
    const modes = std.enums.values(fp.Gemm);
    for ([_]bool{ true, false }) |gate| {
        const n: u32 = if (gate) 1024 else 4096;
        const k: u32 = if (gate) 4096 else 1024;
        var bank = ops.Graph.init(t.allocator, s);
        defer bank.deinit();
        const grid = try bank.contiguous(try bank.full(&.{ experts, @intCast(n / 128), @intCast(k / 128) }, try bank.scalar(0.00001, .float32), .float32));
        const codes = try t.allocator.alloc(u8, experts * n * k);
        defer t.allocator.free(codes);
        var rng = std.Random.DefaultPrng.init(53);
        var w: [2]fp.Weight = undefined;
        for (w[0..if (gate) 2 else 1]) |*weight| {
            rng.random().bytes(codes);
            for (codes) |*v| if (v.* & 127 == 127) {
                v.* -= 1;
            };
            weight.* = .{ .codes = try bank.adopt(mlx.mlx_array_new_data(codes.ptr, &.{ experts, @intCast(n), @intCast(k) }, 3, .uint8)), .grid = grid };
        }
        for ([_]u32{ 256, 1024 }) |rows| {
            var g = bank.scope();
            defer g.deinit();
            const jobs = rows * 8;
            var ids: [1024 * 8]u32 = undefined;
            drawInto(ids[0..jobs], experts);
            const route = try g.adopt(mlx.mlx_array_new_data(&ids, &.{ @intCast(rows), 8 }, 2, .uint32));
            const runs = try fp.Routes.initForBank(route, experts, s);
            defer runs.deinit();
            const x = try g.adopt(try activations(if (gate) rows else jobs, k));
            const q = try g.adopt(try fp.quantize(x, true, s));
            const direct = if (fp.directAvailable()) try fp.Routes.initMode(route, experts, .direct, s) else null;
            defer if (direct) |r| r.deinit();
            const staged = if (direct != null) try fp.Routes.initMode(route, experts, .staged, s) else null;
            defer if (staged) |r| r.deinit();
            const planes = if (direct) |r| try g.adopt(try fp.quantizeFor(if (gate) x else try g.take(x, r.order.?, 0), true, .direct, s)) else null;
            var samples_ns: [modes.len][5]u64 = undefined;
            var baseline: ?Array = null;
            defer if (baseline) |v| {
                _ = mlx.mlx_array_free(v);
            };
            for (0..6) |rep| {
                for (0..modes.len) |idx| {
                    const arm = (idx + rep) % modes.len;
                    const mode = modes[arm];
                    if (mode == .split and !gate) continue;
                    var active = switch (mode) {
                        .staged => staged orelse continue,
                        .split, .direct => direct orelse continue,
                        else => runs,
                    };
                    active.mode = mode;
                    const input = if (mode.planes()) planes.? else q;
                    const sw = Stopwatch.init(t.io);
                    const y = try fp.project(input, w[0], if (gate) w[1] else null, active, if (gate) 10 else 0, if (gate) .bfloat16 else .float32, s);
                    defer _ = mlx.mlx_array_free(y);
                    try ops.eval(y);
                    try mlx.check(mlx.mlx_synchronize(s));
                    if (rep != 0) {
                        samples_ns[arm][rep - 1] = sw.read();
                    } else if (baseline) |ref_y| {
                        const expected = if (gate and mode.planes()) try g.take(ref_y, active.order.?, 0) else ref_y;
                        try ops.eval(expected);
                        const len = mlx.mlx_array_size(y);
                        const same = if (gate)
                            std.mem.eql(u16, mlx.mlx_array_data_bfloat16(expected).?[0..len], mlx.mlx_array_data_bfloat16(y).?[0..len])
                        else
                            std.mem.eql(u8, std.mem.sliceAsBytes(mlx.mlx_array_data_float32(ref_y).?[0..len]), std.mem.sliceAsBytes(mlx.mlx_array_data_float32(y).?[0..len]));
                        try t.expect(same);
                    } else {
                        try finite(y);
                        var copy = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_array_set(&copy, y));
                        baseline = copy;
                    }
                }
            }
            for (modes, &samples_ns) |mode, *ns| {
                if ((mode.planes() and direct == null) or (mode == .split and !gate)) continue;
                const counts = tileCounts(ids[0..jobs], mode);
                std.mem.sort(u64, ns, {}, std.sort.asc(u64));
                std.debug.print("[glm5-routed] {s} mode={s} rows={d} jobs={d} tiles={d} weight_tiles={d} ns={d} TFLOP/s={d:.2}\n", .{
                    if (gate) "gate_up" else "down", @tagName(mode), rows, jobs, counts.tiles, counts.loads, ns[2], promptRate(jobs, if (gate) n * 2 else n, k, ns[2]),
                });
            }
        }
    }
}

test "fp8 dynamic: benchmark reads just the requested cut range and refuses bad shapes, rank and offsets" {
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const header = "{\"__metadata__\":{\"mlx_serve.tensor_part\":\"1/2\"},\"w\":{\"dtype\":\"F8_E4M3\",\"shape\":[2,2],\"data_offsets\":[3,7]},\"bad\":{\"dtype\":\"F8_E4M3\",\"shape\":[2,2],\"data_offsets\":[5,9]}}";
    var prefix: [8]u8 = undefined;
    std.mem.writeInt(u64, &prefix, header.len, .little);
    try tmp.dir.writeFile(io, .{ .sub_path = "fixture", .data = &(prefix ++ header.* ++ "abcDATA!".*) });
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var rank: ?u8 = null;
    const h = try Shard.open(tmp.dir, "fixture", arena.allocator(), &rank);
    defer h.file.close(io);
    var buf: [4]u8 = undefined;
    try h.read("w", "F8_E4M3", 2, 2, &buf);
    try t.expectEqualStrings("DATA", &buf);
    try t.expectEqual(1, rank.?);
    try t.expectError(error.TensorShape, h.read("w", "F8_E4M3", 1, 4, &buf));
    try t.expectError(error.TensorShape, h.read("w", "BF16", 2, 2, &buf));
    try t.expectError(error.TensorRange, h.read("bad", "F8_E4M3", 2, 2, &buf));
    rank = 0;
    try t.expectError(error.MixedRank, Shard.open(tmp.dir, "fixture", arena.allocator(), &rank));
}

test "fp8 dynamic: top eight draws are distinct per token, bandwidth counts the union" {
    for ([_]usize{ 288, 144 }) |pool| {
        const picks = draw(pool);
        var used: [288]bool = @splat(false);
        for (0..16) |i| {
            const row = picks[8 * i ..][0..8];
            for (row, 0..) |v, j| {
                try t.expect(v < pool and std.mem.indexOfScalar(u32, row[0..j], v) == null);
                used[v] = true;
            }
        }
        try t.expectEqual(@as(usize, 8), distinct(picks[0..8]));
        try t.expectEqual(std.mem.countScalar(bool, &used, true), distinct(&picks));
    }
}

test "fp8 dynamic: compact routes preserve expert order and equality under the staging cap" {
    for ([_]usize{ 288, 144 }) |pool| {
        const picks = draw(pool);
        const ids = compact(picks);
        for (ids, 0..) |v, i| {
            try t.expect(v < capacity);
            for (ids, 0..) |u, j| try t.expectEqual(std.math.order(picks[i], picks[j]), std.math.order(v, u));
        }
    }
}

test "fp8 dynamic: placement control moves all eight reads without changing their payloads" {
    for ([_]usize{ 288, 144 }) |pool| {
        const ids = compact(draw(pool))[0..8].*;
        const moved = relocate(ids);
        try t.expectEqual(8, distinct(&moved));
        for (ids, moved) |original, other| {
            try t.expect(other < capacity and std.mem.indexOfScalar(u32, &ids, other) == null);
            try t.expectEqual(original % samples, other % samples);
        }
    }
}

test {
    _ = @import("moe_fused.zig");
}

test "glm5_next FP8 rank microbenchmark" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const dir = @import("../../env.zig").span(.GLM5_FP8_BENCH) orelse return error.SkipZigTest;
    try benchmark(dir);
}

test "fp8 dynamic: benchmark refuses a routed allocation that would cross the process budget" {
    try checkBudget(128 << 20);
    try t.expectError(error.Fp8BenchMemory, checkBudget(800 << 20));
}

test "fp8 dynamic: benchmark checks the scale plane of predecoded rows" {
    var words: [32 * 65]u32 = @splat(0);
    words[32] = 0x7fc00000;
    try t.expectError(error.NonFiniteOutput, finiteScales(words[0 .. 32 * 33], 33));
    try finiteScales(&words, 65);
    words[32 * 64] = 0x7fc00000;
    try t.expectError(error.NonFiniteOutput, finiteScales(&words, 65));
}

test "fp8 dynamic: prompt GEMM rate counts a multiply and add per weight per row" {
    try t.expectEqual(@as(f64, 8.589934592), promptRate(1024, 1024, 4096, 1_000_000));
}

test "fp8 dynamic: routed prompt counts include a short tail but never pad for sharing" {
    const ids = @as([49]u32, @splat(0)) ++ @as([47]u32, @splat(2)) ++ @as([65]u32, @splat(3));
    const run = tileCounts(&ids, .reuse);
    try t.expectEqual(7, tileCounts(&ids, .direct).tiles);
    try t.expectEqual(12, run.tiles);
    try t.expectEqual(6, run.loads);
}
