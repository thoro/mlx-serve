//! One tensor rank's index stage over a 32768-row chunk's three encoder index layers (a span's scores, then its
//! picks), each span's scores at its own size against a tensor pair's padded sizes (`idx_group.padKeys`), under named
//! MLX buffer-pool caps. A third arm pads to the class boundary itself (`idx_group.padKeysAligned`): the same pool
//! behaviour, with every score row a multiple of a large power of two bytes after the one before. On NAX the scores
//! run on the wide indexer kernel, as a pair's split spans do; each line names the scorer. A fourth arm picks from
//! the padded scores as a pair does, on the decode top-k's block pipeline (`decode/topk.zig` `selectWide`); the other
//! arms pick with `topkRows`.
//!
//! A rep is the next chunk of the prompt, so its score sizes are new to the pool, as in a prompt. After every index
//! layer come the "other" buffers: a set the size of a rank's hc stream, live together and then dropped, as the wide
//! layers between two index layers leave theirs in the pool. Their time shows whether the scores pushed them out, and
//! they push out score buffers the pool has no room for. Each arm starts from an empty pool.
//! `DSV41_BENCH_IDX_PAD` = reps, then the caps in GiB (default 16, a pair's, and 32). A cap under about 12 GiB cannot
//! hold the other buffers, so both arms run cold there.

const std = @import("std");
const dz = @import("../deepseek_v41.zig");
const mlx = @import("../../../mlx/ffi.zig");
const device = @import("../../../mlx/device.zig");
const env = @import("../../../env.zig");
const igroup = @import("idx_group.zig");
const dtopk = @import("../decode/topk.zig");

const A = mlx.mlx_array;
const Scope = dz.Scope;
const gpa = std.testing.allocator;

const chunk = 32768;
const spans = chunk / dz.SPAN;
/// A rank's rows of a span, and the keys a chunk adds (ratio 2).
const part = dz.SPAN / 2;
const chunk_keys = chunk / 2;
const layers = 3;
const topk = 512;
const ws: f32 = 1.0 / @sqrt(@as(f32, 32 * 128));
/// A rank's hc stream of the chunk, bf16, and how many buffers of that size the other work holds at once: 10.7 GB, what
/// a 16 GiB pool keeps with a few GiB to spare.
const stream_elems = (chunk / 2) * 4 * 5120;
const other_bufs = 16;

const Arm = enum { exact, padded, aligned, blocks };
const n_arms = std.enums.values(Arm).len;

/// The scorers and the top-k on a model shell, with the bench's inputs.
const Bed = struct {
    m: dz.Dsv41Model,
    blocks: dtopk.Kernels,
    sc: Scope,
    q: A,
    keys: A,
    w: A,
    stream: A,

    fn init(max_keys: usize) !Bed {
        var b: Bed = .{ .m = undefined, .blocks = try dtopk.Kernels.build(), .sc = Scope.init(gpa, mlx.gpuStream()), .q = undefined, .keys = undefined, .w = undefined, .stream = undefined };
        errdefer b.sc.deinit();
        errdefer b.blocks.deinit();
        try dtopk.probe(gpa, &b.blocks, b.sc.s);
        b.m.idx_score_kernel = try dz.buildIdxScoreKernel();
        b.m.idx_tile_kernel = try dz.buildKernel("dsv41_index_tile", &dz.IDX_INS, &.{"scores"}, dz.IDX_TILE_SOURCE, "");
        b.m.idx_nax_kernel = if (device.naxAvailable()) try dz.buildIdxNaxKernel() else null;
        b.m.idx_nax_wide_kernel = if (device.naxAvailable()) try dz.buildIdxNaxWideKernel() else null;
        b.m.idx_nax_wide_gather_kernel = null;
        b.m.topk_kernel = try dz.buildKernel("dsv41_topk", &.{"x"}, &.{"out"}, dz.TOPK_SOURCE, dz.TOPK_HEADER);
        b.m.topk_tg = 1024;
        var key = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(key);
        try mlx.check(mlx.mlx_random_key(&key, 43));
        var t: [3]A = undefined;
        // One span's queries and head weights serve every span.
        for ([_][]const c_int{ &.{ dz.SPAN, 32, 128 }, &.{ @intCast(max_keys), 128 }, &.{ dz.SPAN, 32 } }, &t) |sh, *o| {
            var r = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_random_normal(&r, sh.ptr, sh.len, .bfloat16, 0, 1, key, b.sc.s));
            o.* = try b.sc.keep(r);
        }
        b.q = try b.sc.astype(t[0], .float32);
        b.keys = t[1];
        b.w = t[2];
        var z = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_zeros(&z, &[_]c_int{stream_elems}, 1, .bfloat16, b.sc.s));
        b.stream = try b.sc.keep(z);
        try dz.evalAll(&.{ b.q, b.keys, b.w, b.stream });
        return b;
    }

    fn deinit(b: *Bed) void {
        b.sc.deinit();
        b.blocks.deinit();
        for ([_]mlx.mlx_fast_metal_kernel{ b.m.idx_score_kernel, b.m.idx_tile_kernel, b.m.topk_kernel }) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
        if (b.m.idx_nax_kernel) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
        if (b.m.idx_nax_wide_kernel) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
    }

    /// The keys span `k` of the chunk ending at `end` keys sees, and the keys `arm` scores it over.
    fn seen(end: usize, k: usize) usize {
        return end - chunk_keys + (k + 1) * part;
    }
    fn width(end: usize, k: usize, arm: Arm) usize {
        return switch (arm) {
            .exact => seen(end, k),
            .padded, .blocks => igroup.padKeys(seen(end, k), end),
            .aligned => igroup.padKeysAligned(seen(end, k), end),
        };
    }

    /// Span `k`'s picks of the second rank's rows, as `indexerRows` makes them from its scores.
    fn picks(b: *const Bed, sc: *Scope, end: usize, k: usize, arm: Arm) !A {
        const at = 2 * end - chunk + k * dz.SPAN + part;
        const scores = try dz.indexScores(sc, &b.m, try sc.slice(b.q, 0, part, dz.SPAN), try sc.slice(b.keys, 0, 0, width(end, k, arm)), try sc.slice(b.w, 0, part, dz.SPAN), ws, at, 2);
        if (arm == .blocks) return (try dtopk.selectWideG(sc, .{}, &b.blocks, scores, at, 2)) orelse return error.Declined;
        return dz.topkRows(sc, &b.m, scores, topk);
    }

    /// One index layer of the chunk: its spans' picks, evaluated a group at a time as a wide layer evaluates them.
    fn layer(b: *const Bed, end: usize, arm: Arm) !void {
        const group = igroup.groupSpans(spans, dz.SPAN, end);
        var k: usize = 0;
        while (k < spans) : (k += group) {
            var sc = Scope.init(gpa, b.sc.s);
            defer sc.deinit();
            var made: [spans]A = undefined;
            const n = @min(group, spans - k);
            for (made[0..n], k..) |*p, j| p.* = try b.picks(&sc, end, j, arm);
            try dz.evalAll(made[0..n]);
        }
    }

    /// The other work between two index layers: its buffers made, live together, then dropped. The same sizes every
    /// time, so the pool serves them unless the scores pushed them out.
    fn others(b: *const Bed) !void {
        var sc = Scope.init(gpa, b.sc.s);
        defer sc.deinit();
        var made: [other_bufs]A = undefined;
        for (&made) |*y| y.* = try sc.add(b.stream, b.stream);
        try dz.evalAll(&made);
    }
};

fn msSince(io: std.Io, t0: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).toNanoseconds())) / 1e6;
}

fn median(v: []f64) f64 {
    std.mem.sort(f64, v, {}, std.sort.asc(f64));
    return v[v.len / 2];
}

/// The pool's cap, set to `bytes`; the cap it had.
fn setCap(bytes: usize) usize {
    var prev: usize = 0;
    _ = mlx.mlx_set_cache_limit(&prev, bytes);
    return prev;
}

pub fn run() !void {
    const spec = env.span(.DSV41_BENCH_IDX_PAD) orelse return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    mlx.installErrorHandler();
    var fields = std.mem.splitScalar(u8, spec, ',');
    const max_reps = 15;
    const reps = std.math.clamp(try std.fmt.parseInt(usize, fields.first(), 10), 1, max_reps);
    var caps: [8]usize = undefined;
    var n_caps: usize = 0;
    while (fields.next()) |f| {
        if (n_caps == caps.len) return error.TooManyCaps;
        caps[n_caps] = try std.fmt.parseInt(usize, f, 10);
        n_caps += 1;
    }
    if (n_caps == 0) {
        caps[0] = 16;
        caps[1] = 32;
        n_caps = 2;
    }
    const io = std.Io.Threaded.global_single_threaded.io();
    const base_keys = [_]usize{ 65536, 262144, 520192 };
    var bed = try Bed.init(base_keys[base_keys.len - 1] + reps * chunk_keys);
    defer bed.deinit();
    const cap_was = setCap(0);
    _ = setCap(cap_was);
    defer {
        _ = setCap(cap_was);
        _ = mlx.mlx_clear_cache();
    }
    const scorer = if (dz.useIndexNaxWide(&bed.m, bed.sc.s, try bed.sc.slice(bed.q, 0, part, dz.SPAN), bed.keys)) "wide_nax" else "other";
    std.debug.print("[idx-pad] the process's pool cap was {d} MB; each line names the cap it ran under\n", .{cap_was >> 20});
    var differ = false;
    for (caps[0..n_caps]) |gib| for (base_keys) |keys| {
        var ps: [n_arms][max_reps]f64 = undefined;
        var by: [n_arms][layers * max_reps]f64 = undefined;
        var pool: [n_arms]usize = @splat(0);
        // Cells an arm writes over the cells its spans' rows see, summed over the timed chunks.
        var pad_ratio: [n_arms]f64 = undefined;
        for (std.enums.values(Arm)) |arm| {
            const i = @backingInt(arm);
            // Each arm starts from an empty pool at the cap, so one arm's buffers never serve the other.
            _ = setCap(gib << 30);
            _ = mlx.mlx_clear_cache();
            var real: f64 = 0;
            var written: f64 = 0;
            // Rep 0 warms the kernels and the other buffers. Rep r is the chunk r chunks on.
            for (0..reps + 1) |rep| {
                const end = keys + rep * chunk_keys;
                var cells: f64 = 0;
                for (0..spans) |k| {
                    cells += @floatFromInt(layers * part * Bed.seen(end, k));
                    if (rep > 0) written += @floatFromInt(layers * part * Bed.width(end, k, arm));
                }
                if (rep > 0) real += cells;
                var t_idx: f64 = 0;
                for (0..layers) |l| {
                    var t0 = std.Io.Timestamp.now(io, .awake);
                    try bed.layer(end, arm);
                    t_idx += msSince(io, t0);
                    t0 = std.Io.Timestamp.now(io, .awake);
                    try bed.others();
                    if (rep > 0) by[i][(rep - 1) * layers + l] = msSince(io, t0);
                }
                if (rep > 0) ps[i][rep - 1] = t_idx * 1e9 / cells;
            }
            pad_ratio[i] = written / real;
            _ = mlx.mlx_get_cache_memory(&pool[i]);
        }
        // Every span of the last chunk: each padded arm's picks against the span's own.
        const end = keys + reps * chunk_keys;
        var moved: [n_arms]usize = @splat(0);
        for (0..spans) |k| {
            var sc = Scope.init(gpa, bed.sc.s);
            defer sc.deinit();
            const want = try dz.hostI32(try bed.picks(&sc, end, k, .exact));
            defer gpa.free(want);
            for (std.enums.values(Arm)) |arm| {
                if (arm == .exact) continue;
                const got = try dz.hostI32(try bed.picks(&sc, end, k, arm));
                defer gpa.free(got);
                for (want, got) |x, y| moved[@backingInt(arm)] += @intFromBool(x != y);
            }
        }
        for (moved) |n| differ = differ or n != 0;
        var base_cells: f64 = 0;
        for (0..spans) |k| base_cells += @floatFromInt(layers * part * Bed.seen(keys, k));
        const exact = median(ps[0][0..reps]);
        for (std.enums.values(Arm)) |arm| {
            const i = @backingInt(arm);
            const p = if (arm == .exact) exact else median(ps[i][0..reps]);
            std.debug.print("[idx-pad] cap_gib={d} keys={d} arm={s} scorer={s} ps_cell={d:.1} score_gbps={d:.1} ms_chunk={d:.0} ratio={d:.3} pad_ratio={d:.4} others_ms={d:.1} pool_mb={d} picks_differ={d} reps={d}\n", .{ gib, keys, @tagName(arm), scorer, p, 4000 / p, p * base_cells / 1e9, p / exact, pad_ratio[i], median(by[i][0 .. layers * reps]), pool[i] >> 20, moved[i], reps });
            // The lever's own arm: under 13% more cells than its spans see, at every key count.
            if (arm == .padded) try std.testing.expect(pad_ratio[i] <= 1.13);
        }
    };
    // Padding must not move a pick; every line is printed first.
    try std.testing.expect(!differ);
}
