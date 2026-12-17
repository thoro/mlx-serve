//! A tensor rank's MLX buffers and the block-scaled projections borrowed by its kernels.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const abi = @import("../../abi/plugin.zig");
const host = @import("../../sdk/host.zig");
const Weights = @import("../../sdk/weights/resident.zig").Weights;
const info = if (@import("builtin").is_test) std.debug.print else @import("../../sdk/util/log.zig").info;
const trunk = @import("../../sdk/bases/kda_hybrid/trunk.zig");
const config = @import("config.zig");
const ExpertTiles = @import("../../sdk/quant/fp8_block128_gemv.zig").ExpertTiles;
const Options = @import("../../sdk/bases/kda_hybrid/pair_prefill.zig").Options;
const pack = @import("rank_pack.zig");
const env = @import("../../env.zig");
const system = @import("../../sdk/util/system.zig");
const Cap = @import("../../mlx/pool.zig").Cap;

pub const Guard = struct {
    floor: u64,

    pub fn init() !Guard {
        const raw = env.span(.GLM5_RANK_GUARD_GIB) orelse {
            const diagnostic = @import("builtin").is_test and env.present(.GLM5_RANK_PACK);
            return .{ .floor = if (diagnostic) 16 << 30 else 0 };
        };
        return parse(raw);
    }

    fn parse(raw: []const u8) !Guard {
        const gib = std.fmt.parseUnsigned(u32, raw, 10) catch return error.InvalidGlmRankGuard;
        return .{ .floor = @as(u64, gib) << 30 };
    }

    pub fn require(g: Guard, available: u64, need: u64) !void {
        if (g.floor != 0 and available < g.floor +| need) {
            std.debug.print("[glm5-rank] guard available={d} reserve={d} next={d} bytes\n", .{ available, g.floor, need });
            return error.GlmRankMemoryGuard;
        }
    }

    pub fn check(g: Guard, need: u64) !void {
        if (g.floor != 0) try g.require(system.hostAvailableMemBytes(), need);
    }
};

pub const Stats = struct { footprint: u64, available: u64, active: usize = 0, cache: usize = 0, peak: usize = 0 };

pub fn measure(rank: u32, tag: []const u8, number: usize) !Stats {
    var s: Stats = .{ .footprint = system.getAppMemFootprintBytes(), .available = system.hostAvailableMemBytes() };
    try mlx.check(mlx.mlx_get_active_memory(&s.active));
    try mlx.check(mlx.mlx_get_cache_memory(&s.cache));
    try mlx.check(mlx.mlx_get_peak_memory(&s.peak));
    std.debug.print("[glm5-rank] rank={d} stage={s} n={d} footprint={d} active={d} cache={d} peak={d} available={d} bytes\n", .{ rank, tag, number, s.footprint, s.active, s.cache, s.peak, s.available });
    return s;
}

pub fn released(rank: u32) !Stats {
    try mlx.check(mlx.mlx_clear_cache());
    return measure(rank, "released", 0);
}

/// Borrowed from a bound Linear or Bank. A leading expert axis indexes both arrays.
pub const Fp8 = struct {
    codes: mlx.mlx_array,
    grid: mlx.mlx_array,
    shape: []const i32,

    pub fn of(proj: anytype) !Fp8 {
        if (proj.w.ctx == null or proj.s.ctx == null or mlx.mlx_array_dtype(proj.w) != .uint8 or
            mlx.mlx_array_dtype(proj.s) != .float32) return error.GlmDtype;
        const w = mlx.getShape(proj.w);
        const g = mlx.getShape(proj.s);
        if (w.len == 5) {
            _ = ExpertTiles.grid(w, g) orelse return error.InvalidFp8Layout;
            return .{ .codes = proj.w, .grid = proj.s, .shape = w };
        }
        if ((w.len != 2 and w.len != 3) or g.len != w.len or (w.len == 3 and w[0] != g[0])) return error.GlmScaleGrid;
        for (w[w.len - 2 ..], g[g.len - 2 ..]) |d, s| if (d <= 0 or @mod(d, 128) != 0 or @divExact(d, 128) != s) return error.GlmScaleGrid;
        return .{ .codes = proj.w, .grid = proj.s, .shape = w };
    }
};

const Sink = struct {
    weights: *Weights,
    gpu: *const host.abi.HostGpu,
    rank: u32,
    guard: Guard,

    pub fn start(self: Sink, b: pack.Bill) !void {
        for (std.enums.values(pack.Family)) |f| info("[glm5-rank] rank={d} {s}={d} bytes\n", .{ self.rank, @tagName(f), b.get(f) });
        std.debug.print("[glm5-rank] rank={d} payload={d} resident={d} load_budget={d} guard={d} bytes\n", .{ self.rank, b.payload(), b.resident(), b.peak(), self.guard.floor });
        const s = try measure(self.rank, "plan", 0);
        try self.guard.require(s.available, b.peak() - b.plan_bytes);
    }

    pub fn check(self: Sink) !void {
        try self.guard.check(0);
    }

    pub fn stage(self: Sink, tag: []const u8, n: usize) !void {
        const s = try measure(self.rank, tag, n);
        try self.guard.require(s.available, 0);
    }

    fn create(self: Sink, d: pack.Destination, dt: mlx.mlx_dtype) !mlx.mlx_array {
        try self.guard.check(d.bytes);
        var arr = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(arr);
        const v = self.gpu.alloc_uninit(self.gpu.ctx, &d.dims, d.ndim, @backingInt(dt), @ptrCast(&arr));
        if (!v.isOk()) return error.GlmRankAllocation;
        try self.weights.put(d.name, arr);
        return arr;
    }

    /// The array is freshly allocated and evaluated. The reader fills every row before publishing the map.
    pub fn buffer(self: Sink, d: pack.Destination) ![]u8 {
        const dt: mlx.mlx_dtype = switch (d.dtype) {
            .F8_E4M3 => .uint8,
            .F32 => .float32,
            .BF16 => .bfloat16,
        };
        const arr = self.weights.get(d.name) orelse try self.create(d, dt);
        if (!std.mem.eql(i32, mlx.getShape(arr), d.dims[0..d.ndim]) or mlx.mlx_array_dtype(arr) != dt or
            mlx.mlx_array_size(arr) * mlx.mlx_array_itemsize(arr) != d.bytes) return error.GlmBankGeometry;
        const data: [*]const u8 = switch (d.dtype) {
            .F8_E4M3 => mlx.mlx_array_data_uint8(arr) orelse return error.NoData,
            .F32 => @ptrCast(mlx.mlx_array_data_float32(arr) orelse return error.NoData),
            .BF16 => @ptrCast(mlx.mlx_array_data_bfloat16(arr) orelse return error.NoData),
        };
        return @constCast(data[0..d.bytes]);
    }
};

pub fn load(io: std.Io, a: std.mem.Allocator, dir: std.Io.Dir, options: pack.Options, pins: ?[]const pack.Pin) !Weights {
    const guard = try Guard.init();
    try mlx.check(mlx.mlx_clear_cache());
    errdefer _ = mlx.mlx_clear_cache();
    var weights = Weights.init(a);
    errdefer weights.deinit();
    const sink = Sink{ .weights = &weights, .gpu = (try host.Host.process()).gpu(), .rank = options.sh.?.rank, .guard = guard };
    const opts = Options.read();
    try opts.validate();
    var layout = options;
    layout.tiled = opts.tiled;
    layout.route_fuse = opts.route_fuse;
    layout.mhc_one = opts.mhc_one;
    const bill = try pack.read(a, io, dir, layout, pins, sink);
    try guard.check(bill.split);
    return weights;
}

pub var test_warmed: usize = 0;

fn rankOps(d: *const abi.DistOps, opts: Options) !abi.DistOps {
    if (d.size < @offsetOf(abi.DistOps, "sum_scatter")) return error.DistTensorPartMismatch;
    const scatter = if (d.size >= @sizeOf(abi.DistOps)) d.sum_scatter else null;
    if (opts.row_split == .split and scatter == null) return error.DistTensorPartMismatch;
    return .{ .ctx = d.ctx, .rank = d.rank, .world_size = d.world_size, .all_sum = d.all_sum, .all_gather = d.all_gather, .sum_scatter = scatter };
}

fn pairPoolCap(opts: Options) Cap {
    if (!opts.keep_pool or env.present(.MLX_SERVE_CACHE_LIMIT)) return .{};
    return Cap.raise(11 << 30);
}

pub fn bind(ctx: *const abi.LoadCtx) !*trunk.Model {
    if (ctx.span != null) return error.DistTensorPartMismatch;
    const c = config.of(ctx.parsed);
    const widths = try pack.Widths.init(c, .{ .rank = ctx.tp_rank, .size = ctx.tp_size });
    const opts = Options.read();
    try opts.validate();
    const dist = if (ctx.distOps()) |d| try rankOps(d, opts) else null;
    if (dist) |d| {
        if (d.world_size != ctx.tp_size or d.rank != ctx.tp_rank)
            return error.DistTensorPartMismatch;
    }
    const local = try std.heap.c_allocator.create(config.Config);
    errdefer std.heap.c_allocator.destroy(local);
    local.* = c.*;
    widths.apply(local);
    var parsed = ctx.parsed.*;
    parsed.private = local;
    var rank_ctx = ctx.*;
    rank_ctx.parsed = &parsed;
    const guard = try Guard.init();
    try guard.check(0);
    const pair_cap = if (dist != null) pairPoolCap(opts) else Cap{};
    errdefer pair_cap.restore();
    const cap = Cap.lower(0);
    defer cap.restore();
    const m = try trunk.load(&rank_ctx, .{});
    errdefer {
        m.deinit();
        std.heap.c_allocator.destroy(m);
    }
    if (m.c.first_k_dense_replace >= m.layers.len or m.layers[m.c.first_k_dense_replace].mlp != .moe)
        return error.GlmRankGeometry;
    const head = mlx.getShape(m.head.w);
    if (head.len != 2 or head[0] != widths.vocab_rows or head[1] != c.hidden_size or mlx.mlx_array_dtype(m.head.w) != .bfloat16)
        return error.GlmRankGeometry;
    if (m.mtp) |head_weights| {
        try trunk.readyHead(m);
        try checkMlp(head_weights.moe, opts.tiled);
    }
    for (m.layers) |layer| switch (layer.mlp) {
        .dense => |d| try checkMlp(d, false),
        .moe => |moe| {
            try checkMlp(moe, opts.tiled);
            try checkMlp(moe.shared orelse return error.GlmBankGeometry, false);
        },
    };
    const stats = try measure(ctx.tp_rank, "plugin", m.layers.len);
    try guard.require(stats.available, 0);
    if (dist) |d| {
        m.dist = d;
        m.pair_options = opts;
        m.pair_rotation = try @import("../../sdk/bases/kda_hybrid/pair_rotation.zig").read();
        if (mlx.streamIsGpu(m.s)) {
            const timer = @import("../../sdk/util/io_util.zig").Stopwatch.init(std.Io.Threaded.global_single_threaded.io());
            const count = try @import("pair.zig").warmPrompt(m);
            if (@import("builtin").is_test) test_warmed = count;
            info("[glm5-rank] rank={d} prompt_variants={d} warm_us={d}\n", .{ d.rank, count, timer.read() / 1000 });
            try guard.check(0);
        }
        // The temporary zero cap restores this limit when binding returns.
        info("[glm5-rank] rank={d} pool_cap_bytes={d}\n", .{ d.rank, cap.prev });
        m.pair_pool_cap = pair_cap;
    }
    m.owns_config = true;
    if (!@import("builtin").is_test) report(m, ctx.tp_rank);
    return m;
}

fn checkMlp(mlp: anytype, tiled: bool) !void {
    inline for (.{ "gate", "up", "down" }) |key| {
        const bank = try Fp8.of(@field(mlp, key));
        if ((bank.shape.len == 5) != tiled) return error.InvalidFp8Layout;
    }
}

pub fn report(m: *const trunk.Model, rank: u32) void {
    const moe = m.layers[m.c.first_k_dense_replace].mlp.moe;
    inline for (.{ "gate", "up", "down" }) |key| {
        const b = @field(moe, key);
        info("[glm5-rank] rank={d} {s} u8={any} f32={any}\n", .{ rank, key, mlx.getShape(b.w), mlx.getShape(b.s) });
    }
    info("[glm5-rank] rank={d} mtp={}\n", .{ rank, m.mtp != null });
}

test "glm5_next rank guard: preserve the floor before a new buffer and catch a later drop" {
    const t = std.testing;
    const g = try Guard.parse("16");
    try g.require(18 << 30, 2 << 30);
    try t.expectError(error.GlmRankMemoryGuard, g.require(18 << 30, (2 << 30) + 1));
    try t.expectError(error.GlmRankMemoryGuard, g.require((16 << 30) - 1, 0));
    try t.expectError(error.GlmRankMemoryGuard, g.require(0, 0));
    try t.expectError(error.InvalidGlmRankGuard, Guard.parse("1GB"));
    try t.expectError(error.InvalidGlmRankGuard, Guard.parse("18446744073709551615"));
    const high = env.override(.GLM5_RANK_GUARD_GIB, "4294967295");
    defer high.restore();
    try t.expectError(error.GlmRankMemoryGuard, (try Guard.init()).check(0));
}

test "glm5_next pair: only the split requires a sum scatter entry" {
    const t = std.testing;
    const call = struct {
        fn op(_: ?*anyopaque, _: abi.Array, _: *abi.Array) callconv(.c) abi.Verdict {
            return .ok;
        }
    }.op;
    var d = abi.DistOps{ .all_sum = call, .all_gather = call, .sum_scatter = call };
    try t.expect((try rankOps(&d, .{ .row_split = .split })).sum_scatter != null);
    d.size = @offsetOf(abi.DistOps, "sum_scatter");
    try t.expect((try rankOps(&d, .{ .row_split = .exchange })).sum_scatter == null);
    try t.expectError(error.DistTensorPartMismatch, rankOps(&d, .{ .row_split = .split }));
    d.size -= 1;
    try t.expectError(error.DistTensorPartMismatch, rankOps(&d, .{}));
}

test "glm5_next pair: SET and KEEP_POOL hold 11 GiB through cleanup and respect explicit limits" {
    const t = std.testing;
    const initial = Cap.lower(0);
    defer initial.restore();
    const saved = system.memoryOverrides().mlx;
    defer system.memoryOverrides().mlx = saved;
    system.memoryOverrides().mlx = .{ .active = 0, .pool = 2 << 30 };
    const pool = @import("../../engines/mlx/cluster/glm_pool.zig");
    for ([_]?[*:0]const u8{ null, "4294967296", "17179869184", "0" }, [_]usize{ 8, 4, 16, 8 }) |raw, gib| {
        const limit = env.override(.MLX_SERVE_CACHE_LIMIT, raw);
        defer limit.restore();
        const original = Cap.raise(gib << 30);
        defer original.restore();
        for (0..3) |i| {
            const set = env.override(.GLM5_TP_SET, if (i == 1) "1" else "0");
            defer set.restore();
            const keep = env.override(.GLM5_TP_KEEP_POOL, if (i == 2) "1" else "0");
            defer keep.restore();
            const expected = if (i != 0 and raw == null) 11 else gib;
            {
                const held = pairPoolCap(Options.read());
                defer held.restore();
                const cleanup = pool.cleanupCap(&.{ .deadline = 1 });
                cleanup.restore();
                if (i != 0) try t.expectEqual(expected << 30, cleanup.prev);
                const after = Cap.lower(0);
                after.restore();
                try t.expectEqual(expected << 30, after.prev);
            }
            const restored = Cap.lower(0);
            restored.restore();
            try t.expectEqual(gib << 30, restored.prev);
        }
    }
}
