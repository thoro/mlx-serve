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

pub fn pairPoolCap(opts: Options) Cap {
    if (!opts.keep_pool or env.present(.MLX_SERVE_CACHE_LIMIT)) return .{};
    return Cap.raise(11 << 30);
}

pub fn bind(ctx: *const abi.LoadCtx) !*trunk.Model {
    if (ctx.span != null) return error.DistTensorPartMismatch;
    const c = config.of(ctx.parsed);
    const widths = try pack.Widths.init(c, .{ .rank = ctx.tp_rank, .size = ctx.tp_size });
    const opts = Options.read();
    try opts.validate();
    const dist = ctx.distOps();
    if (dist) |d| {
        if (d.size < @sizeOf(abi.DistOps) or d.world_size != ctx.tp_size or d.rank != ctx.tp_rank)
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
    if (dist) |d| {
        m.dist = d.*;
        m.pair_options = opts;
        m.pair_rotation = try @import("../../sdk/bases/kda_hybrid/pair_rotation.zig").read();
        if (d.rank != 0) {
            try m.pair_options.applyPlan(ctx.settings_json.slice());
        } else if (m.pair_options.mtp_probe or !m.mtp_ready) m.pair_options.mtp_depth = 0;
        if ((m.pair_options.mtp_probe or m.pair_options.mtp_depth != 0) and !m.mtp_ready) return error.NoMtpHead;
        if (m.pair_options.mtp_depth != 0 and m.pair_options.draft4) {
            const bytes = pack.draftBytes(mlx.mlx_array_size(m.head.w) * 2);
            try guard.check(bytes);
            try trunk.quantizeDraftHead(m, m.head.w, 4);
            info("[glm5-mtp] rank={d} draft4 resident bytes={d}\n", .{ d.rank, bytes });
        }
        if (m.pair_options.dsa_top2) try @import("glm5_next.zig").warmSelection(m.s);
        if (m.pair_options.sparse_rows) try @import("sparse_rows.zig").warm(m.s);
        if (m.pair_options.lossy.int8) {
            const int8 = @import("kda_int8.zig");
            for (m.layers) |*layer| if (layer.mixer == .kda) {
                const la = &layer.mixer.kda;
                try guard.check(try int8.bytes(la.qkv.w) + try int8.bytes(la.out.w));
                try int8.bind(m, la);
            };
        }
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
    const stats = try measure(ctx.tp_rank, "plugin", m.layers.len);
    try guard.require(stats.available, 0);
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
    if (m.dist != null) reportOptions(rank, m.pair_options);
    info("[glm5-rank] rank={d} mtp={}\n", .{ rank, m.mtp != null });
}

fn reportOptions(rank: u32, o: @import("../../sdk/bases/kda_hybrid/pair_prefill.zig").Options) void {
    info("[glm5-decode] rank={d} submit={d} prefetch_mb={d} dsa_tail={} dsa_top2={} sparse_rows={} kda_sum16={} kda_tail={} router1={} route1={} combine1={}\n", .{
        rank, o.submit, o.prefetch_mb, o.dsa_tail, o.dsa_top2, o.sparse_rows, o.kda_sum16, o.kda_tail, o.decode.router1, o.decode.route1, o.decode.combine1,
    });
    info("[glm5-decode] rank={d} join_attn={} join_proj={} kda_rows={} expert_rows={} router_rows={} exact_rows={} fp8_tiles={} dsa_rows={}\n", .{
        rank, o.join_attn, o.join_proj, o.kda_rows, o.expert_rows, o.router_rows, o.exact_rows, o.fp8_tiles, o.dsa_rows,
    });
    info("[glm5-decode] rank={d} bf16={} overlap={} combine={} fp8_direct={} half={} reuse={} kda_int8={} dsa_one_p={} profile={}\n", .{
        rank, o.bf16, o.overlap, o.fuse_combine, o.direct, o.half, o.reuse, o.lossy.int8, o.lossy.one_p, o.profile,
    });
    const live = o.mtp_depth != 0;
    const copy = live and o.copy_enabled;
    info("[glm5-mtp] rank={d} depth={d} probe={} copy={} draft_ahead={} draft4={}\n", .{ rank, o.mtp_depth, o.mtp_probe, copy, live and o.draft_ahead, live and o.draft4 });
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
