//! Settings that must agree before the first tensor step, and timings for a single GLM prompt chunk.
const std = @import("std");
const env = @import("../../../env.zig");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const fp = @import("../../quant/fp8_dynamic.zig");
const log = @import("../../util/log.zig");
const Stopwatch = @import("../../util/io_util.zig").Stopwatch;

pub const Rotation = @import("pair_rotation.zig");

const Gate = struct {
    min_rows: u32 = 17,
    max_rows: u32 = std.math.maxInt(u32),
    first_pos: u32 = 0,
    last_pos: u32 = std.math.maxInt(u32),

    fn allows(g: Gate, rows: u32, pos: u32) bool {
        return rows >= g.min_rows and rows <= g.max_rows and pos >= g.first_pos and pos <= g.last_pos;
    }
};

const gates = .{
    .route_fuse = Gate{},
    .wide_groups = Gate{},
    .kda_single = Gate{ .max_rows = 4096 },
    .mhc_one = Gate{ .max_rows = 0 },
    .down_2x2 = Gate{},
    .dsa_select = Gate{},
    .keep_lift = Gate{ .last_pos = 0 },
    .kda_window = Gate{ .max_rows = 0 },
};

pub const Lossy = struct {
    one_p: bool = false,
    int8: bool = false,

    pub fn span(l: Lossy, prefill: bool, rows: u32) Lossy {
        return if (prefill and rows > 16) l else .{};
    }
};

pub const Options = struct {
    pub const max_submit = 8;
    pub const max_depth = 3;
    // A one-row verify clears the shifted history, so it must run last.
    pub const warm_rows = [_]u32{ 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 1 };
    submit: u8 = 0,
    kda_sum16: bool = false,
    kda_tail: bool = false,
    mtp_probe: bool = false,
    mtp_depth: u8 = 0,
    copy_enabled: bool = false,
    verifying: bool = false,
    prefetch_mb: u32 = 0,
    decode: Decode = .{},
    bf16: bool = false,
    overlap: bool = false,
    no_drain: bool = false,
    checkpoint_order: bool = false,
    dsa_select: bool = false,
    index_split: bool = false,
    set: bool = false,
    kda_single: bool = false,
    kda_window: bool = false,
    down_2x2: bool = false,
    keep_pool: bool = false,
    route_fuse: bool = false,
    wide_groups: bool = false,
    keep_lift: bool = false,
    last_rows: bool = false,
    profile: bool = false,
    direct: bool = false,
    split_banks: bool = false,
    tiled: bool = false,
    mhc_fuse: bool = false,
    mhc_one: bool = false,
    exact_rows: bool = false,
    fp8_tiles: bool = false,
    join_attn: bool = false,
    join_proj: bool = false,
    dsa_rows: bool = false,
    dsa_tail: bool = false,
    dsa_top2: bool = false,
    sparse_rows: bool = false,
    kda_rows: bool = false,
    expert_rows: bool = false,
    router_rows: bool = false,
    draft_ahead: bool = false,
    draft4: bool = false,
    lossy: Lossy = .{},
    half: bool = false,
    reuse: bool = false,
    fuse_combine: bool = false,

    pub const Decode = struct { router1: bool = false, route1: bool = false, combine1: bool = false };

    pub fn oneRow(o: Options, rows: c_int, width: u32, experts: u32, k: c_int) Decode {
        if (rows != 1) return .{};
        if (width == 4096 and experts == 288 and k == 8) return o.decode;
        if (width == 128 and experts == 3 and k == 2) return o.decode;
        return .{};
    }

    /// Both spans use the first span's width, including an odd final row in span B.
    pub fn gated(o: Options, pos: u32, rows: u32) Options {
        const first = o.split(rows);
        var active = o;
        inline for (comptime std.meta.fieldNames(@TypeOf(gates))) |field| {
            @field(active, field) = @field(o, field) and @field(gates, field).allows(if (first == 0) rows else first, pos);
        }
        return active;
    }

    pub fn includeSet(o: *Options, select: bool) void {
        inline for (comptime std.meta.fieldNames(@TypeOf(gates))) |field| {
            if (@field(gates, field).max_rows > 0) @field(o, field) = true;
        }
        o.dsa_select = select;
    }

    /// Admission reads the schedule before the device probe.
    pub fn schedule() Options {
        return baseSchedule().forRotation();
    }

    fn forRotation(o: Options) Options {
        if (Rotation.raw().len == 0) return o;
        const rotation = Rotation.read() catch return o; // Invalid settings fail validation before load.
        var opts = o;
        rotation.prepare(&opts);
        return opts;
    }

    fn baseSchedule() Options {
        return .{
            .set = env.notOff(.GLM5_TP_SET),
            .direct = env.notOff(.GLM5_TP_FP8_DIRECT),
            .overlap = env.notOff(.GLM5_TP_OVERLAP),
            .no_drain = env.notOff(.GLM5_TP_NO_DRAIN),
            .keep_lift = Rotation.setFlag(.GLM5_TP_KEEP_LIFT),
            .profile = env.on(.GLM5_TP_PROFILE),
        };
    }

    pub fn pipelined(o: Options, rows: u64) bool {
        return rows > 16 and o.no_drain and o.overlap and !o.profile;
    }

    pub fn read() Options {
        const sched = baseSchedule();
        const direct = sched.direct and fp.directAvailable();
        const split_banks = env.notOff(.GLM5_TP_SPLIT_BANKS);
        return (Options{
            .submit = submitInterval(),
            .kda_sum16 = env.notOff(.GLM5_TP_KDA_SUM16),
            .kda_tail = env.notOff(.GLM5_TP_KDA_TAIL),
            .mtp_probe = probePath() != null,
            .mtp_depth = liveDepth(null),
            .copy_enabled = env.notOff(.GLM5_TP_COPY),
            .decode = .{
                .router1 = env.notOff(.GLM5_TP_ROUTER1),
                .route1 = env.notOff(.GLM5_TP_ROUTE1),
                .combine1 = env.notOff(.GLM5_TP_COMBINE1),
            },
            .prefetch_mb = setting(.GLM5_TP_PREFETCH_MB, u32, 24),
            .bf16 = env.notOff(.GLM5_TP_BF16),
            .overlap = sched.overlap,
            .no_drain = sched.no_drain,
            .checkpoint_order = env.notOff(.GLM5_TP_CKPT_ORDER),
            .set = sched.set,
            .dsa_select = Rotation.setFlag(.GLM5_TP_DSA_SELECT),
            .index_split = env.notOff(.GLM5_TP_INDEX_SPLIT),
            .kda_single = Rotation.setFlag(.GLM5_TP_KDA_SINGLE),
            .kda_window = env.on(.GLM5_TP_KDA_WINDOW),
            .down_2x2 = Rotation.setFlag(.GLM5_TP_DOWN_2X2),
            .keep_pool = Rotation.setFlag(.GLM5_TP_KEEP_POOL),
            .route_fuse = Rotation.setFlag(.GLM5_TP_ROUTE_FUSE),
            .wide_groups = Rotation.setFlag(.GLM5_TP_WIDE_GROUPS),
            .keep_lift = sched.keep_lift,
            .last_rows = Rotation.setFlag(.GLM5_TP_LAST_ROWS),
            .profile = sched.profile,
            .direct = direct,
            .split_banks = split_banks,
            .tiled = if (direct and split_banks) env.notOff(.GLM5_TP_TILED) else env.on(.GLM5_TP_TILED),
            .mhc_fuse = env.notOff(.GLM5_TP_MHC_FUSE),
            .mhc_one = env.on(.GLM5_TP_MHC_ONE),
            .exact_rows = env.notOff(.GLM5_TP_EXACT_ROWS),
            .fp8_tiles = env.notOff(.GLM5_TP_FP8_TILES),
            .join_attn = env.notOff(.GLM5_TP_JOIN_ATTN),
            .join_proj = env.notOff(.GLM5_TP_JOIN_PROJ),
            .dsa_rows = env.notOff(.GLM5_TP_DSA_ROWS),
            .dsa_tail = env.notOff(.GLM5_TP_DSA_TAIL),
            .dsa_top2 = env.notOff(.GLM5_TP_DSA_TOP2),
            .sparse_rows = env.notOff(.GLM5_TP_SPARSE_ROWS),
            .kda_rows = env.notOff(.GLM5_TP_KDA_ROWS),
            .expert_rows = env.notOff(.GLM5_TP_EXPERT_ROWS),
            .router_rows = env.notOff(.GLM5_TP_ROUTER_ROWS),
            .draft_ahead = env.notOff(.GLM5_TP_DRAFT_AHEAD),
            .draft4 = env.notOff(.GLM5_TP_DRAFT4),
            .lossy = .{
                .one_p = env.on(.GLM5_TP_DSA_ONE_P) and @import("../../../mlx/device.zig").device().nax,
                .int8 = env.on(.GLM5_TP_KDA_INT8) and @import("../../../mlx/device.zig").device().nax,
            },
            .half = env.on(.GLM5_TP_HALF),
            .reuse = env.on(.GLM5_TP_REUSE),
            .fuse_combine = env.notOff(.GLM5_TP_COMBINE),
        }).forRotation();
    }

    pub fn validate(o: Options) !void {
        _ = try Rotation.read();
        if (o.tiled and !(o.direct and o.split_banks)) return error.GlmTiledNeedsDirectSplit;
    }

    // An invalid explicit setting still disables that path.
    fn setting(comptime name: @EnumLiteral(), comptime T: type, default: T) T {
        return if (env.present(name)) env.int(name, T, 0) else default;
    }

    pub fn submitInterval() u8 {
        const n = setting(.GLM5_TP_SUBMIT, u8, 1);
        return if (n <= max_submit) n else 0;
    }

    pub fn liveDepth(allowed: ?bool) u8 {
        if (allowed == false) return 0;
        const depth = setting(.GLM5_TP_MTP, u8, max_depth);
        return if (depth <= max_depth) depth else 0;
    }

    pub fn probePath() ?[]const u8 {
        const path = env.span(.GLM5_MTP_PROBE) orelse return null;
        if (path.len == 0 or std.mem.eql(u8, path, "0")) return null;
        return if (std.mem.eql(u8, path, "1")) "glm5-mtp-probe.bin" else path;
    }

    pub fn applyPlan(o: *Options, settings: []const u8) !void {
        const Plan = struct { glm_submit: u8, glm_sum16: bool = false, glm_mtp_depth: u8 = 0, mtp: bool = false };
        const p = try std.json.parseFromSlice(Plan, std.heap.c_allocator, settings, .{ .ignore_unknown_fields = true });
        defer p.deinit();
        if (p.value.glm_submit > max_submit) return error.InvalidSubmitInterval;
        o.submit = p.value.glm_submit;
        o.kda_sum16 = p.value.glm_sum16;
        o.mtp_depth = p.value.glm_mtp_depth;
        if (o.mtp_depth > max_depth or (o.mtp_depth != 0 and !p.value.mtp)) return error.InvalidMtpDepth;
        o.mtp_probe = p.value.mtp and o.mtp_depth == 0;
    }

    pub fn earlySubmit(o: Options, rows: u32) ?u8 {
        return if (o.submit != 0 and rows >= 1 and rows <= 16) o.submit else null;
    }

    pub fn gemm(o: Options, rows: u32, nax: bool) fp.Gemm {
        if (!nax or rows <= 16) return .baseline;
        if (o.direct and o.split_banks) return if (!o.tiled and rows < 3072) .staged else .split;
        if (o.direct) return .direct;
        if (!o.half) return .baseline;
        return if (o.reuse) .reuse else .half;
    }

    pub fn pairedDown(o: Options, mode: fp.Gemm) bool {
        return o.down_2x2 and o.tiled and mode == .split;
    }

    pub fn oneMhc(o: Options, rows: u32, width: u32, last: bool) bool {
        return o.mhc_one and !last and rows > 1024 and width > 0 and width <= 4096 and width % 128 == 0;
    }

    pub fn fuseMhc(o: Options, rows: u32, width: u32) bool {
        // Eight SIMD groups each read half of one stream in steps of eight.
        return o.mhc_fuse and rows >= 4096 and width % 16 == 0;
    }

    pub fn combine(o: Options, rows: u32) bool {
        return o.fuse_combine and rows > 16;
    }

    pub fn wire(o: Options) i32 {
        // Bits 4..6 carry the mesh sum flags in the pair hello.
        return (@as(i32, @intFromBool(o.sparse_rows)) << 25) |
            (@as(i32, @intFromBool(o.dsa_top2)) << 24) |
            (@as(i32, @intFromBool(o.dsa_tail)) << 23) |
            (@as(i32, @intFromBool(o.join_proj)) << 22) |
            (@as(i32, @intFromBool(o.join_attn)) << 21) |
            (@as(i32, @intFromBool(o.draft4)) << 20) |
            (@as(i32, @intFromBool(o.draft_ahead)) << 19) |
            (@as(i32, @intFromBool(o.router_rows)) << 18) |
            (@as(i32, @intFromBool(o.expert_rows)) << 17) |
            (@as(i32, @intFromBool(o.kda_rows)) << 16) |
            (@as(i32, @intFromBool(o.dsa_rows)) << 15) |
            (@as(i32, @intFromBool(o.fp8_tiles)) << 14) |
            (@as(i32, @intFromBool(o.copy_enabled)) << 13) |
            (@as(i32, @intFromBool(o.exact_rows)) << 12) |
            @as(i32, @intFromBool(o.bf16)) | (@as(i32, @intFromBool(o.overlap)) << 1) |
            (@as(i32, @intFromBool(o.profile)) << 2) | (@as(i32, @intFromBool(o.direct)) << 3) |
            (@as(i32, @intFromBool(o.lossy.one_p)) << 7) | (@as(i32, @intFromBool(o.lossy.int8)) << 8) |
            (@as(i32, o.mtp_depth) << 9);
    }

    /// The low half of hello word 7 carries the rotation byte count.
    pub fn promptWire(o: Options) i32 {
        var bits: i32 = 0;
        inline for (.{
            o.tiled,      o.no_drain,  o.checkpoint_order, o.down_2x2,   o.kda_single,
            o.kda_window, o.mhc_one,   o.keep_pool,        o.route_fuse, o.wide_groups,
            o.keep_lift,  o.last_rows, o.dsa_select,       o.set,        o.index_split,
        }, 16..) |enabled, bit| {
            if (enabled) bits |= 1 << bit;
        }
        return bits;
    }

    pub const LastRows = enum {
        all,
        none,
        last,

        pub fn label(mode: LastRows) []const u8 {
            return switch (mode) {
                .all => "off",
                .none => "none",
                .last => "1x17",
            };
        }
    };

    pub fn lastRows(o: Options, rows: u32, prompt: ?@import("../../../abi/plugin.zig").Logits, kda: bool) LastRows {
        if (!o.last_rows or !kda or !o.pipelined(rows)) return .all;
        return switch (prompt orelse return .all) {
            .all_rows => .all,
            .last_row => .last,
            .none => .none,
        };
    }

    pub fn narrow(o: Options, rows: u32) bool {
        return o.bf16 and rows > 1 and !o.verifying;
    }

    pub fn needsWarmup(o: Options) bool {
        return o.mtp_depth != 0 and (o.copy_enabled or o.router_rows or o.kda_rows or o.expert_rows or o.draft_ahead or o.draft4 or o.join_attn or o.join_proj or o.sparse_rows);
    }

    // The 513th complete pool ends at this zero-based position.
    pub const sparse_start = 2051;

    pub fn sparseCount(pos: usize, rows: usize) usize {
        return rows -| (sparse_start -| pos);
    }

    pub fn warmPrefix(o: Options) usize {
        if (o.sparse_rows) return sparse_start;
        // The first pair fits the joined split-K path. Width four already reaches sparse selection.
        return if (o.join_attn) 2046 else 2048;
    }

    pub fn warmWidth(rows: u32, depth: u8, copying: bool) bool {
        return copying or rows <= 1 + depth;
    }

    pub fn verifyCut(o: Options, rows: c_int) c_int {
        return if (!o.expert_rows and o.overlap and rows >= 8) @divTrunc(rows, 2) else 0;
    }

    /// Only span B with both dense and sparse queries reuses span A's lift.
    pub fn liftPrefix(o: Options, rows: u64, topk: u32, pool: u32) u32 {
        if (!o.keep_lift or rows > fp.max_rows or pool == 0) return 0;
        const dense_end = (@as(u64, topk / pool) + 1) * pool - 1;
        const first = o.split(@intCast(rows));
        return if (rows > dense_end and first < dense_end) first else 0;
    }

    /// Keep both halves on GEMM. The second span takes the odd row.
    pub fn split(o: Options, rows: u32) u32 {
        return if (o.overlap and rows >= 34) rows / 2 else 0;
    }
};

/// A subnormal sum of two BF16s is already an exact multiple of 2^-133. Widen it
/// on the collective's CPU stream so the usual Metal cast decides how to flush it.
pub fn finishKdaSum16(g: *ops.Graph, sum: mlx.mlx_array) !mlx.mlx_array {
    const cs = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cs);
    var cpu = ops.Graph.init(g.a, cs);
    defer cpu.deinit();
    return g.astype(try cpu.astype(sum, .float32), .bfloat16);
}

pub const Part = enum {
    embedding,
    mhc,
    kda_projection,
    kda_conv,
    kda_recurrence,
    kda_output,
    dsa_projection,
    dsa_indexer,
    dsa_selection,
    dsa_attention,
    dsa_output,
    dense_mlp,
    moe_router,
    moe_sort,
    moe_quant,
    moe_gate_up,
    moe_down,
    moe_combine,
    sum_cast,
    sum_wait,
    sum_transfer,
    final_norm,
    head,
    gather,
    eval,
};

const Stat = struct { ns: u64 = 0, calls: u32 = 0, max_ns: u64 = 0 };

pub const Profile = struct {
    stats: std.EnumArray(Part, Stat) = .initFill(.{}),
    timer: Stopwatch = undefined,
    s: mlx.mlx_stream = undefined,
    bytes: u64 = 0,
    sums: std.ArrayList(struct { wait_ns: u64, transfer_ns: u64 }) = .empty,
    wait_ns: u64 = 0,

    pub fn deinit(p: *Profile) void {
        p.sums.deinit(std.heap.c_allocator);
    }

    pub fn start(p: *Profile, s: mlx.mlx_stream) !void {
        try mlx.check(mlx.mlx_synchronize(s));
        p.s = s;
        p.timer = Stopwatch.init(std.Io.Threaded.global_single_threaded.io());
    }

    fn add(p: *Profile, part: Part, ns: u64) !void {
        if (part == .sum_wait) p.wait_ns = ns;
        if (part == .sum_transfer) try p.sums.append(std.heap.c_allocator, .{ .wait_ns = p.wait_ns, .transfer_ns = ns });
        const stat = p.stats.getPtr(part);
        stat.ns += ns;
        stat.calls += 1;
        stat.max_ns = @max(stat.max_ns, ns);
    }

    pub fn mark(p: *Profile, part: Part, arrays: []const mlx.mlx_array) !void {
        if (arrays.len > 0) try ops.evalMany(arrays);
        try mlx.check(mlx.mlx_synchronize(p.s));
        try p.add(part, p.timer.read());
        p.timer.reset();
    }

    pub fn report(p: *const Profile, rank: u32, pos: u32, rows: u32) void {
        for (p.sums.items, 0..) |v, i| {
            log.info("[glm5-sum] rank={d} pos={d} rows={d} index={d} wait_us={d} transfer_us={d}\n", .{
                rank, pos, rows, i, v.wait_ns / 1000, v.transfer_ns / 1000,
            });
        }
        for (std.enums.values(Part)) |part| {
            const v = p.stats.get(part);
            log.info("[glm5-profile] rank={d} pos={d} rows={d} part={s} calls={d} us={d} max_us={d} bytes={d}\n", .{
                rank, pos, rows, @tagName(part), v.calls, v.ns / 1000, v.max_ns / 1000, if (part == .sum_transfer) p.bytes else 0,
            });
        }
    }
};

test "glm5_next pair: wire modes cover width, profiling and the number of ordered spans" {
    const t = std.testing;
    const base = Options.read().wire();
    const diag = env.override(.MLX_SERVE_DIAG, "glm5-tp-profile");
    defer diag.restore();
    const bf16 = env.override(.GLM5_TP_BF16, "1");
    defer bf16.restore();
    const overlap = env.override(.GLM5_TP_OVERLAP, "1");
    defer overlap.restore();
    const opts = Options.read();
    try t.expectEqual(base | 7, opts.wire());
    try t.expectEqual(0, opts.split(1));
    try t.expectEqual(0, opts.split(17));
    try t.expectEqual(0, opts.split(33));
    try t.expectEqual(17, opts.split(35));
    try t.expectEqual(1024, opts.split(2049));
    try t.expectEqual(8192, opts.split(16384));
    try t.expectEqual(0, (Options{}).split(16384));
    try t.expect(!opts.narrow(1));
    try t.expect(opts.narrow(2));
    try t.expect(!(Options{}).narrow(2048));
}

test "glm5_next pair: accumulate a part over all layers and keep its slowest call" {
    var p = Profile{};
    try p.add(.moe_down, 900);
    try p.add(.moe_down, 200);
    try p.add(.dsa_indexer, 150);
    try std.testing.expectEqual(1100, p.stats.get(.moe_down).ns);
    try std.testing.expectEqual(900, p.stats.get(.moe_down).max_ns);
    try std.testing.expectEqual(2, p.stats.get(.moe_down).calls);
    try std.testing.expectEqual(0, p.stats.get(.gather).calls);
}

test "glm5_next pair: preserve the wait and payload time for each ordered sum" {
    var p = Profile{};
    defer p.deinit();
    try p.add(.sum_wait, 900);
    try p.add(.sum_transfer, 400);
    try p.add(.sum_wait, 100);
    try p.add(.sum_transfer, 500);
    try std.testing.expectEqual(2, p.sums.items.len);
    try std.testing.expectEqual(900, p.sums.items[0].wait_ns);
    try std.testing.expectEqual(500, p.sums.items[1].transfer_ns);
}

test "glm5_next pair: routed GEMM experiments only run on prompt tiles on NAX" {
    const direct = env.override(.GLM5_TP_FP8_DIRECT, "0");
    defer direct.restore();
    const half = env.override(.GLM5_TP_HALF, "1");
    defer half.restore();
    const reuse = env.override(.GLM5_TP_REUSE, "0");
    defer reuse.restore();
    const opts = Options.read();
    try std.testing.expectEqual(.baseline, opts.gemm(16, true));
    try std.testing.expectEqual(.baseline, opts.gemm(2048, false));
    try std.testing.expectEqual(.half, opts.gemm(17, true));
    const both = env.override(.GLM5_TP_REUSE, "1");
    defer both.restore();
    try std.testing.expectEqual(.reuse, Options.read().gemm(8192, true));
    try std.testing.expectEqual(.baseline, (Options{ .reuse = true }).gemm(8192, true));
    try std.testing.expectEqual((Options{}).wire(), (Options{ .half = true, .reuse = true }).wire());
}

test "glm5_next pair: fused transport leaves per-expert decode and short GEMV spans alone" {
    const marked = env.override(.GLM5_TP_COMBINE, "1");
    defer marked.restore();
    const opts = Options.read();
    try std.testing.expect(!opts.combine(1));
    try std.testing.expect(!opts.combine(16));
    try std.testing.expect(opts.combine(17));
    try std.testing.expect(opts.combine(8192));
    try std.testing.expect(!(Options{}).combine(2048));
}

test "glm5_next pair: only effective FP8 direct on Metal 4.1 and NAX changes the handshake" {
    const device = @import("../../../mlx/device.zig");
    const saved = device.device_override;
    defer device.device_override = saved;
    const t = std.testing;
    const banks = env.override(.GLM5_TP_SPLIT_BANKS, "0");
    defer banks.restore();
    const off = env.override(.GLM5_TP_FP8_DIRECT, "0");
    defer off.restore();
    device.device_override = .{ .nax = true, .os = .{ 27, 0 } };
    const base = Options.read();
    try t.expect(!base.direct);
    const on = env.override(.GLM5_TP_FP8_DIRECT, "1");
    defer on.restore();
    const opts = Options.read();
    try t.expectEqual(base.wire() | 8, opts.wire());
    try t.expectEqual(.direct, opts.gemm(17, true));
    try t.expectEqual(.baseline, opts.gemm(16, true));
    try t.expectEqual(.direct, (Options{ .direct = true, .half = true, .reuse = true }).gemm(2048, true));
    device.device_override = .{ .nax = true, .os = .{ 26, 6 } };
    try t.expectEqual(base.wire(), Options.read().wire());
    device.device_override = .{ .os = .{ 27, 0 } };
    try t.expect(!Options.read().direct);
}

test "glm5_next pair: split banks pick run widths per span without changing the handshake" {
    const device = @import("../../../mlx/device.zig");
    const saved = device.device_override;
    defer device.device_override = saved;
    device.device_override = .{ .nax = true, .os = .{ 27, 0 } };
    const t = std.testing;
    const direct = env.override(.GLM5_TP_FP8_DIRECT, "1");
    defer direct.restore();
    const overlap = env.override(.GLM5_TP_OVERLAP, "1");
    defer overlap.restore();
    const tile = env.override(.GLM5_TP_TILED, "0");
    defer tile.restore();
    const split = env.override(.GLM5_TP_SPLIT_BANKS, "1");
    defer split.restore();
    const opts = Options.read();
    const first = opts.split(6143);
    try t.expectEqual(.staged, opts.gemm(first, true));
    try t.expectEqual(.split, opts.gemm(6143 - first, true));
    try t.expectEqual(.baseline, (Options{ .split_banks = true }).gemm(2048, true));
    try t.expectEqual(.baseline, opts.gemm(16, true));
    try t.expectEqual(.baseline, opts.gemm(2048, false));
    const off = env.override(.GLM5_TP_SPLIT_BANKS, "0");
    defer off.restore();
    try t.expectEqual(opts.wire(), Options.read().wire());
    try t.expectEqual(.direct, Options.read().gemm(first, true));
}

test "glm5_next pair: mHC fusion starts at 4096 rows in each span independently" {
    const t = std.testing;
    const off = env.override(.GLM5_TP_MHC_FUSE, "0");
    defer off.restore();
    const base = Options.read();
    try t.expect(!base.fuseMhc(8192, 4096));
    const on = env.override(.GLM5_TP_MHC_FUSE, "1");
    defer on.restore();
    const opts = Options.read();
    try t.expectEqual(base.wire(), opts.wire());
    try t.expect(!opts.fuseMhc(4095, 4096));
    try t.expect(opts.fuseMhc(4096, 4096));
    try t.expect(opts.fuseMhc(8192, 4096));
    try t.expect(!opts.fuseMhc(8192, 4088));
}

test "glm5_next pair: tiled banks require direct split kernels and advertise their layout" {
    const t = std.testing;
    const device = @import("../../../mlx/device.zig");
    const saved = device.device_override;
    defer device.device_override = saved;
    device.device_override = .{ .nax = true, .os = .{ 27, 0 } };
    const direct = env.override(.GLM5_TP_FP8_DIRECT, "1");
    defer direct.restore();
    const banks = env.override(.GLM5_TP_SPLIT_BANKS, "1");
    defer banks.restore();
    const untiled = env.override(.GLM5_TP_TILED, "0");
    defer untiled.restore();
    const base = Options.read();
    const tile = env.override(.GLM5_TP_TILED, "1");
    defer tile.restore();
    const opts = Options.read();
    try opts.validate();
    try t.expectEqual(base.promptWire() | (1 << 16), opts.promptWire());
    try t.expectEqual(.baseline, opts.gemm(16, true));
    for ([_]u32{ 17, 1024, 2048, 3071, 3072, 8192 }) |n| {
        try t.expectEqual(.split, opts.gemm(n, true));
        try t.expectEqual(.direct, opts.gemm(n, true).kernel(0));
    }
    try t.expectError(error.GlmTiledNeedsDirectSplit, (Options{ .tiled = true, .direct = true }).validate());
    device.device_override = .{ .nax = true, .os = .{ 26, 6 } };
    try t.expectError(error.GlmTiledNeedsDirectSplit, Options.read().validate());
}

test "glm5_next pair: no drain requires matching ranks, overlap and a wide unprofiled prompt" {
    const overlap = env.override(.GLM5_TP_OVERLAP, "1");
    defer overlap.restore();
    const off = env.override(.GLM5_TP_NO_DRAIN, "0");
    defer off.restore();
    const base = Options.read();
    const on = env.override(.GLM5_TP_NO_DRAIN, "1");
    defer on.restore();
    const opts = Options.read();
    try std.testing.expectEqual(base.promptWire() | (1 << 17), opts.promptWire());
    try std.testing.expect(!base.pipelined(2048));
    for ([_]u32{ 1, 16, 17, 35, 2048 }) |rows| try std.testing.expectEqual(rows > 16, opts.pipelined(rows));
    try std.testing.expect(!(Options{ .no_drain = true }).pipelined(35));
    try std.testing.expect(!(Options{ .no_drain = true, .overlap = true, .profile = true }).pipelined(35));
}

test "glm5_next pair: no drain checkpoint order has its own rank handshake bit" {
    const overlap = env.override(.GLM5_TP_OVERLAP, "1");
    defer overlap.restore();
    const pipeline = env.override(.GLM5_TP_NO_DRAIN, "1");
    defer pipeline.restore();
    const off = env.override(.GLM5_TP_CKPT_ORDER, "0");
    defer off.restore();
    const base = Options.read();
    const on = env.override(.GLM5_TP_CKPT_ORDER, "1");
    defer on.restore();
    const opts = Options.read();
    try std.testing.expectEqual(base.promptWire() | (1 << 18), opts.promptWire());
}

test "glm5_next pair: prompt kernel choices are independent and down needs tiled direct" {
    const t = std.testing;
    const base = Options{ .direct = true, .split_banks = true, .tiled = true };
    var opts = base;
    opts.down_2x2 = true;
    try t.expectEqual(base.promptWire() | (1 << 19), opts.promptWire());
    try t.expect(!base.pairedDown(.split));
    try t.expect(!opts.pairedDown(opts.gemm(16, true)));
    try t.expect(!opts.pairedDown(opts.gemm(17, false)));
    try t.expect(opts.pairedDown(opts.gemm(17, true)));
    opts.tiled = false;
    try t.expect(!opts.pairedDown(opts.gemm(4096, true)));
}

test "glm5_next pair: KDA window and one-launch mHC are opt-in and independent" {
    const t = std.testing;
    const base = Options.read().promptWire();
    const kda = env.override(.GLM5_TP_KDA_WINDOW, "1");
    defer kda.restore();
    try t.expectEqual(base | (1 << 21), Options.read().promptWire());
    const mhc = env.override(.GLM5_TP_MHC_ONE, "1");
    defer mhc.restore();
    try t.expectEqual(base | (3 << 21), Options.read().promptWire());
}

test "glm5_next pair: one-launch mHC chooses each span independently through the penultimate sum" {
    const t = std.testing;
    const o = Options{ .mhc_one = true, .mhc_fuse = true, .overlap = true };
    const a = o.split(2049);
    try t.expect(!o.oneMhc(a, 4096, false));
    try t.expect(o.oneMhc(2049 - a, 4096, false));
    for ([_]u32{ 2048, 3072 }) |span| try t.expect(o.oneMhc(span, 4096, false));
    try t.expect(o.oneMhc(4095, 4096, false));
    try t.expect(o.oneMhc(4096, 4096, false));
    try t.expect(!o.oneMhc(8192, 4096, true));
    try t.expect(!o.oneMhc(8192, 4097, false));
    try t.expect(!(Options{ .mhc_fuse = true }).oneMhc(8192, 4096, false));
    try t.expect((Options{ .mhc_one = true }).oneMhc(8192, 128, false));
}

test "glm5_next pair: each prefill switch owns one distinct hello bit" {
    const flags = .{ .GLM5_TP_DOWN_2X2, .GLM5_TP_KDA_SINGLE, .GLM5_TP_KDA_WINDOW, .GLM5_TP_MHC_ONE, .GLM5_TP_KEEP_POOL, .GLM5_TP_ROUTE_FUSE, .GLM5_TP_WIDE_GROUPS, .GLM5_TP_KEEP_LIFT, .GLM5_TP_LAST_ROWS, .GLM5_TP_DSA_SELECT };
    inline for (flags, 0..) |flag, i| {
        const off = env.override(flag, "0");
        defer off.restore();
        const base = Options.read().promptWire();
        const on = env.override(flag, "1");
        defer on.restore();
        try std.testing.expectEqual(@as(i32, 1 << 19) << i, base ^ Options.read().promptWire());
    }
}

test "glm5_next pair: lift reuse requires two spans straddling the dense limit" {
    const on = Options{ .keep_lift = true, .overlap = true };
    for ([_]u32{ 17, 35, 2048, 2051, 2052, 3000, 3927, 4096, 4101, 4102, 16384 }) |rows| {
        const prefix = if (rows > 2051 and rows < 4102) rows / 2 else 0;
        try std.testing.expectEqual(prefix, on.liftPrefix(rows, 2048, 4));
        try std.testing.expectEqual(0, (Options{ .overlap = true }).liftPrefix(rows, 2048, 4));
        try std.testing.expectEqual(0, (Options{ .keep_lift = true }).liftPrefix(rows, 2048, 4));
    }
}

test "glm5_next pair: rotation prepares the union and preserves the 2049-row exception" {
    const t = std.testing;
    const set = env.override(.GLM5_TP_SET, "0");
    defer set.restore();
    var pipeline = Options.read();
    Rotation.off(&pipeline);
    const list = "off,route,mhc,groups,single,window,down,lift,all,off2,set+select,last";
    const rotate = env.override(.GLM5_TP_ROTATE, list ++ "," ++ list ++ "," ++ list ++ "," ++ list);
    defer rotate.restore();
    const union_bits = (15 << 19) | (7 << 24);
    const set_bits = (1 << 19) | (7 << 24) | (1 << 28);
    const last = 1 << 27;
    try t.expectEqual(pipeline.promptWire() | union_bits | set_bits | last, Options.read().promptWire());
    try t.expect(Options.schedule().keep_lift);
    var opts = Options{ .overlap = true, .checkpoint_order = true, .keep_pool = true, .mhc_fuse = true };
    const fixed = opts.promptWire();
    var a = try Rotation.read();
    var b = try Rotation.read();
    try t.expectEqual(48, a.len);
    for (0..5) |_| {
        for ([_]i32{ 0, 1 << 24, 1 << 22, 1 << 25, 1 << 20, 1 << 21, 1 << 19, 1 << 26, union_bits, 0, set_bits, last }, std.enums.values(Rotation.Arm)) |bits, arm| {
            for ([_]*Rotation{ &a, &b }) |r| {
                try t.expectEqual(.off, r.start(0, 2049, &opts).?);
                try t.expectEqual(fixed, opts.promptWire());
                try t.expectEqual(arm, r.start(0, 16384, &opts).?);
                try t.expectEqual(fixed | bits, opts.promptWire());
                try t.expect(r.start(18433, 1, &opts) == null);
                try t.expectEqual(fixed | bits, opts.promptWire());
                try t.expect(opts.mhc_fuse);
            }
        }
    }
}

test "glm5_next pair: rotation rejects unknown arms and profiling, empty preserves fixed options" {
    const t = std.testing;
    for ([_][:0]const u8{ "pool", "kda160", "off,", "route,,down", "other", "+select", "set+select+select", "off+bad", "off+select+last", "set+index", "set+select+index", "off+select+last+index", "set+select+last+index+index" }) |invalid| {
        const bad = env.override(.GLM5_TP_ROTATE, invalid);
        defer bad.restore();
        try t.expectError(error.GlmRotationArm, Options.read().validate());
    }
    const route = env.override(.GLM5_TP_ROUTE_FUSE, "1");
    defer route.restore();
    const rotate = env.override(.GLM5_TP_ROTATE, "");
    defer rotate.restore();
    var opts = Options.read();
    var r = try Rotation.read();
    try t.expect(r.start(0, 17, &opts) == null);
    try t.expect(opts.route_fuse);
    const active = env.override(.GLM5_TP_ROTATE, "mhc,off,mhc");
    defer active.restore();
    const only = Options.read();
    try t.expect(only.mhc_one and !only.route_fuse and !only.keep_lift);
    const profile = env.override(.MLX_SERVE_DIAG, "glm5-tp-profile");
    defer profile.restore();
    try t.expectError(error.GlmRotationProfile, Options.read().validate());
}

test "glm5_next pair: rotation refuses direct profiling and overlong lists" {
    const t = std.testing;
    var long: [2051:0]u8 = undefined;
    for (0..512) |i| long[4 * i ..][0..4].* = "off,".*;
    long[2048..].* = "off".*;
    const too_many = env.override(.GLM5_TP_ROTATE, &long);
    defer too_many.restore();
    try t.expectError(error.GlmRotationTooLong, Rotation.read());
    const list = env.override(.GLM5_TP_ROTATE, "off,all");
    defer list.restore();
    const profile = env.override(.GLM5_TP_PROFILE, "1");
    defer profile.restore();
    try t.expectError(error.GlmRotationProfile, Options.read().validate());
}

test "glm5_next pair: last rows require a pipelined KDA prompt without hidden rows" {
    const t = std.testing;
    const flag = env.override(.GLM5_TP_LAST_ROWS, "1");
    defer flag.restore();
    var opts = Options.read();
    opts.overlap = true;
    opts.no_drain = true;
    try t.expectEqual(.last, opts.lastRows(35, .last_row, true));
    try t.expectEqual(.none, opts.lastRows(35, .none, true));
    try t.expectEqual(.all, opts.lastRows(35, .all_rows, true));
    try t.expectEqual(.all, opts.lastRows(35, .last_row, false));
    try t.expectEqual(.all, opts.lastRows(16, .last_row, true));
    opts.profile = true;
    try t.expectEqual(.all, opts.lastRows(35, .last_row, true));
    opts.profile = false;
    opts.overlap = false;
    try t.expectEqual(.all, opts.lastRows(35, .last_row, true));
}

test "glm5_next pair: deep chunks consume the same rotation on both ranks and leave decode alone" {
    const t = std.testing;
    const rotate = env.override(.GLM5_TP_ROTATE, "off,route,mhc,groups");
    defer rotate.restore();
    var a = try Rotation.read();
    var b = try Rotation.read();
    for ([_]*Rotation{ &a, &b }) |r| {
        var o: Options = .{ .overlap = true };
        for ([_]Rotation.Arm{ .off, .route, .mhc, .groups }, 0..) |arm, i| {
            const pos: u32 = @intCast(i * 16384);
            try t.expectEqual(arm, r.start(pos, 16384, &o));
            const saved = o;
            for ([_]u32{ 1, 16 }) |n| try t.expect(r.start(pos + 16384, n, &o) == null);
            try t.expectEqualDeep(saved, o);
            try t.expectEqual((i + 1) % 4, r.cursor);
        }
    }
}

test "glm5_next pair: a full rotation accepts the longest suffix on every arm" {
    const entry = "set+select+last+index,";
    var names: [entry.len * 512 - 1:0]u8 = undefined;
    for (0..511) |i| names[i * entry.len ..][0..entry.len].* = entry.*;
    names[511 * entry.len ..].* = "set+select+last+index".*;
    try std.testing.expectEqual(names.len, Rotation.max_bytes);
    const rotate = env.override(.GLM5_TP_ROTATE, &names);
    defer rotate.restore();
    const r = try Rotation.read();
    try std.testing.expectEqual(512, r.len);
    try std.testing.expect(r.uses(.set) and !r.uses(.window));
}

test "glm5_next pair: set gates both spans by the first span and the chunk position" {
    const t = std.testing;
    const set = env.override(.GLM5_TP_SET, "1");
    defer set.restore();
    const overlap = env.override(.GLM5_TP_OVERLAP, "1");
    defer overlap.restore();
    const opts = Options.read();
    try t.expect(opts.keep_pool and Options.schedule().keep_lift);
    for ([_]u32{ 17, 2048, 4096, 4097, 8191, 8192 }) |span| {
        for ([_]u32{ 0, 16384, 131072, 245760 }) |pos| {
            const o = opts.gated(pos, span * 2 + 1);
            try t.expect(o.route_fuse and o.wide_groups);
            try t.expectEqual(span <= 4096, o.kda_single);
            try t.expect(!o.mhc_one);
            try t.expectEqual(pos == 0, o.keep_lift);
            try t.expect(o.down_2x2 and o.dsa_select and !o.kda_window);
        }
    }
    const short = opts.gated(0, 16);
    try t.expect(!short.route_fuse and !short.wide_groups and !short.kda_single and !short.mhc_one);
    const bounded = Gate{ .first_pos = 16384, .last_pos = 131072 };
    for ([_]u32{ 0, 16384, 131072, 245760 }, [_]bool{ false, true, true, false }) |pos, active|
        try t.expectEqual(active, bounded.allows(8192, pos));
}

test "glm5_next pair: fixed switches gate again on the next chunk and explicit arms bypass gates" {
    const t = std.testing;
    const fixed = Options{ .mhc_one = true, .route_fuse = true, .kda_window = true };
    try t.expect(!fixed.gated(0, 4096).mhc_one and fixed.gated(0, 4096).route_fuse);
    try t.expect(fixed.gated(16384, 8192).route_fuse and !fixed.gated(16384, 8192).mhc_one);
    try t.expect(!fixed.gated(0, 17).kda_window);
    const rotate = env.override(.GLM5_TP_ROTATE, "set,route+select,off+select,mhc+select,window");
    defer rotate.restore();
    var r = try Rotation.read();
    var o = Options.read();
    try t.expect(o.kda_window and o.route_fuse and o.mhc_one and o.dsa_select and o.keep_lift);
    try t.expectEqual(.set, r.start(0, 8192, &o).?);
    try t.expect(!o.mhc_one and !o.dsa_select and o.route_fuse and !o.kda_window);
    try t.expectEqual(.route, r.start(8192, 8192, &o).?);
    try t.expect(o.route_fuse and o.dsa_select and !o.mhc_one);
    try t.expectEqual(.off, r.start(16384, 17, &o).?);
    try t.expect(!o.route_fuse and o.dsa_select);
    try t.expectEqual(.mhc, r.start(16401, 17, &o).?);
    try t.expect(o.mhc_one and o.dsa_select);
    try t.expectEqual(.window, r.start(16418, 17, &o).?);
    try t.expect(o.kda_window and !o.dsa_select);
}

test "glm5_next pair: defaults match the measured pipeline with set+select+last+index" {
    const device = @import("../../../mlx/device.zig");
    const saved = device.device_override;
    defer device.device_override = saved;
    device.device_override = .{ .nax = true, .os = .{ 27, 0 } };
    const t = std.testing;
    const defaults = Options.read();
    try defaults.validate();
    const pipeline = Options{
        .submit = 1,
        .kda_sum16 = true,
        .kda_tail = true,
        .mtp_depth = 3,
        .copy_enabled = true,
        .prefetch_mb = 24,
        .decode = .{ .router1 = true, .route1 = true, .combine1 = true },
        .exact_rows = true,
        .fp8_tiles = true,
        .join_attn = true,
        .join_proj = true,
        .dsa_rows = true,
        .dsa_tail = true,
        .dsa_top2 = true,
        .sparse_rows = true,
        .kda_rows = true,
        .expert_rows = true,
        .router_rows = true,
        .draft_ahead = true,
        .draft4 = true,
        .bf16 = true,
        .index_split = true,
        .overlap = true,
        .fuse_combine = true,
        .direct = true,
        .split_banks = true,
        .mhc_fuse = true,
        .tiled = true,
        .no_drain = true,
        .checkpoint_order = true,
    };
    var expected = pipeline;
    expected.set = true;
    expected.keep_pool = true;
    expected.last_rows = true;
    expected.includeSet(true);
    try t.expectEqualDeep(expected, defaults);
    try t.expectEqualStrings("set+select+last+index", Rotation.fixedName(defaults));
    try t.expectEqual(0x7f9f0000, defaults.promptWire());
    try t.expect(Options.schedule().keep_lift and Options.schedule().pipelined(35));
    const set = env.override(.GLM5_TP_SET, "1");
    defer set.restore();
    try t.expectEqualDeep(defaults, Options.read());
    const off = env.override(.GLM5_TP_SET, "0");
    defer off.restore();
    try t.expectEqualDeep(pipeline, Options.read());
    try t.expectEqualStrings("custom", Rotation.fixedName(Options.read()));
    try t.expect(!Options.schedule().keep_lift);
    const last = env.override(.GLM5_TP_LAST_ROWS, "1");
    defer last.restore();
    var with_last = pipeline;
    with_last.last_rows = true;
    try t.expectEqualDeep(with_last, Options.read());
}

test "glm5_next pair: each zero overrides the prompt set independently" {
    const flags = .{ .GLM5_TP_DOWN_2X2, .GLM5_TP_KDA_SINGLE, .GLM5_TP_KEEP_POOL, .GLM5_TP_ROUTE_FUSE, .GLM5_TP_WIDE_GROUPS, .GLM5_TP_KEEP_LIFT, .GLM5_TP_LAST_ROWS, .GLM5_TP_DSA_SELECT };
    const fields = .{ "down_2x2", "kda_single", "keep_pool", "route_fuse", "wide_groups", "keep_lift", "last_rows", "dsa_select" };
    for ([_]?[*:0]const u8{ null, "1" }) |value| {
        const set = env.override(.GLM5_TP_SET, value);
        defer set.restore();
        const base = Options.read();
        inline for (flags, fields) |flag, field| {
            const zero = env.override(flag, "0");
            defer zero.restore();
            var want = base;
            try std.testing.expect(@field(want, field));
            @field(want, field) = false;
            try std.testing.expectEqualDeep(want, Options.read());
            try std.testing.expectEqual(want.keep_lift, Options.schedule().keep_lift);
        }
    }
}

test "glm5_next pair: rotation controls stay off between default prompts" {
    const t = std.testing;
    const defaults = Options.read();
    var control = defaults;
    Rotation.off(&control);
    const list = env.override(.GLM5_TP_ROTATE, "off,set+select+last+index,off2");
    defer list.restore();
    var r = try Rotation.read();
    var o = Options.read();
    for ([_]u32{ 4096, 8192, 16384 }) |rows| {
        try t.expectEqual(.off, r.start(0, rows, &o).?);
        try t.expectEqualDeep(control, o);
        try t.expectEqual(.set, r.start(0, rows, &o).?);
        try t.expectEqualDeep(defaults.gated(0, rows), o);
        try t.expectEqual(.off2, r.start(0, rows, &o).?);
        try t.expectEqualDeep(control, o);
    }
}

test "glm5_next pair: index split rotation only gathers on the requested chunks" {
    const t = std.testing;
    const defaults = Options.read();
    const disabled = env.override(.GLM5_TP_INDEX_SPLIT, "0");
    defer disabled.restore();
    const baseline = Options.read();
    try t.expectEqualStrings("set+select+last", Rotation.fixedName(baseline));
    const base = "set+select+last";
    const list = env.override(.GLM5_TP_ROTATE, base ++ "," ++ base ++ "+index");
    defer list.restore();
    var rotation = try Rotation.read();
    var o = Options.read();
    const bit = 1 << 30;
    try t.expect(o.promptWire() & bit != 0);
    for (0..4) |i| {
        const pos: u32 = @intCast(65536 + 16384 * i);
        try t.expectEqual(.set, rotation.start(pos, 16384, &o));
        try t.expectEqualStrings(if (i % 2 == 0) "+select+last" else "+select+last+index", rotation.suffix);
        try t.expectEqualDeep((if (i % 2 == 0) baseline else defaults).gated(pos, 16384), o);
        try t.expectEqual(i % 2 == 1, o.promptWire() & bit != 0);
    }
}

test "glm5_next pair: hello distinguishes index split, last rows, selection and set in combination" {
    var seen: std.StaticBitSet(32) = .empty;
    for (0..16) |flags| {
        const o = Options{
            .last_rows = flags & 1 != 0,
            .dsa_select = flags & 2 != 0,
            .set = flags & 4 != 0,
            .index_split = flags & 8 != 0,
        };
        const bits: usize = @intCast(o.promptWire() >> 27);
        try std.testing.expect(bits < 32 and !seen.isSet(bits));
        seen.set(bits);
    }
}

test "glm5_next pair: early submission is restricted to one through sixteen rows" {
    const t = std.testing;
    const mark = env.override(.GLM5_TP_SUBMIT, "4");
    defer mark.restore();
    try t.expectEqual(4, Options.read().submit);
    for ([_]u8{ 0, 1, 2, 4, 8 }) |n| {
        const opts = Options{ .submit = n };
        for ([_]u32{ 1, 2, 16 }) |rows| try t.expectEqual(n, opts.earlySubmit(rows) orelse 0);
        for ([_]u32{ 0, 17, 2048 }) |rows| try t.expectEqual(null, opts.earlySubmit(rows));
    }
}

test "glm5_next pair: KDA read length is local to the rank" {
    const invalid = env.override(.GLM5_TP_PREFETCH_MB, "-1");
    defer invalid.restore();
    try std.testing.expectEqual(0, Options.read().prefetch_mb);
    const off = env.override(.GLM5_TP_PREFETCH_MB, "0");
    defer off.restore();
    const base = Options.read();
    const on = env.override(.GLM5_TP_PREFETCH_MB, "24");
    defer on.restore();
    const opts = Options.read();
    try std.testing.expectEqual(0, base.prefetch_mb);
    try std.testing.expectEqual(24, opts.prefetch_mb);
    try std.testing.expectEqual(base.wire(), opts.wire());
}

test "glm5_next pair: one-row MoE switches are independent and leave the wire unchanged" {
    const t = std.testing;
    for (0..8) |bits| {
        const a = env.override(.GLM5_TP_ROUTER1, if (bits & 1 != 0) "1" else "0");
        defer a.restore();
        const b = env.override(.GLM5_TP_ROUTE1, if (bits & 2 != 0) "1" else "0");
        defer b.restore();
        const c = env.override(.GLM5_TP_COMBINE1, if (bits & 4 != 0) "1" else "0");
        defer c.restore();
        const opts = Options.read();
        try t.expectEqual(bits & 1 != 0, opts.decode.router1);
        try t.expectEqual(bits & 2 != 0, opts.decode.route1);
        try t.expectEqual(bits & 4 != 0, opts.decode.combine1);
        var base = opts;
        base.decode = .{};
        try t.expectEqual(base.wire(), opts.wire());
        try t.expectEqual(opts.decode, opts.oneRow(1, 4096, 288, 8));
        try t.expectEqual(opts.decode, opts.oneRow(1, 128, 3, 2));
        try t.expectEqual((Options{}).decode, opts.oneRow(2, 4096, 288, 8));
        try t.expectEqual((Options{}).decode, opts.oneRow(1, 4096, 288, 9));
    }
}

test "glm5_next pair: lossy choices are independent of mesh flags and limited to wide prompt spans" {
    const t = std.testing;
    const device = @import("../../../mlx/device.zig");
    const saved = device.device_override;
    defer device.device_override = saved;
    device.device_override = .{ .nax = true, .os = .{ 27, 0 } };
    const direct = env.override(.GLM5_TP_FP8_DIRECT, "0");
    defer direct.restore();
    const off = Options.read();
    try t.expectEqual(Lossy{}, off.lossy);
    const p = env.override(.GLM5_TP_DSA_ONE_P, "1");
    defer p.restore();
    try t.expectEqual(off.wire() | 128, Options.read().wire());
    const i = env.override(.GLM5_TP_KDA_INT8, "1");
    defer i.restore();
    const both = Options.read();
    try t.expectEqual(off.wire() | 384, both.wire());
    for ([_]u32{ 1, 16, 17, 8192 }) |rows| {
        try t.expectEqual(Lossy{}, both.lossy.span(false, rows));
        try t.expectEqual(Lossy{ .one_p = rows > 16, .int8 = rows > 16 }, both.lossy.span(true, rows));
    }
    const no_p = env.override(.GLM5_TP_DSA_ONE_P, "0");
    defer no_p.restore();
    try t.expectEqual(off.wire() | 256, Options.read().wire());
    device.device_override = .{};
    try t.expectEqual(off.wire(), Options.read().wire());
}

test "glm5_next pair: KDA tail is local to the rank and on by default" {
    const t = std.testing;
    const unset = env.override(.GLM5_TP_KDA_TAIL, null);
    defer unset.restore();
    const base = Options.read();
    try t.expect(base.kda_tail);
    const off = env.override(.GLM5_TP_KDA_TAIL, "0");
    defer off.restore();
    try t.expect(!Options.read().kda_tail);
    try t.expectEqual(base.wire(), Options.read().wire());
    const on = env.override(.GLM5_TP_KDA_TAIL, "1");
    defer on.restore();
    var opts = Options.read();
    try opts.applyPlan("{\"glm_submit\":1,\"glm_sum16\":true}");
    try t.expect(opts.kda_tail);
}

test "glm5_next pair: exact BF16 rows need their own hello bit on both ranks" {
    const t = std.testing;
    const off = env.override(.GLM5_TP_EXACT_ROWS, "0");
    defer off.restore();
    const base = Options.read().wire();
    try t.expectEqual(0, base & 4096);
    const on = env.override(.GLM5_TP_EXACT_ROWS, null);
    defer on.restore();
    var worker = Options.read();
    try t.expectEqual(base | 4096, worker.wire());
    try worker.applyPlan("{\"glm_submit\":1,\"glm_sum16\":true}");
    try t.expect(worker.exact_rows);
}

test "glm5_next pair: one expert sum across all verify rows still splits long prompts" {
    const split: Options = .{ .overlap = true };
    const whole: Options = .{ .overlap = true, .expert_rows = true };
    for (2..17) |width| {
        try std.testing.expectEqual(0, whole.verifyCut(@intCast(width)));
        try std.testing.expectEqual(@as(c_int, @intCast(if (width < 8) 0 else width / 2)), split.verifyCut(@intCast(width)));
    }
    try std.testing.expectEqual(1024, whole.split(2048));
}

test "glm5_next pair: warm only reachable widths without copies and keep width one last" {
    for (1..4) |depth| {
        const opts = Options{ .mtp_depth = @intCast(depth), .router_rows = true };
        try std.testing.expect(opts.needsWarmup());
        var seen: [4]bool = @splat(false);
        for (Options.warm_rows) |width| {
            if (!Options.warmWidth(width, opts.mtp_depth, false)) continue;
            try std.testing.expect(width <= depth + 1 and !seen[0]);
            seen[width - 1] = true;
        }
        try std.testing.expect(std.mem.allEqual(bool, seen[0 .. depth + 1], true));
    }
    try std.testing.expect(!(Options{ .mtp_depth = 3 }).needsWarmup());
    try std.testing.expect(!(Options{ .draft4 = true }).needsWarmup());
}

test "glm5_next pair: either joined switch alone warms live rounds" {
    try std.testing.expect((Options{ .mtp_depth = 2, .join_attn = true }).needsWarmup());
    try std.testing.expect((Options{ .mtp_depth = 2, .join_proj = true }).needsWarmup());
}

test "glm5_next pair: warm joined values before crossing into sparse selection" {
    const prefix = (Options{ .join_attn = true }).warmPrefix();
    try std.testing.expect(prefix > 1024 and prefix + Options.warm_rows[0] <= 2048);
    try std.testing.expect(prefix + 2 + Options.warm_rows[2] >= 2052);
    try std.testing.expectEqual(2048, (Options{}).warmPrefix());
}

test "glm5_next pair: sparse rows warm every reachable width wholly past the last dense query" {
    const depth = env.override(.GLM5_TP_MTP, "1");
    defer depth.restore();
    const sparse = env.override(.GLM5_TP_SPARSE_ROWS, "1");
    defer sparse.restore();
    for ([_]bool{ false, true }) |join| {
        const joined = env.override(.GLM5_TP_JOIN_ATTN, if (join) "1" else "0");
        defer joined.restore();
        const opts = Options.read();
        try std.testing.expect(opts.needsWarmup());
        try std.testing.expect(opts.warmPrefix() >= 2051);
    }
}
