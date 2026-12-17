//! Settings that must agree before the first tensor step, and timings for a single GLM prompt chunk.
const std = @import("std");
const env = @import("../../../env.zig");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const fp = @import("../../quant/fp8_dynamic.zig");
const log = @import("../../util/log.zig");
const Stopwatch = @import("../../util/io_util.zig").Stopwatch;

pub const Rotation = @import("pair_rotation.zig");

pub const RowSplit = enum(u2) {
    off,
    order,
    exchange,
    split,

    pub fn read() !RowSplit {
        const raw = env.span(.GLM5_TP_ROW_SPLIT) orelse return .off;
        if (raw.len == 0 or std.mem.eql(u8, raw, "0") or std.mem.eql(u8, raw, "off")) return .off;
        if (std.mem.eql(u8, raw, "1")) return .split;
        if (std.mem.eql(u8, raw, "order")) return .order;
        if (std.mem.eql(u8, raw, "exchange")) return .exchange;
        return error.GlmRowSplit;
    }

    pub fn label(mode: RowSplit) []const u8 {
        return if (mode == .split) "1" else @tagName(mode);
    }
};

pub const Hold = enum(u2) {
    off,
    attention,
    all,

    fn read() !Hold {
        const raw = env.span(.GLM5_TP_HOLD) orelse return .off;
        if (raw.len == 0 or std.mem.eql(u8, raw, "0") or std.mem.eql(u8, raw, "off")) return .off;
        if (std.mem.eql(u8, raw, "1")) return .attention;
        if (std.mem.eql(u8, raw, "all")) return .all;
        return error.GlmHold;
    }
};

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

pub const Options = struct {
    bf16: bool = false,
    overlap: bool = false,
    no_drain: bool = false,
    checkpoint_order: bool = false,
    dsa_select: bool = false,
    set: bool = false,
    kda_single: bool = false,
    kda_window: bool = false,
    down_2x2: bool = false,
    keep_pool: bool = false,
    route_fuse: bool = false,
    wide_groups: bool = false,
    keep_lift: bool = false,
    last_rows: bool = false,
    hold: Hold = .off,
    row_split: RowSplit = .off,
    min_span: u32 = 2048,
    profile: bool = false,
    direct: bool = false,
    split_banks: bool = false,
    tiled: bool = false,
    mhc_fuse: bool = false,
    mhc_one: bool = false,
    half: bool = false,
    reuse: bool = false,
    fuse_combine: bool = false,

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
        if (Rotation.raw().len == 0) {
            if (!o.set) return o;
            var opts = o;
            opts.includeSet(true);
            return opts;
        }
        const rotation = Rotation.read() catch return o; // Invalid settings fail validation before load.
        var opts = o;
        rotation.prepare(&opts);
        return opts;
    }

    fn baseSchedule() Options {
        return .{
            .set = env.on(.GLM5_TP_SET),
            .overlap = env.on(.GLM5_TP_OVERLAP),
            .no_drain = env.on(.GLM5_TP_NO_DRAIN),
            .keep_lift = env.on(.GLM5_TP_KEEP_LIFT),
            .profile = env.on(.GLM5_TP_PROFILE),
        };
    }

    pub fn pipelined(o: Options, rows: u64) bool {
        return rows > 16 and o.no_drain and o.overlap and !o.profile;
    }

    pub fn read() Options {
        const sched = baseSchedule();
        return (Options{
            .bf16 = env.on(.GLM5_TP_BF16),
            .overlap = sched.overlap,
            .no_drain = sched.no_drain,
            .checkpoint_order = env.on(.GLM5_TP_CKPT_ORDER),
            .set = sched.set,
            .dsa_select = env.on(.GLM5_TP_DSA_SELECT),
            .kda_single = env.on(.GLM5_TP_KDA_SINGLE),
            .kda_window = env.on(.GLM5_TP_KDA_WINDOW),
            .down_2x2 = env.on(.GLM5_TP_DOWN_2X2),
            .keep_pool = sched.set or env.on(.GLM5_TP_KEEP_POOL),
            .route_fuse = env.on(.GLM5_TP_ROUTE_FUSE),
            .wide_groups = env.on(.GLM5_TP_WIDE_GROUPS),
            .keep_lift = sched.keep_lift,
            .last_rows = env.on(.GLM5_TP_LAST_ROWS),
            .hold = Hold.read() catch .off,
            .row_split = RowSplit.read() catch .off,
            .profile = sched.profile,
            .direct = env.on(.GLM5_TP_FP8_DIRECT) and fp.directAvailable(),
            .split_banks = env.on(.GLM5_TP_SPLIT_BANKS),
            .tiled = env.on(.GLM5_TP_TILED),
            .mhc_fuse = env.on(.GLM5_TP_MHC_FUSE),
            .mhc_one = env.on(.GLM5_TP_MHC_ONE),
            .half = env.on(.GLM5_TP_HALF),
            .reuse = env.on(.GLM5_TP_REUSE),
            .fuse_combine = env.on(.GLM5_TP_COMBINE),
        }).forRotation();
    }

    pub fn validate(o: Options) !void {
        _ = try Rotation.read();
        _ = try RowSplit.read();
        _ = try Hold.read();
        if (o.tiled and !(o.direct and o.split_banks)) return error.GlmTiledNeedsDirectSplit;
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
        return @as(i32, @intFromBool(o.bf16)) + 2 * @as(i32, @intFromBool(o.overlap)) + 4 * @as(i32, @intFromBool(o.profile)) +
            8 * @as(i32, @intFromBool(o.direct)) + 16 * @as(i32, @intFromBool(o.tiled)) + 32 * @as(i32, @intFromBool(o.no_drain)) +
            64 * @as(i32, @intFromBool(o.checkpoint_order)) +
            256 * @as(i32, @intFromBool(o.down_2x2)) + 512 * @as(i32, @intFromBool(o.kda_single)) +
            1024 * @as(i32, @intFromBool(o.kda_window)) + 2048 * @as(i32, @intFromBool(o.mhc_one)) +
            4096 * @as(i32, @intFromBool(o.keep_pool)) + 8192 * @as(i32, @intFromBool(o.route_fuse)) +
            16384 * @as(i32, @intFromBool(o.wide_groups)) + 32768 * @as(i32, @intFromBool(o.keep_lift)) +
            65536 * @as(i32, @intFromBool(o.last_rows)) + 131072 * @as(i32, @backingInt(o.row_split)) +
            524288 * @as(i32, @intFromBool(o.dsa_select)) + 1048576 * @as(i32, @intFromBool(o.set)) +
            2097152 * @as(i32, @backingInt(o.hold));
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

    pub fn rowMode(o: Options, rows: u32, prompt: ?@import("../../../abi/plugin.zig").Logits) RowSplit {
        if (prompt == null or prompt == .all_rows or !o.pipelined(rows) or o.split(rows) < @max(34, o.min_span)) return .off;
        return o.row_split;
    }

    pub fn narrow(o: Options, rows: u32) bool {
        return o.bf16 and rows > 1;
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
    const diag = env.override(.MLX_SERVE_DIAG, "glm5-tp-profile");
    defer diag.restore();
    const bf16 = env.override(.GLM5_TP_BF16, "1");
    defer bf16.restore();
    const overlap = env.override(.GLM5_TP_OVERLAP, "1");
    defer overlap.restore();
    const opts = Options.read();
    try t.expectEqual(7, opts.wire());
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
    const base = Options.read();
    const tile = env.override(.GLM5_TP_TILED, "1");
    defer tile.restore();
    const opts = Options.read();
    try opts.validate();
    try t.expectEqual(base.wire() | 16, opts.wire());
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
    try std.testing.expectEqual(base.wire() | 32, opts.wire());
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
    try std.testing.expectEqual(base.wire() | 64, opts.wire());
}

test "glm5_next pair: prompt kernel choices are independent and down needs tiled direct" {
    const t = std.testing;
    const base = Options{ .direct = true, .split_banks = true, .tiled = true };
    var opts = base;
    opts.down_2x2 = true;
    try t.expectEqual(base.wire() | 256, opts.wire());
    try t.expect(!base.pairedDown(.split));
    try t.expect(!opts.pairedDown(opts.gemm(16, true)));
    try t.expect(!opts.pairedDown(opts.gemm(17, false)));
    try t.expect(opts.pairedDown(opts.gemm(17, true)));
    opts.tiled = false;
    try t.expect(!opts.pairedDown(opts.gemm(4096, true)));
}

test "glm5_next pair: KDA window and one-launch mHC are opt-in and independent" {
    const t = std.testing;
    const base = (Options{}).wire();
    const kda = env.override(.GLM5_TP_KDA_WINDOW, "1");
    defer kda.restore();
    try t.expectEqual(base | 1024, Options.read().wire());
    const mhc = env.override(.GLM5_TP_MHC_ONE, "1");
    defer mhc.restore();
    try t.expectEqual(base | 1024 | 2048, Options.read().wire());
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
    const flags = .{ .GLM5_TP_DOWN_2X2, .GLM5_TP_KDA_SINGLE, .GLM5_TP_KDA_WINDOW, .GLM5_TP_MHC_ONE, .GLM5_TP_KEEP_POOL, .GLM5_TP_ROUTE_FUSE, .GLM5_TP_WIDE_GROUPS, .GLM5_TP_KEEP_LIFT, .GLM5_TP_LAST_ROWS };
    inline for (flags, 0..) |flag, i| {
        const off = env.override(flag, "0");
        defer off.restore();
        const base = Options.read().wire();
        const on = env.override(flag, "1");
        defer on.restore();
        try std.testing.expectEqual(@as(i32, 256) << i, base ^ Options.read().wire());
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
    const base = (Options{}).wire();
    const list = "off,route,mhc,groups,single,window,down,lift,all,off2,set+select,last,order,exchange,split,both";
    const rotate = env.override(.GLM5_TP_ROTATE, list ++ "," ++ list ++ "," ++ list ++ "," ++ list);
    defer rotate.restore();
    const union_bits = 8192 | 2048 | 16384 | 512 | 1024 | 256 | 32768;
    const set_bits = 8192 | 16384 | 256 | 32768 | 524288;
    const last = 65536;
    const order = 131072;
    const split = 3 * order;
    try t.expectEqual(base | union_bits | set_bits | last | split, Options.read().wire());
    try t.expect(Options.schedule().keep_lift);
    var opts = Options{ .overlap = true, .checkpoint_order = true, .keep_pool = true, .mhc_fuse = true };
    const fixed = opts.wire();
    var a = try Rotation.read();
    var b = try Rotation.read();
    try t.expectEqual(64, a.len);
    for (0..5) |_| {
        for ([_]i32{ 0, 8192, 2048, 16384, 512, 1024, 256, 32768, union_bits, 0, set_bits, last, order, 2 * order, split, last | split }, std.enums.values(Rotation.Arm)) |bits, arm| {
            for ([_]*Rotation{ &a, &b }) |r| {
                try t.expectEqual(.off, r.start(0, 2049, &opts).?);
                try t.expectEqual(fixed, opts.wire());
                try t.expectEqual(arm, r.start(0, 16384, &opts).?);
                try t.expectEqual(fixed | bits, opts.wire());
                try t.expect(r.start(18433, 1, &opts) == null);
                try t.expectEqual(fixed | bits, opts.wire());
                try t.expect(opts.mhc_fuse);
            }
        }
    }
}

test "glm5_next pair: rotation rejects unknown arms and profiling, empty preserves fixed options" {
    const t = std.testing;
    for ([_][:0]const u8{ "pool", "kda160", "off,", "route,,down", "other", "+select", "set+select+select", "off+bad", "last+hold", "set+hold", "off+select+last", "off+hold", "order+hold+hold", "set+holdall" }) |invalid| {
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

test "glm5_next pair: split arms wrap without leaking switches into all or controls" {
    const t = std.testing;
    const list = env.override(.GLM5_TP_ROTATE, "off,last,order,exchange,split,both,off2,all");
    defer list.restore();
    var r = try Rotation.read();
    var o = Options{ .overlap = true, .no_drain = true };
    for ([_]RowSplit{ .off, .off, .order, .exchange, .split, .split, .off, .off, .off }, 0..) |mode, i| {
        _ = r.start(0, 4096, &o);
        try t.expectEqual(i == 1 or i == 5, o.last_rows);
        try t.expectEqual(mode, o.rowMode(4096, .last_row));
        try t.expectEqual(mode, o.rowMode(4097, .none));
        try t.expectEqual(.off, o.rowMode(4095, .last_row));
        try t.expectEqual(.off, o.rowMode(4096, .all_rows));
        try t.expectEqual(.off, o.rowMode(4096, null));
        o.profile = true;
        try t.expectEqual(.off, o.rowMode(4096, .last_row));
        o.profile = false;
    }
    const invalid = env.override(.GLM5_TP_ROW_SPLIT, "typo");
    defer invalid.restore();
    try t.expectError(error.GlmRowSplit, o.validate());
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
    const entry = "exchange+holdall,";
    var names: [entry.len * 512 - 1:0]u8 = undefined;
    for (0..511) |i| names[i * entry.len ..][0..entry.len].* = entry.*;
    names[511 * entry.len ..].* = "exchange+holdall".*;
    try std.testing.expectEqual(names.len, Rotation.max_bytes);
    const rotate = env.override(.GLM5_TP_ROTATE, &names);
    defer rotate.restore();
    const r = try Rotation.read();
    try std.testing.expectEqual(512, r.len);
    try std.testing.expect(r.uses(.exchange) and !r.uses(.window));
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

test "glm5_next pair: hello distinguishes last rows, row split, selection, set and hold in combination" {
    var seen: std.StaticBitSet(96) = .empty;
    for (std.enums.values(RowSplit)) |mode| {
        for (0..24) |flags| {
            const o = Options{
                .row_split = mode,
                .last_rows = flags & 1 != 0,
                .dsa_select = flags & 2 != 0,
                .set = flags & 4 != 0,
                .hold = @fromBackingInt(@intCast(flags / 8)),
            };
            const bits: usize = @intCast(o.wire() >> 16);
            try std.testing.expect(bits < 96 and !seen.isSet(bits));
            seen.set(bits);
        }
    }
}

test "glm5_next pair: selected split chunks alternate with gated chunks without leaking options" {
    const t = std.testing;
    const list = env.override(.GLM5_TP_ROTATE, "both+select,set,exchange+select,off2");
    defer list.restore();
    var r = try Rotation.read();
    var o = Options{ .overlap = true, .no_drain = true };
    r.prepare(&o);
    try t.expect(o.last_rows and o.row_split == .split and o.dsa_select and !o.mhc_one);
    try t.expectEqual(.both, r.start(0, 16384, &o).?);
    try t.expect(o.dsa_select and !o.mhc_one);
    try t.expectEqual(.none, o.lastRows(16384, .none, true));
    try t.expectEqual(.split, o.rowMode(16384, .none));
    try t.expectEqual(.set, r.start(16384, 16384, &o).?);
    try t.expect(o.route_fuse and o.wide_groups and !o.mhc_one and !o.dsa_select and !o.keep_lift and !o.last_rows and o.row_split == .off);
    try t.expectEqual(.exchange, r.start(32768, 4096, &o).?);
    try t.expect(o.dsa_select and o.rowMode(4096, .last_row) == .exchange);
    try t.expectEqual(.off2, r.start(36864, 4096, &o).?);
    try t.expect(!o.dsa_select and o.row_split == .off);
}

test "glm5_next pair: hold and gated selection with last rows rotate independently" {
    const t = std.testing;
    const rotate = env.override(.GLM5_TP_ROTATE, "order+holdall,order+hold,exchange+hold,split+hold,both+hold,set+select+last,off2");
    defer rotate.restore();
    var r = try Rotation.read();
    var o = Options{ .overlap = true, .no_drain = true };
    r.prepare(&o);
    try t.expect(o.hold == .all and o.last_rows and o.dsa_select and o.row_split == .split);
    for ([_]u32{ 4096, 8192, 16384 }) |rows| {
        try t.expectEqual(.off, r.start(0, 2049, &o).?);
        try t.expectEqual(.off, o.hold);
        for ([_]RowSplit{ .order, .order, .exchange, .split, .split, .off, .off }, 0..) |mode, i| {
            _ = r.start(0, rows, &o);
            try t.expectEqual(mode, o.rowMode(rows, .last_row));
            const hold: Hold = if (i == 0) .all else if (i < 5) .attention else .off;
            try t.expectEqual(hold, o.hold);
            try t.expectEqual(@as(i32, @backingInt(hold)), o.wire() >> 21);
            try t.expectEqual(i == 4 or i == 5, o.last_rows);
            try t.expectEqual(i == 5, o.dsa_select);
            try t.expectEqual(i == 5, o.route_fuse and o.wide_groups and o.keep_lift and o.down_2x2);
            try t.expectEqual(i == 5 and rows <= 8192, o.kda_single);
        }
    }
    const invalid = env.override(.GLM5_TP_HOLD, "almost");
    defer invalid.restore();
    try t.expectError(error.GlmHold, Options.read().validate());
}
