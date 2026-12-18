//! Settings that must agree before the first tensor step, and timings for a single GLM prompt chunk.
const std = @import("std");
const env = @import("../../../env.zig");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const fp = @import("../../quant/fp8_dynamic.zig");
const log = @import("../../util/log.zig");
const Stopwatch = @import("../../util/io_util.zig").Stopwatch;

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
    profile: bool = false,
    direct: bool = false,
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

    pub fn read() Options {
        return .{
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
            .overlap = env.notOff(.GLM5_TP_OVERLAP),
            .profile = env.on(.GLM5_TP_PROFILE),
            .direct = env.notOff(.GLM5_TP_FP8_DIRECT) and fp.directAvailable(),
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
        };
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
        if (o.direct) return .direct;
        if (!o.half) return .baseline;
        return if (o.reuse) .reuse else .half;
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
    const diag = env.override(.MLX_SERVE_DIAG, "glm5-tp-profile");
    defer diag.restore();
    const bf16 = env.override(.GLM5_TP_BF16, "1");
    defer bf16.restore();
    const overlap = env.override(.GLM5_TP_OVERLAP, "1");
    defer overlap.restore();
    const opts = Options.read();
    try t.expectEqual(7, opts.wire() & 7);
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
