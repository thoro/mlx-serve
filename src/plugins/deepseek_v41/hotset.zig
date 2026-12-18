//! Lossy expert routing for wide tensor-parallel verification only.
const std = @import("std");
const env = @import("../../env.zig");
const mlx = @import("../../mlx/ffi.zig");
const v41 = @import("deepseek_v41.zig");

const source = @import("../../mlx/kernels.zig").source;
const A = mlx.mlx_array;
const Kernel = mlx.mlx_fast_metal_kernel;

pub const header = source("plugins/deepseek_v41/kernels/hotset_header.metal");
pub const vote = source("plugins/deepseek_v41/kernels/hotset_vote.metal");
pub const rank = source("plugins/deepseek_v41/kernels/hotset_rank.metal");
pub const select = source("plugins/deepseek_v41/kernels/hotset_select.metal");

pub const Kernels = struct {
    ballot: Kernel,
    tally: Kernel,
    choose: Kernel,

    pub fn init() !Kernels {
        const ballot = try v41.buildKernel("dsv41_hotset_vote", &.{ "logits", "bias" }, &.{"candidates"}, vote, header);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(ballot);
        const tally = try v41.buildKernel("dsv41_hotset_rank", &.{ "candidates", "params" }, &.{"votes"}, rank, "");
        errdefer _ = mlx.mlx_fast_metal_kernel_free(tally);
        const choose = try v41.buildKernel("dsv41_hotset_select", &.{ "logits", "bias", "candidates", "votes", "scal" }, &.{ "idx", "wts" }, select, header);
        return .{ .ballot = ballot, .tally = tally, .choose = choose };
    }

    pub fn deinit(k: Kernels) void {
        inline for (.{ k.ballot, k.tally, k.choose }) |kernel| _ = mlx.mlx_fast_metal_kernel_free(kernel);
    }

    pub const Output = struct { idx: A, wts: A, votes: A };

    pub fn route(k: Kernels, sc: *v41.Scope, logits: A, bias: A, rows: c_int, experts: c_int, u: u16, scale: f32) !Output {
        if (!mlx.streamIsGpu(sc.s) or experts < 16 or experts > 384 or u < 6 or u > experts) return error.Dsv41LossyHotsetUnsupported;
        const row: @import("prompt/attn_core.zig").Launch = .{ .grid = .{ 32, rows, 1 }, .tg = .{ 32, 1, 1 } };
        var candidates: [1]A = undefined;
        try v41.runKernelAt(sc, k.ballot, &.{ logits, bias }, &.{.{ .shape = &.{ rows, 16 }, .dt = .uint32 }}, row, &.{}, &.{}, &candidates);
        var votes: [1]A = undefined;
        const params = try sc.ints(&.{ experts, u }, &.{2});
        try v41.runKernelAt(sc, k.tally, &.{ candidates[0], params }, &.{.{ .shape = &.{experts}, .dt = .uint32 }}, .{ .grid = .{ 128, 1, 1 }, .tg = .{ 128, 1, 1 } }, &.{}, &.{}, &votes);
        var picked: [2]A = undefined;
        const scal = try sc.keep(mlx.mlx_array_new_data(&[_]f32{scale}, &.{1}, 1, .float32));
        try v41.runKernelAt(sc, k.choose, &.{ logits, bias, candidates[0], votes[0], scal }, &.{
            .{ .shape = &.{ rows, 6 }, .dt = .uint32 },
            .{ .shape = &.{ rows, 6 }, .dt = .float32 },
        }, row, &.{}, &.{}, &picked);
        return .{ .idx = picked[0], .wts = picked[1], .votes = votes[0] };
    }
};

pub fn wanted() !u16 {
    return parse(env.span(.MLX_SERVE_DSV41_LOSSY_HOTSET));
}

fn parse(value: ?[]const u8) !u16 {
    const s = value orelse return 0;
    for (s) |c| if (!std.ascii.isDigit(c)) return error.Dsv41LossyHotsetInvalid;
    const u = std.fmt.parseInt(u16, s, 10) catch return error.Dsv41LossyHotsetInvalid;
    if (!valid(u)) return error.Dsv41LossyHotsetInvalid;
    return u;
}

pub fn valid(u: u16) bool {
    return u == 0 or (u >= 6 and u <= 384);
}

pub fn eligible(u: u16, verify: bool, slots: usize, rows: usize) bool {
    return u != 0 and verify and slots >= 2 and rows >= 48;
}

pub fn identity(id: u64, u: u16) u64 {
    if (u == 0) return id;
    return std.hash.Wyhash.hash(id ^ 0x686f74736574, std.mem.asBytes(&u));
}

pub fn checkVotes(stacked: []const u32, ranks: usize) !void {
    const n = @divExact(stacked.len, ranks);
    for (1..ranks) |i| if (!std.mem.eql(u32, stacked[0..n], stacked[i * n ..][0..n])) return error.DistPeerDiverged;
}

test "dsv41 lossy hotset requires explicit U, a verify, 48 rows and company" {
    const t = std.testing;
    try t.expectEqual(@as(u16, 0), try parse(null));
    try t.expectEqual(@as(u16, 0), try parse("0"));
    for ([_][]const u8{ "", "-1", "5", "1", "385", "6.0", "on", "6_0", "65536" }) |bad| {
        try t.expectError(error.Dsv41LossyHotsetInvalid, parse(bad));
    }
    for ([_][]const u8{ "6", "8", "61", "80", "96", "128", "384" }) |s| {
        const u = try parse(s);
        try t.expectEqual(try std.fmt.parseInt(u16, s, 10), u);
        try t.expect(eligible(u, true, 2, 48));
        try t.expect(!eligible(u, true, 16, 47));
        try t.expect(!eligible(u, true, 1, 64));
        try t.expect(!eligible(u, false, 16, 64));
    }
    try t.expect(!eligible(0, true, 16, 64));
}

test "dsv41 lossy hotset catches two experts' votes swapped on one rank even within U" {
    var pair = [_]u32{ 81, 13, 0, 0, 81, 13, 0, 0 };
    try checkVotes(&pair, 2);
    std.mem.swap(u32, &pair[4], &pair[5]);
    try std.testing.expectError(error.DistPeerDiverged, checkVotes(&pair, 2));
}

// Ties, bias-only selection and replacements below the first sixteen.
test "dsv41 lossy hotset fills from all U and normalizes unbiased scores" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const t = std.testing;
    var sc = v41.Scope.init(t.allocator, mlx.gpuStream());
    defer sc.deinit();
    const kernels = try Kernels.init();
    defer kernels.deinit();
    var bias: [384]f32 = @splat(0);
    for (bias[360..]) |*b| b.* = 1;
    bias[383] = 3;
    const b = try sc.keep(mlx.mlx_array_new_data(&bias, &.{ 1, 384 }, 2, .float32));
    const logits = try sc.zeros(&.{ 48, 384 }, .float32);
    const out = try kernels.route(&sc, logits, b, 48, 384, 6, 1.5);
    try v41.evalAll(&.{ out.idx, out.wts, out.votes });
    const ids = mlx.mlx_array_data_uint32(out.idx).?;
    const wts = mlx.mlx_array_data_float32(out.wts).?;
    const votes = mlx.mlx_array_data_uint32(out.votes).?;
    try t.expectEqual(@as(u32, 683 * 48), votes[383] >> 1);
    try t.expectEqual(votes[383], votes[360]);
    try t.expectEqual(@as(u32, 0), votes[361]);
    for (0..48) |r| {
        try t.expectEqualSlices(u32, &.{ 383, 360, 0, 1, 2, 3 }, ids[r * 6 ..][0..6]);
        for (wts[r * 6 ..][0..6]) |weight| try t.expectApproxEqAbs(@as(f32, 0.25), weight, 1e-6);
    }
}
