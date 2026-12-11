//! A wide DSpark verify on a tensor rank against plain decode (`DSV41_WIDE_VERIFY`): 16 states verifying 1 + k rows
//! each (k = 1..3: 32 to 64 rows) give every row the logits k + 1 plain 16-state steps give it, bit for bit. It holds
//! only once every part of a batched call past 16 rows runs a 16-row step's arithmetic: the projections and head in
//! `rowSlices`, the MoE, the states' attention and Engram.

const std = @import("std");
const env = @import("../../../env.zig");
const mlx = @import("../../../mlx/ffi.zig");
const dsv41 = @import("../deepseek_v41.zig");
const fixture = @import("fixture.zig");

const A = mlx.mlx_array;
const N = 16;

test "dsv41 wide verify: 16 states verifying 1 + k rows give each row the logits of k + 1 plain 16-state steps, bit for bit, k = 1..3, a served round's mix and copies of up to a state's most rows (DSV41_WIDE_VERIFY)" {
    // Also under `dsv41-rows-kept` or `dsv41-wo-a-rb2` alone: the load then builds that rows twin, and this is its bar
    // in the model.
    if (env.get(.DSV41_WIDE_VERIFY) == null and env.get(.DSV41_ROWS_KEPT) == null and env.get(.DSV41_WO_A_RB2) == null) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    // Rank 1 of a pair, alone: no rank 0 runs, so each sum is its own part (rank 0 would hand rounds over). Each call
    // starts the rank's program again (`Group.begin`), so the group holds two calls' parts at most.
    fixture.Group.join(2);
    defer fixture.Group.leave();
    const fx = try fixture.Fixture.initPairRank(gpa, .{ .rank = 1, .size = 2 }, 16, vocab);
    defer fx.deinit();
    // A served round: each slot 0 to 3 drafts, 52 rows. Then copies up to a state's most rows beside it, 64 rows.
    const mix = [N]usize{ 3, 3, 2, 3, 0, 3, 1, 3, 3, 2, 3, 0, 3, 3, 1, 3 };
    const copies = [N]usize{ dsv41.dec_state_rows - 1, 3, 4, 0, dsv41.dec_state_rows - 1, 3, 1, 3, dsv41.dec_state_rows - 1, 2, 3, 0, 3, dsv41.dec_state_rows - 1, 1, 3 };
    comptime std.debug.assert(N + sum(copies) <= dsv41.dec_rows);
    var cases: [5]Diff = undefined;
    for (cases[0..3], 1..) |*c, k| {
        const ks: [N]usize = @splat(k);
        c.* = try differing(gpa, fx.m, &ks);
    }
    cases[3] = try differing(gpa, fx.m, &mix);
    cases[4] = try differing(gpa, fx.m, &copies);
    std.debug.print("\n[wide-verify] {f}; {f}; {f}; mix {f}; copies {f}\n", .{ cases[0], cases[1], cases[2], cases[3], cases[4] });
    for (cases) |c| try std.testing.expectEqual(@as(usize, 0), c.rows);
}

test "dsv41 wide verify past the proven shape (DSV41_WIDE_VERIFY): 16 states verifying 1 + 4 rows (80 rows); one state verifying 1 + k rows (a copy) beside 15 one-row states, k = 4, 5, 6, 7, 15; groups of 2, 5 and 9 states; counts, no bar" {
    if (env.get(.DSV41_WIDE_VERIFY) == null and env.get(.DSV41_ROWS_KEPT) == null) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    fixture.Group.join(2);
    defer fixture.Group.leave();
    const fx = try fixture.Fixture.initPairRank(gpa, .{ .rank = 1, .size = 2 }, 16, vocab);
    defer fx.deinit();
    comptime std.debug.assert(N * 5 > dsv41.dec_rows);
    const four: [N]usize = @splat(4);
    const wide = try differing(gpa, fx.m, &four);
    const lens = [_]usize{ 4, 5, 6, 7, 15 };
    var copies: [lens.len]Diff = undefined;
    for (&copies, lens) |*c, k| {
        var ks: [N]usize = @splat(0);
        ks[0] = k;
        c.* = try differing(gpa, fx.m, &ks);
    }
    // Smaller groups (a wave's start and tail): their plain steps are calls of 2 to 9 rows, below or past the MoE
    // twin's first rows (`moe_fp4.twin_from`), where the verify's wider call runs the twin.
    const pair = [_]usize{ dsv41.dec_state_rows - 1, dsv41.dec_state_rows - 1 };
    const five = [_]usize{ 3, dsv41.dec_state_rows - 1, 0, 2, dsv41.dec_state_rows - 1 };
    const nine: [9]usize = @splat(3);
    const small = [_]Diff{ try differing(gpa, fx.m, &pair), try differing(gpa, fx.m, &five), try differing(gpa, fx.m, &nine) };
    std.debug.print("\n[wide-verify-past] {f}; a copy of 4: {f}; 5: {f}; 6: {f}; 7: {f}; 15: {f}; 2 states {f}; 5 {f}; 9 {f}\n", .{ wide, copies[0], copies[1], copies[2], copies[3], copies[4], small[0], small[1], small[2] });
}

fn sum(xs: [N]usize) usize {
    var t: usize = 0;
    for (xs) |x| t += x;
    return t;
}

/// How many verify rows of a call differ from their plain step, of how many, and the widest gap.
const Diff = struct {
    rows: usize,
    total: usize,
    gap: f32,

    pub fn format(d: Diff, w: *std.Io.Writer) std.Io.Writer.Error!void {
        try w.print("{d} of {d} rows differ (gap {e:.2})", .{ d.rows, d.total, d.gap });
    }
};

const vocab = 32768;

/// The verify rows of `ks.len` states (2 to 16), state s verifying 1 + `ks[s]` rows in one call, whose logits differ
/// from the same row's in plain steps of those states.
fn differing(gpa: std.mem.Allocator, m: *dsv41.Dsv41Model, ks: []const usize) !Diff {
    const n = ks.len;
    std.debug.assert(n >= 2 and n <= N);
    const k = std.mem.max(usize, ks);
    var total: usize = 0;
    for (ks) |x| total += x + 1;
    // Prompt lengths inside the 128-row window and past it, before the first compressed row and past 512 picks.
    const lens = [N]usize{ 5, 200, 1100, 40, 131, 600, 1030, 17, 300, 1200, 2, 129, 1050, 90, 520, 1024 };
    const gens: [N]u64 = @splat(0);
    {
        var plain: [N]dsv41.State = undefined;
        var wide: [N]dsv41.State = undefined;
        var made: usize = 0;
        defer for (plain[0..made], wide[0..made]) |*x, *y| {
            x.deinit();
            y.deinit();
        };
        for (lens[0..n], 0..) |len, s| {
            const prompt = try gpa.alloc(u32, len + ks[s]);
            defer gpa.free(prompt);
            for (prompt, 0..) |*t, i| t.* = @intCast((i * 7919 + 13 + s * 104729) % vocab);
            plain[s] = try dsv41.initState(m, gpa);
            wide[s] = dsv41.initState(m, gpa) catch |e| {
                plain[s].deinit();
                return e;
            };
            made += 1;
            for ([_]*dsv41.State{ &plain[s], &wide[s] }) |st| {
                fixture.Group.begin(1);
                _ = mlx.mlx_array_free(try dsv41.extend(m, gpa, st, prompt, .last));
            }
        }
        var plain_of: [N]*dsv41.State = undefined;
        var wide_of: [N]*dsv41.State = undefined;
        for (plain[0..n], wide[0..n], plain_of[0..n], wide_of[0..n]) |*x, *y, *px, *py| {
            px.* = x;
            py.* = y;
        }
        // Each state's block: its t1 and k drafts.
        var blocks: [N][K]u32 = undefined;
        for (&blocks, 0..) |*b, s| for (b, 0..) |*t, j| {
            t.* = @intCast((s * 131 + j * 977 + k * 7 + 1) % vocab);
        };
        var steps: [K][]f32 = undefined;
        var taken: usize = 0;
        defer for (steps[0..taken]) |x| gpa.free(x);
        var chunks: [N][]const u32 = undefined;
        for (0..k + 1) |j| {
            for (chunks[0..n], blocks[0..n]) |*ch, *b| ch.* = b[j .. j + 1];
            fixture.Group.begin(1);
            const logits = try dsv41.extendBatched(m, gpa, plain_of[0..n], gens[0..n], chunks[0..n], false);
            defer _ = mlx.mlx_array_free(logits);
            steps[j] = try dsv41.hostF32(logits);
            taken += 1;
        }
        for (chunks[0..n], blocks[0..n], ks) |*ch, *b, x| ch.* = b[0 .. x + 1];
        fixture.Group.begin(1);
        const logits = try dsv41.extendBatched(m, gpa, wide_of[0..n], gens[0..n], chunks[0..n], true);
        const got = blk: {
            defer _ = mlx.mlx_array_free(logits);
            break :blk try dsv41.hostF32(logits);
        };
        defer gpa.free(got);
        for (wide_of[0..n], ks) |st, x| try dsv41.finishVerify(m, gpa, st, x + 1);
        const V = got.len / total;
        var rows: usize = 0;
        var gap: f32 = 0;
        var peak: f32 = 0;
        var off: usize = 0;
        for (0..n) |s| for (0..ks[s] + 1) |j| {
            const want = steps[j][s * V ..][0..V];
            const have = got[off * V ..][0..V];
            off += 1;
            var same = true;
            for (want, have) |a, b| {
                if (!std.math.isFinite(a)) return error.NonFinite;
                peak = @max(peak, @abs(a));
                if (@as(u32, @bitCast(a)) != @as(u32, @bitCast(b))) {
                    same = false;
                    gap = @max(gap, @abs(a - b));
                }
            }
            if (!same) rows += 1;
        };
        try std.testing.expect(peak > 0);
        for (plain_of[0..n], wide_of[0..n], ks) |x, y, d| try std.testing.expectEqual(x.n, y.n + k - d);
        return .{ .rows = rows, .total = total, .gap = gap };
    }
}

/// The most rows a state verifies here: a copy's 1 + 15.
const K = 16;
