//! A lone DSpark verify on a tensor rank against plain decode (`MLX_SERVE_DIAG=dsv41-lone-verify`, a token so that
//! one variable carries it with the kernels' switches): one state verifying 1 + k rows
//! (k = 1..5, a lone round's row counts) against k + 1 plain one-row steps, logits bit for bit. A lone request's
//! greedy words are the same whatever rows its rounds verify only where this holds.

const std = @import("std");
const env = @import("../../../env.zig");
const mlx = @import("../../../mlx/ffi.zig");
const dsv41 = @import("../deepseek_v41.zig");
const fixture = @import("fixture.zig");

test "dsv41 lone verify: one state verifying 1 + k rows gives each row the logits of k + 1 plain one-row steps, bit for bit, k = 1..5 (dsv41-lone-verify)" {
    if (!env.on(.DSV41_LONE_VERIFY)) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    // Rank 1 of a pair, alone, as `wide_verify_test.zig`: each sum is its own part.
    fixture.Group.join(2);
    defer fixture.Group.leave();
    const vocab = 32768;
    const fx = try fixture.Fixture.initPairRank(gpa, .{ .rank = 1, .size = 2 }, 16, vocab);
    defer fx.deinit();
    const m = fx.m;
    // Prompt lengths inside the 128-row window and past it, before the first compressed row and past 512 picks.
    const lens = [_]usize{ 5, 40, 131, 300, 600, 1100 };
    var bad: usize = 0;
    for (1..6) |k| {
        var rows: usize = 0;
        var picks: usize = 0;
        var by_pos: [6]usize = @splat(0);
        var gap: f32 = 0;
        var peak: f32 = 0;
        for (lens, 0..) |len, s| {
            const prompt = try gpa.alloc(u32, len + k);
            defer gpa.free(prompt);
            for (prompt, 0..) |*t, i| t.* = @intCast((i * 7919 + 13 + s * 104729) % vocab);
            var block: [6]u32 = undefined;
            for (&block, 0..) |*t, j| t.* = @intCast((s * 131 + j * 977 + k * 7 + 1) % vocab);
            var plain = try dsv41.initState(m, gpa);
            defer plain.deinit();
            var wide = try dsv41.initState(m, gpa);
            defer wide.deinit();
            for ([_]*dsv41.State{ &plain, &wide }) |st| {
                fixture.Group.begin(1);
                _ = mlx.mlx_array_free(try dsv41.extend(m, gpa, st, prompt, .last));
            }
            var steps: [6][]f32 = undefined;
            var taken: usize = 0;
            defer for (steps[0..taken]) |x| gpa.free(x);
            for (0..k + 1) |j| {
                fixture.Group.begin(1);
                const logits = try dsv41.extend(m, gpa, &plain, block[j .. j + 1], .last);
                defer _ = mlx.mlx_array_free(logits);
                steps[j] = try dsv41.hostF32(logits);
                taken += 1;
            }
            fixture.Group.begin(1);
            try dsv41.armVerify(&wide, m.n_layers);
            const logits = try dsv41.extend(m, gpa, &wide, block[0 .. k + 1], .all);
            const got = blk: {
                defer _ = mlx.mlx_array_free(logits);
                break :blk try dsv41.hostF32(logits);
            };
            defer gpa.free(got);
            try dsv41.finishVerify(m, gpa, &wide, k + 1);
            try std.testing.expectEqual(plain.n, wide.n);
            const V = steps[0].len;
            try std.testing.expectEqual(V * (k + 1), got.len);
            for (0..k + 1) |j| {
                const have = got[j * V ..][0..V];
                var same = true;
                for (steps[j], have) |a, b| {
                    if (!std.math.isFinite(a)) return error.NonFinite;
                    peak = @max(peak, @abs(a));
                    if (@as(u32, @bitCast(a)) != @as(u32, @bitCast(b))) {
                        same = false;
                        gap = @max(gap, @abs(a - b));
                    }
                }
                if (!same) {
                    rows += 1;
                    by_pos[j] += 1;
                }
                if (std.mem.indexOfMax(f32, steps[j]) != std.mem.indexOfMax(f32, have)) picks += 1;
            }
        }
        try std.testing.expect(peak > 0);
        std.debug.print("[lone-verify] k={d}: {d} of {d} verify rows differ from their plain step (by position {any}), {d} greedy picks differ, widest gap {e:.2} of peak {e:.2}\n", .{ k, rows, lens.len * (k + 1), by_pos[0 .. k + 1], picks, gap, peak });
        bad += rows;
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
}
