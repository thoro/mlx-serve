//! Check the packed ballots, integer totals and final routes against stable float64 sorts.
const std = @import("std");
const kit = @import("../deepseek_v4/contract_kit.zig");
const kc = @import("../../sdk/testing/kernel_contract/root.zig");
const base = @import("contract.zig");
const hot = @import("hotset.zig");

const Route = struct {
    pub const Params = enum { vote, rank, select };

    pub fn geometry(p: Params, s: kit.Shape) ?kit.metal.Geometry {
        if (s.rows == 0 or s.rows > 256 or s.n != 384 or s.k < 6 or s.k > s.n) return null;
        const r: c_int = @intCast(s.rows);
        var g = kit.metal.Geometry{ .grid = .{ 32, r, 1 }, .tg = .{ 32, 1, 1 } };
        switch (p) {
            .vote => g.out(&.{ r, 16 }, .uint32),
            .rank => {
                g.tg = .{ 128, 1, 1 };
                g.grid = g.tg;
                g.out(&.{384}, .uint32);
            },
            .select => {
                g.out(&.{ r, 6 }, .uint32);
                g.out(&.{ r, 6 }, .float32);
            },
        }
        return g;
    }

    fn higher(keys: []const f64, a: usize, b: usize) bool {
        return keys[a] > keys[b];
    }

    fn score(x: f64) f64 {
        return if (std.math.isFinite(x)) @sqrt(@log(1 + @exp(x))) else 0;
    }

    fn best(x: []const f64, bias: []const f64, mask: ?[]const f64) [16]usize {
        var ids: [384]usize = undefined;
        var keys: [384]f64 = undefined;
        for (&ids, &keys, x, bias, 0..) |*id, *key, z, b, i| {
            id.* = i;
            key.* = if (mask == null or mask.?[i] != 0) score(z) + b else -1;
        }
        std.sort.block(usize, &ids, @as([]const f64, &keys), higher);
        return ids[0..16].*;
    }

    pub fn fill(k: anytype, f: kit.Fill, rng: std.Random) !void {
        const s = k.shape;
        if (k.p == .rank) {
            const ballots = try k.add(.uint32, &.{ s.rows, 16 });
            for (ballots, 0..) |*v, i| v.* = @floatFromInt((if (i % 16 < 2) @as(usize, 683 * 512) else 0) + rng.uintLessThan(usize, 384));
            @memcpy(try k.add(.int32, &.{2}), &[2]f64{ 384, @floatFromInt(s.k) });
            return;
        }
        const logits = try k.add(.float32, &.{ s.rows, 384 });
        const bias = try k.add(.float32, &.{384});
        for (logits) |*z| z.* = @floatFromInt(rng.uintLessThan(u32, 8));
        for (bias, 0..) |*b, i| b.* = @as(f64, @floatFromInt(i % 64)) / 256;
        if (f == .nonfinite) kit.plantRows(logits, s.rows, 384);
        if (k.p == .select) {
            const ids = try k.add(.uint32, &.{ s.rows, 16 });
            for (0..s.rows) |r| {
                for (best(logits[384 * r ..][0..384], bias, null), 0..) |e, j| ids[16 * r + j] = @floatFromInt(e);
            }
            @memset((try k.add(.uint32, &.{384}))[0..s.k], 1);
            (try k.add(.float32, &.{1}))[0] = 1.5;
        }
    }

    pub fn count(p: Params, s: kit.Shape) usize {
        return switch (p) {
            .vote => s.rows * 16,
            .rank => 384,
            .select => s.rows * 12,
        };
    }

    pub fn compute(k: anytype, out: []f64, _: []f64, _: kit.Sum) !void {
        if (k.p == .rank) {
            @memset(out, 0);
            for (k.in(0)) |v| {
                const b: u32 = @intFromFloat(v);
                out[b & 511] += @floatFromInt(2 * (b >> 9));
            }
            var order: [384]usize = undefined;
            for (&order, 0..) |*id, i| id.* = i;
            std.sort.block(usize, &order, @as([]const f64, out), higher);
            for (order[0..k.shape.k]) |e| out[e] += 1;
            return;
        }
        for (0..k.shape.rows) |r| {
            const x = k.in(0)[384 * r ..][0..384];
            const ids = best(x, k.in(1), if (k.p == .select) k.in(3) else null);
            var sum: f64 = 0;
            for (ids[0..6]) |e| sum += score(x[e]);
            if (k.p == .vote) {
                for (ids, 0..) |e, j| {
                    const mass = if (j < 2) @max(1, @round(4096 * score(x[e]) / sum)) else 0;
                    out[r * 16 + j] = 512 * mass + @as(f64, @floatFromInt(e));
                }
            } else {
                for (ids[0..6], 0..) |e, j| {
                    out[r * 6 + j] = @floatFromInt(e);
                    out[k.shape.rows * 6 + r * 6 + j] = 1.5 * score(x[e]) / sum;
                }
            }
        }
    }

    pub fn check(k: anytype, _: kit.spec.Gate) !?[]const u8 {
        const want = try k.scratch().alloc(f64, k.count());
        defer k.scratch().free(want);
        try compute(k, want, &.{}, .{});
        for (want, 0..) |v, i| {
            const weight = k.p == .select and i >= k.shape.rows * 6;
            const got = kit.spec.read(if (weight) .f32 else .u32, k.outBytes(), i);
            if (!std.math.isFinite(got) or @abs(v - got) > @as(f64, if (weight) 1e-6 else 0)) return "route differs from stable sort";
        }
        return null;
    }
};

const vote = base.launch("dsv41_hotset_vote", &.{ "logits", "bias" }, &.{"candidates"}, hot.vote, hot.header, 0, 1024, false);
const rank = base.launch("dsv41_hotset_rank", &.{ "candidates", "params" }, &.{"votes"}, hot.rank, "", 384 * 4, 1024, false);
const select = base.launch("dsv41_hotset_select", &.{ "logits", "bias", "candidates", "votes", "scal" }, &.{ "idx", "wts" }, hot.select, hot.header, 0, 1024, false);

fn picks(s: kit.Shape) usize {
    return s.rows * 6;
}

pub fn register(set: *kc.Set) !void {
    inline for (.{ &vote, &rank, &select }, std.enums.values(Route.Params)) |l, p| {
        try kit.add(set, Route, l, p, .{
            .name = "dsv41 lossy hotset " ++ @tagName(p),
            .accum = .none,
            .out = .u32,
            .outs = if (p == .select) &.{ .{ .elem = .u32, .count = picks }, .{ .elem = .f32, .count = picks } } else &.{},
            .depth = base.depthOne,
            .nan = .{ .stated = "nonfinite logits have zero score, rank uses only integer votes" },
            .served = &.{ .{ .rows = 48, .n = 384, .k = 6 }, .{ .rows = 57, .n = 384, .k = 61 }, .{ .rows = 64, .n = 384, .k = 128 }, .{ .rows = 256, .n = 384, .k = 384 } },
        });
    }
}

test "dsv41 lossy hotset kernel contract" {
    const mlx = @import("../../mlx/ffi.zig");
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var set = kc.Set.init(std.testing.allocator);
    defer set.deinit();
    try register(&set);
    var tally: kc.gates.Tally = .{};
    try kc.gates.runAll(std.testing.allocator, set.kernels.items, 0xc0de, &tally);
    try std.testing.expectEqual(@as(usize, 0), tally.problems());
}
