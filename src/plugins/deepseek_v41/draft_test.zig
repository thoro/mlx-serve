//! The DSpark draft over release-shaped fixtures of random weights (`decode/fixture.zig` `initDraft`): four tensor
//! ranks on their slices of the stages and rows of the heads draft what one model drafts, through rank 0's draft and
//! the workers' `tpWorkerDraft`, issuing the same collectives in the same order; the ubench times one rank's share
//! (`DSV41_DEC_UBENCH`).

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const iou = @import("../../sdk/util/io_util.zig");
const decode = @import("decode/decode.zig");
const fixture = @import("decode/fixture.zig");
const dsv41 = @import("deepseek_v41.zig");
const device = @import("../../mlx/device.zig");
const env = @import("../../env.zig");
const qtwin = @import("decode/qmv_twin.zig");
const rtwin = @import("decode/rows_twin.zig");
const markov = @import("spec/markov.zig");

const A = mlx.mlx_array;
const testing = std.testing;
const ranks = 4;

fn gpuUnavailable() bool {
    return !mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu();
}

const Group = fixture.Group;

const Opts = struct { experts: u32 = 16, vocab: u32 = 4096, ctx: usize = 120, act: mlx.mlx_dtype = .float32 };

/// One whole model and four ranks of it, each at the same weights and windows.
const Models = struct {
    whole: *fixture.Fixture,
    rank: [ranks]*fixture.Fixture,

    fn init(gpa: std.mem.Allocator, o: Opts) !Models {
        const base: fixture.DraftOpts = .{ .experts = o.experts, .vocab = o.vocab, .ctx = o.ctx, .act = o.act };
        var ms: Models = undefined;
        ms.whole = try fixture.Fixture.initDraft(gpa, base);
        errdefer ms.whole.deinit();
        var made: usize = 0;
        errdefer for (ms.rank[0..made]) |f| f.deinit();
        for (&ms.rank, 0..) |*f, r| {
            var t = base;
            t.tp = .{ .rank = @intCast(r), .size = ranks };
            f.* = try fixture.Fixture.initDraft(gpa, t);
            made += 1;
        }
        return ms;
    }

    fn deinit(ms: *Models) void {
        ms.whole.deinit();
        for (ms.rank) |f| f.deinit();
    }

    fn all(ms: *Models) [ranks + 1]*fixture.Fixture {
        return .{ ms.whole, ms.rank[0], ms.rank[1], ms.rank[2], ms.rank[3] };
    }
};

fn freeDrafts(gpa: std.mem.Allocator, ds: []dsv41.DsparkDraft) void {
    for (ds) |*d| d.deinit(gpa);
}

/// What rank 0 hands the workers (`ClusterHooksState.tp_draft`).
const Sent = struct {
    var gens: [dsv41.region_rows]u64 = undefined;
    var p0s: [dsv41.region_rows]usize = undefined;
    var t1s: [dsv41.region_rows]u32 = undefined;
    var n: usize = 0;
    var block: usize = 0;
    var sends: usize = 0;

    fn send(gens_: []const u64, p0s_: []const usize, t1s_: []const u32, block_: usize) anyerror!void {
        n = gens_.len;
        @memcpy(gens[0..n], gens_);
        @memcpy(p0s[0..n], p0s_);
        @memcpy(t1s[0..n], t1s_);
        block = block_;
        sends += 1;
    }
};

/// Rank 0's drafts of `states` (`gens`) after the group settles, each worker on its own copies of them through
/// `tpWorkerDraft`, looked up by gen.
fn groupDraft(gpa: std.mem.Allocator, ms: *Models, states: [ranks][]const *dsv41.State, parked: []dsv41.Parked, gens: []const u64, t1s: []const u32, out: []dsv41.DsparkDraft) !void {
    const n = gens.len;
    dsv41.clusterHooks().tp_draft = &Sent.send;
    defer dsv41.clusterHooks().tp_draft = null;
    Group.join(ranks);
    defer Group.leave();
    var have = false;
    defer if (have) freeDrafts(gpa, out[0..n]);
    // Three stages a sum each for attention and MoE, then a gather a Markov step.
    const collectives = 2 * ms.whole.m.n_mtp + ms.whole.m.ds_block;
    for (0..collectives + 2) |_| for (0..ranks) |r| {
        Group.begin(r);
        if (r == 0) {
            if (have) freeDrafts(gpa, out[0..n]);
            have = false;
            try dsv41.dsparkDraftBatched(ms.rank[0].m, gpa, states[0], gens, t1s, false, out[0..n]);
            have = true;
            try testing.expectEqualSlices(u64, gens, Sent.gens[0..Sent.n]);
            for (states[0], Sent.p0s[0..n]) |st, p| try testing.expectEqual(st.n, p);
            continue;
        }
        try dsv41.tpWorkerDraft(ms.rank[r].m, gpa, &parked[r], Sent.gens[0..n], Sent.p0s[0..n], Sent.t1s[0..n], Sent.block);
    };
    try Group.expectSettled();
    have = false;
}

/// The same ids; the confidences within the four-rank trunk's bar, against the largest one.
fn expectSameIds(want: []const dsv41.DsparkDraft, got: []const dsv41.DsparkDraft) !void {
    const tol: f32 = if (device.naxAvailable()) 1e-2 else 1e-3;
    var peak: f32 = 0;
    for (want) |a| for (a.confidence) |u| {
        peak = @max(peak, @abs(u));
    };
    try testing.expect(peak > 0);
    for (want, got) |a, b| {
        try testing.expectEqualSlices(u32, a.ids, b.ids);
        try testing.expectEqual(a.len, b.len);
        for (a.confidence, b.confidence) |u, v| try testing.expect(@abs(u - v) <= tol * peak);
    }
}

fn expectSameWindows(gpa: std.mem.Allocator, a: *const dsv41.State, b: *const dsv41.State) !void {
    try testing.expectEqual(a.n, b.n);
    for (a.ds, b.ds) |x, y| {
        const u = try dsv41.hostF32(x.buf);
        defer gpa.free(u);
        const v = try dsv41.hostF32(y.buf);
        defer gpa.free(v);
        try testing.expectEqualSlices(f32, u, v);
    }
}

/// Opens a verify of `rows` positions on `st`, its main rows random, as a verify step leaves it.
fn openVerify(fx: *fixture.Fixture, st: *dsv41.State, rows: usize) !void {
    const c = &fx.m.cfg;
    try dsv41.armVerify(st, fx.m.n_layers);
    st.verify.?.mh = try fx.normal(&.{ @intCast(rows), @intCast(c.dsv4_n_dspark_target_layers * c.hidden_size) }, fx.m.act, 0, 1);
    st.n += rows;
}

test "dsv41 draft shard: four ranks' tails over the same stream draft the whole head's ids and confidences, bit for bit" {
    if (gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    var ms = try Models.init(gpa, .{});
    defer ms.deinit();
    const B = ms.whole.m.ds_block;
    for ([_]usize{ 1, 3 }) |N| {
        Group.join(ranks);
        defer Group.leave();
        const x = try ms.whole.normal(&.{ @intCast(N * B), @intCast(ms.whole.m.cfg.dsv4_hc_mult), @intCast(ms.whole.m.cfg.hidden_size) }, .float32, 0, 1);
        defer _ = mlx.mlx_array_free(x);
        const pre = try ms.whole.cpre(N * B);
        defer _ = mlx.mlx_array_free(pre);
        const firsts = [_]i32{ 17, 900, 4095 };
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const f = try sc.ints(firsts[0..N], &.{@intCast(N)});
        const want = try dsv41.draftTail(&sc, ms.whole.m, x, pre, f, true, false);
        const want_ids = try dsv41.hostI32(want.ids);
        defer gpa.free(want_ids);
        const want_conf = try dsv41.hostF32(want.conf);
        defer gpa.free(want_conf);
        var got: dsv41.BatchGraph = undefined;
        for (0..B + 2) |_| for (0..ranks) |r| {
            Group.begin(r);
            const g = try dsv41.draftTail(&sc, ms.rank[r].m, x, pre, f, true, false);
            if (r == 0) got = g;
        };
        try Group.expectSettled();
        const got_ids = try dsv41.hostI32(got.ids);
        defer gpa.free(got_ids);
        const got_conf = try dsv41.hostF32(got.conf);
        defer gpa.free(got_conf);
        try testing.expectEqualSlices(i32, want_ids, got_ids);
        try testing.expectEqualSlices(f32, want_conf, got_conf);
    }
}

test "dsv41 draft shard: the gathered argmax is the whole row's, the first of equal values across and within ranks" {
    if (gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    var ms = try Models.init(gpa, .{ .experts = 4, .vocab = 4093, .ctx = 8 });
    defer ms.deinit();
    Group.join(ranks);
    defer Group.leave();
    const V = ms.whole.m.vocab;
    // Row 0: the max at ids 1500 and 3500 (ranks 1 and 3); row 1: at ids 10 and 11 (rank 0); row 2: the last id alone.
    const whole = try gpa.alloc(f32, 3 * V);
    defer gpa.free(whole);
    for (whole, 0..) |*v, k| v.* = @floatFromInt((k * 7919) % 1000);
    for ([_][2]usize{ .{ 0, 1500 }, .{ 0, 3500 }, .{ 1, 10 }, .{ 1, 11 }, .{ 2, V - 1 } }) |at| whole[at[0] * V + at[1]] = 5000;
    const want = [_]i32{ 1500, 10, @intCast(V - 1) };
    var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    const rows = try sc.keep(mlx.mlx_array_new_data(whole.ptr, &[_]c_int{ 3, @intCast(V) }, 2, .float32));
    const alone = try dsv41.hostI32(try dsv41.vocabArgmax(&sc, ms.whole.m, rows));
    defer gpa.free(alone);
    try testing.expectEqualSlices(i32, &want, alone);
    var got: A = undefined;
    for (0..3) |_| for (0..ranks) |r| {
        Group.begin(r);
        const p = ms.rank[r].m.head_part.?;
        got = try dsv41.vocabArgmax(&sc, ms.rank[r].m, try sc.slice(rows, 1, p.lo, p.hi));
    };
    try Group.expectSettled();
    const ids = try dsv41.hostI32(got);
    defer gpa.free(ids);
    try testing.expectEqualSlices(i32, &want, ids);
}

test "dsv41 draft shard: four ranks draft the unsharded draft's ids, one state and two, through the workers' entry, with the same collectives in the same order" {
    if (gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    var ms = try Models.init(gpa, .{});
    defer ms.deinit();
    const fxs = ms.all();
    var seconds: [ranks + 1]dsv41.State = undefined;
    var made: usize = 0;
    defer for (seconds[0..made]) |*st| st.deinit();
    for (fxs, &seconds) |fx, *st| {
        fx.m.ds_want_conf = fx == ms.whole or fx == ms.rank[0];
        st.* = try dsv41.initState(fx.m, gpa);
        made += 1;
        try fx.fillWindows(st, 40);
    }
    // Each worker knows the second state by its gen, parked.
    const second_gen: u64 = 7;
    var parked: [ranks]dsv41.Parked = undefined;
    for (&parked) |*p| p.* = .init(gpa);
    defer for (&parked, 0..) |*p, r| if (r == 0) p.deinit() else dsv41.dropParked(p);
    for (1..ranks) |r| try parked[r].put(second_gen, seconds[r + 1]);
    made = 2;
    var worker_second: [ranks]*dsv41.State = undefined;
    worker_second[0] = &seconds[1];
    for (1..ranks) |r| worker_second[r] = parked[r].getPtr(second_gen).?;
    const first_gen = ms.rank[0].m.state_gen;

    for (0..3) |round| {
        // Round 1 drafts after a verify of 4 rows that kept 3: rank 0 finishes it, a worker follows it in the draft.
        if (round == 1) for (fxs, 0..) |fx, i| {
            const st = if (i == 0) &seconds[0] else worker_second[i - 1];
            try openVerify(fx, st, 4);
            if (i <= 1) try dsv41.finishVerify(fx.m, gpa, st, 3);
        };
        const t1s = [_]u32{ @intCast(7 + 31 * round), @intCast(1000 + 13 * round) };
        for ([_]usize{ 1, 2 }) |n| {
            var want: [2]dsv41.DsparkDraft = undefined;
            try dsv41.dsparkDraftBatched(ms.whole.m, gpa, (&[_]*dsv41.State{ ms.whole.state(), &seconds[0] })[0..n], (&[_]u64{ 0, 0 })[0..n], t1s[0..n], false, want[0..n]);
            defer freeDrafts(gpa, want[0..n]);
            var states: [ranks][]const *dsv41.State = undefined;
            var lists: [ranks][2]*dsv41.State = undefined;
            for (&lists, &states, 0..) |*l, *s, r| {
                l.* = .{ ms.rank[r].state(), worker_second[r] };
                s.* = l[0..n];
            }
            var got: [2]dsv41.DsparkDraft = undefined;
            try groupDraft(gpa, &ms, states, &parked, (&[_]u64{ first_gen, second_gen })[0..n], t1s[0..n], got[0..n]);
            defer freeDrafts(gpa, got[0..n]);
            try expectSameIds(want[0..n], got[0..n]);
        }
        try expectSameWindows(gpa, &seconds[0], worker_second[0]);
        for (1..ranks) |r| try expectSameWindows(gpa, worker_second[0], worker_second[r]);
        for (fxs) |fx| fx.state().n += 1;
        seconds[0].n += 1;
        for (worker_second) |st| st.n += 1;
    }
}

/// Rank 0's lone draft of its live state from `t1` at its `lone_block` and the workers' `tpWorkerDraft` of it, the
/// workers told the block `told` (null: what rank 0 sent); `out` is rank 0's draft. The group checks its collectives.
fn loneDraft(gpa: std.mem.Allocator, ms: *Models, parked: []dsv41.Parked, t1: u32, told: ?usize, out: *dsv41.DsparkDraft) !void {
    dsv41.clusterHooks().tp_draft = &Sent.send;
    defer dsv41.clusterHooks().tp_draft = null;
    Group.join(ranks);
    defer Group.leave();
    var have = false;
    errdefer if (have) out.deinit(gpa);
    for (0..2 * ms.whole.m.n_mtp + ms.whole.m.ds_block + 2) |_| for (0..ranks) |r| {
        Group.begin(r);
        if (r == 0) {
            if (have) out.deinit(gpa);
            have = false;
            out.* = try dsv41.dsparkDraft(ms.rank[0].m, gpa, ms.rank[0].state(), t1);
            have = true;
            continue;
        }
        try dsv41.tpWorkerDraft(ms.rank[r].m, gpa, &parked[r], Sent.gens[0..1], Sent.p0s[0..1], Sent.t1s[0..1], told orelse Sent.block);
    };
    try Group.expectSettled();
}

test "dsv41 draft shard: a lone draft at a lone block of 3 (dsv41-solo-block) is the unsharded 3-token draft on every rank, its block in the draft message; control: a worker at the model's block issues other collectives" {
    if (gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    var ms = try Models.init(gpa, .{});
    defer ms.deinit();
    for (ms.all()) |fx| fx.m.ds_want_conf = fx == ms.whole or fx == ms.rank[0];
    var parked: [ranks]dsv41.Parked = undefined;
    for (&parked) |*p| p.* = .init(gpa);
    defer for (&parked, 0..) |*p, r| if (r == 0) p.deinit() else dsv41.dropParked(p);
    const block = ms.whole.m.ds_block;
    const t1: u32 = 77;
    // The unsharded draft of a 3-token block, and of the model's.
    var want: [2]dsv41.DsparkDraft = undefined;
    ms.whole.m.lone_block = 3;
    want[0] = try dsv41.dsparkDraft(ms.whole.m, gpa, ms.whole.state(), t1);
    defer want[0].deinit(gpa);
    ms.whole.m.lone_block = 0;
    want[1] = try dsv41.dsparkDraft(ms.whole.m, gpa, ms.whole.state(), t1);
    defer want[1].deinit(gpa);
    try testing.expectEqual(@as(usize, 4), want[0].ids.len);
    try testing.expectEqual(block + 1, want[1].ids.len);
    try testing.expectEqual(block, ms.whole.m.ds_block);
    for ([_]usize{ 3, 0 }, 0..) |lone, k| {
        ms.rank[0].m.lone_block = lone;
        defer ms.rank[0].m.lone_block = 0;
        var got: dsv41.DsparkDraft = undefined;
        try loneDraft(gpa, &ms, &parked, t1, null, &got);
        defer got.deinit(gpa);
        try testing.expectEqual(if (lone != 0) lone else block, Sent.block);
        try testing.expectEqual(block, ms.rank[0].m.ds_block);
        for (ms.rank[1..]) |rf| try testing.expectEqual(block, rf.m.ds_block);
        try expectSameIds(want[k .. k + 1], (&got)[0..1]);
    }
    // Control: rank 0 drafts 3, a worker told no block drafts the model's 5 and meets other collectives.
    ms.rank[0].m.lone_block = 3;
    defer ms.rank[0].m.lone_block = 0;
    var got: dsv41.DsparkDraft = undefined;
    if (loneDraft(gpa, &ms, &parked, t1, 0, &got)) |_| {
        got.deinit(gpa);
        return error.ControlPassed;
    } else |_| {}
}

/// What rank 0 tells the workers when a group round accepts (`ClusterHooksState.tp_commit`).
const Committed = struct {
    var gens: [dsv41.region_rows]u64 = undefined;
    var p0s: [dsv41.region_rows]usize = undefined;
    var n: usize = 0;
    var sends: usize = 0;

    fn send(gens_: []const u64, p0s_: []const usize) anyerror!void {
        n = gens_.len;
        @memcpy(gens[0..n], gens_);
        @memcpy(p0s[0..n], p0s_);
        sends += 1;
    }
};

fn sameWindows(gpa: std.mem.Allocator, a: *const dsv41.State, b: *const dsv41.State) !bool {
    if (a.n != b.n) return false;
    for (a.ds, b.ds) |x, y| {
        const u = try dsv41.hostF32(x.buf);
        defer gpa.free(u);
        const v = try dsv41.hostF32(y.buf);
        defer gpa.free(v);
        if (!std.mem.eql(u32, @ptrCast(u), @ptrCast(v))) return false;
    }
    return true;
}

test "dsv41 markov shard: four ranks' lone tails on the fused chain draft the op chain's and the whole head's ids and confidences, bit for bit; a rank's ids read one off move them" {
    if (gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    var ms = try Models.init(gpa, .{ .act = .bfloat16 });
    defer ms.deinit();
    const wm = ms.whole.m;
    const B = wm.ds_block;
    defer for (ms.rank) |f| {
        f.m.markov_shard = false;
    };
    for (0..3) |case| for ([_]bool{ true, false }) |conf| {
        const x = try ms.whole.normal(&.{ @intCast(B), @intCast(wm.cfg.dsv4_hc_mult), @intCast(wm.cfg.hidden_size) }, .bfloat16, 0, 1);
        defer _ = mlx.mlx_array_free(x);
        const pre = try ms.whole.cpre(B);
        defer _ = mlx.mlx_array_free(pre);
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const f = try sc.ints(&.{@intCast(17 + 1300 * case)}, &.{1});
        const want = try dsv41.draftTail(&sc, wm, x, pre, f, conf, false);
        const want_ids = try dsv41.hostI32(want.ids);
        defer gpa.free(want_ids);
        const want_conf = try dsv41.hostF32(try sc.astype(want.conf, .float32));
        defer gpa.free(want_conf);
        // Arms: the op chain, the fused chain, and the fused chain with the rank holding the first token reading its ids
        // one off (the control).
        for (0..3) |arm| {
            Group.join(ranks);
            defer Group.leave();
            const first: usize = @intCast(want_ids[0]);
            var moved: ?struct { r: usize, lo: usize } = null;
            defer if (moved) |mv| {
                ms.rank[mv.r].m.head_part.?.lo = mv.lo;
            };
            for (ms.rank, 0..) |rf, r| {
                rf.m.markov_shard = arm > 0;
                const p = &rf.m.head_part.?;
                if (arm == 2 and first >= p.lo and first < p.hi) {
                    moved = .{ .r = r, .lo = p.lo };
                    p.lo = if (p.lo > 0) p.lo - 1 else 1;
                }
            }
            var got: dsv41.BatchGraph = undefined;
            for (0..B + 2) |_| for (0..ranks) |r| {
                Group.begin(r);
                const g = try dsv41.draftTail(&sc, ms.rank[r].m, x, pre, f, conf, false);
                if (r == 0) got = g;
            };
            try Group.expectSettled();
            const ids = try dsv41.hostI32(got.ids);
            defer gpa.free(ids);
            const cf = try dsv41.hostF32(try sc.astype(got.conf, .float32));
            defer gpa.free(cf);
            if (arm == 2) {
                try testing.expect(!std.mem.eql(i32, want_ids, ids));
                continue;
            }
            try testing.expectEqualSlices(i32, want_ids, ids);
            if (conf) try testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(want_conf)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(cf)));
        }
    };
}

test "dsv41 markov shard: the fused chain's tokens are the whole row's argmax: NaN first, the first of equal values across and within ranks" {
    if (gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const V = 4096;
    const R = 256;
    const D = 128;
    const B = 4;
    var prng = std.Random.DefaultPrng.init(41);
    const rng = prng.random();
    const emb_h = try gpa.alloc(f32, V * R);
    defer gpa.free(emb_h);
    const mh_h = try gpa.alloc(f32, V * R);
    defer gpa.free(mh_h);
    const lg_h = try gpa.alloc(f32, B * V);
    defer gpa.free(lg_h);
    for (emb_h) |*v| v.* = @floatCast(rng.floatNorm(f64) * 0.5);
    for (mh_h) |*v| v.* = @floatCast(rng.floatNorm(f64) * 0.5);
    for (lg_h) |*v| v.* = @floatCast(rng.float(f64) * 2 - 1);
    // Step 0: equal rows at ids 1500 (rank 1) and 3500 (rank 3); step 1: at ids 10 and 11 (rank 0); step 2: NaN at ids
    // 3000 (rank 2) and 2000 (rank 1) beside a large id 5; step 3: the last id alone.
    @memcpy(mh_h[3500 * R ..][0..R], mh_h[1500 * R ..][0..R]);
    @memcpy(mh_h[11 * R ..][0..R], mh_h[10 * R ..][0..R]);
    for ([_][2]usize{ .{ 0, 1500 }, .{ 0, 3500 }, .{ 1, 10 }, .{ 1, 11 }, .{ 2, 5 }, .{ 3, V - 1 } }) |at| lg_h[at[0] * V + at[1]] = 1000;
    lg_h[2 * V + 3000] = std.math.nan(f32);
    lg_h[2 * V + 2000] = std.math.nan(f32);
    const want = [_]i32{ 1500, 10, 2000, V - 1 };
    var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    const emb = try sc.astype(try sc.keep(mlx.mlx_array_new_data(emb_h.ptr, &[_]c_int{ V, R }, 2, .float32)), .bfloat16);
    const mh = try sc.astype(try sc.keep(mlx.mlx_array_new_data(mh_h.ptr, &[_]c_int{ V, R }, 2, .float32)), .bfloat16);
    const lg = try sc.keep(mlx.mlx_array_new_data(lg_h.ptr, &[_]c_int{ B, V }, 2, .float32));
    const t1 = try sc.ints(&.{77}, &.{1});
    // MLX's op chain over the whole rows.
    var cur = t1;
    for (want, 0..) |w, k| {
        const bias = try sc.astype(try sc.matmul(try sc.take(emb, cur, 0), try sc.t2(mh)), .float32);
        cur = try sc.astype(try sc.argmax(try sc.add(try sc.slice(lg, 0, k, k + 1), bias), -1), .int32);
        const got = try dsv41.hostI32(cur);
        defer gpa.free(got);
        try testing.expectEqual(w, got[0]);
    }
    const hout = try sc.zeros(&.{ B, D }, .bfloat16);
    const cw = try sc.zeros(&.{ 1, D + R }, .float32);
    Group.join(ranks);
    defer Group.leave();
    var outs: [ranks]?markov.Out = @splat(null);
    defer for (outs) |o| if (o) |x| {
        _ = mlx.mlx_array_free(x.toks);
    };
    const rows = V / ranks;
    for (0..B + 2) |_| for (0..ranks) |r| {
        Group.begin(r);
        if (outs[r]) |x| _ = mlx.mlx_array_free(x.toks);
        outs[r] = try markov.chainShard(mlx.gpuStream(), .{ .logits = try sc.slice(lg, 1, r * rows, (r + 1) * rows), .hout = hout, .t1 = t1, .emb = emb, .mh = try sc.slice(mh, 0, r * rows, (r + 1) * rows), .cw = cw, .want_conf = false, .lo = r * rows, .size = ranks, .gather = &Group.gather });
    };
    try Group.expectSettled();
    for (outs) |o| {
        const got = try dsv41.hostI32(o.?.toks);
        defer gpa.free(got);
        try testing.expectEqualSlices(i32, &want, got);
    }
}

test "dsv41 commit early: the workers follow rank 0's group and lone commits when it accepts; their windows are rank 0's and the next drafts the whole model's" {
    if (gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    var ms = try Models.init(gpa, .{});
    defer ms.deinit();
    const fxs = ms.all();
    var seconds: [ranks + 1]dsv41.State = undefined;
    var made: usize = 0;
    defer for (seconds[0..made]) |*st| st.deinit();
    for (fxs, &seconds) |fx, *st| {
        fx.m.ds_want_conf = fx == ms.whole or fx == ms.rank[0];
        st.* = try dsv41.initState(fx.m, gpa);
        made += 1;
        try fx.fillWindows(st, 40);
    }
    const second_gen: u64 = 7;
    var parked: [ranks]dsv41.Parked = undefined;
    for (&parked) |*p| p.* = .init(gpa);
    defer for (&parked, 0..) |*p, r| if (r == 0) p.deinit() else dsv41.dropParked(p);
    for (1..ranks) |r| try parked[r].put(second_gen, seconds[r + 1]);
    made = 2;
    var worker_second: [ranks]*dsv41.State = undefined;
    worker_second[0] = &seconds[1];
    for (1..ranks) |r| worker_second[r] = parked[r].getPtr(second_gen).?;
    const first_gen = ms.rank[0].m.state_gen;
    const gens = [_]u64{ first_gen, second_gen };
    const r0 = ms.rank[0].m;
    r0.commit_early = true;
    defer r0.commit_early = false;
    dsv41.clusterHooks().tp_commit = &Committed.send;
    defer dsv41.clusterHooks().tp_commit = null;
    // Round 0 keeps 3 of 4 rows on the first state and 2 on the second; round 1 is the first state's lone round (it
    // keeps 2); round 2 keeps 1 and 4, and worker 1 is told one row less on the first state (the control: its windows
    // then differ from rank 0's).
    const Round = struct { n: usize, keeps: [2]usize };
    const rounds = [_]Round{ .{ .n = 2, .keeps = .{ 3, 2 } }, .{ .n = 1, .keeps = .{ 2, 0 } }, .{ .n = 2, .keeps = .{ 1, 4 } } };
    for (rounds, 0..) |rd, round| {
        const n = rd.n;
        const keeps = rd.keeps[0..n];
        for (fxs, 0..) |fx, i| {
            const pair = [_]*dsv41.State{ fx.state(), if (i == 0) &seconds[0] else worker_second[i - 1] };
            for (pair[0..n]) |st| try openVerify(fx, st, 4);
        }
        for ((&[_]*dsv41.State{ ms.whole.state(), &seconds[0] })[0..n], keeps) |st, keep_n| try dsv41.finishVerify(ms.whole.m, gpa, st, keep_n);
        Committed.sends = 0;
        try dsv41.finishVerifyGroup(r0, gpa, (&[_]*dsv41.State{ ms.rank[0].state(), worker_second[0] })[0..n], gens[0..n], keeps);
        try testing.expectEqual(@as(usize, 1), Committed.sends);
        try testing.expectEqualSlices(u64, gens[0..n], Committed.gens[0..Committed.n]);
        const planted_round = round == rounds.len - 1;
        for (1..ranks) |r| {
            var p0s: [2]usize = Committed.p0s[0..2].*;
            const planted = planted_round and r == 1;
            if (planted) p0s[0] -= 1;
            try dsv41.tpWorkerCommit(ms.rank[r].m, gpa, &parked[r], gens[0..n], p0s[0..n]);
            try testing.expectEqual(!planted, try sameWindows(gpa, ms.rank[0].state(), ms.rank[r].state()));
            try testing.expect(try sameWindows(gpa, worker_second[0], worker_second[r]));
        }
        if (planted_round) break;
        // The next drafts: the workers find their verifies followed, and draft the whole model's ids.
        const t1s = [_]u32{ 7, 1000 };
        var want: [2]dsv41.DsparkDraft = undefined;
        try dsv41.dsparkDraftBatched(ms.whole.m, gpa, (&[_]*dsv41.State{ ms.whole.state(), &seconds[0] })[0..n], (&[_]u64{ 0, 0 })[0..n], t1s[0..n], false, want[0..n]);
        defer freeDrafts(gpa, want[0..n]);
        var states: [ranks][]const *dsv41.State = undefined;
        var lists: [ranks][2]*dsv41.State = undefined;
        for (&lists, &states, 0..) |*l, *st, r| {
            l.* = .{ ms.rank[r].state(), worker_second[r] };
            st.* = l[0..n];
        }
        var got: [2]dsv41.DsparkDraft = undefined;
        try groupDraft(gpa, &ms, states, &parked, gens[0..n], t1s[0..n], got[0..n]);
        defer freeDrafts(gpa, got[0..n]);
        try expectSameIds(want[0..n], got[0..n]);
        for (fxs) |fx| fx.state().n += 1;
        seconds[0].n += 1;
        for (worker_second) |st| st.n += 1;
    }
}

test "dsv41 draft shard: what a snapshot read from disk sends is the same on rank 0 and a worker, the DSpark windows included" {
    if (gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    var ms = try Models.init(gpa, .{ .experts = 4, .ctx = 8 });
    defer ms.deinit();
    for ([_]usize{ 1, 130, 4096 }) |n| {
        const a = try dsv41.tpLoadPlan(ms.rank[0].m, n);
        for (ms.rank[1..]) |fx| {
            const b = try dsv41.tpLoadPlan(fx.m, n);
            try testing.expectEqual(a.len, b.len);
            var windows: usize = 0;
            for (a.specs(), b.specs()) |x, y| {
                try testing.expectEqualDeep(x, y);
                windows += @intFromBool(x.kind == .ds);
            }
            try testing.expectEqual(ms.rank[0].m.n_mtp, windows);
        }
    }
}

test "dsv41 draft shard: a sharded draft refuses to copy logits and a state other ranks do not know by gen" {
    if (gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try fixture.Fixture.initDraft(gpa, .{ .experts = 4, .vocab = 4096, .ctx = 8, .act = .float32, .tp = .{ .rank = 0, .size = ranks } });
    defer fx.deinit();
    try testing.expect(fx.m.draft_shard);
    var out: [1]dsv41.DsparkDraft = undefined;
    try testing.expectError(error.Dsv41DraftShardLogits, dsv41.dsparkDraftBatched(fx.m, gpa, &.{fx.state()}, &.{0}, &.{1}, true, &out));
    var other = try dsv41.initState(fx.m, gpa);
    defer other.deinit();
    try testing.expectError(error.Dsv41TpStateNotLive, dsv41.dsparkDraft(fx.m, gpa, &other, 1));
}

/// `n` states of `fx` at its first state's position, each with its own random DSpark windows; the first is `fx`'s.
fn moreStates(fx: *fixture.Fixture, buf: []dsv41.State, ptrs: []*dsv41.State) !usize {
    ptrs[0] = fx.state();
    var made: usize = 0;
    errdefer for (buf[0..made]) |*st| st.deinit();
    for (buf[0 .. ptrs.len - 1], ptrs[1..]) |*st, *p| {
        st.* = try dsv41.initState(fx.m, fx.gpa);
        made += 1;
        try fx.fillWindows(st, fx.state().n);
        p.* = st;
    }
    return made;
}

test "dsv41 draft profile: a profiled draft times each stage and drafts the unprofiled draft's ids and confidences, bit for bit" {
    if (gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try fixture.Fixture.initDraft(gpa, .{ .experts = 16, .vocab = 4096, .ctx = 120, .act = .float32 });
    defer fx.deinit();
    fx.m.ds_want_conf = true;
    var buf: [1]dsv41.State = undefined;
    var ptrs: [2]*dsv41.State = undefined;
    const made = try moreStates(fx, &buf, &ptrs);
    defer for (buf[0..made]) |*st| st.deinit();
    const gens = [_]u64{ 0, 0 };
    const t1s = [_]u32{ 42, 4000 };
    var want: [2]dsv41.DsparkDraft = undefined;
    try dsv41.dsparkDraftBatched(fx.m, gpa, &ptrs, &gens, &t1s, false, &want);
    defer freeDrafts(gpa, &want);
    fx.m.draft_prof = .{ .gpa = gpa, .label = "dsv41-draft-prof" };
    defer fx.m.draft_prof = null;
    var got: [2]dsv41.DsparkDraft = undefined;
    try dsv41.dsparkDraftBatched(fx.m, gpa, &ptrs, &gens, &t1s, false, &got);
    defer freeDrafts(gpa, &got);
    for (want, got) |a, b| {
        try testing.expectEqualSlices(u32, a.ids, b.ids);
        try testing.expectEqualSlices(f32, a.confidence, b.confidence);
    }
    const p = &fx.m.draft_prof.?;
    try testing.expectEqual(@as(u32, 1), p.calls);
    try testing.expectEqual(@as(usize, 2), p.states);
    try testing.expectEqual(2 * fx.m.ds_block, p.rows);
    try testing.expect(!p.on);
    for ([_]dsv41.DecodeProf.Stage{ .ds_in, .ds_attn, .ds_out, .ds_moe, .ds_expand, .ds_head, .ds_markov }) |stage| try testing.expect(p.us.get(stage) > 0);
}

/// Rank 1 of a tensor pair (`Loop`'s collectives): 16 states' group draft at block 3, plain and with the draft cuts
/// (`dsv41-draft-early`, `dsv41-draft-free`), each draft's ids and confidence words compared. Returns the collectives
/// that took rows an evaluation had committed in the arm with the cuts.
fn roundCutArms(gpa: std.mem.Allocator, plant: bool) !usize {
    const tp: @import("../../sdk/weights/shard.zig").Shard = .{ .rank = 1, .size = 2 };
    const N = 16;
    const gens: [N]u64 = @splat(0);
    fixture.Loop.join();
    defer fixture.Loop.leave();
    const fx = try fixture.Fixture.initDraft(gpa, .{ .tp = tp, .experts = 8, .vocab = 4096 });
    defer fx.deinit();
    const m = fx.m;
    m.ds_group_block = 3;
    m.ds_want_conf = true;
    var buf: [N - 1]dsv41.State = undefined;
    var ptrs: [N]*dsv41.State = undefined;
    const made = try moreStates(fx, &buf, &ptrs);
    defer for (buf[0..made]) |*st| st.deinit();
    var t1s: [N]u32 = undefined;
    for (&t1s, 0..) |*t, k| t.* = @intCast(9 * k + 1);
    var want: [N]dsv41.DsparkDraft = undefined;
    fixture.Loop.calls = 0;
    fixture.Loop.committed = 0;
    try dsv41.dsparkDraftBatched(m, gpa, &ptrs, &gens, &t1s, false, &want);
    defer freeDrafts(gpa, &want);
    const calls = fixture.Loop.calls;
    try testing.expect(calls > 0);
    try testing.expectEqual(@as(usize, 0), fixture.Loop.committed);
    m.round_cuts = .{ .draft = true, .free = true };
    m.round_cut_plant = plant;
    const n0 = m.round_cut_n;
    var got: [N]dsv41.DsparkDraft = undefined;
    try dsv41.dsparkDraftBatched(m, gpa, &ptrs, &gens, &t1s, false, &got);
    defer freeDrafts(gpa, &got);
    for (want, got) |a, b| {
        try testing.expectEqualSlices(u32, a.ids, b.ids);
        try testing.expectEqualSlices(u32, @ptrCast(a.confidence), @ptrCast(b.confidence));
    }
    try testing.expectEqual(2 * calls, fixture.Loop.calls);
    try testing.expectEqual(n0[0] + 1, m.round_cut_n[0]);
    try testing.expectEqual(n0[1] + 1, m.round_cut_n[1]);
    return fixture.Loop.committed;
}

test "dsv41 draft cuts: a tensor rank's group draft handed over early and its handles let go under it keep 16 states' drafts, and no collective takes rows they committed" {
    if (gpuUnavailable()) return error.SkipZigTest;
    try testing.expectEqual(@as(usize, 0), try roundCutArms(testing.allocator, false));
}

test "dsv41 draft cuts: control: an early hand-over that also commits the rows its sum takes is caught" {
    if (gpuUnavailable() or @import("builtin").os.tag != .macos) return error.SkipZigTest;
    try testing.expect(try roundCutArms(testing.allocator, true) > 0);
}

test "dsv41 draft ahead: a tensor rank's lone draft launched ahead is the lone draft, with the same collectives; another token or state generation is refused and drafted afresh" {
    if (gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    fixture.Loop.join();
    defer fixture.Loop.leave();
    const fx = try fixture.Fixture.initDraft(gpa, .{ .tp = .{ .rank = 1, .size = 2 }, .experts = 8, .vocab = 4096 });
    defer fx.deinit();
    const m = fx.m;
    m.ds_want_conf = true;
    const st = fx.state();
    const t1: u32 = 77;
    fixture.Loop.calls = 0;
    fixture.Loop.committed = 0;
    var want = try dsv41.dsparkDraft(m, gpa, st, t1);
    defer want.deinit(gpa);
    const calls = fixture.Loop.calls;
    try testing.expect(calls > 0);
    try dsv41.launchDraftAhead(m, gpa, st, t1);
    try testing.expect(m.ahead != null);
    var got = (try dsv41.takeDraftAhead(m, gpa, st, t1)).?;
    defer got.deinit(gpa);
    try testing.expectEqualSlices(u32, want.ids, got.ids);
    try testing.expectEqualSlices(u32, @ptrCast(want.confidence), @ptrCast(got.confidence));
    try testing.expectEqual(want.len, got.len);
    try testing.expectEqual(2 * calls, fixture.Loop.calls);
    try testing.expectEqual(@as(usize, 0), fixture.Loop.committed);
    try testing.expect(m.ahead == null and m.ahead_taken == 1);
    // Planted: a launched draft read for another token, or after the state's generation moved, is not taken.
    try dsv41.launchDraftAhead(m, gpa, st, t1);
    try testing.expectEqual(@as(?dsv41.DsparkDraft, null), try dsv41.takeDraftAhead(m, gpa, st, t1 + 1));
    try dsv41.launchDraftAhead(m, gpa, st, t1);
    m.state_gen +%= 1;
    try testing.expectEqual(@as(?dsv41.DsparkDraft, null), try dsv41.takeDraftAhead(m, gpa, st, t1));
    m.state_gen -%= 1;
    try testing.expect(m.ahead == null and m.ahead_dropped == 2 and m.ahead_taken == 1);
    // Nothing launched: the next draft is a fresh one.
    try testing.expectEqual(@as(?dsv41.DsparkDraft, null), try dsv41.takeDraftAhead(m, gpa, st, t1));
}

test "dsv41 draft ahead: a lone draft launched at a lone block of 3 is that block's lone draft, taken only at that block" {
    if (gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    fixture.Loop.join();
    defer fixture.Loop.leave();
    const fx = try fixture.Fixture.initDraft(gpa, .{ .tp = .{ .rank = 1, .size = 2 }, .experts = 8, .vocab = 4096 });
    defer fx.deinit();
    const m = fx.m;
    m.ds_want_conf = true;
    const block = m.ds_block;
    const st = fx.state();
    const t1: u32 = 77;
    m.lone_block = 3;
    defer m.lone_block = 0;
    var want = try dsv41.dsparkDraft(m, gpa, st, t1);
    defer want.deinit(gpa);
    try testing.expectEqual(@as(usize, 4), want.ids.len);
    try dsv41.launchDraftAhead(m, gpa, st, t1);
    var got = (try dsv41.takeDraftAhead(m, gpa, st, t1)).?;
    defer got.deinit(gpa);
    try testing.expectEqualSlices(u32, want.ids, got.ids);
    try testing.expectEqualSlices(u32, @ptrCast(want.confidence), @ptrCast(got.confidence));
    try testing.expectEqual(block, m.ds_block);
    // Planted: launched at 3, read where the next draft is the model's block: let go.
    try dsv41.launchDraftAhead(m, gpa, st, t1);
    m.lone_block = 0;
    try testing.expectEqual(@as(?dsv41.DsparkDraft, null), try dsv41.takeDraftAhead(m, gpa, st, t1));
    try testing.expect(m.ahead == null and m.ahead_dropped == 1 and m.ahead_taken == 1);
}

test "dsv41 draft ahead: a tensor rank's group draft launched ahead gives each state its group draft, in any order and for a subset; a state it did not draft, or another block, is refused" {
    if (gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const N = 16;
    fixture.Loop.join();
    defer fixture.Loop.leave();
    const fx = try fixture.Fixture.initDraft(gpa, .{ .tp = .{ .rank = 1, .size = 2 }, .experts = 8, .vocab = 4096 });
    defer fx.deinit();
    const m = fx.m;
    m.ds_group_block = 3;
    m.ds_want_conf = true;
    var buf: [N - 1]dsv41.State = undefined;
    var ptrs: [N]*dsv41.State = undefined;
    const made = try moreStates(fx, &buf, &ptrs);
    defer for (buf[0..made]) |*st| st.deinit();
    var gens: [N]u64 = undefined;
    var t1s: [N]u32 = undefined;
    for (&gens, &t1s, 0..) |*g, *t, k| {
        g.* = 100 + k;
        t.* = @intCast(13 * k + 5);
    }
    fixture.Loop.calls = 0;
    fixture.Loop.committed = 0;
    var want: [N]dsv41.DsparkDraft = undefined;
    try dsv41.dsparkDraftBatched(m, gpa, &ptrs, &gens, &t1s, false, &want);
    defer freeDrafts(gpa, &want);
    const calls = fixture.Loop.calls;
    try dsv41.launchGroupAhead(m, gpa, &ptrs, &gens, &t1s);
    try testing.expect(m.group_ahead != null);
    // The next round stages 12 of them, in another order.
    const order = [_]usize{ 15, 3, 7, 0, 9, 2, 11, 5, 13, 1, 8, 6 };
    var sts: [order.len]*dsv41.State = undefined;
    var sg: [order.len]u64 = undefined;
    var st1: [order.len]u32 = undefined;
    for (order, &sts, &sg, &st1) |k, *s_, *g, *t| {
        s_.* = ptrs[k];
        g.* = gens[k];
        t.* = t1s[k];
    }
    var got: [order.len]dsv41.DsparkDraft = undefined;
    const launch_ms = (try dsv41.takeGroupAhead(m, gpa, &sts, &sg, &st1, &got)) orelse return error.TestUnexpectedResult;
    defer freeDrafts(gpa, &got);
    try testing.expect(launch_ms > 0);
    for (order, got) |k, g| {
        try testing.expectEqualSlices(u32, want[k].ids, g.ids);
        try testing.expectEqualSlices(u32, @ptrCast(want[k].confidence), @ptrCast(g.confidence));
    }
    try testing.expectEqual(2 * calls, fixture.Loop.calls);
    try testing.expectEqual(@as(usize, 0), fixture.Loop.committed);
    try testing.expect(m.group_ahead == null and m.group_ahead_taken == 1);
    // Planted: a staged state the launch did not draft (another first token), and another block, are refused.
    var none_got: [order.len]dsv41.DsparkDraft = undefined;
    try dsv41.launchGroupAhead(m, gpa, ptrs[0..8], gens[0..8], t1s[0..8]);
    st1[0] +%= 1;
    try testing.expect(try dsv41.takeGroupAhead(m, gpa, sts[0..2], sg[0..2], st1[0..2], none_got[0..2]) == null);
    st1[0] -%= 1;
    try dsv41.launchGroupAhead(m, gpa, ptrs[0..8], gens[0..8], t1s[0..8]);
    m.ds_group_block = 2;
    try testing.expect(try dsv41.takeGroupAhead(m, gpa, sts[1..3], sg[1..3], st1[1..3], none_got[0..2]) == null);
    m.ds_group_block = 3;
    try testing.expect(m.group_ahead == null and m.group_ahead_dropped == 2);
}

test "dsv41 draft block switch: a group draft at a group block of k is the draft of a k-token block, a lone draft keeps the model's" {
    if (gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try fixture.Fixture.initDraft(gpa, .{ .experts = 16, .vocab = 4096 });
    defer fx.deinit();
    const m = fx.m;
    const N = 8;
    var buf: [N - 1]dsv41.State = undefined;
    var ptrs: [N]*dsv41.State = undefined;
    const made = try moreStates(fx, &buf, &ptrs);
    defer for (buf[0..made]) |*st| st.deinit();
    const gens: [N]u64 = @splat(0);
    var t1s: [N]u32 = undefined;
    for (&t1s, 0..) |*t, k| t.* = @intCast((k * 7919 + 13) % m.vocab);
    const block = m.ds_block;
    defer {
        m.ds_block = block;
        m.ds_group_block = 0;
    }
    for ([_]usize{ 3, 4 }) |k| {
        m.ds_group_block = 0;
        m.ds_block = k;
        var want: [N]dsv41.DsparkDraft = undefined;
        try dsv41.dsparkDraftBatched(m, gpa, &ptrs, &gens, &t1s, false, &want);
        defer freeDrafts(gpa, &want);
        m.ds_block = block;
        m.ds_group_block = k;
        try testing.expectEqual(k, dsv41.groupBlock(m));
        var got: [N]dsv41.DsparkDraft = undefined;
        try dsv41.dsparkDraftBatched(m, gpa, &ptrs, &gens, &t1s, false, &got);
        defer freeDrafts(gpa, &got);
        try testing.expectEqual(block, m.ds_block);
        for (want, got) |a, b| {
            try testing.expectEqual(k + 1, b.ids.len);
            try testing.expectEqualSlices(u32, a.ids, b.ids);
        }
        // A lone draft keeps the model's block.
        var lone: [1]dsv41.DsparkDraft = undefined;
        try dsv41.dsparkDraftBatched(m, gpa, ptrs[0..1], gens[0..1], t1s[0..1], false, &lone);
        defer freeDrafts(gpa, &lone);
        try testing.expectEqual(block + 1, lone[0].ids.len);
    }
}

test "dsv41 draft block: 16 states' first k drafts from a 5-row block and from a (k + 1)-row block, bit for bit (DSV41_DRAFT_BLOCK)" {
    // A measurement: it prints what differs for k = 1 to 3, and fails only when the 5-row draft does not repeat itself.
    if (env.get(.DSV41_DRAFT_BLOCK) == null or gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try fixture.Fixture.initDraft(gpa, .{});
    defer fx.deinit();
    const m = fx.m;
    m.ds_want_conf = true;
    const N = dsv41.region_rows;
    var buf: [N - 1]dsv41.State = undefined;
    var ptrs: [N]*dsv41.State = undefined;
    const made = try moreStates(fx, &buf, &ptrs);
    defer for (buf[0..made]) |*st| st.deinit();
    const gens: [N]u64 = @splat(0);
    var t1s: [N]u32 = undefined;
    for (&t1s, 0..) |*t, k| t.* = @intCast((k * 7919 + 13) % m.vocab);
    const block = m.ds_block;
    defer m.ds_block = block;
    var want: [N]dsv41.DsparkDraft = undefined;
    try dsv41.dsparkDraftBatched(m, gpa, &ptrs, &gens, &t1s, true, &want);
    defer freeDrafts(gpa, &want);
    var again: [N]dsv41.DsparkDraft = undefined;
    try dsv41.dsparkDraftBatched(m, gpa, &ptrs, &gens, &t1s, true, &again);
    defer freeDrafts(gpa, &again);
    for (want, again) |a, b| try testing.expectEqualSlices(u32, a.ids, b.ids);
    const V = m.vocab;
    for (1..@min(4, block)) |k| {
        m.ds_block = k + 1;
        var got: [N]dsv41.DsparkDraft = undefined;
        try dsv41.dsparkDraftBatched(m, gpa, &ptrs, &gens, &t1s, true, &got);
        defer freeDrafts(gpa, &got);
        var ids_same: usize = 0;
        var rows_same: usize = 0;
        var conf_same: usize = 0;
        var gap: f32 = 0;
        var first_miss: ?[2]usize = null;
        for (want, got, 0..) |a, b, si| for (0..k) |j| {
            const same_id = a.ids[j + 1] == b.ids[j + 1];
            ids_same += @intFromBool(same_id);
            if (!same_id and first_miss == null) first_miss = .{ si, j };
            const ra = a.logits[j * V ..][0..V];
            const rb = b.logits[j * V ..][0..V];
            rows_same += @intFromBool(std.mem.eql(u32, @ptrCast(ra), @ptrCast(rb)));
            conf_same += @intFromBool(@as(u32, @bitCast(a.confidence[j])) == @as(u32, @bitCast(b.confidence[j])));
            for (ra, rb) |x, y| gap = @max(gap, @abs(x - y));
        };
        const n = N * k;
        std.debug.print("[draft-block] k={d} B={d} vs {d}, {d} states: ids same {d}/{d}, logit rows same {d}/{d} (widest gap {e:.2}), confidences same {d}/{d}", .{ k, k + 1, block, N, ids_same, n, rows_same, n, gap, conf_same, n });
        if (first_miss) |f| std.debug.print(", first id miss at state {d} draft {d}\n", .{ f[0], f[1] }) else std.debug.print("\n", .{});
    }
}

/// States of `fx` at the positions `at` (the first is `fx`'s own state), each with its own random DSpark windows.
fn statesAt(fx: *fixture.Fixture, buf: []dsv41.State, ptrs: []*dsv41.State, at: []const usize) !usize {
    ptrs[0] = fx.state();
    try fx.fillWindows(fx.state(), at[0]);
    var made: usize = 0;
    errdefer for (buf[0..made]) |*st| st.deinit();
    for (buf[0 .. ptrs.len - 1], ptrs[1..], at[1..]) |*st, *p, n| {
        st.* = try dsv41.initState(fx.m, fx.gpa);
        made += 1;
        try fx.fillWindows(st, n);
        p.* = st;
    }
    return made;
}

/// Stage `si`'s projections of `states`' draft rows from a random stream.
fn stageRows(fx: *fixture.Fixture, sc: *dsv41.Scope, si: usize, states: usize) !dsv41.Proj {
    const m = fx.m;
    const x = try sc.keep(try fx.normal(&.{ @intCast(states * m.ds_block), @intCast(m.cfg.hidden_size) }, m.act, 0, 1));
    return dsv41.qkvRows(sc, m, &m.layers[m.n_layers + si], x);
}

/// Stage `si`'s heads of `states` on the host: through the batched call (`stage_attn`), or state by state without it.
fn stageHeadsHost(fx: *fixture.Fixture, sc: *dsv41.Scope, si: usize, states: []const *dsv41.State, rows: dsv41.Proj, batched: bool) ![]f32 {
    const m = fx.m;
    const kernels = m.stage_attn;
    defer m.stage_attn = kernels;
    if (!batched) m.stage_attn = null;
    return dsv41.hostF32(try dsv41.stageHeads(sc, m, &m.layers[m.n_layers + si], si, states, rows, m.ds_block));
}

/// Whether state `k`'s rows of `a` and `b` (each `[states * B, H, hd]`) hold the same bits.
fn sameState(a: []const f32, b: []const f32, states: usize, k: usize) bool {
    const per = a.len / states;
    return std.mem.eql(u32, @ptrCast(a[k * per ..][0..per]), @ptrCast(b[k * per ..][0..per]));
}

/// Replaces the row a ring holds for position `pos` with a random one.
fn plantRow(fx: *fixture.Fixture, ring: *dsv41.Ring, pos: usize) !void {
    const row = try fx.normal(&.{ 1, @intCast(ring.width) }, fx.m.act, 3, 1);
    defer _ = mlx.mlx_array_free(row);
    const slot: c_int = @intCast(pos % ring.cap);
    var up = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice_update(&up, ring.buf, row, &[_]c_int{ slot, 0 }, 2, &[_]c_int{ slot + 1, @intCast(ring.width) }, 2, &[_]c_int{ 1, 1 }, 2, mlx.gpuStream()));
    _ = mlx.mlx_array_free(ring.buf);
    ring.buf = up;
}

test "dsv41 draft attn: 16 states' stage heads from the batched call are each state's own heads, bit for bit, whole and on a tensor rank, with runs of windows" {
    if (gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const N = 16;
    // Every window full; then runs of equal windows (two of 128, two of 60, three of 100, three of 128) between states
    // alone, some under the window.
    const spreads = [_][N]usize{
        .{ 1024, 1061, 1098, 1135, 1172, 1209, 1246, 1283, 1320, 1357, 1394, 1431, 1468, 1505, 1542, 1579 },
        .{ 1024, 1061, 60, 60, 300, 100, 100, 100, 7, 2000, 2001, 2002, 50, 128, 127, 129 },
    };
    for ([_]fixture.DraftOpts{ .{ .experts = 16, .vocab = 4096 }, .{ .experts = 16, .vocab = 4096, .tp = .{ .rank = 1, .size = 2 } } }) |o| {
        const fx = try fixture.Fixture.initDraft(gpa, o);
        defer fx.deinit();
        const m = fx.m;
        try testing.expect(m.stage_attn != null);
        try testing.expectEqual(@as(usize, 5), m.ds_block);
        for (spreads, 0..) |at, case| {
            var buf: [N - 1]dsv41.State = undefined;
            var ptrs: [N]*dsv41.State = undefined;
            const made = try statesAt(fx, &buf, &ptrs, &at);
            defer for (buf[0..made]) |*st| st.deinit();
            for (0..m.n_mtp) |si| {
                var sc = dsv41.Scope.init(gpa, m.s);
                defer sc.deinit();
                const rows = try stageRows(fx, &sc, si, N);
                if (case == 0) try testing.expect(try decode.stage_attn.heads(&sc, m, &m.stage_attn.?, &m.layers[m.n_layers + si], si, &ptrs, rows, m.ds_block) != null);
                const want = try stageHeadsHost(fx, &sc, si, &ptrs, rows, false);
                defer gpa.free(want);
                const got = try stageHeadsHost(fx, &sc, si, &ptrs, rows, true);
                defer gpa.free(got);
                try testing.expectEqual(want.len, got.len);
                for (0..N) |k| if (!sameState(want, got, N, k)) {
                    std.debug.print("[draft-attn] tp={any} case {d} stage {d}: state {d} (n {d}) differs\n", .{ o.tp, case, si, k, at[k] });
                    return error.TestUnexpectedResult;
                };
            }
        }
    }
}

test "dsv41 draft attn: 16 states' drafts at B = 5 with the batched stage attention are the state-by-state drafts: ids, logit rows and confidences bit for bit" {
    if (gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try fixture.Fixture.initDraft(gpa, .{});
    defer fx.deinit();
    const m = fx.m;
    m.ds_want_conf = true;
    try testing.expectEqual(@as(usize, 5), m.ds_block);
    const N = 16;
    var at: [N]usize = undefined;
    for (&at, 0..) |*n, k| n.* = 1024 + 37 * k;
    var buf: [N - 1]dsv41.State = undefined;
    var ptrs: [N]*dsv41.State = undefined;
    const made = try statesAt(fx, &buf, &ptrs, &at);
    defer for (buf[0..made]) |*st| st.deinit();
    const gens: [N]u64 = @splat(0);
    var t1s: [N]u32 = undefined;
    for (&t1s, 0..) |*t, k| t.* = @intCast((k * 7919 + 13) % m.vocab);
    const kernels = m.stage_attn;
    m.stage_attn = null;
    var want: [N]dsv41.DsparkDraft = undefined;
    dsv41.dsparkDraftBatched(m, gpa, &ptrs, &gens, &t1s, true, &want) catch |e| {
        m.stage_attn = kernels;
        return e;
    };
    defer freeDrafts(gpa, &want);
    m.stage_attn = kernels;
    var got: [N]dsv41.DsparkDraft = undefined;
    try dsv41.dsparkDraftBatched(m, gpa, &ptrs, &gens, &t1s, true, &got);
    defer freeDrafts(gpa, &got);
    for (want, got) |a, b| {
        try testing.expectEqualSlices(u32, a.ids, b.ids);
        try testing.expectEqual(a.len, b.len);
        try testing.expect(std.mem.eql(u32, @ptrCast(a.logits), @ptrCast(b.logits)));
        try testing.expect(std.mem.eql(u32, @ptrCast(a.confidence), @ptrCast(b.confidence)));
    }
}

test "dsv41 draft attn control: a row changed inside one state's window moves that state's batched heads alone; one outside every window moves none" {
    if (gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try fixture.Fixture.initDraft(gpa, .{ .experts = 16, .vocab = 4096 });
    defer fx.deinit();
    const m = fx.m;
    const N = 16;
    var at: [N]usize = undefined;
    for (&at, 0..) |*n, k| n.* = 1024 + 37 * k;
    var buf: [N - 1]dsv41.State = undefined;
    var ptrs: [N]*dsv41.State = undefined;
    const made = try statesAt(fx, &buf, &ptrs, &at);
    defer for (buf[0..made]) |*st| st.deinit();
    var sc = dsv41.Scope.init(gpa, m.s);
    defer sc.deinit();
    const rows = try stageRows(fx, &sc, 0, N);
    const want = try stageHeadsHost(fx, &sc, 0, &ptrs, rows, false);
    defer gpa.free(want);
    const W = m.cfg.sliding_window;
    try plantRow(fx, &ptrs[7].ds[0], at[7] - W - 1);
    const outside = try stageHeadsHost(fx, &sc, 0, &ptrs, rows, true);
    defer gpa.free(outside);
    for (0..N) |k| try testing.expect(sameState(want, outside, N, k));
    try plantRow(fx, &ptrs[5].ds[0], at[5] - 1);
    const inside = try stageHeadsHost(fx, &sc, 0, &ptrs, rows, true);
    defer gpa.free(inside);
    for (0..N) |k| try testing.expectEqual(k != 5, sameState(want, inside, N, k));
}

fn nowUs() i64 {
    return iou.nowUsMonotonic(std.Io.Threaded.global_single_threaded.io());
}

fn median(xs: []f64) f64 {
    std.mem.sort(f64, xs, {}, std.sort.asc(f64));
    return xs[xs.len / 2];
}

/// A rank alone: each sum returns its own part and each gather its own part once a rank, so the time is the rank's
/// own work at its shapes, without the link.
const Alone = struct {
    fn sum(x: A) anyerror!A {
        var o = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(&o, x);
        return o;
    }
    fn gather(x: A) anyerror!A {
        const xs: [ranks]A = @splat(x);
        const v = mlx.mlx_vector_array_new_data(&xs, ranks);
        defer _ = mlx.mlx_vector_array_free(v);
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_concatenate_axis(&o, v, 0, mlx.gpuStream()));
        return o;
    }
    fn send(_: []const u64, _: []const usize, _: []const u32, _: usize) anyerror!void {}
};

fn draftMs(fx: *fixture.Fixture, n: usize) !f64 {
    const gpa = fx.gpa;
    var second = try dsv41.initState(fx.m, gpa);
    defer second.deinit();
    try fx.fillWindows(&second, fx.state().n);
    const states = [_]*dsv41.State{ fx.state(), &second };
    const reps = 40;
    var t: [reps]f64 = undefined;
    for (0..reps + 5) |i| {
        var out: [2]dsv41.DsparkDraft = undefined;
        const t0 = nowUs();
        try dsv41.dsparkDraftBatched(fx.m, gpa, states[0..n], (&[_]u64{ 0, 1 })[0..n], (&[_]u32{ 42, 43 })[0..n], false, out[0..n]);
        if (i >= 5) t[i - 5] = @floatFromInt(nowUs() - t0);
        freeDrafts(gpa, out[0..n]);
    }
    return median(&t) / 1e3;
}

test "dsv41 draft ubench: one draft of the release's DSpark stages whole, and as one rank of four's share (DSV41_DEC_UBENCH)" {
    if (!decode.ubenchOn() or gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    dsv41.clusterHooks().tp_sum = &Alone.sum;
    dsv41.clusterHooks().tp_gather = &Alone.gather;
    dsv41.clusterHooks().tp_draft = &Alone.send;
    defer {
        dsv41.clusterHooks().tp_sum = null;
        dsv41.clusterHooks().tp_gather = null;
        dsv41.clusterHooks().tp_draft = null;
    }
    for ([_]?u32{ null, 0, 3 }) |rank| {
        const fx = try fixture.Fixture.initDraft(gpa, .{ .tp = if (rank) |r| .{ .rank = r, .size = ranks } else null });
        defer fx.deinit();
        const stages = fx.m.n_mtp;
        // Twice each, the first warming the kernels; no stages is the tail alone.
        for ([_]usize{ stages, stages, 0 }) |n_stages| for ([_]usize{ 1, 2 }) |n| {
            fx.m.n_mtp = n_stages;
            defer fx.m.n_mtp = stages;
            const ms = try draftMs(fx, n);
            if (rank) |r| {
                std.debug.print("[draft-ubench] tp4 rank={d} stages={d} states={d} ms_per_draft={d:.3} (own work, collectives stubbed)\n", .{ r, n_stages, n, ms });
            } else std.debug.print("[draft-ubench] whole stages={d} states={d} ms_per_draft={d:.3}\n", .{ n_stages, n, ms });
        };
    }
}

/// `Alone` for a rank of two.
const AlonePair = struct {
    fn gather(x: A) anyerror!A {
        const xs: [2]A = @splat(x);
        const v = mlx.mlx_vector_array_new_data(&xs, xs.len);
        defer _ = mlx.mlx_vector_array_free(v);
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_concatenate_axis(&o, v, 0, mlx.gpuStream()));
        return o;
    }
};

/// Median ms of `states`' batched draft, and its profiled stage attention (`ds_attn`) ms a draft.
fn draftAttnMs(fx: *fixture.Fixture, states: []const *dsv41.State) ![2]f64 {
    const gpa = fx.gpa;
    var gens: [dsv41.region_rows]u64 = undefined;
    var t1s: [dsv41.region_rows]u32 = undefined;
    for (gens[0..states.len], t1s[0..states.len], 0..) |*g, *t, k| {
        g.* = k;
        t.* = @intCast(k + 42);
    }
    var out: [dsv41.region_rows]dsv41.DsparkDraft = undefined;
    const reps = 20;
    var t: [reps]f64 = undefined;
    for (0..reps + 3) |i| {
        const t0 = nowUs();
        try dsv41.dsparkDraftBatched(fx.m, gpa, states, gens[0..states.len], t1s[0..states.len], false, out[0..states.len]);
        if (i >= 3) t[i - 3] = @floatFromInt(nowUs() - t0);
        freeDrafts(gpa, out[0..states.len]);
    }
    fx.m.draft_prof = .{ .gpa = gpa, .label = "dsv41-draft-prof" };
    defer fx.m.draft_prof = null;
    const profiled = 8;
    for (0..profiled) |_| {
        try dsv41.dsparkDraftBatched(fx.m, gpa, states, gens[0..states.len], t1s[0..states.len], false, out[0..states.len]);
        freeDrafts(gpa, out[0..states.len]);
    }
    return .{ median(&t) / 1e3, @as(f64, @floatFromInt(fx.m.draft_prof.?.us.get(.ds_attn))) / 1e3 / profiled };
}

test "dsv41 draft attn ubench: 2, 8 and 16 states' draft with the batched stage attention and state by state, whole and as a pair rank (DSV41_DEC_UBENCH)" {
    if (!decode.ubenchOn() or gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    dsv41.clusterHooks().tp_sum = &Alone.sum;
    dsv41.clusterHooks().tp_gather = &AlonePair.gather;
    dsv41.clusterHooks().tp_draft = &Alone.send;
    defer {
        dsv41.clusterHooks().tp_sum = null;
        dsv41.clusterHooks().tp_gather = null;
        dsv41.clusterHooks().tp_draft = null;
    }
    const N = 16;
    for ([_]?u32{ null, 0 }) |rank| {
        const fx = try fixture.Fixture.initDraft(gpa, .{ .tp = if (rank) |r| .{ .rank = r, .size = 2 } else null });
        defer fx.deinit();
        var at: [N]usize = undefined;
        for (&at, 0..) |*n, k| n.* = 1024 + 37 * k;
        var buf: [N - 1]dsv41.State = undefined;
        var ptrs: [N]*dsv41.State = undefined;
        const made = try statesAt(fx, &buf, &ptrs, &at);
        defer for (buf[0..made]) |*st| st.deinit();
        const kernels = fx.m.stage_attn;
        defer fx.m.stage_attn = kernels;
        for ([_]usize{ 2, 8, 16 }) |n| for ([_]bool{ false, true }) |batched| {
            fx.m.stage_attn = if (batched) kernels else null;
            const ms = try draftAttnMs(fx, ptrs[0..n]);
            std.debug.print("[draft-attn-ubench] {s} states={d} attn={s} ms_per_draft={d:.3} ds_attn_profiled_ms={d:.3}\n", .{ if (rank != null) "pair-rank0" else "whole", n, if (batched) "batched" else "per-state", ms[0], ms[1] });
        };
    }
}

test "dsv41 commit early ubench: a pair rank's group commit, a host gap, then the 16-state draft: today, exact, early, both (DSV41_DEC_UBENCH)" {
    if (!decode.ubenchOn() or gpuUnavailable() or !device.naxAvailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const hooks = dsv41.clusterHooks();
    hooks.tp_sum = &Alone.sum;
    hooks.tp_gather = &AlonePair.gather;
    hooks.tp_draft = &Alone.send;
    hooks.tp_commit = &Committed.send;
    defer {
        hooks.tp_sum = null;
        hooks.tp_gather = null;
        hooks.tp_draft = null;
        hooks.tp_commit = null;
    }
    std.debug.print("\n", .{});
    const fx = try fixture.Fixture.initDraft(gpa, .{ .tp = .{ .rank = 0, .size = 2 }, .main_fp8 = true, .pair_line = true });
    defer fx.deinit();
    const m = fx.m;
    m.ds_group_block = 3;
    const was_q = m.qmv_twin;
    const was_r = m.rows_twin;
    const was_b = m.dec_batch;
    var qt = try qtwin.Twin.build();
    defer qt.deinit();
    var rt = try rtwin.Rows.build(.{ .kept = true, .short = true, .wide_kept = true });
    defer rt.deinit();
    m.dec_batch = try dsv41.DecBatch.build();
    m.qmv_twin = qt;
    m.rows_twin = .{ .k = rt, .head = false };
    defer {
        m.dec_batch.?.deinit();
        m.dec_batch = was_b;
        m.qmv_twin = was_q;
        m.rows_twin = was_r;
        m.commit_exact = false;
        m.commit_early = false;
        m.ds_group_block = 0;
    }
    const N = 16;
    var at: [N]usize = undefined;
    for (&at, 0..) |*n, k| n.* = 1024 + 37 * k;
    var buf: [N - 1]dsv41.State = undefined;
    var ptrs: [N]*dsv41.State = undefined;
    const made = try statesAt(fx, &buf, &ptrs, &at);
    defer for (buf[0..made]) |*st| st.deinit();
    const keeps = [N]usize{ 1, 3, 4, 2, 4, 3, 1, 4, 2, 3, 4, 4, 2, 3, 1, 4 };
    var mhs: [N]A = undefined;
    var mh_made: usize = 0;
    defer for (mhs[0..mh_made]) |x| {
        _ = mlx.mlx_array_free(x);
    };
    const width: c_int = @intCast(m.cfg.dsv4_n_dspark_target_layers * m.cfg.hidden_size);
    for (&mhs, keeps) |*mh, keep_n| {
        mh.* = try fx.normal(&.{ @intCast(keep_n), width }, m.act, 0, 1);
        mh_made += 1;
    }
    var gens: [N]u64 = undefined;
    var t1s: [N]u32 = undefined;
    for (&gens, &t1s, 0..) |*g, *t, k| {
        g.* = k;
        t.* = @intCast((k * 7919 + 13) % m.vocab);
    }
    const Arm = enum { none, today, exact, early, both };
    const arms = std.enums.values(Arm);
    // Arms interleaved a rep at a time after a warm-up, so a clock or thermal drift falls on every arm alike.
    for ([_]i64{ 1000, 500 }) |gap_us| {
        const reps = 12;
        var t: [arms.len][reps]f64 = undefined;
        for (0..reps + 2) |rep| for (arms, 0..) |arm, ai| {
            m.commit_exact = arm == .exact or arm == .both;
            m.commit_early = arm == .early or arm == .both;
            if (arm != .none) for (ptrs, mhs) |st, mh| {
                try dsv41.armVerify(st, m.n_layers);
                st.n += @intCast(dim0(mh));
                var h = mlx.mlx_array_new();
                _ = mlx.mlx_array_set(&h, mh);
                st.verify.?.mh = h;
            };
            const t0 = nowUs();
            if (arm != .none) try dsv41.finishVerifyGroup(m, gpa, &ptrs, &gens, &keeps);
            while (nowUs() - t0 < gap_us) {}
            var out: [N]dsv41.DsparkDraft = undefined;
            try dsv41.dsparkDraftBatched(m, gpa, &ptrs, &gens, &t1s, false, &out);
            if (rep >= 2) t[ai][rep - 2] = @floatFromInt(nowUs() - t0);
            freeDrafts(gpa, &out);
        };
        for (arms, &t) |arm, *ta| std.debug.print("[commit-early-ubench] pair-rank0 states=16 rows=45 gap_us={d} arm={s}: commit+gap+draft {d:.3} ms\n", .{ gap_us, @tagName(arm), median(ta) / 1e3 });
    }
}

fn dim0(x: A) usize {
    return @intCast(mlx.getShape(x)[0]);
}

// ── `dsv41-host-early`, `dsv41-host-gaps` ────────────────────────────────

/// Rank 0 of a pair on the draft fixture, its collectives through the CPU stream as a pair's are (`fixture.Loop`), with
/// `n` states at their own positions.
const EarlyDraft = struct {
    fx: *fixture.Fixture,
    buf: [dsv41.region_rows - 1]dsv41.State = undefined,
    ptrs: [dsv41.region_rows]*dsv41.State = undefined,
    made: usize = 0,
    gens: [dsv41.region_rows]u64 = undefined,
    t1s: [dsv41.region_rows]u32 = undefined,

    fn init(e: *EarlyDraft, gpa: std.mem.Allocator, o: fixture.DraftOpts) !void {
        var opts = o;
        opts.tp = .{ .rank = 0, .size = 2 };
        e.* = .{ .fx = try fixture.Fixture.initDraft(gpa, opts) };
        errdefer e.fx.deinit();
        var at: [dsv41.region_rows]usize = undefined;
        for (&at, &e.gens, &e.t1s, 0..) |*n, *g, *t, k| {
            n.* = 1024 + 37 * k;
            g.* = k;
            t.* = @intCast((k * 7919 + 13) % e.fx.m.vocab);
        }
        e.made = try statesAt(e.fx, &e.buf, &e.ptrs, &at);
        dsv41.clusterHooks().tp_draft = &Alone.send;
        fixture.Loop.join();
    }

    fn deinit(e: *EarlyDraft) void {
        fixture.Loop.leave();
        dsv41.clusterHooks().tp_draft = null;
        for (e.buf[0..e.made]) |*st| st.deinit();
        e.fx.deinit();
    }

    /// `n` states' draft with the draft handed over as `how`: the collectives it issued and those that took committed rows.
    fn draft(e: *EarlyDraft, n: usize, how: @TypeOf(e.fx.m.early.draft), out: []dsv41.DsparkDraft) ![2]usize {
        const m = e.fx.m;
        m.early.draft = how;
        defer m.early.draft = .off;
        fixture.Loop.calls = 0;
        fixture.Loop.committed = 0;
        try dsv41.dsparkDraftBatched(m, e.fx.gpa, e.ptrs[0..n], e.gens[0..n], e.t1s[0..n], false, out[0..n]);
        return .{ fixture.Loop.calls, fixture.Loop.committed };
    }
};

test "dsv41 host early: a draft handed to the GPU stage by stage drafts the same ids and confidences, bit for bit, one state and 16, and no collective takes rows it committed" {
    if (gpuUnavailable() or @import("builtin").os.tag != .macos) return error.SkipZigTest;
    const gpa = testing.allocator;
    var e: EarlyDraft = undefined;
    try e.init(gpa, .{ .experts = 16, .vocab = 4096 });
    defer e.deinit();
    const m = e.fx.m;
    m.ds_want_conf = true;
    for ([_]usize{ 1, 16 }) |n| {
        var want: [dsv41.region_rows]dsv41.DsparkDraft = undefined;
        const off = try e.draft(n, .off, &want);
        defer freeDrafts(gpa, want[0..n]);
        const c0 = m.early.draft_commits;
        var got: [dsv41.region_rows]dsv41.DsparkDraft = undefined;
        const on = try e.draft(n, .stages, &got);
        defer freeDrafts(gpa, got[0..n]);
        try testing.expectEqual(@as(u64, m.n_mtp), m.early.draft_commits - c0);
        try testing.expect(off[0] > 0);
        try testing.expectEqual(off[0], on[0]);
        try testing.expectEqual(@as(usize, 0), off[1]);
        try testing.expectEqual(@as(usize, 0), on[1]);
        // `dsv41-read-cpu` on top: the ids and confidences read through the CPU stream are the same words.
        m.read_cpu = true;
        defer m.read_cpu = false;
        const r0 = m.cpu_reads;
        var read: [dsv41.region_rows]dsv41.DsparkDraft = undefined;
        const cpu = try e.draft(n, .stages, &read);
        defer freeDrafts(gpa, read[0..n]);
        try testing.expectEqual(@as(u64, 2), m.cpu_reads - r0);
        try testing.expectEqual(off[0], cpu[0]);
        try testing.expectEqual(@as(usize, 0), cpu[1]);
        var peak: f32 = 0;
        for (want[0..n], got[0..n], read[0..n]) |a, b, c| {
            for ([_]dsv41.DsparkDraft{ b, c }) |x| {
                try testing.expectEqualSlices(u32, a.ids, x.ids);
                try testing.expectEqual(a.len, x.len);
                try testing.expect(std.mem.eql(u32, @ptrCast(a.confidence), @ptrCast(x.confidence)));
            }
            for (a.confidence) |v| peak = @max(peak, @abs(v));
        }
        try testing.expect(peak > 0);
    }
}

test "dsv41 host early: control: a draft that commits a stage's attention output, its sum's own rows, is caught" {
    if (gpuUnavailable() or @import("builtin").os.tag != .macos) return error.SkipZigTest;
    const gpa = testing.allocator;
    var e: EarlyDraft = undefined;
    try e.init(gpa, .{ .experts = 16, .vocab = 4096 });
    defer e.deinit();
    var got: [dsv41.region_rows]dsv41.DsparkDraft = undefined;
    const planted = try e.draft(2, .sum_rows, &got);
    defer freeDrafts(gpa, got[0..2]);
    try testing.expect(planted[1] > 0);
}

/// Rank 1 of a pair (`initPairRank`) with 16 states after short prompts, twice over the same tokens.
const EarlyVerify = struct {
    const N = 16;
    const vocab = 32768;
    fx: *fixture.Fixture,
    sets: [2][N]dsv41.State = undefined,
    made: usize = 0,

    fn init(e: *EarlyVerify, gpa: std.mem.Allocator) !void {
        e.* = .{ .fx = try fixture.Fixture.initPairRank(gpa, .{ .rank = 1, .size = 2 }, 16, vocab) };
        errdefer e.fx.deinit();
        fixture.Loop.join();
        errdefer fixture.Loop.leave();
        errdefer for (0..e.made) |i| e.sets[i / N][i % N].deinit();
        for (&e.sets) |*set| for (set, 0..) |*st, s| {
            var prompt: [140]u32 = undefined;
            const len = 5 + 9 * s;
            for (prompt[0..len], 0..) |*t, i| t.* = @intCast((i * 7919 + 13 + s * 104729) % vocab);
            st.* = try dsv41.initState(e.fx.m, gpa);
            e.made += 1;
            _ = mlx.mlx_array_free(try dsv41.extend(e.fx.m, gpa, st, prompt[0..len], .last));
        };
    }

    fn deinit(e: *EarlyVerify) void {
        for (0..e.made) |i| e.sets[i / N][i % N].deinit();
        fixture.Loop.leave();
        e.fx.deinit();
    }

    /// Set `set`'s states verify `rows` rows each with the early commit `early`: the logits (caller frees), the
    /// collectives issued and those that took committed rows. Every row is kept.
    fn verify(e: *EarlyVerify, set: usize, rows: usize, round: usize, early: bool) !struct { logits: []f32, calls: usize, committed: usize } {
        const m = e.fx.m;
        const gpa = e.fx.gpa;
        m.early.verify = early;
        defer m.early.verify = false;
        var blocks: [N][4]u32 = undefined;
        var chunks: [N][]const u32 = undefined;
        var ptrs: [N]*dsv41.State = undefined;
        const gens: [N]u64 = @splat(0);
        for (&blocks, &chunks, &ptrs, &e.sets[set], 0..) |*b, *ch, *p, *st, s| {
            for (b, 0..) |*t, j| t.* = @intCast((s * 131 + j * 977 + round * 7 + 1) % vocab);
            ch.* = b[0..rows];
            p.* = st;
        }
        fixture.Loop.calls = 0;
        fixture.Loop.committed = 0;
        const l = try dsv41.extendBatched(m, gpa, &ptrs, &gens, &chunks, true);
        defer _ = mlx.mlx_array_free(l);
        const logits = try dsv41.hostF32(l);
        errdefer gpa.free(logits);
        dsv41.hostRead(m, .group_verify);
        const calls = fixture.Loop.calls;
        const committed = fixture.Loop.committed;
        for (ptrs) |st| try dsv41.finishVerify(m, gpa, st, rows);
        return .{ .logits = logits, .calls = calls, .committed = committed };
    }

    /// Set `set`'s states verify `rows[s]` rows each (`verifies`), or step one row each, under `whole`: the logits (caller
    /// frees), the collectives issued and those that took committed rows. Every row is kept.
    fn batch(e: *EarlyVerify, set: usize, rows: *const [N]usize, round: usize, verifies: bool, whole: @FieldType(dsv41.Dsv41Model, "verify_whole")) !struct { logits: []f32, calls: usize, committed: usize } {
        const m = e.fx.m;
        const gpa = e.fx.gpa;
        m.verify_whole = whole;
        defer m.verify_whole = .off;
        var blocks: [N][4]u32 = undefined;
        var chunks: [N][]const u32 = undefined;
        var ptrs: [N]*dsv41.State = undefined;
        const gens: [N]u64 = @splat(0);
        for (&blocks, &chunks, &ptrs, &e.sets[set], rows, 0..) |*b, *ch, *p, *st, r, s| {
            for (b, 0..) |*t, j| t.* = @intCast((s * 131 + j * 977 + round * 7 + 1) % vocab);
            ch.* = b[0..r];
            p.* = st;
        }
        fixture.Loop.calls = 0;
        fixture.Loop.committed = 0;
        const l = try dsv41.extendBatched(m, gpa, &ptrs, &gens, &chunks, verifies);
        defer _ = mlx.mlx_array_free(l);
        const logits = try dsv41.hostF32(l);
        errdefer gpa.free(logits);
        dsv41.hostRead(m, .group_verify);
        const calls = fixture.Loop.calls;
        const committed = fixture.Loop.committed;
        if (verifies) for (ptrs, rows) |st, r| try dsv41.finishVerify(m, gpa, st, r);
        return .{ .logits = logits, .calls = calls, .committed = committed };
    }
};

test "dsv41 verify whole: 16 states' group verify of 1 to 4 rows a state and their plain step, the stream and mix built whole, give every row's logits bit for bit over four calls, the same collectives, none on committed rows; the whole stream with two rows traded is caught" {
    if (gpuUnavailable() or @import("builtin").os.tag != .macos) return error.SkipZigTest;
    const gpa = testing.allocator;
    var e: EarlyVerify = undefined;
    try e.init(gpa);
    defer e.deinit();
    const N = EarlyVerify.N;
    for (0..4) |round| {
        // Three ragged verifies, then a plain step; each call starts from the states the calls before left.
        const verify = round < 3;
        var rows: [N]usize = undefined;
        for (&rows, 0..) |*r, s| r.* = if (verify) 1 + (s * 3 + round) % 4 else 1;
        const off = try e.batch(0, &rows, round, verify, .off);
        defer gpa.free(off.logits);
        const on = try e.batch(1, &rows, round, verify, .on);
        defer gpa.free(on.logits);
        try testing.expect(off.calls > 0);
        try testing.expectEqual(off.calls, on.calls);
        try testing.expectEqual(@as(usize, 0), on.committed);
        var peak: f32 = 0;
        for (off.logits) |v| peak = @max(peak, @abs(v));
        try testing.expect(peak > 0);
        try testing.expect(std.mem.eql(u32, @ptrCast(off.logits), @ptrCast(on.logits)));
    }
    // Planted: the whole stream's first two rows traded, the states' rows as today: the first layer reads the whole.
    const two: [N]usize = @splat(2);
    const a = try e.batch(0, &two, 9, true, .off);
    defer gpa.free(a.logits);
    const b = try e.batch(1, &two, 9, true, .planted);
    defer gpa.free(b.logits);
    try testing.expect(!std.mem.eql(u32, @ptrCast(a.logits), @ptrCast(b.logits)));
}

test "dsv41 host early: a group verify whose first layer hands its projections over early gives every row's logits bit for bit at 32, 48 and 64 rows, and no collective takes rows it committed" {
    if (gpuUnavailable() or @import("builtin").os.tag != .macos) return error.SkipZigTest;
    const gpa = testing.allocator;
    var e: EarlyVerify = undefined;
    try e.init(gpa);
    defer e.deinit();
    const m = e.fx.m;
    for ([_]usize{ 2, 3, 4 }, 0..) |rows, round| {
        const off = try e.verify(0, rows, round, false);
        defer gpa.free(off.logits);
        const c0 = m.early.verify_commits;
        const on = try e.verify(1, rows, round, true);
        defer gpa.free(on.logits);
        try testing.expectEqual(@as(u64, 1), m.early.verify_commits - c0);
        try testing.expect(off.calls > 0);
        try testing.expectEqual(off.calls, on.calls);
        try testing.expectEqual(@as(usize, 0), off.committed);
        try testing.expectEqual(@as(usize, 0), on.committed);
        var peak: f32 = 0;
        for (off.logits) |v| peak = @max(peak, @abs(v));
        try testing.expect(peak > 0);
        try testing.expect(std.mem.eql(u32, @ptrCast(off.logits), @ptrCast(on.logits)));
    }
    // Planted control: the second set one token apart moves the logits, so the comparison reads them.
    const a = try e.verify(0, 2, 7, false);
    defer gpa.free(a.logits);
    const b = try e.verify(1, 2, 8, false);
    defer gpa.free(b.logits);
    try testing.expect(!std.mem.eql(u32, @ptrCast(a.logits), @ptrCast(b.logits)));
}

test "dsv41 verify whole ubench: a pair rank's group verify of 16 states, from its call to its first commit and to its logits, today and with the stream and mix built whole (DSV41_DEC_UBENCH)" {
    if (!decode.ubenchOn() or gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    if (env.get(.MLX_METAL_FAST_SYNCH) == null) env.set(.MLX_METAL_FAST_SYNCH, "1");
    var e: EarlyVerify = undefined;
    try e.init(gpa);
    defer e.deinit();
    const m = e.fx.m;
    const N = EarlyVerify.N;
    m.early.verify = true;
    defer m.early.verify = false;
    // 58 rows (10 states of 4, 6 of 3, a held-out wave's round) and 32.
    for ([_]usize{ 10, 0 }) |fours| {
        var rows: [N]usize = undefined;
        for (&rows, 0..) |*r, s| r.* = if (s < fours) 4 else if (fours == 0) 2 else 3;
        var first: [2][15]f64 = undefined;
        var call: [2][15]f64 = undefined;
        for (0..first[0].len + 3) |i| for (0..2) |arm| {
            m.gaps = .{ .every = 1 << 30 };
            defer m.gaps = .{};
            const t0 = nowUs();
            const r = try e.batch(arm, &rows, i, true, if (arm == 1) .on else .off);
            gpa.free(r.logits);
            if (i >= 3) {
                first[arm][i - 3] = @floatFromInt(m.gaps.first_us - t0);
                call[arm][i - 3] = @floatFromInt(nowUs() - t0);
            }
        };
        var R: usize = 0;
        for (rows) |r| R += r;
        std.debug.print("\n[verify-whole] R={d}: first commit today {d:.0} us, whole {d:.0} us\n", .{ R, median(&first[0]), median(&first[1]) });
        std.debug.print("\n[verify-whole] R={d}: call to logits today {d:.3} ms, whole {d:.3} ms (two layers)\n", .{ R, median(&call[0]) / 1e3, median(&call[1]) / 1e3 });
    }
}

test "dsv41 read cpu: a group verify's and a lone verify's greedy ids read through the CPU stream are the ids read from the GPU" {
    if (gpuUnavailable() or @import("builtin").os.tag != .macos) return error.SkipZigTest;
    const gpa = testing.allocator;
    var e: EarlyVerify = undefined;
    try e.init(gpa);
    defer e.deinit();
    const m = e.fx.m;
    const N = EarlyVerify.N;
    m.head_argmax_gather = true;
    var got: [2][]i32 = undefined;
    var lone: [2][]i32 = undefined;
    var made: usize = 0;
    defer for (got[0..made], lone[0..made]) |a, b| {
        gpa.free(a);
        gpa.free(b);
    };
    for (0..2) |set| {
        m.read_cpu = set == 1;
        defer m.read_cpu = false;
        const r0 = m.cpu_reads;
        var blocks: [N][3]u32 = undefined;
        var chunks: [N][]const u32 = undefined;
        var ptrs: [N]*dsv41.State = undefined;
        const gens: [N]u64 = @splat(0);
        for (&blocks, &chunks, &ptrs, &e.sets[set], 0..) |*b, *ch, *p, *st, s| {
            for (b, 0..) |*t, j| t.* = @intCast((s * 131 + j * 977 + 1) % EarlyVerify.vocab);
            ch.* = b;
            p.* = st;
        }
        const ids = try dsv41.extendBatchedOutput(m, gpa, &ptrs, &gens, &chunks, true, dsv41.HeadPicks{});
        const group = blk: {
            defer _ = mlx.mlx_array_free(ids);
            break :blk try dsv41.hostI32(ids);
        };
        errdefer gpa.free(group);
        for (ptrs) |st| try dsv41.finishVerify(m, gpa, st, 3);
        // A lone verify of 6 rows on the first state.
        const st = &e.sets[set][0];
        try dsv41.armVerify(st, m.n_layers);
        const l = try dsv41.extend(m, gpa, st, &.{ 11, 222, 3333, 4444, 555, 66 }, .greedy_ids);
        const one = blk: {
            defer _ = mlx.mlx_array_free(l);
            break :blk try dsv41.hostI32(l);
        };
        errdefer gpa.free(one);
        try dsv41.finishVerify(m, gpa, st, 6);
        try testing.expectEqual(@as(u64, if (set == 1) 2 else 0), m.cpu_reads - r0);
        got[set] = group;
        lone[set] = one;
        made += 1;
    }
    try testing.expectEqual(@as(usize, 3 * N), got[0].len);
    try testing.expectEqual(@as(usize, 6), lone[0].len);
    try testing.expectEqualSlices(i32, got[0], got[1]);
    try testing.expectEqualSlices(i32, lone[0], lone[1]);
    // The ids are not one constant: a read of the wrong words would show.
    var distinct = false;
    for (got[0]) |v| distinct = distinct or v != got[0][0];
    try testing.expect(distinct);
}

test "dsv41 host gaps ubench: a pair rank's draft and group verify, whole and handed over early, with the host's gap, build and wait (DSV41_DEC_UBENCH)" {
    if (!decode.ubenchOn() or gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    if (env.get(.MLX_METAL_FAST_SYNCH) == null) env.set(.MLX_METAL_FAST_SYNCH, "1");
    var lines: [2048]u8 = undefined;
    {
        // The release's stages, experts and vocabulary; one state and 16 (a group drafts 3 of the block's 5).
        var e: EarlyDraft = undefined;
        try e.init(gpa, .{});
        defer e.deinit();
        const m = e.fx.m;
        m.ds_want_conf = true;
        for ([_]usize{ 1, 16 }) |n| {
            m.ds_group_block = if (n > 1) 3 else 0;
            for ([_]bool{ false, true, false, true }) |early| {
                m.gaps = .{ .every = 1 << 30 };
                var t: [24]f64 = undefined;
                for (0..t.len + 4) |i| {
                    // The host's own work between a read-back and the next draft, as a round has it.
                    const w0 = nowUs();
                    while (nowUs() - w0 < 300) {}
                    if (i == 4) m.gaps = .{ .every = 1 << 30, .read_us = nowUs() - 300 };
                    var out: [dsv41.region_rows]dsv41.DsparkDraft = undefined;
                    const t0 = nowUs();
                    _ = try e.draft(n, if (early) .stages else .off, &out);
                    if (i >= 4) t[i - 4] = @floatFromInt(nowUs() - t0);
                    freeDrafts(gpa, out[0..n]);
                }
                std.debug.print("[host-gaps-ubench] draft states={d} early={} median_ms={d:.3} (a 300 us host pause before each draft is in gap_us)\n", .{ n, early, median(&t) / 1e3 });
                if (m.gaps.take(&lines)) |l| std.debug.print("{s}", .{l});
            }
        }
        m.gaps = .{};
    }
    {
        // Two layers of a pair rank: the verify's own length is not a round's, its gap to the first commit is.
        var e: EarlyVerify = undefined;
        try e.init(gpa);
        defer e.deinit();
        const m = e.fx.m;
        for ([_]usize{ 1, 3, 4 }) |rows| for ([_]bool{ false, true, false, true }) |early| {
            m.gaps = .{ .every = 1 << 30 };
            var t: [12]f64 = undefined;
            for (0..t.len + 3) |i| {
                const w0 = nowUs();
                while (nowUs() - w0 < 300) {}
                if (i == 3) m.gaps = .{ .every = 1 << 30, .read_us = nowUs() - 300 };
                const t0 = nowUs();
                const r = try e.verify(@intFromBool(early), rows, i, early);
                if (i >= 3) t[i - 3] = @floatFromInt(nowUs() - t0);
                gpa.free(r.logits);
            }
            std.debug.print("[host-gaps-ubench] group verify rows={d} early={} median_ms={d:.3} (two layers; 300 us host pause before each)\n", .{ 16 * rows, early, median(&t) / 1e3 });
            if (m.gaps.take(&lines)) |l| std.debug.print("{s}", .{l});
        };
        m.gaps = .{};
    }
}

/// One profiled-or-not draft split on the host's clock: the graph built, handed to the GPU, and read.
const HostSplit = struct { build: f64, submit: f64, wait: f64 };

fn draftHostSplit(fx: *fixture.Fixture, states: []const *dsv41.State, t1s: []const u32) !HostSplit {
    const reps = 20;
    var b: [reps]f64 = undefined;
    var s: [reps]f64 = undefined;
    var w: [reps]f64 = undefined;
    for (0..reps + 3) |i| {
        var sc = dsv41.Scope.init(fx.gpa, fx.m.s);
        defer sc.deinit();
        const t0 = nowUs();
        const g = try dsv41.batchGraph(&sc, fx.m, fx.gpa, states, t1s, false);
        const t1 = nowUs();
        const v = mlx.mlx_vector_array_new_data(&[_]A{g.ids}, 1);
        defer _ = mlx.mlx_vector_array_free(v);
        try mlx.check(mlx.mlx_async_eval(v));
        const t2 = nowUs();
        try mlx.check(mlx.mlx_eval(v));
        const t3 = nowUs();
        if (i >= 3) {
            b[i - 3] = @floatFromInt(t1 - t0);
            s[i - 3] = @floatFromInt(t2 - t1);
            w[i - 3] = @floatFromInt(t3 - t2);
        }
    }
    return .{ .build = median(&b) / 1e3, .submit = median(&s) / 1e3, .wait = median(&w) / 1e3 };
}

test "dsv41 draft stages ubench: a pair rank's batched draft by stage and by host step, 1 to 16 states at blocks of 3 and 5 (DSV41_DEC_UBENCH)" {
    if (!decode.ubenchOn() or gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    dsv41.clusterHooks().tp_sum = &Alone.sum;
    dsv41.clusterHooks().tp_gather = &AlonePair.gather;
    dsv41.clusterHooks().tp_draft = &Alone.send;
    defer {
        dsv41.clusterHooks().tp_sum = null;
        dsv41.clusterHooks().tp_gather = null;
        dsv41.clusterHooks().tp_draft = null;
    }
    const N = 16;
    const fx = try fixture.Fixture.initDraft(gpa, .{ .tp = .{ .rank = 0, .size = 2 }, .pair_line = true });
    defer fx.deinit();
    const m = fx.m;
    var at: [N]usize = undefined;
    for (&at, 0..) |*n, k| n.* = 1024 + 37 * k;
    var buf: [N - 1]dsv41.State = undefined;
    var ptrs: [N]*dsv41.State = undefined;
    const made = try statesAt(fx, &buf, &ptrs, &at);
    defer for (buf[0..made]) |*st| st.deinit();
    var gens: [N]u64 = undefined;
    var t1s: [N]u32 = undefined;
    for (&gens, &t1s, 0..) |*g, *t, k| {
        g.* = k;
        t.* = @intCast((k * 7919 + 13) % m.vocab);
    }
    const block = m.ds_block;
    defer m.ds_block = block;
    // The best decode string's `dsv41-hc-mix-decode=pad`: it reaches the draft's 17 to 64 rows too.
    m.hc_mix_decode = true;
    m.hc_mix_pad = true;
    const Case = struct { n: usize, b: usize, join: decode.stage_attn.Join = .{}, ctx: ?usize = null, ragged: bool = false, gemm: bool = false, sm: bool = false };
    const both: decode.stage_attn.Join = .{ .qk = true, .pv = true };
    defer m.stage_join = .{};
    for ([_]Case{ .{ .n = 16, .b = 3 }, .{ .n = 16, .b = 3 }, .{ .n = 16, .b = 3, .join = both }, .{ .n = 16, .b = 3, .join = .{ .qk = true } }, .{ .n = 16, .b = 3, .join = .{ .pv = true } }, .{ .n = 16, .b = 3 }, .{ .n = 16, .b = 3, .join = both }, .{ .n = 12, .b = 3 }, .{ .n = 8, .b = 3 }, .{ .n = 8, .b = 3, .join = both }, .{ .n = 4, .b = 3 }, .{ .n = 16, .b = 5 }, .{ .n = 16, .b = 5, .join = both }, .{ .n = 1, .b = 5 }, .{ .n = 16, .b = 3, .ctx = 24 }, .{ .n = 16, .b = 3, .ctx = 24, .ragged = true }, .{ .n = 16, .b = 3, .ctx = 70 }, .{ .n = 16, .b = 3, .ctx = 70, .ragged = true }, .{ .n = 16, .b = 3, .ctx = 48 }, .{ .n = 16, .b = 3, .ctx = 48, .ragged = true }, .{ .n = 8, .b = 3, .ctx = 24 }, .{ .n = 8, .b = 3, .ctx = 24, .ragged = true }, .{ .n = 16, .b = 3, .gemm = true }, .{ .n = 16, .b = 3 }, .{ .n = 16, .b = 3, .gemm = true }, .{ .n = 8, .b = 3, .gemm = true }, .{ .n = 16, .b = 5, .gemm = true }, .{ .n = 16, .b = 3, .ctx = 24, .gemm = true }, .{ .n = 16, .b = 3, .ctx = 70, .gemm = true }, .{ .n = 16, .b = 3, .ctx = 48, .gemm = true }, .{ .n = 16, .b = 3 }, .{ .n = 16, .b = 3, .gemm = true }, .{ .n = 16, .b = 3, .gemm = true, .sm = true }, .{ .n = 16, .b = 3 }, .{ .n = 16, .b = 3, .gemm = true }, .{ .n = 16, .b = 3, .gemm = true, .sm = true }, .{ .n = 16, .b = 3, .ctx = 24, .gemm = true, .sm = true }, .{ .n = 16, .b = 3, .ctx = 70, .gemm = true, .sm = true }, .{ .n = 8, .b = 3, .gemm = true, .sm = true }, .{ .n = 16, .b = 5, .gemm = true, .sm = true }, .{ .n = 1, .b = 5 }, .{ .n = 1, .b = 5, .gemm = true, .sm = true }, .{ .n = 1, .b = 5 }, .{ .n = 1, .b = 5, .gemm = true, .sm = true } }) |c| {
        m.ds_block = c.b;
        m.stage_join = c.join;
        m.stage_ragged = c.ragged or c.gemm;
        m.stage_gemm = if (c.gemm) .on else .off;
        m.stage_softmax = if (c.sm) .on else .off;
        defer m.stage_ragged = false;
        defer m.stage_gemm = .off;
        defer m.stage_softmax = .off;
        // `ctx`: contexts under the window, two tokens apart from it (a wave's early rounds); else full windows.
        for (ptrs[0..N], 0..) |st, k| try fx.fillWindows(st, if (c.ctx) |c0| c0 + 2 * k else at[k]);
        m.ds_group_block = 0;
        const states = ptrs[0..c.n];
        var out: [N]dsv41.DsparkDraft = undefined;
        const reps = 30;
        var t: [reps]f64 = undefined;
        for (0..reps + 4) |i| {
            const t0 = nowUs();
            try dsv41.dsparkDraftBatched(m, gpa, states, gens[0..c.n], t1s[0..c.n], false, out[0..c.n]);
            if (i >= 4) t[i - 4] = @floatFromInt(nowUs() - t0);
            freeDrafts(gpa, out[0..c.n]);
        }
        const hs = try draftHostSplit(fx, states, t1s[0..c.n]);
        m.draft_prof = .{ .gpa = gpa, .label = "dsv41-draft-prof" };
        defer m.draft_prof = null;
        const profiled = 12;
        for (0..profiled) |_| {
            try dsv41.dsparkDraftBatched(m, gpa, states, gens[0..c.n], t1s[0..c.n], false, out[0..c.n]);
            freeDrafts(gpa, out[0..c.n]);
        }
        const p = &m.draft_prof.?;
        std.debug.print("[draft-stages] ctx={d} ragged={} gemm={} sm={} states={d} block={d} rows={d} join={s}{s} ms_per_draft={d:.3} build={d:.3} submit={d:.3} wait={d:.3} | profiled:", .{ c.ctx orelse 1024, c.ragged, c.gemm, c.sm, c.n, c.b, c.n * c.b, if (c.join.qk) "qk" else "-", if (c.join.pv) "pv" else "-", median(&t) / 1e3, hs.build, hs.submit, hs.wait });
        var total: f64 = 0;
        for (std.enums.values(dsv41.DecodeProf.Stage)) |stage| {
            const us = p.us.get(stage);
            if (us == 0 or stage == .between) continue;
            const ms = @as(f64, @floatFromInt(us)) / 1e3 / profiled;
            total += ms;
            std.debug.print(" {s}={d:.3}", .{ @tagName(stage), ms });
        }
        std.debug.print(" total={d:.3}\n", .{total});
    }
}

test "dsv41 lone draft block ubench: a pair rank's lone draft at blocks of 5, 4, 3 and 2 under the served lone switches (DSV41_DEC_UBENCH)" {
    if (!decode.ubenchOn() or gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    dsv41.clusterHooks().tp_sum = &Alone.sum;
    dsv41.clusterHooks().tp_gather = &AlonePair.gather;
    dsv41.clusterHooks().tp_draft = &Alone.send;
    defer {
        dsv41.clusterHooks().tp_sum = null;
        dsv41.clusterHooks().tp_gather = null;
        dsv41.clusterHooks().tp_draft = null;
    }
    const diag = env.override(.MLX_SERVE_DIAG, "dsv41-markov-shard,dsv41-moe-act-rows");
    defer diag.restore();
    const fx = try fixture.Fixture.initDraft(gpa, .{ .tp = .{ .rank = 0, .size = 2 }, .pair_line = true });
    defer fx.deinit();
    const m = fx.m;
    const block = m.ds_block;
    defer m.ds_block = block;
    const blocks = [_]usize{ 5, 4, 3, 2 };
    const passes = 3;
    var med: [passes][blocks.len]f64 = undefined;
    for (0..passes) |pass| for (blocks, 0..) |b, bi| {
        m.ds_block = b;
        const reps = 30;
        var t: [reps]f64 = undefined;
        for (0..reps + 4) |i| {
            const t0 = nowUs();
            var d = try dsv41.dsparkDraft(m, gpa, fx.state(), @intCast((i * 7919 + 13) % m.vocab));
            if (i >= 4) t[i - 4] = @floatFromInt(nowUs() - t0);
            try testing.expect(d.len <= b);
            d.deinit(gpa);
        }
        med[pass][bi] = median(&t) / 1e3;
    };
    std.debug.print("\n[lone-block] markov_shard={} ms by block 5/4/3/2, pass by pass:", .{m.markov_shard});
    for (med) |row| std.debug.print(" {d:.3}/{d:.3}/{d:.3}/{d:.3}", .{ row[0], row[1], row[2], row[3] });
    std.debug.print("\n", .{});
}

test "dsv41 draft pace ubench: a pair rank's 16-state group draft on XA's switches, served, and behind GPU work that outlasts its build: the GPU time the host's pace leaves idle (DSV41_DEC_UBENCH)" {
    if (!decode.ubenchOn() or gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const diag = env.override(.MLX_SERVE_DIAG, dsv41.xa_decode_diag);
    defer diag.restore();
    if (env.get(.MLX_METAL_FAST_SYNCH) == null) env.set(.MLX_METAL_FAST_SYNCH, "1");
    fixture.Loop.join();
    defer fixture.Loop.leave();
    dsv41.clusterHooks().tp_draft = &Alone.send;
    defer dsv41.clusterHooks().tp_draft = null;
    const N = 16;
    const fx = try fixture.Fixture.initDraft(gpa, .{ .tp = .{ .rank = 0, .size = 2 }, .pair_line = true });
    defer fx.deinit();
    const m = fx.m;
    var at: [N]usize = undefined;
    for (&at, 0..) |*n, k| n.* = 1024 + 37 * k;
    var buf: [N - 1]dsv41.State = undefined;
    var ptrs: [N]*dsv41.State = undefined;
    const made = try statesAt(fx, &buf, &ptrs, &at);
    defer for (buf[0..made]) |*st| st.deinit();
    var gens: [N]u64 = undefined;
    var t1s: [N]u32 = undefined;
    for (&gens, &t1s, 0..) |*g, *t, k| {
        g.* = k;
        t.* = @intCast((k * 7919 + 13) % m.vocab);
    }
    if (m.ds_group_block == 0) m.ds_group_block = 3;
    std.debug.print("\n[draft-pace] config: group block {d}, host early {s}, stage gemm {s}, softmax {s}, draft free {}\n", .{ m.ds_group_block, @tagName(m.early.draft), @tagName(m.stage_gemm), @tagName(m.stage_softmax), m.round_cuts.free });
    const reps = 15;
    const busy_n = 12;
    // Arm 3: served right after MLX's pool is returned, as the engine does every 256 tokens a slot. Arm 4: served right
    // after the products ran to their end, the GPU's clock up and its queue empty (a busy round's next pass).
    var t: [5][reps]f64 = undefined;
    var clear_us: [reps]f64 = undefined;
    var pool_mb: [reps]f64 = undefined;
    var first: [reps]f64 = undefined;
    var host: [reps]f64 = undefined;
    for (0..reps + 4) |i| for (0..5) |arm| {
        var out: [N]dsv41.DsparkDraft = undefined;
        var busy: A = .{ .ctx = null };
        defer if (busy.ctx != null) {
            _ = mlx.mlx_array_free(busy);
        };
        if (arm == 3) {
            var pool: usize = 0;
            _ = mlx.mlx_get_cache_memory(&pool);
            const c0 = nowUs();
            _ = mlx.mlx_clear_cache();
            if (i >= 4) {
                clear_us[i - 4] = @floatFromInt(nowUs() - c0);
                pool_mb[i - 4] = @as(f64, @floatFromInt(pool)) / (1 << 20);
            }
        }
        if (arm == 4) {
            const warm = try dsv41.busyChainForTest(fx, m.s, busy_n);
            defer _ = mlx.mlx_array_free(warm);
            try dsv41.evalAll(&.{warm});
        }
        const t0 = nowUs();
        if (arm == 1 or arm == 2) busy = try dsv41.busyChainForTest(fx, m.s, busy_n);
        if (arm == 1) {
            try dsv41.evalAll(&.{busy});
        } else {
            // The host-gaps timer stamps the draft's first and last commits.
            m.gaps = .{ .every = 1 << 30 };
            defer m.gaps = .{};
            const tb = nowUs();
            try dsv41.dsparkDraftBatched(m, gpa, &ptrs, &gens, &t1s, false, &out);
            if (arm == 0 and i >= 4) {
                first[i - 4] = @floatFromInt(m.gaps.first_us - tb);
                host[i - 4] = @floatFromInt(m.gaps.last_us - tb);
            }
            freeDrafts(gpa, &out);
        }
        if (i >= 4) t[arm][i - 4] = @floatFromInt(nowUs() - t0);
    };
    const served = median(&t[0]);
    const busy = median(&t[1]);
    const behind = median(&t[2]);
    std.debug.print("\n[draft-pace] states={d} rows={d}: served {d:.3} ms, first commit {d:.3}, last {d:.3}\n", .{ N, N * m.ds_group_block, served / 1e3, median(&first) / 1e3, median(&host) / 1e3 });
    std.debug.print("\n[draft-pace] behind {d} products {d:.3} ms, alone {d:.3}: GPU and read {d:.3} ms, idle {d:.3} ms\n", .{ busy_n, behind / 1e3, busy / 1e3, (behind - busy) / 1e3, (served - (behind - busy)) / 1e3 });
    std.debug.print("\n[draft-pace] warm (right after {d} products ran): served {d:.3} ms, {d:.3} over the GPU and read\n", .{ busy_n, median(&t[4]) / 1e3, (median(&t[4]) - (behind - busy)) / 1e3 });
    std.debug.print("\n[draft-pace] pool {d:.0} MB returned in {d:.0} us, then served {d:.3} ms ({d:.3} over served)\n", .{ median(&pool_mb), median(&clear_us), median(&t[3]) / 1e3, (median(&t[3]) - served) / 1e3 });
}

/// Words of `a` and `b` (f32 copies of equal length) that differ, and the widest gap.
fn wordsApart(a: []const f32, b: []const f32) struct { usize, f32 } {
    var n: usize = 0;
    var gap: f32 = 0;
    for (a, b) |x, y| {
        if (@as(u32, @bitCast(x)) != @as(u32, @bitCast(y))) n += 1;
        gap = @max(gap, @abs(x - y));
    }
    return .{ n, gap };
}

test "dsv41 draft words: a stage's linears at a draft's row counts against the rows twin and against MLX's own call on other row counts (DSV41_DEC_UBENCH)" {
    // A measurement: it prints which calls give a row the same words; it fails on nothing.
    if (env.get(.DSV41_DEC_UBENCH) == null or gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try fixture.Fixture.initDraft(gpa, .{ .experts = 16, .vocab = 4096, .tp = .{ .rank = 0, .size = 2 }, .pair_line = true });
    defer fx.deinit();
    const m = fx.m;
    const ly = &m.layers[m.n_layers];
    var twin = try rtwin.Rows.build(.{});
    defer twin.deinit();
    var kept = try rtwin.Rows.build(.{ .kept = true, .wide_kept = true });
    defer kept.deinit();
    const Named = struct { name: []const u8, l: *const dsv41.Lin };
    var lins: [4]Named = undefined;
    var nl: usize = 0;
    if (ly.q_kv) |*f| {
        lins[nl] = .{ .name = "q_kv", .l = f };
        nl += 1;
    } else {
        lins[0] = .{ .name = "wq_a", .l = &ly.wq_a };
        lins[1] = .{ .name = "wkv", .l = &ly.wkv };
        nl = 2;
    }
    lins[nl] = .{ .name = "wq_b", .l = &ly.wq_b };
    nl += 1;
    lins[nl] = .{ .name = "wo_b", .l = &ly.wo_b };
    nl += 1;
    for (lins[0..nl]) |ln| {
        const K: usize = @intCast(4 * mlx.getShape(ln.l.w)[1]);
        for ([_]usize{ 5, 6, 9, 15, 16, 17, 24, 32, 45, 48, 80 }) |R| {
            var sc = dsv41.Scope.init(gpa, m.s);
            defer sc.deinit();
            const x = try sc.keep(try fx.normal(&.{ @intCast(R), @intCast(K) }, .bfloat16, 0, 1));
            const whole = try dsv41.hostF32(try ln.l.apply(&sc, x));
            defer gpa.free(whole);
            const N = whole.len / R;
            // The same rows from MLX's call on the first 16 of them, on the last R - 1, and on rows doubled to 2 R.
            const head_rows = @min(R, 16);
            const first = try dsv41.hostF32(try ln.l.apply(&sc, try sc.slice(x, 0, 0, head_rows)));
            defer gpa.free(first);
            const tail = try dsv41.hostF32(try ln.l.apply(&sc, try sc.slice(x, 0, 1, R)));
            defer gpa.free(tail);
            const twice = try dsv41.hostF32(try ln.l.apply(&sc, try sc.concat(&.{ x, x }, 0)));
            defer gpa.free(twice);
            const a16 = wordsApart(whole[0 .. head_rows * N], first);
            const a1 = wordsApart(whole[N..], tail);
            const a2 = wordsApart(whole, twice[0 .. R * N]);
            std.debug.print("[draft-words] {s} K={d} N={d} rows={d}: vs MLX first {d} rows apart {d} (gap {e:.2}); vs MLX rows 1.. apart {d}; vs MLX 2x rows apart {d}", .{ ln.name, K, N, R, head_rows, a16[0], a16[1], a1[0], a2[0] });
            inline for (.{ &twin, &kept }, .{ "twin", "kept" }) |t, tname| {
                if (try t.fp8(m.s, x, ln.l.w, ln.l.s)) |y| {
                    const got = try dsv41.hostF32(try sc.keep(y));
                    defer gpa.free(got);
                    const d = wordsApart(whole, got);
                    std.debug.print("; vs {s} apart {d} (gap {e:.2})", .{ tname, d[0], d[1] });
                } else std.debug.print("; {s} declined", .{tname});
            }
            std.debug.print("\n", .{});
        }
    }
}

test "dsv41 draft attn join: which of the stage attention's batched products give each state its own call's words, whole and on a pair rank, blocks of 3 and 5" {
    // A measurement: one line an arm, the states whose heads differ from the per-state products'. It fails on nothing.
    if (gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const N = 16;
    const spreads = [_][N]usize{
        .{ 1024, 1061, 1098, 1135, 1172, 1209, 1246, 1283, 1320, 1357, 1394, 1431, 1468, 1505, 1542, 1579 },
        .{ 60, 60, 60, 60, 100, 100, 100, 100, 7, 7, 7, 7, 127, 127, 127, 127 },
    };
    for ([_]fixture.DraftOpts{ .{ .experts = 16, .vocab = 4096 }, .{ .experts = 16, .vocab = 4096, .tp = .{ .rank = 1, .size = 2 } } }) |o| {
        const fx = try fixture.Fixture.initDraft(gpa, o);
        defer fx.deinit();
        const m = fx.m;
        const block = m.ds_block;
        defer m.ds_block = block;
        defer m.stage_join = .{};
        for ([_]usize{ 3, 5, 1, 2, 4 }) |B| for (spreads, 0..) |at, case| for ([_]usize{ 16, 9, 2 }) |n| {
            m.ds_block = B;
            var buf: [N - 1]dsv41.State = undefined;
            var ptrs: [N]*dsv41.State = undefined;
            const made = try statesAt(fx, &buf, &ptrs, &at);
            defer for (buf[0..made]) |*st| st.deinit();
            // The mixed case in runs of four equal windows: the first run of `n` states.
            const run = if (case == 0) n else @min(n, 4);
            var sc = dsv41.Scope.init(gpa, m.s);
            defer sc.deinit();
            const rows = try stageRows(fx, &sc, 0, run);
            m.stage_join = .{};
            const want = try stageHeadsHost(fx, &sc, 0, ptrs[0..run], rows, true);
            defer gpa.free(want);
            for ([_]decode.stage_attn.Join{ .{ .qk = true }, .{ .pv = true }, .{ .qk = true, .pv = true } }) |jn| {
                m.stage_join = jn;
                const got = try stageHeadsHost(fx, &sc, 0, ptrs[0..run], rows, true);
                defer gpa.free(got);
                var differ: usize = 0;
                for (0..run) |k| differ += @intFromBool(!sameState(want, got, run, k));
                const d = wordsApart(want, got);
                std.debug.print("[draft-attn-join] tp={s} B={d} window={d} states={d} join={s}{s}: states that differ {d}, words {d} of {d} (gap {e:.2})\n", .{ if (o.tp != null) "pair" else "whole", B, @min(at[0], m.cfg.sliding_window), run, if (jn.qk) "qk" else "", if (jn.pv) "pv" else "", differ, d[0], want.len, d[1] });
            }
        };
    }
}

/// What one draft piece builds from the prepared inputs: the arrays its evaluation ends on (at most 3).
const Piece = enum { pre_norm, qkv, heads, attn_out, expand_norm, route, shared, experts, moe, expand, tail };

const PieceCtx = struct {
    fx: *fixture.Fixture,
    states: []const *dsv41.State,
    B: usize,
    x: A,
    pre: A,
    pa: dsv41.Normed,
    rows: dsv41.Proj,
    heads: A,
    h: A,
    pf: dsv41.Staged,
    y: A,
    firsts: A,

    fn build(c: *const PieceCtx, sc: *dsv41.Scope, piece: Piece, out: *[3]A) !usize {
        const m = c.fx.m;
        const li = m.n_layers;
        const ly = &m.layers[li];
        switch (piece) {
            .pre_norm => {
                const r = try dsv41.hcPreNorm(sc, m, c.x, c.pre, &ly.hc_attn, ly.attn_norm);
                out.* = .{ r.h, r.sp.pre, r.sp.comb };
                return 3;
            },
            .qkv => {
                const r = try dsv41.qkvRows(sc, m, ly, c.pa.h);
                out.* = .{ r.q, r.kv, r.qr };
                return 3;
            },
            .heads => out[0] = try dsv41.stageHeads(sc, m, ly, 0, c.states, c.rows, c.B),
            .attn_out => out[0] = try dsv41.attnOutRoped(sc, m, ly, c.heads),
            .expand_norm => {
                const r = try dsv41.hcExpandPreNorm(sc, m, c.x, c.h, &c.pa.sp, c.pa.sp.pre, &ly.hc_ffn, ly.ffn_norm);
                out.* = .{ r.x1, r.h, r.sp.comb };
                return 3;
            },
            .route => {
                const r = try dsv41.route(sc, m, ly, c.pf.h, .{ .ctx = null });
                out.* = .{ r.idx, r.wts, r.wts };
                return 2;
            },
            .shared => out[0] = try dsv41.shared(sc, m, ly, c.pf.h),
            .experts => {
                const r = try dsv41.route(sc, m, ly, c.pf.h, .{ .ctx = null });
                out[0] = try dsv41.moePartial(sc, m, ly, c.pf.h, r.idx, r.wts);
            },
            .moe => out[0] = try dsv41.moe(sc, m, li, c.pf.h, .{ .ctx = null }),
            .expand => out[0] = try dsv41.hcExpand(sc, c.pf.x1, c.y, &c.pf.sp),
            .tail => {
                const g = try dsv41.draftTail(sc, m, c.x, c.pre, c.firsts, false, false);
                out[0] = g.ids;
            },
        }
        return 1;
    }

    /// Median us of one `piece`: `n` instances built and evaluated together.
    fn us(c: *const PieceCtx, piece: Piece, n: usize) !f64 {
        var times: [9]f64 = undefined;
        for (0..3 + times.len) |rep| {
            var sc = dsv41.Scope.init(c.fx.gpa, c.fx.m.s);
            defer sc.deinit();
            var ev: [3 * 8]A = undefined;
            var k: usize = 0;
            const t0 = nowUs();
            for (0..n) |_| {
                var out: [3]A = undefined;
                const got = try c.build(&sc, piece, &out);
                @memcpy(ev[k..][0..got], out[0..got]);
                k += got;
            }
            try dsv41.evalAll(ev[0..k]);
            if (rep >= 3) times[rep - 3] = @as(f64, @floatFromInt(nowUs() - t0)) / @as(f64, @floatFromInt(n));
        }
        return median(&times);
    }
};

test "dsv41 draft pieces ubench: each piece of a pair rank's draft stage alone, 16 states at a block of 3 and one state at 5 (DSV41_DEC_UBENCH)" {
    if (!decode.ubenchOn() or gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    dsv41.clusterHooks().tp_sum = &Alone.sum;
    dsv41.clusterHooks().tp_gather = &AlonePair.gather;
    dsv41.clusterHooks().tp_draft = &Alone.send;
    defer {
        dsv41.clusterHooks().tp_sum = null;
        dsv41.clusterHooks().tp_gather = null;
        dsv41.clusterHooks().tp_draft = null;
    }
    const N = 16;
    const fx = try fixture.Fixture.initDraft(gpa, .{ .tp = .{ .rank = 0, .size = 2 }, .pair_line = true });
    defer fx.deinit();
    const m = fx.m;
    var at: [N]usize = undefined;
    for (&at, 0..) |*n, k| n.* = 1024 + 37 * k;
    var buf: [N - 1]dsv41.State = undefined;
    var ptrs: [N]*dsv41.State = undefined;
    const made = try statesAt(fx, &buf, &ptrs, &at);
    defer for (buf[0..made]) |*st| st.deinit();
    const block = m.ds_block;
    defer m.ds_block = block;
    defer m.stage_join = .{};
    // The best decode string's `dsv41-hc-mix-decode=pad`: it reaches the draft's 17 to 64 rows too.
    m.hc_mix_decode = true;
    m.hc_mix_pad = true;
    const Case = struct { n: usize, b: usize, join: bool = false, gemm: bool = false };
    defer m.stage_gemm = .off;
    defer m.stage_ragged = false;
    for ([_]Case{ .{ .n = 16, .b = 3 }, .{ .n = 16, .b = 3, .join = true }, .{ .n = 16, .b = 3, .gemm = true }, .{ .n = 8, .b = 3 }, .{ .n = 5, .b = 3 }, .{ .n = 1, .b = 5 } }) |cs| {
        m.ds_block = cs.b;
        m.stage_join = if (cs.join) .{ .qk = true, .pv = true } else .{};
        m.stage_gemm = if (cs.gemm) .on else .off;
        m.stage_ragged = cs.gemm;
        const R = cs.n * cs.b;
        const c = &m.cfg;
        const ly = &m.layers[m.n_layers];
        var sc = dsv41.Scope.init(gpa, m.s);
        defer sc.deinit();
        const x = try sc.keep(try fx.normal(&.{ @intCast(R), @intCast(c.dsv4_hc_mult), @intCast(c.hidden_size) }, m.act, 0, 1));
        const pre = try dsv41.onehotPre(&sc, m, R);
        const pa = try dsv41.hcPreNorm(&sc, m, x, pre, &ly.hc_attn, ly.attn_norm);
        const rows = try dsv41.qkvRows(&sc, m, ly, pa.h);
        const heads = try dsv41.stageHeads(&sc, m, ly, 0, ptrs[0..cs.n], rows, cs.b);
        const h = try dsv41.tpSum(&sc, m, try dsv41.attnOutRoped(&sc, m, ly, heads));
        const pf = try dsv41.hcExpandPreNorm(&sc, m, x, h, &pa.sp, pa.sp.pre, &ly.hc_ffn, ly.ffn_norm);
        const y = try dsv41.moe(&sc, m, m.n_layers, pf.h, .{ .ctx = null });
        var firsts_v: [N]i32 = undefined;
        for (&firsts_v, 0..) |*f, k| f.* = @intCast((k * 7919 + 13) % m.vocab);
        const firsts = try sc.ints(firsts_v[0..cs.n], &.{@intCast(cs.n)});
        try dsv41.evalAll(&.{ x, pre, pa.h, pa.sp.pre, pa.sp.post, pa.sp.comb, rows.q, rows.kv, rows.qr, heads, h, pf.x1, pf.h, pf.sp.pre, pf.sp.post, pf.sp.comb, y, firsts });
        const ctx: PieceCtx = .{ .fx = fx, .states = ptrs[0..cs.n], .B = cs.b, .x = x, .pre = pre, .pa = pa, .rows = rows, .heads = heads, .h = h, .pf = pf, .y = y, .firsts = firsts };
        std.debug.print("[draft-pieces] states={d} block={d} rows={d} join={} gemm={}:", .{ cs.n, cs.b, R, cs.join, cs.gemm });
        var stage: f64 = 0;
        for (std.enums.values(Piece)) |piece| {
            const one = try ctx.us(piece, 1);
            const four = try ctx.us(piece, 4);
            std.debug.print(" {s}={d:.0}/{d:.0}", .{ @tagName(piece), one, four });
            if (piece != .tail and piece != .route and piece != .shared and piece != .experts) stage += four;
        }
        std.debug.print(" us (alone / each of 4 at once); a stage's pieces sum {d:.0} us\n", .{stage});
    }
}

/// Positions whose windows differ: short contexts (rows of at most 64 keys at a block of 3 or 5), ones between that
/// and the full window, and a mix of both with full windows.
const ragged_spreads = [_][16]usize{
    .{ 5, 9, 14, 20, 23, 27, 31, 36, 40, 44, 47, 51, 53, 55, 57, 59 },
    .{ 62, 66, 71, 75, 80, 84, 89, 93, 98, 102, 107, 111, 116, 120, 125, 127 },
    .{ 30, 45, 59, 60, 61, 62, 70, 100, 127, 128, 500, 20, 21, 58, 1024, 90 },
    .{ 1, 2, 3, 300, 300, 126, 127, 128, 129, 64, 63, 62, 61, 60, 59, 58 },
};

test "dsv41 draft attn ragged: states whose windows differ take the batched stage attention with each state's own heads, bit for bit, whole and on a pair rank, blocks of 3 and 5" {
    if (gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const N = 16;
    for ([_]fixture.DraftOpts{ .{ .experts = 16, .vocab = 4096 }, .{ .experts = 16, .vocab = 4096, .tp = .{ .rank = 1, .size = 2 } } }) |o| {
        const fx = try fixture.Fixture.initDraft(gpa, o);
        defer fx.deinit();
        const m = fx.m;
        const block = m.ds_block;
        defer m.ds_block = block;
        defer m.stage_ragged = false;
        for ([_]usize{ 3, 5 }) |B| for (ragged_spreads, 0..) |at, case| {
            m.ds_block = B;
            var buf: [N - 1]dsv41.State = undefined;
            var ptrs: [N]*dsv41.State = undefined;
            const made = try statesAt(fx, &buf, &ptrs, &at);
            defer for (buf[0..made]) |*st| st.deinit();
            for (0..m.n_mtp) |si| {
                var sc = dsv41.Scope.init(gpa, m.s);
                defer sc.deinit();
                const rows = try stageRows(fx, &sc, si, N);
                m.stage_ragged = false;
                const want = try stageHeadsHost(fx, &sc, si, &ptrs, rows, false);
                defer gpa.free(want);
                m.stage_ragged = true;
                // The first two cases are one sum class each: the whole run is one call.
                if (case < 2) try testing.expect(try decode.stage_attn.heads(&sc, m, &m.stage_attn.?, &m.layers[m.n_layers + si], si, &ptrs, rows, B) != null);
                const got = try stageHeadsHost(fx, &sc, si, &ptrs, rows, true);
                defer gpa.free(got);
                try testing.expectEqual(want.len, got.len);
                for (0..N) |k| if (!sameState(want, got, N, k)) {
                    std.debug.print("[draft-attn-ragged] tp={any} B={d} case {d} stage {d}: state {d} (n {d}) differs\n", .{ o.tp, B, case, si, k, at[k] });
                    return error.TestUnexpectedResult;
                };
            }
        };
    }
}

test "dsv41 draft attn ragged: 16 states' drafts with windows that differ are the state-by-state drafts: ids, logit rows and confidences bit for bit" {
    if (gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try fixture.Fixture.initDraft(gpa, .{ .experts = 16, .vocab = 4096 });
    defer fx.deinit();
    const m = fx.m;
    m.ds_want_conf = true;
    const N = 16;
    const block = m.ds_block;
    defer m.ds_block = block;
    defer m.stage_ragged = false;
    const gens: [N]u64 = @splat(0);
    var t1s: [N]u32 = undefined;
    for (&t1s, 0..) |*t, k| t.* = @intCast((k * 7919 + 13) % m.vocab);
    for ([_]usize{ 3, 5 }) |B| for (ragged_spreads) |at| {
        m.ds_block = B;
        var buf: [N - 1]dsv41.State = undefined;
        var ptrs: [N]*dsv41.State = undefined;
        const made = try statesAt(fx, &buf, &ptrs, &at);
        defer for (buf[0..made]) |*st| st.deinit();
        m.stage_ragged = false;
        var want: [N]dsv41.DsparkDraft = undefined;
        try dsv41.dsparkDraftBatched(m, gpa, &ptrs, &gens, &t1s, true, &want);
        defer freeDrafts(gpa, &want);
        m.stage_ragged = true;
        var got: [N]dsv41.DsparkDraft = undefined;
        try dsv41.dsparkDraftBatched(m, gpa, &ptrs, &gens, &t1s, true, &got);
        defer freeDrafts(gpa, &got);
        for (want, got) |a, b| {
            try testing.expectEqualSlices(u32, a.ids, b.ids);
            try testing.expectEqual(a.len, b.len);
            try testing.expect(std.mem.eql(u32, @ptrCast(a.logits), @ptrCast(b.logits)));
            try testing.expect(std.mem.eql(u32, @ptrCast(a.confidence), @ptrCast(b.confidence)));
        }
    };
}

test "dsv41 draft attn ragged control: a pad of +inf instead of -inf moves the heads of the padded states and of no other" {
    if (gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try fixture.Fixture.initDraft(gpa, .{ .experts = 16, .vocab = 4096 });
    defer fx.deinit();
    const m = fx.m;
    const N = 16;
    defer m.stage_ragged = false;
    defer m.stage_ragged_plant = false;
    for (ragged_spreads[0..2]) |at| {
        var buf: [N - 1]dsv41.State = undefined;
        var ptrs: [N]*dsv41.State = undefined;
        const made = try statesAt(fx, &buf, &ptrs, &at);
        defer for (buf[0..made]) |*st| st.deinit();
        var sc = dsv41.Scope.init(gpa, m.s);
        defer sc.deinit();
        const rows = try stageRows(fx, &sc, 0, N);
        m.stage_ragged = true;
        m.stage_ragged_plant = false;
        const want = try stageHeadsHost(fx, &sc, 0, &ptrs, rows, true);
        defer gpa.free(want);
        m.stage_ragged_plant = true;
        const got = try stageHeadsHost(fx, &sc, 0, &ptrs, rows, true);
        defer gpa.free(got);
        // The run's longest window (the last state's) has no pad; every other state has one.
        for (0..N) |k| try testing.expectEqual(k == N - 1, sameState(want, got, N, k));
    }
}

const full_spread = [16]usize{ 1024, 1061, 1098, 1135, 1172, 1209, 1246, 1283, 1320, 1357, 1394, 1431, 1468, 1505, 1542, 1579 };

test "dsv41 draft attn gemm: the products' launch gives every state its own heads, bit for bit, whole and on a pair rank, blocks of 3 and 5, windows full and of several lengths" {
    if (gpuUnavailable() or !device.naxAvailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const N = 16;
    for ([_]fixture.DraftOpts{ .{ .experts = 16, .vocab = 4096 }, .{ .experts = 16, .vocab = 4096, .tp = .{ .rank = 1, .size = 2 } } }) |o| {
        const fx = try fixture.Fixture.initDraft(gpa, o);
        defer fx.deinit();
        const m = fx.m;
        const block = m.ds_block;
        defer m.ds_block = block;
        defer m.stage_ragged = false;
        defer m.stage_gemm = .off;
        const H = m.cfg.num_attention_heads;
        for ([_]usize{ 3, 5 }) |B| for ([_][N]usize{full_spread} ++ ragged_spreads, 0..) |at, case| {
            m.ds_block = B;
            var buf: [N - 1]dsv41.State = undefined;
            var ptrs: [N]*dsv41.State = undefined;
            const made = try statesAt(fx, &buf, &ptrs, &at);
            defer for (buf[0..made]) |*st| st.deinit();
            for (0..m.n_mtp) |si| {
                var sc = dsv41.Scope.init(gpa, m.s);
                defer sc.deinit();
                const rows = try stageRows(fx, &sc, si, N);
                m.stage_ragged = false;
                m.stage_gemm = .off;
                const want = try stageHeadsHost(fx, &sc, si, &ptrs, rows, false);
                defer gpa.free(want);
                m.stage_ragged = true;
                m.stage_gemm = .on;
                const calls = decode.stage_attn.gemm_calls;
                const got = try stageHeadsHost(fx, &sc, si, &ptrs, rows, true);
                defer gpa.free(got);
                const served = decode.stage_attn.gemmServes(true, device.tf32Matmul(), B * H, m.cfg.sliding_window + B, m.cfg.head_dim);
                try testing.expectEqual(served, decode.stage_attn.gemm_calls > calls);
                for (0..N) |k| if (!sameState(want, got, N, k)) {
                    std.debug.print("[draft-attn-gemm] tp={any} B={d} case {d} stage {d}: state {d} (n {d}) differs\n", .{ o.tp, B, case, si, k, at[k] });
                    return error.TestUnexpectedResult;
                };
                // The softmax's terms in one launch too.
                m.stage_softmax = .on;
                defer m.stage_softmax = .off;
                const fused = try stageHeadsHost(fx, &sc, si, &ptrs, rows, true);
                defer gpa.free(fused);
                for (0..N) |k| if (!sameState(want, fused, N, k)) {
                    std.debug.print("[draft-attn-gemm] softmax: tp={any} B={d} case {d} stage {d}: state {d} (n {d}) differs\n", .{ o.tp, B, case, si, k, at[k] });
                    return error.TestUnexpectedResult;
                };
            }
        };
    }
}

test "dsv41 draft attn gemm: 16 states' drafts through the products' launch are the state-by-state drafts: ids, logit rows and confidences bit for bit" {
    if (gpuUnavailable() or !device.naxAvailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try fixture.Fixture.initDraft(gpa, .{ .experts = 16, .vocab = 4096 });
    defer fx.deinit();
    const m = fx.m;
    m.ds_want_conf = true;
    const N = 16;
    const block = m.ds_block;
    defer m.ds_block = block;
    defer m.stage_ragged = false;
    defer m.stage_gemm = .off;
    const gens: [N]u64 = @splat(0);
    var t1s: [N]u32 = undefined;
    for (&t1s, 0..) |*t, k| t.* = @intCast((k * 7919 + 13) % m.vocab);
    for ([_][N]usize{ full_spread, ragged_spreads[0], ragged_spreads[2] }) |at| {
        m.ds_block = 3;
        var buf: [N - 1]dsv41.State = undefined;
        var ptrs: [N]*dsv41.State = undefined;
        const made = try statesAt(fx, &buf, &ptrs, &at);
        defer for (buf[0..made]) |*st| st.deinit();
        const kernels = m.stage_attn;
        m.stage_attn = null;
        m.stage_ragged = false;
        m.stage_gemm = .off;
        var want: [N]dsv41.DsparkDraft = undefined;
        dsv41.dsparkDraftBatched(m, gpa, &ptrs, &gens, &t1s, true, &want) catch |e| {
            m.stage_attn = kernels;
            return e;
        };
        defer freeDrafts(gpa, &want);
        m.stage_attn = kernels;
        m.stage_ragged = true;
        m.stage_gemm = .on;
        m.stage_softmax = .on;
        defer m.stage_softmax = .off;
        const calls = decode.stage_attn.gemm_calls;
        var got: [N]dsv41.DsparkDraft = undefined;
        try dsv41.dsparkDraftBatched(m, gpa, &ptrs, &gens, &t1s, true, &got);
        defer freeDrafts(gpa, &got);
        try testing.expect(decode.stage_attn.gemm_calls > calls);
        for (want, got) |a, b| {
            try testing.expectEqualSlices(u32, a.ids, b.ids);
            try testing.expectEqual(a.len, b.len);
            try testing.expect(std.mem.eql(u32, @ptrCast(a.logits), @ptrCast(b.logits)));
            try testing.expect(std.mem.eql(u32, @ptrCast(a.confidence), @ptrCast(b.confidence)));
        }
    }
}

test "dsv41 draft attn gemm control: the logits summed in one pass over K, not MLX's two halves, move some state's heads" {
    if (gpuUnavailable() or !device.naxAvailable() or !device.tf32Matmul()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try fixture.Fixture.initDraft(gpa, .{ .experts = 16, .vocab = 4096, .tp = .{ .rank = 1, .size = 2 } });
    defer fx.deinit();
    const m = fx.m;
    const N = 16;
    defer m.stage_gemm = .off;
    var buf: [N - 1]dsv41.State = undefined;
    var ptrs: [N]*dsv41.State = undefined;
    const made = try statesAt(fx, &buf, &ptrs, &full_spread);
    defer for (buf[0..made]) |*st| st.deinit();
    var sc = dsv41.Scope.init(gpa, m.s);
    defer sc.deinit();
    const rows = try stageRows(fx, &sc, 0, N);
    m.stage_gemm = .on;
    const want = try stageHeadsHost(fx, &sc, 0, &ptrs, rows, true);
    defer gpa.free(want);
    m.stage_gemm = .plant;
    const got = try stageHeadsHost(fx, &sc, 0, &ptrs, rows, true);
    defer gpa.free(got);
    var moved: usize = 0;
    for (0..N) |k| moved += @intFromBool(!sameState(want, got, N, k));
    std.debug.print("[draft-attn-gemm] control: {d} of {d} states' heads moved\n", .{ moved, N });
    try testing.expect(moved > 0);
    // The softmax's control: every row's sum doubled moves every state.
    m.stage_gemm = .on;
    m.stage_softmax = .plant;
    defer m.stage_softmax = .off;
    const no_sink = try stageHeadsHost(fx, &sc, 0, &ptrs, rows, true);
    defer gpa.free(no_sink);
    for (0..N) |k| try testing.expect(!sameState(want, no_sink, N, k));
}

test "dsv41 draft attn gemm switch: a load under the switch builds the launch, joins windows of several lengths and drafts the ids of a load without it" {
    if (gpuUnavailable() or !device.naxAvailable() or !device.tf32Matmul()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const N = 16;
    const opts: fixture.DraftOpts = .{ .experts = 16, .vocab = 4096, .tp = .{ .rank = 0, .size = 2 } };
    dsv41.clusterHooks().tp_sum = &Alone.sum;
    dsv41.clusterHooks().tp_gather = &AlonePair.gather;
    dsv41.clusterHooks().tp_draft = &Alone.send;
    defer {
        dsv41.clusterHooks().tp_sum = null;
        dsv41.clusterHooks().tp_gather = null;
        dsv41.clusterHooks().tp_draft = null;
    }
    const gens: [N]u64 = @splat(0);
    var t1s: [N]u32 = undefined;
    for (&t1s, 0..) |*t, k| t.* = @intCast((k * 7919 + 13) % opts.vocab);
    var ids: [2][N * 4]u32 = undefined;
    for ([_][:0]const u8{ "", "dsv41-draft-attn-gemm=sm" }, 0..) |diag, arm| {
        const d = env.override(.MLX_SERVE_DIAG, diag);
        defer d.restore();
        const fx = try fixture.Fixture.initDraft(gpa, opts);
        defer fx.deinit();
        const m = fx.m;
        try testing.expectEqual(arm == 1, m.stage_gemm == .on);
        try testing.expectEqual(arm == 1, m.stage_softmax == .on);
        try testing.expectEqual(arm == 1, m.stage_ragged);
        m.ds_block = 3;
        var buf: [N - 1]dsv41.State = undefined;
        var ptrs: [N]*dsv41.State = undefined;
        // Seeded alike in both loads: the same windows.
        const made = try statesAt(fx, &buf, &ptrs, &ragged_spreads[2]);
        defer for (buf[0..made]) |*st| st.deinit();
        const calls = decode.stage_attn.gemm_calls;
        var out: [N]dsv41.DsparkDraft = undefined;
        try dsv41.dsparkDraftBatched(m, gpa, &ptrs, &gens, &t1s, false, &out);
        defer freeDrafts(gpa, &out);
        try testing.expectEqual(arm == 1, decode.stage_attn.gemm_calls > calls);
        for (out, 0..) |o, k| @memcpy(ids[arm][k * 4 ..][0..4], o.ids[0..4]);
    }
    try testing.expectEqualSlices(u32, &ids[0], &ids[1]);
}

test "dsv41 draft attn gemm lone: one state's heads and draft through the two launches are its own chain's, bit for bit, whole and on a pair rank" {
    if (gpuUnavailable() or !device.naxAvailable() or !device.tf32Matmul()) return error.SkipZigTest;
    const gpa = testing.allocator;
    for ([_]fixture.DraftOpts{ .{ .experts = 16, .vocab = 4096 }, .{ .experts = 16, .vocab = 4096, .tp = .{ .rank = 1, .size = 2 } } }) |o| {
        const fx = try fixture.Fixture.initDraft(gpa, o);
        defer fx.deinit();
        const m = fx.m;
        const block = m.ds_block;
        defer m.ds_block = block;
        defer m.stage_ragged = false;
        defer m.stage_gemm = .off;
        defer m.stage_softmax = .off;
        const H = m.cfg.num_attention_heads;
        for ([_]usize{ 5, 3 }) |B| for ([_]usize{ 1024, 127, 64, 59, 20, 3, 1 }) |n| {
            m.ds_block = B;
            try fx.fillWindows(fx.state(), n);
            const one = [_]*dsv41.State{fx.state()};
            const served = decode.stage_attn.gemmServes(true, true, B * H, @min(n, m.cfg.sliding_window) + B, m.cfg.head_dim);
            for (0..m.n_mtp) |si| {
                var sc = dsv41.Scope.init(gpa, m.s);
                defer sc.deinit();
                const rows = try stageRows(fx, &sc, si, 1);
                m.stage_ragged = false;
                m.stage_gemm = .off;
                m.stage_softmax = .off;
                const want = try stageHeadsHost(fx, &sc, si, &one, rows, true);
                defer gpa.free(want);
                m.stage_ragged = true;
                m.stage_gemm = .on;
                m.stage_softmax = .on;
                const calls = decode.stage_attn.gemm_calls;
                const got = try stageHeadsHost(fx, &sc, si, &one, rows, true);
                defer gpa.free(got);
                try testing.expectEqual(served, decode.stage_attn.gemm_calls > calls);
                if (!sameState(want, got, 1, 0)) {
                    std.debug.print("[draft-attn-gemm] lone: tp={any} B={d} n={d} stage {d} differs\n", .{ o.tp, B, n, si });
                    return error.TestUnexpectedResult;
                }
            }
        };
        // The whole lone draft at the model's block and at 3 (a rank's with its collectives stubbed).
        dsv41.clusterHooks().tp_sum = &Alone.sum;
        dsv41.clusterHooks().tp_gather = &AlonePair.gather;
        dsv41.clusterHooks().tp_draft = &Alone.send;
        defer {
            dsv41.clusterHooks().tp_sum = null;
            dsv41.clusterHooks().tp_gather = null;
            dsv41.clusterHooks().tp_draft = null;
        }
        m.ds_want_conf = true;
        for ([_]usize{ block, 3 }) |B| {
            m.ds_block = B;
            try fx.fillWindows(fx.state(), 300);
            m.stage_ragged = false;
            m.stage_gemm = .off;
            m.stage_softmax = .off;
            var want = try dsv41.dsparkDraft(m, gpa, fx.state(), 42);
            defer want.deinit(gpa);
            m.stage_ragged = true;
            m.stage_gemm = .on;
            m.stage_softmax = .on;
            var got = try dsv41.dsparkDraft(m, gpa, fx.state(), 42);
            defer got.deinit(gpa);
            try testing.expectEqualSlices(u32, want.ids, got.ids);
            try testing.expect(std.mem.eql(u32, @ptrCast(want.confidence), @ptrCast(got.confidence)));
        }
    }
}


test "dsv41 moe sb ubench: a pair rank's 16-state block-3 draft with the stage MoE's gathers on db and sb (DSV41_DEC_UBENCH)" {
    if (!decode.ubenchOn() or gpuUnavailable() or !device.naxAvailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const hooks = dsv41.clusterHooks();
    hooks.tp_sum = &Alone.sum;
    hooks.tp_gather = &AlonePair.gather;
    hooks.tp_draft = &Alone.send;
    defer {
        hooks.tp_sum = null;
        hooks.tp_gather = null;
        hooks.tp_draft = null;
    }
    std.debug.print("\n", .{});
    const fx = try fixture.Fixture.initDraft(gpa, .{ .tp = .{ .rank = 0, .size = 2 }, .pair_line = true });
    defer fx.deinit();
    const m = fx.m;
    m.ds_group_block = 3;
    defer {
        m.ds_group_block = 0;
        m.moe_sb = false;
    }
    const N = 16;
    var at: [N]usize = undefined;
    for (&at, 0..) |*n, k| n.* = 1024 + 37 * k;
    var buf: [N - 1]dsv41.State = undefined;
    var ptrs: [N]*dsv41.State = undefined;
    const made = try statesAt(fx, &buf, &ptrs, &at);
    defer for (buf[0..made]) |*st| st.deinit();
    var gens: [N]u64 = undefined;
    var t1s: [N]u32 = undefined;
    for (&gens, &t1s, 0..) |*g, *t, k| {
        g.* = k;
        t.* = @intCast((k * 7919 + 13) % m.vocab);
    }
    const reps = 15;
    var t: [2][reps]f64 = undefined;
    for (0..reps + 3) |rep| for (0..2) |arm| {
        m.moe_sb = arm == 1;
        var out: [N]dsv41.DsparkDraft = undefined;
        const t0 = nowUs();
        try dsv41.dsparkDraftBatched(m, gpa, &ptrs, &gens, &t1s, false, &out);
        if (rep >= 3) t[arm][rep - 3] = @floatFromInt(nowUs() - t0);
        freeDrafts(gpa, &out);
    };
    for (&t, 0..) |*ta, arm| std.debug.print("[moe-sb-ubench] pair-rank0 states=16 block=3 moe={s}: draft {d:.3} ms\n", .{ if (arm == 1) "sb" else "db", median(ta) / 1e3 });
}

test "dsv41 commit early lone ubench: a pair rank's lone round commit, a host gap, then its 5-row draft: today and early (DSV41_DEC_UBENCH)" {
    if (!decode.ubenchOn() or gpuUnavailable() or !device.naxAvailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const hooks = dsv41.clusterHooks();
    hooks.tp_sum = &Alone.sum;
    hooks.tp_gather = &AlonePair.gather;
    hooks.tp_draft = &Alone.send;
    hooks.tp_commit = &Committed.send;
    defer {
        hooks.tp_sum = null;
        hooks.tp_gather = null;
        hooks.tp_draft = null;
        hooks.tp_commit = null;
    }
    std.debug.print("\n", .{});
    const fx = try fixture.Fixture.initDraft(gpa, .{ .tp = .{ .rank = 0, .size = 2 }, .main_fp8 = true, .pair_line = true });
    defer fx.deinit();
    const m = fx.m;
    defer m.commit_early = false;
    const st = fx.state();
    const gen = m.state_gen;
    const width: c_int = @intCast(m.cfg.dsv4_n_dspark_target_layers * m.cfg.hidden_size);
    const Arm = enum { none, today, early };
    const arms = std.enums.values(Arm);
    // Keeps of a code round (3 to 6 rows), each through a gap as long as a lone round's host work after its verify.
    for ([_]usize{ 4, 6 }) |keep| for ([_]i64{ 300, 1000 }) |gap_us| {
        const mh = try fx.normal(&.{ @intCast(keep), width }, m.act, 0, 1);
        defer _ = mlx.mlx_array_free(mh);
        const reps = 15;
        var t: [arms.len][reps]f64 = undefined;
        for (0..reps + 3) |rep| for (arms, 0..) |arm, ai| {
            m.commit_early = arm == .early;
            if (arm != .none) {
                try dsv41.armVerify(st, m.n_layers);
                st.n += keep;
                var h = mlx.mlx_array_new();
                _ = mlx.mlx_array_set(&h, mh);
                st.verify.?.mh = h;
            }
            const t0 = nowUs();
            if (arm != .none) try dsv41.finishVerifyGroup(m, gpa, &.{st}, &.{gen}, &.{keep});
            while (nowUs() - t0 < gap_us) {}
            var out: [1]dsv41.DsparkDraft = undefined;
            try dsv41.dsparkDraftBatched(m, gpa, &.{st}, &.{gen}, &.{42}, false, &out);
            if (rep >= 3) t[ai][rep - 3] = @floatFromInt(nowUs() - t0);
            freeDrafts(gpa, &out);
        };
        for (arms, &t) |arm, *ta| std.debug.print("[commit-early-lone] pair-rank0 keep={d} gap_us={d} arm={s}: commit+gap+draft {d:.3} ms\n", .{ keep, gap_us, @tagName(arm), median(ta) / 1e3 });
    };
}

test "dsv41 moe act rows ubench: a pair rank's lone and 5-state drafts with the MoE's activation chain and in one launch (DSV41_DEC_UBENCH)" {
    if (!decode.ubenchOn() or gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const hooks = dsv41.clusterHooks();
    hooks.tp_sum = &Alone.sum;
    hooks.tp_gather = &AlonePair.gather;
    hooks.tp_draft = &Alone.send;
    defer {
        hooks.tp_sum = null;
        hooks.tp_gather = null;
        hooks.tp_draft = null;
    }
    std.debug.print("\n", .{});
    const fx = try fixture.Fixture.initDraft(gpa, .{ .tp = .{ .rank = 0, .size = 2 }, .pair_line = true });
    defer fx.deinit();
    const m = fx.m;
    try dsv41.buildActRows(m);
    const kern = m.act_rows;
    defer {
        m.act_rows = kern;
        m.ds_group_block = 0;
    }
    var at: [5]usize = undefined;
    for (&at, 0..) |*n, k| n.* = 1024 + 37 * k;
    var buf: [4]dsv41.State = undefined;
    var ptrs: [5]*dsv41.State = undefined;
    const made = try statesAt(fx, &buf, &ptrs, &at);
    defer for (buf[0..made]) |*st| st.deinit();
    var gens: [5]u64 = undefined;
    var t1s: [5]u32 = undefined;
    for (&gens, &t1s, 0..) |*g, *t, k| {
        g.* = k;
        t.* = @intCast((k * 7919 + 13) % m.vocab);
    }
    for ([_]usize{ 1, 5 }) |n| {
        m.ds_group_block = if (n > 1) 3 else 0;
        const reps = 20;
        var t: [2][reps]f64 = undefined;
        for (0..reps + 3) |rep| for (0..2) |arm| {
            m.act_rows = if (arm == 1) kern else null;
            var out: [5]dsv41.DsparkDraft = undefined;
            const t0 = nowUs();
            try dsv41.dsparkDraftBatched(m, gpa, ptrs[0..n], gens[0..n], t1s[0..n], false, out[0..n]);
            if (rep >= 3) t[arm][rep - 3] = @floatFromInt(nowUs() - t0);
            freeDrafts(gpa, out[0..n]);
        };
        for (&t, 0..) |*ta, arm| std.debug.print("[moe-act-rows-ubench] pair-rank0 states={d} block={d} act={s}: draft {d:.3} ms\n", .{ n, if (n > 1) @as(usize, 3) else m.ds_block, if (arm == 1) "rows" else "chain", median(ta) / 1e3 });
    }
}

test "dsv41 markov shard ubench: a pair rank's lone draft tail: the head alone, today's chain, the fused chain (DSV41_DEC_UBENCH)" {
    if (!decode.ubenchOn() or gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const hooks = dsv41.clusterHooks();
    hooks.tp_sum = &Alone.sum;
    hooks.tp_gather = &AlonePair.gather;
    hooks.tp_draft = &Alone.send;
    defer {
        hooks.tp_sum = null;
        hooks.tp_gather = null;
        hooks.tp_draft = null;
    }
    std.debug.print("\n", .{});
    const fx = try fixture.Fixture.initDraft(gpa, .{ .tp = .{ .rank = 0, .size = 2 }, .pair_line = true });
    defer fx.deinit();
    const m = fx.m;
    defer m.markov_shard = false;
    const ds = &m.dspark.?;
    const B = m.ds_block;
    const x = try fx.normal(&.{ @intCast(B), @intCast(m.cfg.dsv4_hc_mult), @intCast(m.cfg.hidden_size) }, m.act, 0, 1);
    defer _ = mlx.mlx_array_free(x);
    const pre = try fx.cpre(B);
    defer _ = mlx.mlx_array_free(pre);
    const reps = 30;
    const arms = [_][]const u8{ "head", "chain", "fused", "chain-noconf", "fused-noconf" };
    var t: [arms.len][reps]f64 = undefined;
    for (0..reps + 3) |rep| for (0..arms.len) |arm| {
        var sc = dsv41.Scope.init(gpa, m.s);
        defer sc.deinit();
        const t1 = try sc.ints(&.{42}, &.{1});
        const conf = arm < 3;
        m.markov_shard = arm == 2 or arm == 4;
        const t0 = nowUs();
        var ev: [2]A = undefined;
        if (arm > 0) {
            const g = try dsv41.draftTail(&sc, m, x, pre, t1, conf, false);
            ev = .{ g.ids, g.conf };
        } else {
            const flat = try dsv41.hcCollapse(&sc, x, pre);
            const logits = try sc.astype(try m.head_part.?.lin.apply(&sc, try sc.rms(flat, ds.norm, m.cfg.rms_norm_eps)), .float32);
            ev = .{ logits, logits };
        }
        try dsv41.evalAll(&ev);
        if (rep >= 3) t[arm][rep - 3] = @floatFromInt(nowUs() - t0);
    };
    for (&t, arms) |*ta, name| std.debug.print("[markov-shard-ubench] pair-rank0 block={d} {s}: {d:.3} ms\n", .{ B, name, median(ta) / 1e3 });
    // A lone draft whole, the op chain and the fused chain interleaved.
    var st = try dsv41.initState(m, gpa);
    defer st.deinit();
    try fx.fillWindows(&st, 1024);
    var td: [2][reps]f64 = undefined;
    for (0..reps + 3) |rep| for (0..2) |arm| {
        m.markov_shard = arm == 1;
        var out: [1]dsv41.DsparkDraft = undefined;
        const t0 = nowUs();
        try dsv41.dsparkDraftBatched(m, gpa, &.{&st}, &.{0}, &.{42}, false, &out);
        if (rep >= 3) td[arm][rep - 3] = @floatFromInt(nowUs() - t0);
        freeDrafts(gpa, &out);
    };
    for (&td, 0..) |*ta, arm| std.debug.print("[markov-shard-ubench] pair-rank0 lone draft markov={s}: {d:.3} ms\n", .{ if (arm == 1) "fused" else "chain", median(ta) / 1e3 });
}

test "dsv41 lone stack ubench: a pair rank's lone draft with the MoE act rows and the fused Markov chain, alone and together (DSV41_DEC_UBENCH)" {
    if (!decode.ubenchOn() or gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const hooks = dsv41.clusterHooks();
    hooks.tp_sum = &Alone.sum;
    hooks.tp_gather = &AlonePair.gather;
    hooks.tp_draft = &Alone.send;
    defer {
        hooks.tp_sum = null;
        hooks.tp_gather = null;
        hooks.tp_draft = null;
    }
    std.debug.print("\n", .{});
    const fx = try fixture.Fixture.initDraft(gpa, .{ .tp = .{ .rank = 0, .size = 2 }, .pair_line = true });
    defer fx.deinit();
    const m = fx.m;
    try dsv41.buildActRows(m);
    const kern = m.act_rows;
    defer {
        m.act_rows = kern;
        m.markov_shard = false;
    }
    var st = try dsv41.initState(m, gpa);
    defer st.deinit();
    try fx.fillWindows(&st, 1024);
    const reps = 30;
    const names = [_][]const u8{ "none", "act-rows", "markov-shard", "both" };
    var t: [names.len][reps]f64 = undefined;
    for (0..reps + 3) |rep| for (0..names.len) |arm| {
        m.act_rows = if (arm & 1 != 0) kern else null;
        m.markov_shard = arm & 2 != 0;
        var out: [1]dsv41.DsparkDraft = undefined;
        const t0 = nowUs();
        try dsv41.dsparkDraftBatched(m, gpa, &.{&st}, &.{0}, &.{42}, false, &out);
        if (rep >= 3) t[arm][rep - 3] = @floatFromInt(nowUs() - t0);
        freeDrafts(gpa, &out);
    };
    for (&t, names) |*ta, name| std.debug.print("[lone-stack-ubench] pair-rank0 lone draft {s}: {d:.3} ms\n", .{ name, median(ta) / 1e3 });
}

/// A pair rank's lone draft with the act rows and the fused Markov chain: its first draft after MLX's own kernels are
/// warm (with `warm`, after `warmLoneDraft`), against the median of the next ones.
fn loneWarmMeter(warm: bool) !void {
    const gpa = testing.allocator;
    const hooks = dsv41.clusterHooks();
    hooks.tp_sum = &Alone.sum;
    hooks.tp_gather = &AlonePair.gather;
    hooks.tp_draft = &Alone.send;
    defer {
        hooks.tp_sum = null;
        hooks.tp_gather = null;
        hooks.tp_draft = null;
    }
    std.debug.print("\n", .{});
    const fx = try fixture.Fixture.initDraft(gpa, .{ .tp = .{ .rank = 0, .size = 2 }, .pair_line = true });
    defer fx.deinit();
    const m = fx.m;
    defer m.markov_shard = false;
    var st = try dsv41.initState(m, gpa);
    defer st.deinit();
    try fx.fillWindows(&st, 1024);
    var out: [1]dsv41.DsparkDraft = undefined;
    // MLX's own kernels for this draft, compiled by a draft on the op chains.
    for (0..2) |_| {
        try dsv41.dsparkDraftBatched(m, gpa, &.{&st}, &.{0}, &.{42}, false, &out);
        freeDrafts(gpa, &out);
    }
    try dsv41.buildActRows(m);
    m.markov_shard = true;
    var warm_ms: f64 = 0;
    if (warm) {
        const t0 = nowUs();
        try dsv41.warmLoneDraft(m);
        warm_ms = @as(f64, @floatFromInt(nowUs() - t0)) / 1e3;
    }
    var t: [11]f64 = undefined;
    for (&t) |*x| {
        const t0 = nowUs();
        try dsv41.dsparkDraftBatched(m, gpa, &.{&st}, &.{0}, &.{42}, false, &out);
        x.* = @floatFromInt(nowUs() - t0);
        freeDrafts(gpa, &out);
    }
    const first = t[0] / 1e3;
    std.debug.print("[lone-warm-ubench] pair-rank0 {s}: warm {d:.1} ms, first lone draft {d:.3} ms, then median {d:.3} ms\n", .{ if (warm) "warmed at load" else "cold", warm_ms, first, median(t[1..]) / 1e3 });
}

test "dsv41 lone warm ubench cold: a pair rank's first lone draft on the act rows and the fused Markov chain, not warmed (DSV41_DEC_UBENCH)" {
    if (!decode.ubenchOn() or gpuUnavailable()) return error.SkipZigTest;
    try loneWarmMeter(false);
}

test "dsv41 lone warm ubench warmed: a pair rank's first lone draft on the act rows and the fused Markov chain after warmLoneDraft (DSV41_DEC_UBENCH)" {
    if (!decode.ubenchOn() or gpuUnavailable()) return error.SkipZigTest;
    try loneWarmMeter(true);
}
