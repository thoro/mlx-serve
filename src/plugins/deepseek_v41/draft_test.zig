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
    var sends: usize = 0;

    fn send(gens_: []const u64, p0s_: []const usize, t1s_: []const u32) anyerror!void {
        n = gens_.len;
        @memcpy(gens[0..n], gens_);
        @memcpy(p0s[0..n], p0s_);
        @memcpy(t1s[0..n], t1s_);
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
        try dsv41.tpWorkerDraft(ms.rank[r].m, gpa, &parked[r], Sent.gens[0..n], Sent.p0s[0..n], Sent.t1s[0..n]);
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

test "dsv41 commit early: the workers follow rank 0's group commit when it accepts; their windows are rank 0's and the next drafts the whole model's" {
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
    // Round 0 keeps 3 of 4 rows on the first state and 2 on the second; round 1 keeps 1 and 4, and worker 1 is told
    // one row less on the first state (the control: its windows then differ from rank 0's).
    const rounds = [_][2]usize{ .{ 3, 2 }, .{ 1, 4 } };
    for (rounds, 0..) |keeps, round| {
        for (fxs, 0..) |fx, i| {
            const pair = [_]*dsv41.State{ fx.state(), if (i == 0) &seconds[0] else worker_second[i - 1] };
            for (pair) |st| try openVerify(fx, st, 4);
        }
        for ([_]*dsv41.State{ ms.whole.state(), &seconds[0] }, keeps) |st, keep_n| try dsv41.finishVerify(ms.whole.m, gpa, st, keep_n);
        Committed.sends = 0;
        try dsv41.finishVerifyGroup(r0, gpa, &.{ ms.rank[0].state(), worker_second[0] }, &gens, &keeps);
        try testing.expectEqual(@as(usize, 1), Committed.sends);
        try testing.expectEqualSlices(u64, &gens, Committed.gens[0..Committed.n]);
        for (1..ranks) |r| {
            var p0s: [2]usize = Committed.p0s[0..2].*;
            const planted = round == 1 and r == 1;
            if (planted) p0s[0] -= 1;
            try dsv41.tpWorkerCommit(ms.rank[r].m, gpa, &parked[r], &gens, &p0s);
            try testing.expectEqual(!planted, try sameWindows(gpa, ms.rank[0].state(), ms.rank[r].state()));
            try testing.expect(try sameWindows(gpa, worker_second[0], worker_second[r]));
        }
        if (round == 1) break;
        // The next drafts: the workers find their verifies followed, and draft the whole model's ids.
        const t1s = [_]u32{ 7, 1000 };
        var want: [2]dsv41.DsparkDraft = undefined;
        try dsv41.dsparkDraftBatched(ms.whole.m, gpa, &.{ ms.whole.state(), &seconds[0] }, &.{ 0, 0 }, &t1s, false, &want);
        defer freeDrafts(gpa, &want);
        var states: [ranks][]const *dsv41.State = undefined;
        var lists: [ranks][2]*dsv41.State = undefined;
        for (&lists, &states, 0..) |*l, *st, r| {
            l.* = .{ ms.rank[r].state(), worker_second[r] };
            st.* = l[0..2];
        }
        var got: [2]dsv41.DsparkDraft = undefined;
        try groupDraft(gpa, &ms, states, &parked, &gens, &t1s, &got);
        defer freeDrafts(gpa, &got);
        try expectSameIds(&want, &got);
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
    fn send(_: []const u64, _: []const usize, _: []const u32) anyerror!void {}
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
};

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
