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

test "dsv41 host round: a tensor rank's early draft and verify preserve 16 states' words and leave the collective inputs lazy" {
    if (gpuUnavailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const tp: @import("../../sdk/weights/shard.zig").Shard = .{ .rank = 1, .size = 2 };
    const N = 16;
    const gens: [N]u64 = @splat(0);
    var words: [N][3]u32 = undefined;
    fixture.Loop.join();
    defer fixture.Loop.leave();
    {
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
        try testing.expectEqual(2 * m.n_mtp + 3, calls);
        try testing.expectEqual(@as(usize, 0), fixture.Loop.committed);
        m.round_cuts = .{ .draft = true, .free = true };
        var got: [N]dsv41.DsparkDraft = undefined;
        try dsv41.dsparkDraftBatched(m, gpa, &ptrs, &gens, &t1s, false, &got);
        defer freeDrafts(gpa, &got);
        for (want, got, &words) |a, b, *w| {
            try testing.expectEqualSlices(u32, a.ids, b.ids);
            try testing.expectEqualSlices(u32, @ptrCast(a.confidence), @ptrCast(b.confidence));
            w.* = b.ids[0..3].*;
        }
        try testing.expectEqual(2 * calls, fixture.Loop.calls);
        try testing.expectEqual(@as(usize, 0), fixture.Loop.committed);
    }
    const fx = try fixture.Fixture.initPairRank(gpa, tp, 8, 4096);
    defer fx.deinit();
    var chunks: [N][]const u32 = undefined;
    for (&words, &chunks) |*w, *c| c.* = w;
    var want: []f32 = &.{};
    defer gpa.free(want);
    var calls: usize = 0;
    for ([_]bool{ false, true }) |early| {
        fx.m.round_cuts.verify = early;
        var buf: [N]dsv41.State = undefined;
        var ptrs: [N]*dsv41.State = undefined;
        var made: usize = 0;
        defer for (buf[0..made]) |*st| st.deinit();
        for (&buf, &ptrs) |*st, *ptr| {
            st.* = try dsv41.initState(fx.m, gpa);
            made += 1;
            ptr.* = st;
        }
        fixture.Loop.calls = 0;
        fixture.Loop.committed = 0;
        const l = try dsv41.extendBatched(fx.m, gpa, &ptrs, &gens, &chunks, true);
        defer _ = mlx.mlx_array_free(l);
        const logits = try dsv41.hostF32(l);
        if (early) {
            defer gpa.free(logits);
            try testing.expectEqualSlices(u32, @ptrCast(want), @ptrCast(logits));
            try testing.expectEqual(calls, fixture.Loop.calls);
        } else {
            want = logits;
            try testing.expectEqual(N * 3 * fx.m.vocab, want.len);
            for (want) |v| try testing.expect(std.math.isFinite(v));
            try testing.expect(std.mem.max(f32, want) > std.mem.min(f32, want));
            calls = fixture.Loop.calls;
            try testing.expect(calls > 0);
        }
        try testing.expectEqual(@as(usize, 0), fixture.Loop.committed);
    }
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
    for ([_]Case{ .{ .n = 16, .b = 3 }, .{ .n = 16, .b = 3 }, .{ .n = 16, .b = 3, .join = both }, .{ .n = 16, .b = 3, .join = .{ .qk = true } }, .{ .n = 16, .b = 3, .join = .{ .pv = true } }, .{ .n = 16, .b = 3 }, .{ .n = 16, .b = 3, .join = both }, .{ .n = 12, .b = 3 }, .{ .n = 8, .b = 3 }, .{ .n = 8, .b = 3, .join = both }, .{ .n = 4, .b = 3 }, .{ .n = 16, .b = 5 }, .{ .n = 16, .b = 5, .join = both }, .{ .n = 1, .b = 5 }, .{ .n = 16, .b = 3, .ctx = 24 }, .{ .n = 16, .b = 3, .ctx = 24, .ragged = true }, .{ .n = 16, .b = 3, .ctx = 70 }, .{ .n = 16, .b = 3, .ctx = 70, .ragged = true }, .{ .n = 16, .b = 3, .ctx = 48 }, .{ .n = 16, .b = 3, .ctx = 48, .ragged = true }, .{ .n = 8, .b = 3, .ctx = 24 }, .{ .n = 8, .b = 3, .ctx = 24, .ragged = true }, .{ .n = 16, .b = 3, .gemm = true }, .{ .n = 16, .b = 3 }, .{ .n = 16, .b = 3, .gemm = true }, .{ .n = 8, .b = 3, .gemm = true }, .{ .n = 16, .b = 5, .gemm = true }, .{ .n = 16, .b = 3, .ctx = 24, .gemm = true }, .{ .n = 16, .b = 3, .ctx = 70, .gemm = true }, .{ .n = 16, .b = 3, .ctx = 48, .gemm = true }, .{ .n = 16, .b = 3 }, .{ .n = 16, .b = 3, .gemm = true }, .{ .n = 16, .b = 3, .gemm = true, .sm = true }, .{ .n = 16, .b = 3 }, .{ .n = 16, .b = 3, .gemm = true }, .{ .n = 16, .b = 3, .gemm = true, .sm = true }, .{ .n = 16, .b = 3, .ctx = 24, .gemm = true, .sm = true }, .{ .n = 16, .b = 3, .ctx = 70, .gemm = true, .sm = true }, .{ .n = 8, .b = 3, .gemm = true, .sm = true }, .{ .n = 16, .b = 5, .gemm = true, .sm = true } }) |c| {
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
    const rtwin = @import("decode/rows_twin.zig");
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

