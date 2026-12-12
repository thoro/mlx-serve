//! A DeepSeek-V4.1 model at the release's shapes over random weights in the served formats, built through the plugin's
//! own `init` as a pair worker holding layers [lo, hi) (no embed, head or Engram), its state prefilled with `ctx`
//! random stream rows through those layers: what the decode kernels' tests and ubenches run against.

const ggemm = @import("../prompt/gate_gemm.zig");
const std = @import("std");
const builtin = @import("builtin");
const mlx = @import("../../../mlx/ffi.zig");
const resident = @import("../../../sdk/weights/resident.zig");
const sdk_fixture = @import("../../../sdk/testing/fixture.zig");
const config = @import("../config.zig");
const dsv41 = @import("../deepseek_v41.zig");
const abl = @import("../ablation.zig");
const decode = @import("decode.zig");
const device = @import("../../../mlx/device.zig");
const digest = @import("../prompt/digest.zig");
const engram = @import("../engram.zig");
const edec = @import("engram_decode.zig");
const env = @import("../../../env.zig");
const seq_split = @import("../prompt/seq_split.zig");
const Shard = @import("../../../sdk/weights/shard.zig").Shard;

const A = mlx.mlx_array;
const none: A = .{ .ctx = null };

pub const Opts = struct {
    lo: usize = 20,
    hi: usize = 25,
    /// Routed experts a layer (the release has 384; tests use few, a ubench the full bank).
    experts: u32 = 16,
    /// Positions prefilled before the decode step under test.
    ctx: usize = 1024,
    seed: u64 = 1,
    /// The activation dtype (f32: the reference a bf16 model's decode is measured against).
    act: mlx.mlx_dtype = .bfloat16,
    /// The model decodes on the fused kernels (`Dsv41Model.dec`); off, today's chain, what a kernel is measured against.
    fused: bool = false,
    /// The routed experts as the release ships them (mxfp4, group 32) instead of the iQ pack's affine 2/3-bit.
    experts_fp4: bool = false,
    /// This rank's slice of every expert and attention head, cut as the loader cuts it (`Shard.axis`).
    tp: ?Shard = null,
    /// Every routed projection affine at this width over groups of 128 (the expert-pruned packs) instead of the iQ
    /// pack's plan (gate/up 2 or 3 bits, down 3, groups of 64).
    experts_affine: ?u32 = null,
    /// A tensor rank scores its own rows of a wide index span and gathers the picks (`Dsv41Model.idx_split`); off, every
    /// rank scores every row. Set here whatever the environment says.
    idx_split: bool = true,
    seq_split: bool = false,
    /// The sequence split's packed gathers and the run of its attention sum (`Dsv41Model.seq_pack`, `seq_sum_run`).
    seq_pack: bool = false,
    seq_sum_run: usize = 0,
    seq_halves: bool = false,
    /// The halves' experts in two parts around the other half's work (`Dsv41Model.seq_hide`).
    seq_hide: bool = false,
    /// An encode pass's halves gather CED's compressor rows (`Dsv41Model.seq_ced`).
    seq_ced: bool = false,
    /// A replaying chunk's halves gather CED's rows and the replayed rows (`Dsv41Model.tail_hide`).
    tail_hide: bool = false,
    /// A chunk past 16384 rows runs halves of up to 16384 rows (`Dsv41Model.half_wide`).
    half_wide: bool = false,
    /// A half's index picks are sent ahead of the GPU work before them (`Dsv41Model.picks_hide`).
    picks_hide: bool = false,
    /// The chunk plan's cut of a chunk's halves (`Dsv41Model.plan`).
    plan: bool = false,
    /// A step's short expert tail rides the call before it (`Dsv41Model.tail_ride`).
    tail_ride: bool = false,
    /// A split layer's compressor spans in one launch (`Dsv41Model.comp_mem16`), where MLX's TF32 matmul runs on NAX.
    comp_mem16: bool = false,
    moe_rows: ?usize = null,
    /// The prompt paths a tensor pair's load takes, set on the model here: `Dsv41Model.out_piece`, `combine_epi`,
    /// `moe_csort`, `hc_t` and `dense_t`. `dense_keep`: the encoder layers' dense weights kept from the load.
    out_piece: bool = false,
    dense_keep: bool = false,
    combine_epi: bool = false,
    moe_csort: bool = false,
    hc_t: @import("../prompt/hc_tiles.zig").Plan = .off,
    dense_t: @import("../prompt/dense_tiles.zig").Plan = @import("../prompt/dense_tiles.zig").off,
    /// The prompt paths and the kept dense weights as the load decides them (a tensor pair's, or a single Mac's
    /// `dsv41-solo-*` tokens), not as the fields above set them.
    load_paths: bool = false,
    /// The split's pooled compressor and Engram runs (`Dsv41Model.compress_run`, `engram_run`); null: the load's.
    split_runs: ?bool = null,
    /// The attention gather rebuilt on attn_core.zig's variants, with `dsv41-attn-order` as given; null: the load's.
    attn: ?Attn = null,

    pub const Attn = struct { win: @import("../prompt/attn_core.zig").Win = .{}, order: bool = false };
};

/// `opts`' prompt paths on a fixture's model, as a tensor pair's load sets them.
fn applyOpts(m: *dsv41.Dsv41Model, opts: Opts) void {
    if (opts.load_paths) return;
    m.out_piece = opts.out_piece;
    m.combine_epi = opts.combine_epi and device.naxAvailable();
    m.moe_csort = opts.moe_csort;
    m.hc_t = opts.hc_t;
    m.dense_t = opts.dense_t;
    m.comp_mem16 = opts.comp_mem16 and device.naxAvailable() and device.tf32Matmul();
    if (opts.split_runs) |on| {
        m.compress_run = on and m.seq_split;
        m.engram_run = on and m.engram_run;
    }
}

/// How many bf16 steps apart two bf16 values (widened to f32) are; +0 and -0 are 0 apart.
pub fn bf16Ulps(a: f32, b: f32) u32 {
    return @abs(bf16Rank(a) - bf16Rank(b));
}

/// A bf16 value's place among the bf16 values in order.
fn bf16Rank(v: f32) i32 {
    const word: u16 = @truncate(@as(u32, @bitCast(v)) >> 16);
    const mag: i32 = word & 0x7fff;
    return if (word & 0x8000 != 0) -mag else mag;
}

test "bf16 steps: neighbours are one apart, across an exponent and across zero" {
    const f = struct {
        fn of(word: u16) f32 {
            return @bitCast(@as(u32, word) << 16);
        }
    }.of;
    try std.testing.expectEqual(@as(u32, 0), bf16Ulps(1.0, 1.0));
    try std.testing.expectEqual(@as(u32, 1), bf16Ulps(f(0x3f80), f(0x3f81)));
    try std.testing.expectEqual(@as(u32, 1), bf16Ulps(f(0x3fff), f(0x4000)));
    try std.testing.expectEqual(@as(u32, 0), bf16Ulps(f(0x0000), f(0x8000)));
    try std.testing.expectEqual(@as(u32, 2), bf16Ulps(f(0x0001), f(0x8001)));
    try std.testing.expectEqual(@as(u32, 3), bf16Ulps(f(0xbf82), f(0xbf7f)));
}

/// The plan a worker gets from rank 0, as `opts` sets it.
fn planOf(opts: Opts) dsv41.TpPlan {
    return .{ .idx_split = opts.idx_split, .seq_split = opts.seq_split, .seq_pack = opts.seq_pack, .seq_halves = opts.seq_halves, .seq_hide = opts.seq_hide, .seq_ced = opts.seq_ced, .tail_hide = opts.tail_hide, .half_wide = opts.half_wide, .picks_hide = opts.picks_hide, .plan = opts.plan, .tail_ride = opts.tail_ride, .seq_sum_run = opts.seq_sum_run };
}

pub const DraftOpts = struct {
    /// The DSpark stages' routed experts (the release has 128).
    experts: u32 = 128,
    vocab: u32 = 129280,
    /// Committed positions the stages' windows hold.
    ctx: usize = 1024,
    act: mlx.mlx_dtype = .bfloat16,
    /// This rank's slice of the stages and its rows of the heads, the draft sharded (`InitOpts.draft_shard`).
    tp: ?Shard = null,
    /// `main_proj` in mxfp8, as the packs carry it (bf16 otherwise).
    main_fp8: bool = false,
    /// Loaded as a tensor pair loads (`InitOpts.pair_line`): the stage MoE's paired gathers among others.
    pair_line: bool = false,
};

pub const Fixture = struct {
    gpa: std.mem.Allocator,
    m: *dsv41.Dsv41Model,
    w: resident.Weights,
    seed: u64,
    draws: u64 = 0,
    /// The routed experts' affine group.
    group: c_int = 64,

    pub fn init(gpa: std.mem.Allocator, opts: Opts) !*Fixture {
        const fx = try gpa.create(Fixture);
        errdefer gpa.destroy(fx);
        var cfg = try releaseConfig();
        cfg.num_experts = opts.experts;
        fx.* = .{ .gpa = gpa, .m = undefined, .w = resident.Weights.init(gpa), .seed = opts.seed, .group = if (opts.experts_affine != null) 128 else 64 };
        errdefer fx.w.deinit();
        for (opts.lo..opts.hi) |li| try fx.putLayer(&cfg, "layers.{d}.", li, opts.experts, opts.experts_fp4, opts.experts_affine);
        if (opts.tp) |t| try fx.sliceShard(t);
        // The plan a worker gets from rank 0, on every rank.
        fx.m = try dsv41.init(gpa, &cfg, &fx.w, mlx.gpuStream(), .{ .pair = .{ .lo = opts.lo, .hi = opts.hi, .worker = true }, .act = opts.act, .tp = opts.tp, .tensor = planOf(opts), .pair_line = opts.tp != null and opts.tp.?.size == 2, .solo_fixture = opts.load_paths, .dense_keep = if (opts.load_paths) null else opts.dense_keep });
        errdefer fx.m.deinit();
        applyOpts(fx.m, opts);
        if (opts.attn) |a| if (fx.m.attn_gather != null) {
            fx.m.attn_gather.?.deinit();
            fx.m.attn_gather = null;
            fx.m.attn_gather = try dsv41.GatherAttn.initWin(a.win);
            fx.m.attn_gather.?.order = a.order;
        };
        if (!opts.fused) fx.m.dec.deinit();
        if (opts.moe_rows) |rows| fx.m.moe_rows = rows;
        var p0: usize = 0;
        while (p0 < opts.ctx) {
            const L = @min(opts.ctx - p0, 2048);
            const x = try fx.stream(L);
            defer _ = mlx.mlx_array_free(x);
            const pre = try fx.cpre(L);
            defer _ = mlx.mlx_array_free(pre);
            const out = try dsv41.workerStep(fx.m, gpa, x, pre, p0, false, false);
            for (out) |o| _ = mlx.mlx_array_free(o);
            p0 += L;
        }
        if (opts.ctx == 0) fx.m.dec_state = try dsv41.initState(fx.m, gpa);
        return fx;
    }

    /// A whole-model host at the release's shapes holding only the embedding, head and DSpark stages (the trunk's
    /// layers are empty), its state at `ctx` positions with random rows in every stage's window ring: what a draft runs
    /// on. With `tp` it is that rank of a sharded draft, its weights cut as the loader cuts them.
    pub fn initDraft(gpa: std.mem.Allocator, opts: DraftOpts) !*Fixture {
        const fx = try gpa.create(Fixture);
        errdefer gpa.destroy(fx);
        var cfg = try releaseConfig();
        cfg.dsv41_dspark_experts = opts.experts;
        cfg.vocab_size = opts.vocab;
        cfg.dsv4_dspark_noise_token_id = @min(cfg.dsv4_dspark_noise_token_id, opts.vocab - 1);
        fx.* = .{ .gpa = gpa, .m = undefined, .w = resident.Weights.init(gpa), .seed = 1 };
        errdefer fx.w.deinit();
        try fx.putDraftHeads(&cfg, opts.main_fp8);
        for (0..cfg.dsparkStages()) |si| try fx.putLayer(&cfg, "mtp.{d}.", si, opts.experts, true, null);
        if (opts.tp) |t| try fx.sliceShard(.{ .rank = t.rank, .size = t.size, .stages = true });
        const holds_nothing: dsv41.Pair = .{ .lo = 0, .hi = cfg.num_hidden_layers, .worker = false };
        fx.m = try dsv41.init(gpa, &cfg, &fx.w, mlx.gpuStream(), .{ .pair = holds_nothing, .act = opts.act, .dspark = true, .head_8bit = true, .tp = opts.tp, .draft_shard = opts.tp != null, .pair_line = opts.pair_line });
        errdefer fx.m.deinit();
        fx.m.dec.deinit();
        fx.m.dec_state = try dsv41.initState(fx.m, gpa);
        try fx.fillWindows(fx.state(), opts.ctx);
        return fx;
    }

    /// Rank `tp` of a whole model at the release's widths, two trunk layers deep over a small vocabulary (its
    /// embedding, head and final norm; no Engram, no DSpark), with no state yet: what a tensor group's decode runs on.
    pub fn initWhole(gpa: std.mem.Allocator, tp: Shard) !*Fixture {
        const layers = 2;
        const experts = 8;
        const fx = try gpa.create(Fixture);
        errdefer gpa.destroy(fx);
        var cfg = try releaseConfig();
        cfg.num_experts = experts;
        cfg.num_hidden_layers = layers;
        cfg.vocab_size = 1024;
        cfg.dsv41_n_engram_layers = 0;
        fx.* = .{ .gpa = gpa, .m = undefined, .w = resident.Weights.init(gpa), .seed = 1 };
        errdefer fx.w.deinit();
        const d: c_int = @intCast(cfg.hidden_size);
        const v: c_int = @intCast(cfg.vocab_size);
        try fx.putVec("embed.weight", .{}, &.{ v, d }, .bfloat16, 0, 1);
        try fx.putVec("head.weight", .{}, &.{ v, d }, .bfloat16, 0, 0.05);
        try fx.putVec("norm.weight", .{}, &.{d}, .bfloat16, 1, 0.1);
        for (0..layers) |li| try fx.putLayer(&cfg, "layers.{d}.", li, experts, true, null);
        try fx.sliceShard(tp);
        fx.m = try dsv41.init(gpa, &cfg, &fx.w, mlx.gpuStream(), .{ .tp = tp });
        return fx;
    }

    /// One rank of a two-Mac tensor split at the release's widths and expert count (its half of every expert and head,
    /// summing nothing), one encoder layer deep (a KV and index source, as layer 2) and `dec` decoder layers past the
    /// CED split (the first a KV, index and candidate source, as layer 20), over a small vocabulary.
    pub fn initCedRank(gpa: std.mem.Allocator, dec: usize) !*Fixture {
        return initCedRankOf(gpa, dec, null);
    }

    /// `initCedRank` with `experts` experts a layer (null: the release's count).
    pub fn initCedRankOf(gpa: std.mem.Allocator, dec: usize, experts: ?u32) !*Fixture {
        return initCed(gpa, dec, experts, .rank);
    }

    fn initCed(gpa: std.mem.Allocator, dec: usize, experts: ?u32, width: enum { rank, whole }) !*Fixture {
        const fx = try gpa.create(Fixture);
        errdefer gpa.destroy(fx);
        var cfg = try cedConfig(dec, experts);
        const n = 1 + dec;
        if (width == .rank) {
            cfg.num_attention_heads /= 2;
            cfg.dsv4_o_groups /= 2;
            cfg.moe_intermediate_size /= 2;
        }
        fx.* = .{ .gpa = gpa, .m = undefined, .w = resident.Weights.init(gpa), .seed = 1 };
        errdefer fx.w.deinit();
        const d: c_int = @intCast(cfg.hidden_size);
        const v: c_int = @intCast(cfg.vocab_size);
        try fx.putVec("embed.weight", .{}, &.{ v, d }, .bfloat16, 0, 1);
        try fx.putVec("head.weight", .{}, &.{ v, d }, .bfloat16, 0, 0.05);
        try fx.putVec("norm.weight", .{}, &.{d}, .bfloat16, 1, 0.1);
        for (0..n) |li| try fx.putLayer(&cfg, "layers.{d}.", li, cfg.num_experts, true, null);
        fx.m = try dsv41.init(gpa, &cfg, &fx.w, mlx.gpuStream(), .{});
        errdefer fx.m.deinit();
        if ((fx.m.ced_split orelse 0) != 1) return error.TestUnexpectedResult;
        return fx;
    }

    /// The release's config cut to `initCedRankOf`'s layers (1 + `dec`, the first pooling pairs, the rest at ratio 1;
    /// layers 0 and 1 KV and index sources, 1 the candidate source) over a 1024-row vocabulary, without Engram.
    fn cedConfig(dec: usize, experts: ?u32) !config.Config {
        var cfg = try releaseConfig();
        if (experts) |e| cfg.num_experts = e;
        const n = 1 + dec;
        cfg.num_hidden_layers = @intCast(n);
        cfg.vocab_size = 1024;
        cfg.dsv41_n_engram_layers = 0;
        cfg.dsv4_n_compress_ratios = @intCast(n);
        cfg.dsv4_compress_ratios = @splat(1);
        cfg.dsv4_compress_ratios[0] = 2;
        cfg.dsv41_kv_sources = 0b11;
        cfg.dsv41_index_sources = 0b11;
        cfg.dsv41_candidate_source = 1;
        return cfg;
    }

    /// Rank `tp` of a tensor pair as a pair's load builds it, over `cedConfig(1, experts)` with a `vocab`-row head: its
    /// slice of every expert and head, its vocabulary rows of the head served 8-bit (`head_part`), the pair's decode
    /// batch on. It sums through `Group`. No state yet.
    pub fn initPairRank(gpa: std.mem.Allocator, tp: Shard, experts: u32, vocab: u32) !*Fixture {
        const fx = try gpa.create(Fixture);
        errdefer gpa.destroy(fx);
        var cfg = try cedConfig(1, experts);
        cfg.vocab_size = vocab;
        fx.* = .{ .gpa = gpa, .m = undefined, .w = resident.Weights.init(gpa), .seed = 1 };
        errdefer fx.w.deinit();
        const d: c_int = @intCast(cfg.hidden_size);
        const v: c_int = @intCast(cfg.vocab_size);
        try fx.putVec("embed.weight", .{}, &.{ v, d }, .bfloat16, 0, 1);
        try fx.putVec("head.weight", .{}, &.{ v, d }, .bfloat16, 0, 0.05);
        try fx.putVec("norm.weight", .{}, &.{d}, .bfloat16, 1, 0.1);
        for (0..cfg.num_hidden_layers) |li| try fx.putLayer(&cfg, "layers.{d}.", li, experts, true, null);
        try fx.sliceShard(tp);
        fx.m = try dsv41.init(gpa, &cfg, &fx.w, mlx.gpuStream(), .{ .tp = tp, .pair_line = tp.size == 2, .head_8bit = true });
        return fx;
    }

    /// One rank of a tensor pair (`opts.tp`) as a pair worker over a CED model two layers deep: layer 0 pools pairs and
    /// indexes them (as layer 2), layer 1 is the CED split with its ratio-1 compressor (as layer 20). `opts` gives the
    /// experts and the plan; its layer range and context are not read.
    pub fn initCedPair(gpa: std.mem.Allocator, opts: Opts) !*Fixture {
        const fx = try gpa.create(Fixture);
        errdefer gpa.destroy(fx);
        var cfg = try releaseConfig();
        const n = 2;
        cfg.num_hidden_layers = n;
        cfg.num_experts = opts.experts;
        cfg.dsv41_n_engram_layers = 0;
        cfg.dsv4_n_compress_ratios = n;
        cfg.dsv4_compress_ratios = @splat(1);
        cfg.dsv4_compress_ratios[0] = 2;
        cfg.dsv41_kv_sources = 0b11;
        cfg.dsv41_index_sources = 0b11;
        cfg.dsv41_candidate_source = 1;
        fx.* = .{ .gpa = gpa, .m = undefined, .w = resident.Weights.init(gpa), .seed = opts.seed };
        errdefer fx.w.deinit();
        for (0..n) |li| try fx.putLayer(&cfg, "layers.{d}.", li, opts.experts, opts.experts_fp4, opts.experts_affine);
        if (opts.tp) |t| try fx.sliceShard(t);
        fx.m = try dsv41.init(gpa, &cfg, &fx.w, mlx.gpuStream(), .{ .pair = .{ .lo = 0, .hi = n, .worker = true }, .act = opts.act, .tp = opts.tp, .tensor = planOf(opts), .pair_line = opts.tp != null and opts.tp.?.size == 2, .dense_keep = opts.dense_keep });
        errdefer fx.m.deinit();
        applyOpts(fx.m, opts);
        if (!opts.fused) fx.m.dec.deinit();
        if (opts.moe_rows) |rows| fx.m.moe_rows = rows;
        if ((fx.m.ced_split orelse 0) != 1) return error.TestUnexpectedResult;
        return fx;
    }

    /// `st` at `n` committed positions, random rows in every stage's window ring.
    pub fn fillWindows(fx: *Fixture, st: *dsv41.State, n: usize) !void {
        st.n = n;
        for (st.ds) |*ring| {
            _ = mlx.mlx_array_free(ring.buf);
            ring.buf = try fx.normal(&.{ @intCast(ring.cap), @intCast(ring.width) }, fx.m.act, 0, 1);
        }
    }

    fn putDraftHeads(fx: *Fixture, c: *const config.Config, main_fp8: bool) !void {
        const d: c_int = @intCast(c.hidden_size);
        const v: c_int = @intCast(c.vocab_size);
        const rank: c_int = @intCast(c.dsv4_dspark_markov_rank);
        const targets: c_int = @intCast(c.dsv4_n_dspark_target_layers);
        const last = c.dsparkStages() - 1;
        try fx.putVec("embed.weight", .{}, &.{ v, d }, .bfloat16, 0, 0.02);
        try fx.putVec("head.weight", .{}, &.{ v, d }, .bfloat16, 0, 0.02);
        try fx.putVec("norm.weight", .{}, &.{d}, .bfloat16, 1, 0.1);
        if (main_fp8) try fx.putLin("mtp.0.main_proj", .{}, &.{ d, targets * d }, .mxfp8) else try fx.putVec("mtp.0.main_proj.weight", .{}, &.{ d, targets * d }, .bfloat16, 0, 0.02);
        try fx.putVec("mtp.0.main_norm.weight", .{}, &.{d}, .bfloat16, 1, 0.1);
        try fx.putVec("mtp.{d}.norm.weight", .{last}, &.{d}, .bfloat16, 1, 0.1);
        try fx.putVec("mtp.{d}.markov_head.embed.weight", .{last}, &.{ v, rank }, .bfloat16, 0, 0.5);
        try fx.putVec("mtp.{d}.markov_head.head.weight", .{last}, &.{ v, rank }, .bfloat16, 0, 0.5);
        try fx.putVec("mtp.{d}.confidence_head.proj.weight", .{last}, &.{ 1, d + rank }, .bfloat16, 0, 0.02);
    }

    /// Every tensor `t.axisOf` names cut to `t`'s part of its axis, in a buffer of its own.
    fn sliceShard(fx: *Fixture, t: Shard) !void {
        const s = mlx.gpuStream();
        var it = fx.w.map.iterator();
        while (it.next()) |kv| {
            const axis = t.axisOf(kv.key_ptr.*) orelse continue;
            const shape = mlx.getShape(kv.value_ptr.*);
            const ax = axis.of(shape.len);
            const part: c_int = @divExact(shape[ax], @as(c_int, @intCast(t.size)));
            var start: [4]c_int = @splat(0);
            var stop: [4]c_int = undefined;
            const strides: [4]c_int = @splat(1);
            @memcpy(stop[0..shape.len], shape);
            start[ax] = part * @as(c_int, @intCast(t.rank));
            stop[ax] = start[ax] + part;
            var view = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(view);
            try mlx.check(mlx.mlx_slice(&view, kv.value_ptr.*, &start, shape.len, &stop, shape.len, &strides, shape.len, s));
            var copy = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(copy);
            try mlx.check(mlx.mlx_contiguous(&copy, view, false, s));
            try mlx.check(mlx.mlx_array_eval(copy));
            _ = mlx.mlx_array_free(kv.value_ptr.*);
            kv.value_ptr.* = copy;
        }
    }

    pub fn deinit(fx: *Fixture) void {
        fx.m.deinit();
        fx.w.deinit();
        fx.gpa.destroy(fx);
    }

    /// The decode state (positions [0, ctx) filled).
    pub fn state(fx: *Fixture) *dsv41.State {
        return &fx.m.dec_state.?;
    }

    pub fn layer(fx: *Fixture, li: usize) *dsv41.Layer {
        return &fx.m.layers[li];
    }

    /// Random stream rows `[R, hc, dim]`, bf16 values in the model's activation dtype (caller frees).
    pub fn stream(fx: *Fixture, rows: usize) !A {
        const c = &fx.m.cfg;
        const x = try fx.normal(&.{ @intCast(rows), @intCast(c.dsv4_hc_mult), @intCast(c.hidden_size) }, .bfloat16, 0, 1);
        if (fx.m.act == .bfloat16) return x;
        defer _ = mlx.mlx_array_free(x);
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&o, x, fx.m.act, mlx.gpuStream()));
        try mlx.check(mlx.mlx_array_eval(o));
        return o;
    }

    /// A previous mix `[R, hc]` f32 as the hc split makes it (positive, summing near 1; caller frees).
    pub fn cpre(fx: *Fixture, rows: usize) !A {
        return fx.uniform(&.{ @intCast(rows), @intCast(fx.m.cfg.dsv4_hc_mult) }, 0.05, 0.45);
    }

    /// N(mean, std) of `shape` in `dt` (caller frees).
    pub fn normal(fx: *Fixture, shape: []const c_int, dt: mlx.mlx_dtype, mean: f32, std_: f32) !A {
        const k = try fx.nextKey();
        defer _ = mlx.mlx_array_free(k);
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_normal(&o, shape.ptr, shape.len, dt, mean, std_, k, mlx.gpuStream()));
        try mlx.check(mlx.mlx_array_eval(o));
        return o;
    }

    pub fn uniform(fx: *Fixture, shape: []const c_int, lo: f32, hi: f32) !A {
        const k = try fx.nextKey();
        defer _ = mlx.mlx_array_free(k);
        const s = mlx.gpuStream();
        const l = mlx.mlx_array_new_float(lo);
        defer _ = mlx.mlx_array_free(l);
        const h = mlx.mlx_array_new_float(hi);
        defer _ = mlx.mlx_array_free(h);
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_uniform(&o, l, h, shape.ptr, shape.len, .float32, k, s));
        try mlx.check(mlx.mlx_array_eval(o));
        return o;
    }

    fn nextKey(fx: *Fixture) !A {
        fx.draws += 1;
        var k = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_key(&k, fx.seed *% 1_000_003 +% fx.draws));
        return k;
    }

    fn put(fx: *Fixture, name: []const u8, x: A) !void {
        try fx.w.put(name, x);
    }

    fn putNamed(fx: *Fixture, comptime fmt: []const u8, args: anytype, x: A) !void {
        var buf: [160]u8 = undefined;
        try fx.put(try std.fmt.bufPrint(&buf, fmt, args), x);
    }

    /// `base`.weight (+ .scales, .biases) of an `[out, in]` linear (or `[E, out, in]` bank) in `fmt`.
    fn putLin(fx: *Fixture, comptime base: []const u8, args: anytype, shape: []const c_int, fmt: Fmt) !void {
        const fan_in: f32 = @floatFromInt(shape[shape.len - 1]);
        const w = try fx.normal(shape, .bfloat16, 0, 1 / @sqrt(fan_in));
        switch (fmt) {
            .bf16 => return fx.putNamed(base ++ ".weight", args, w),
            .fp8_exact => {
                // Values an mxfp8 code holds exactly, kept as bf16 (the release's fp8 wo_a).
                defer _ = mlx.mlx_array_free(w);
                const q = try quantize(w, 32, 8, "mxfp8");
                defer for (q) |a| if (a.ctx != null) {
                    _ = mlx.mlx_array_free(a);
                };
                var d = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_dequantize(&d, q[0], q[1], none, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", none, .{ .value = .bfloat16, .has_value = true }, mlx.gpuStream()));
                try mlx.check(mlx.mlx_array_eval(d));
                return fx.putNamed(base ++ ".weight", args, d);
            },
            .mxfp8, .mxfp4, .affine => {
                defer _ = mlx.mlx_array_free(w);
                const q = if (fmt == .mxfp8) try quantize(w, 32, 8, "mxfp8") else if (fmt == .mxfp4) try quantize(w, 32, 4, "mxfp4") else try quantize(w, fx.group, @intCast(fmt.affine), "affine");
                try fx.putNamed(base ++ ".weight", args, q[0]);
                try fx.putNamed(base ++ ".scales", args, q[1]);
                if (q[2].ctx != null) try fx.putNamed(base ++ ".biases", args, q[2]);
            },
        }
    }

    fn putVec(fx: *Fixture, comptime name: []const u8, args: anytype, shape: []const c_int, dt: mlx.mlx_dtype, mean: f32, std_: f32) !void {
        try fx.putNamed(name, args, try fx.normal(shape, dt, mean, std_));
    }

    /// One trunk layer's tensors under the names `loadLayer` reads, in the release's formats.
    /// Layer `li`'s tensors under `pfx` (a trunk layer's, or a DSpark stage's under "mtp.{d}.").
    pub fn putLayer(fx: *Fixture, c: *const config.Config, comptime pfx: []const u8, li: usize, E: u32, fp4: bool, affine: ?u32) !void {
        const d: c_int = @intCast(c.hidden_size);
        const hc: c_int = @intCast(c.dsv4_hc_mult);
        const mix = (2 + hc) * hc;
        const H: c_int = @intCast(c.num_attention_heads);
        const hd: c_int = @intCast(c.head_dim);
        const ql: c_int = @intCast(c.dsv4_q_lora_rank);
        const og: c_int = @intCast(c.dsv4_o_groups);
        const ol: c_int = @intCast(c.dsv4_o_lora_rank);
        const inter: c_int = @intCast(c.moe_intermediate_size);
        const ih: c_int = @intCast(c.dsv4_index_n_heads);
        const ihd: c_int = @intCast(c.dsv4_index_head_dim);
        const e: c_int = @intCast(E);
        const kv_src = (c.dsv41_kv_sources >> @intCast(li)) & 1 != 0;
        const ix_src = (c.dsv41_index_sources >> @intCast(li)) & 1 != 0;
        const ratio = c.dsv4_compress_ratios[li];
        // The release's expert plan: gate/up 3-bit at layers 1-9 and 14, 2-bit elsewhere; down 3-bit.
        const gu_bits: u32 = affine orelse if ((li >= 1 and li <= 9) or li == 14) 3 else 2;
        try fx.putVec(pfx ++ "attn_norm.weight", .{li}, &.{d}, .bfloat16, 1, 0.1);
        try fx.putVec(pfx ++ "ffn_norm.weight", .{li}, &.{d}, .bfloat16, 1, 0.1);
        try fx.putVec(pfx ++ "attn.q_norm.weight", .{li}, &.{ql}, .bfloat16, 1, 0.1);
        try fx.putVec(pfx ++ "attn.kv_norm.weight", .{li}, &.{hd}, .bfloat16, 1, 0.1);
        inline for (.{ "attn", "ffn" }) |which| {
            try fx.putVec(pfx ++ "hc_" ++ which ++ "_fn", .{li}, &.{ mix, hc * d }, .float32, 0, 0.01);
            try fx.putVec(pfx ++ "hc_" ++ which ++ "_scale", .{li}, &.{3}, .float32, 0.5, 0.1);
            try fx.putVec(pfx ++ "hc_" ++ which ++ "_base", .{li}, &.{mix}, .float32, 0, 0.5);
        }
        try fx.putLin(pfx ++ "attn.wq_a", .{li}, &.{ ql, d }, .mxfp8);
        try fx.putLin(pfx ++ "attn.wq_b", .{li}, &.{ H * hd, ql }, .mxfp8);
        try fx.putLin(pfx ++ "attn.wkv", .{li}, &.{ hd, d }, .mxfp8);
        try fx.putLin(pfx ++ "attn.wo_a", .{li}, &.{ og * ol, @divExact(H * hd, og) }, .fp8_exact);
        try fx.putLin(pfx ++ "attn.wo_b", .{li}, &.{ d, og * ol }, .mxfp8);
        try fx.putVec(pfx ++ "attn.attn_sink", .{li}, &.{H}, .float32, 0, 1);
        if (kv_src) {
            try fx.putLin(pfx ++ "attn.compressor.wkv", .{li}, &.{ hd, d }, .bf16);
            if (ratio > 1) try fx.putLin(pfx ++ "attn.compressor.wgate", .{li}, &.{ hd, d }, .bf16);
            try fx.putVec(pfx ++ "attn.compressor.norm.weight", .{li}, &.{hd}, .bfloat16, 1, 0.1);
        }
        if (ix_src) {
            try fx.putLin(pfx ++ "attn.indexer.wq_b", .{li}, &.{ ih * ihd, ql }, .mxfp8);
            try fx.putLin(pfx ++ "attn.indexer.weights_proj", .{li}, &.{ ih, d }, .bf16);
            if (kv_src) {
                try fx.putLin(pfx ++ "attn.indexer.wk", .{li}, &.{ ihd, hd }, .bf16);
                try fx.putVec(pfx ++ "attn.indexer.k_norm.weight", .{li}, &.{ihd}, .bfloat16, 1, 0.1);
            }
        }
        try fx.putLin(pfx ++ "ffn.gate", .{li}, &.{ e, d }, .bf16);
        try fx.putVec(pfx ++ "ffn.gate.bias", .{li}, &.{e}, .float32, 0, 0.05);
        try fx.putVec(pfx ++ "ffn.gate.bias_vl", .{li}, &.{e}, .float32, 0, 0.05);
        try fx.putLin(pfx ++ "ffn.shared_experts.w1", .{li}, &.{ inter, d }, .mxfp8);
        try fx.putLin(pfx ++ "ffn.shared_experts.w3", .{li}, &.{ inter, d }, .mxfp8);
        try fx.putLin(pfx ++ "ffn.shared_experts.w2", .{li}, &.{ d, inter }, .mxfp8);
        // One tensor an expert (the loader stacks them), so a full 384-expert bank never exists in bf16.
        for (0..E) |x| {
            try fx.putLin(pfx ++ "ffn.experts.{d}.w1", .{ li, x }, &.{ inter, d }, if (fp4) .mxfp4 else .{ .affine = gu_bits });
            try fx.putLin(pfx ++ "ffn.experts.{d}.w3", .{ li, x }, &.{ inter, d }, if (fp4) .mxfp4 else .{ .affine = gu_bits });
            try fx.putLin(pfx ++ "ffn.experts.{d}.w2", .{ li, x }, &.{ d, inter }, if (fp4) .mxfp4 else .{ .affine = affine orelse 3 });
        }
    }
};

const Fmt = union(enum) { bf16, fp8_exact, mxfp8, mxfp4, affine: u32 };

pub fn quantize(w: A, gs: c_int, bits: c_int, mode: [*:0]const u8) ![3]A {
    var qv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(qv);
    try mlx.check(mlx.mlx_quantize(&qv, w, mlx.mlx_optional_int.some(gs), mlx.mlx_optional_int.some(bits), mode, none, mlx.gpuStream()));
    var out: [3]A = .{ none, none, none };
    const n = mlx.mlx_vector_array_size(qv);
    for (out[0..n], 0..) |*a, i| {
        a.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(a, qv, i));
    }
    const vec = mlx.mlx_vector_array_new_data(&out, n);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_eval(vec));
    return out;
}

/// The release pack's config (`src/fixtures/model-configs`), parsed by the plugin.
pub fn releaseConfig() !config.Config {
    const json = @embedFile("../../../fixtures/model-configs/deepseek_v41-iq-mlx-3.0bpw.json");
    const mem: sdk_fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = json }} };
    const dir = mem.packDir();
    var p: @import("../../../abi/plugin.zig").Parsed = .{};
    const abi = @import("../../../abi/plugin.zig");
    if (!config.parse(&dir, abi.Str.of(json), .{}, null, false, &p).isOk()) return error.ConfigRefused;
    defer config.freeParsed(&p);
    return config.of(&p).*;
}

test "dsv41 dec fixture: layers 20..25 at the release's shapes build, prefill, and decode one token through today's path" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.init(gpa, .{ .ctx = 300 });
    defer fx.deinit();
    try std.testing.expectEqual(@as(usize, 300), fx.state().n);
    const ly = fx.layer(20);
    try std.testing.expect(ly.q_kv != null and ly.wo_a.qp.mode == .mxfp8 and ly.experts.gu != null and ly.idx != null and ly.comp != null);
    try std.testing.expectEqual(@as(u32, 2), ly.experts.gu.?.qp.bits);
    const x = try fx.stream(1);
    defer _ = mlx.mlx_array_free(x);
    const pre = try fx.cpre(1);
    defer _ = mlx.mlx_array_free(pre);
    const out = try dsv41.workerStep(fx.m, gpa, x, pre, 300, false, false);
    defer for (out) |o| {
        _ = mlx.mlx_array_free(o);
    };
    const host = try dsv41.hostF32(out[0]);
    defer gpa.free(host);
    for (host) |v| try std.testing.expect(std.math.isFinite(v));
}

test "dsv41 tensor parallel: the two ranks' experts add up to the whole layer's MoE, decode and prompt rows" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const base: Opts = .{ .lo = 20, .hi = 21, .experts = 8, .ctx = 0, .act = .float32, .experts_fp4 = true };
    const whole = try Fixture.init(gpa, base);
    defer whole.deinit();
    var ranks: [2]*Fixture = undefined;
    for (&ranks, 0..) |*r, i| {
        var o = base;
        o.tp = .{ .rank = @intCast(i), .size = 2 };
        r.* = try Fixture.init(gpa, o);
    }
    defer for (ranks) |r| r.deinit();
    try std.testing.expectEqual(whole.m.cfg.moe_intermediate_size / 2, ranks[0].m.cfg.moe_intermediate_size);
    for ([_]usize{ 1, dsv41.region_rows + 9 }) |rows| {
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const x = try sc.keep(try whole.normal(&.{ @intCast(rows), @intCast(whole.m.cfg.hidden_size) }, .float32, 0, 1));
        const r = try dsv41.route(&sc, whole.m, whole.layer(20), x, none);
        const want = try dsv41.moeShare(whole.m, gpa, 20, x, r.idx, r.wts);
        defer _ = mlx.mlx_array_free(want);
        var got: [2]A = undefined;
        for (&got, ranks) |*g, rank| g.* = try dsv41.moeShare(rank.m, gpa, 20, x, r.idx, r.wts);
        defer for (got) |g| {
            _ = mlx.mlx_array_free(g);
        };
        const sum = try sc.add(got[0], got[1]);
        const a = try dsv41.hostF32(want);
        defer gpa.free(a);
        const b = try dsv41.hostF32(sum);
        defer gpa.free(b);
        var peak: f32 = 0;
        for (a) |v| peak = @max(peak, @abs(v));
        try std.testing.expect(peak > 0);
        for (a, b) |u, v| try std.testing.expect(@abs(u - v) <= 2e-4 * peak);
    }
}

test "dsv41 tensor parallel: two ranks on half the heads and experts, summing each attention and MoE, give the whole model's stream" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const base: Opts = .{ .lo = 20, .hi = 22, .experts = 8, .ctx = 0, .act = .float32, .experts_fp4 = true };
    const whole = try Fixture.init(gpa, base);
    defer whole.deinit();
    var half = base;
    half.tp = .{ .rank = 1, .size = 2 };
    const rank1 = try Fixture.init(gpa, half);
    defer rank1.deinit();
    try std.testing.expectEqual(whole.m.cfg.num_attention_heads / 2, rank1.m.cfg.num_attention_heads);
    // On a NAX GPU MLX runs these f32 GEMMs as TF32 (`MLX_ENABLE_TF32`, on by default): a 10-bit mantissa. A wrong
    // shard sum is off by the summand, far above either bound.
    const tol: f32 = if (device.naxAvailable()) 1e-2 else 1e-3;
    // Two spans and a tail: a wide chunk, whose spans each sum their attention.
    for ([_]usize{ 1, 6, dsv41.region_rows + 9, 2 * dsv41.SPAN + 8 }) |rows| {
        const in = try Input.of(whole, rows);
        defer in.deinit();
        const want = try streamOf(gpa, whole, in);
        defer gpa.free(want);
        // Layer 20's second span is the first to see as many groups as it keeps picks: the ranks score it in parts.
        const got = try tpStream(gpa, base, in, 2, @intFromBool(rows >= 2 * dsv41.SPAN));
        defer gpa.free(got);
        var peak: f32 = 0;
        for (want) |v| peak = @max(peak, @abs(v));
        try std.testing.expect(peak > 0);
        for (want, got) |u, v| try std.testing.expect(@abs(u - v) <= tol * peak);
    }
}

test "dist N-rank: four ranks on a quarter of the heads and experts, summing each attention and MoE, give the whole model's stream" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const base: Opts = .{ .lo = 20, .hi = 22, .experts = 8, .ctx = 0, .act = .float32, .experts_fp4 = true };
    const whole = try Fixture.init(gpa, base);
    defer whole.deinit();
    var quarter = base;
    quarter.tp = .{ .rank = 3, .size = 4 };
    const rank3 = try Fixture.init(gpa, quarter);
    defer rank3.deinit();
    try std.testing.expectEqual(whole.m.cfg.num_attention_heads / 4, rank3.m.cfg.num_attention_heads);
    try std.testing.expectEqual(whole.m.cfg.dsv4_o_groups / 4, rank3.m.cfg.dsv4_o_groups);
    try std.testing.expectEqual(whole.m.cfg.moe_intermediate_size / 4, rank3.m.cfg.moe_intermediate_size);
    const tol: f32 = if (device.naxAvailable()) 1e-2 else 1e-3;
    for ([_]usize{ 1, dsv41.region_rows + 9 }) |rows| {
        const in = try Input.of(whole, rows);
        defer in.deinit();
        const want = try streamOf(gpa, whole, in);
        defer gpa.free(want);
        const got = try tpStream(gpa, base, in, 4, 0);
        defer gpa.free(got);
        var peak: f32 = 0;
        for (want) |v| peak = @max(peak, @abs(v));
        try std.testing.expect(peak > 0);
        for (want, got) |u, v| try std.testing.expect(@abs(u - v) <= tol * peak);
    }
}

test "dsv41 tensor parallel: two ranks under an ablation give the whole ablated model's stream, ablated where it parts from the plain one" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const base: Opts = .{ .lo = 20, .hi = 22, .experts = 8, .ctx = 0, .act = .float32, .experts_fp4 = true };
    const whole = try Fixture.init(gpa, base);
    defer whole.deinit();
    defer disarmPass(whole.m);
    const hidden = whole.m.cfg.hidden_size;
    const col = 3;
    const dir = try oneHot(gpa, hidden, col);
    defer _ = mlx.mlx_array_free(dir);
    const tol: f32 = if (device.naxAvailable()) 1e-2 else 1e-3;
    for ([_]usize{ 1, 6, dsv41.region_rows + 9, 2 * dsv41.SPAN + 8 }) |rows| {
        const in = try Input.of(whole, rows);
        defer in.deinit();
        const plain = try streamOf(gpa, whole, in);
        defer gpa.free(plain);
        try armPass(whole.m, ablationSpec(dir));
        const want = try streamOf(gpa, whole, in);
        defer gpa.free(want);
        disarmPass(whole.m);
        // As the plain test's: layer 20's second span may score its picks in parts.
        var gathered: usize = 0;
        const got = try tpStreamSeen(gpa, base, in, 2, 1, null, &gathered, ablationSpec(dir));
        defer gpa.free(got);
        var peak: f32 = 0;
        for (want) |v| peak = @max(peak, @abs(v));
        for (want, got) |u, v| try std.testing.expect(@abs(u - v) <= tol * peak);
        // Column `col` is where the ablation acts: a write a split path left unablated lands there.
        var moved: f32 = 0;
        var off: f32 = 0;
        var i: usize = col;
        while (i < want.len) : (i += hidden) {
            moved = @max(moved, @abs(plain[i] - want[i]));
            off = @max(off, @abs(got[i] - want[i]));
        }
        try std.testing.expect(moved > 0);
        try std.testing.expect(off <= moved / 8);
    }
}

test "dsv41 tensor parallel: on the fused decode kernels a layered profile empties the column only at the writes its sites name, alone and on two ranks" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const base: Opts = .{ .lo = 20, .hi = 22, .experts = 8, .ctx = 0, .experts_fp4 = true, .fused = true };
    const whole = try Fixture.init(gpa, base);
    defer whole.deinit();
    defer disarmPass(whole.m);
    // A step ablates in `blockTail` only where the fused kernels take its layers.
    for (base.lo..base.hi) |li| if (decode.in_proj.planRows(whole.m, whole.layer(li), 1) == null) return error.SkipZigTest;
    const hidden = whole.m.cfg.hidden_size;
    const col = 3;
    // Layers 20 and 21 read and write the unit vector along `col` (rows 21 and 22); the rows before them are zero.
    const rows: u32 = base.hi + 1;
    const host = try gpa.alloc(f32, rows * hidden);
    defer gpa.free(host);
    @memset(host, 0);
    for (base.lo..base.hi) |li| host[(li + 1) * hidden + col] = 1;
    const table = mlx.mlx_array_new_data(host.ptr, &[_]c_int{ 1, @intCast(rows), @intCast(hidden) }, 3, .float32);
    defer _ = mlx.mlx_array_free(table);
    const attn = @intFromEnum(abl.Site.attn);
    const ffn = @intFromEnum(abl.Site.ffn);
    for ([_]usize{ 1, decode.max_rows }) |n| {
        const raw = try Input.of(whole, n);
        defer raw.deinit();
        // The stream enters without the column, so it leaves without it only when every write loses it.
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const keep = try sc.astype(try sc.sub(try sc.f(1), try sc.keep(try oneHot(gpa, hidden, col))), .bfloat16);
        const in: Input = .{ .x = sc.out(try sc.mul(raw.x, keep)), .pre = raw.pre };
        defer _ = mlx.mlx_array_free(in.x);
        for ([_]u8{ attn | ffn, ffn, attn }) |sites| {
            const spec: abl.Spec = .{ .directions = .{ .ctx = table.ctx }, .strength = 1, .key = 0x1a1e, .deep = true, .rows = rows, .reads = .{ .ctx = table.ctx }, .sites = sites };
            try armPass(whole.m, spec);
            const one = try streamOf(gpa, whole, in);
            defer gpa.free(one);
            disarmPass(whole.m);
            const two = try tpStreamSeen(gpa, base, in, 2, 0, null, null, spec);
            defer gpa.free(two);
            for ([_][]const f32{ one, two }) |out| {
                var peak: f32 = 0;
                var i: usize = col;
                while (i < out.len) : (i += hidden) peak = @max(peak, @abs(out[i]));
                try std.testing.expectEqual(sites == attn | ffn, peak == 0);
            }
        }
    }
}

test "dsv41 seq split: two ranks preserve the stream words with whole spans and a short odd last span" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    for ([_]usize{ 2 * dsv41.SPAN, dsv41.SPAN + 33 }, [_]usize{ 20, 2 }) |rows, lo| {
        // Layer 20 splits the second span's picks. Layer 2 pools pairs and keeps the odd row for the next chunk.
        var o: Opts = .{ .lo = lo, .hi = lo + 2, .experts = 8, .ctx = 0, .experts_fp4 = true };
        const f = try Fixture.init(gpa, o);
        defer f.deinit();
        const picks: usize = @intFromBool(lo == 20);
        const in = try Input.of(f, rows);
        defer in.deinit();
        var baseline: [][]f32 = undefined;
        const want = try tpStreamWithCaches(gpa, o, in, 2, picks, &baseline);
        defer freeF32s(gpa, baseline);
        defer gpa.free(want);
        o.seq_split = true;
        o.seq_halves = true; // Short chunks keep one attention and one MoE scatter per layer.
        // Two latent/window and three router gathers per layer, two source projections and the terminal stream and mix.
        const gathers = 5 * (o.hi - o.lo) + 2 + 2 + picks;
        var split: [][]f32 = undefined;
        const got = try tpStreamWithCaches(gpa, o, in, 2, gathers, &split);
        defer freeF32s(gpa, split);
        defer gpa.free(got);
        var moved: usize = 0;
        var worst: u32 = 0;
        for (want, got) |u, v| {
            const ulps = bf16Ulps(u, v);
            moved += @intFromBool(ulps != 0);
            worst = @max(worst, ulps);
        }
        std.debug.print("[seq-split] {d} rows: {d}/{d} stream words moved, maximum {d} bf16 steps\n", .{ rows, moved, got.len, worst });
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
        try expectSameF32s(baseline, split);
    }
}

test "dsv41 seq halves: skewed ranks preserve the split stream and caches across the cut" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    for ([_]usize{ 8192, 7001 }, [_]bool{ false, true }) |rows, pack| {
        // Layer 2 pools and indexes the rows. Layer 3 consumes its keys on both sides of the cut.
        var opts: Opts = .{ .lo = 2, .hi = 4, .ctx = 0, .experts = 8, .experts_fp4 = true, .seq_split = true };
        const src = try Fixture.init(gpa, opts);
        defer src.deinit();
        const in = try Input.of(src, rows);
        defer in.deinit();
        var plain: [][]f32 = undefined;
        const want = try tpStreamWithCaches(gpa, opts, in, 2, 15, &plain);
        defer freeF32s(gpa, plain);
        defer gpa.free(want);
        opts.seq_halves = true;
        opts.seq_pack = pack;
        opts.seq_sum_run = if (pack) 2 else 0;
        // Each also with `Dsv41Model.out_piece` (`wo_a`'s rows regrouped as words, one `wo_b` a full piece of a half's
        // sum) and the encoder layers' dense weights kept from the load.
        for ([_]bool{ false, true }) |piece| {
            opts.out_piece = piece;
            opts.dense_keep = piece;
            var halves: [][]f32 = undefined;
            const got = try tpStreamWithCaches(gpa, opts, in, 2, if (pack) 20 else 30, &halves);
            defer freeF32s(gpa, halves);
            defer gpa.free(got);
            var moved: usize = 0;
            var worst: u32 = 0;
            for (want, got) |x, y| {
                const ulps = bf16Ulps(x, y);
                moved += @intFromBool(ulps != 0);
                worst = @max(worst, ulps);
            }
            std.debug.print("[seq-halves] {d} rows, out piece and dense keep {}: {d} stream words moved, at most {d} bf16 steps\n", .{ rows, piece, moved, worst });
            try std.testing.expect(std.mem.eql(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got)));
            try expectSameF32s(plain, halves);
        }
    }
}

test "dsv41 seq halves: full and ragged wide chunks match the plain split on two ranks" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var o: Opts = .{ .lo = 2, .hi = 4, .ctx = 0, .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_sum_run = 2, .moe_rows = 8192 };
    const f = try Fixture.init(gpa, o);
    defer f.deinit();
    for ([_]usize{ 16384, 11350 }, [_]usize{ 8192, 5632 }) |rows, cut| {
        const in = try Input.of(f, rows);
        defer in.deinit();
        o.seq_halves = false;
        var plain: [][]f32 = undefined;
        const want = try tpChunked(gpa, o, in, &.{rows}, splitScatters(o, rows), &plain);
        defer _ = mlx.mlx_array_free(want);
        defer freeF32s(gpa, plain);
        o.seq_halves = true;
        // The halves also with `Dsv41Model.out_piece` (one `wo_b` a full piece of each half's sum) and the encoder
        // layers' dense weights kept from the load.
        for ([_]bool{ false, true }) |piece| {
            o.out_piece = piece;
            o.dense_keep = piece;
            var halves: [][]f32 = undefined;
            const got = try tpChunked(gpa, o, in, &.{rows}, splitScatters(o, cut) + splitScatters(o, rows - cut), &halves);
            defer _ = mlx.mlx_array_free(got);
            defer freeF32s(gpa, halves);
            try std.testing.expect(try sameStream(gpa, if (piece) "skewed halves with one wo_b a piece and dense weights kept against the plain split" else "skewed halves against the plain split", want, got));
            try expectSameF32s(plain, halves);
        }
        o.out_piece = false;
        o.dense_keep = false;
    }
}

test "dsv41 seq hide: the halves' experts in two parts keep two ranks' stream, mix and caches, with the same collectives in another order" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var o: Opts = .{ .lo = 2, .hi = 4, .ctx = 0, .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_halves = true, .seq_sum_run = 2, .moe_rows = 8192, .out_piece = true, .dense_keep = true };
    const source = try Fixture.init(gpa, o);
    defer source.deinit();
    // A 16k chunk and an 8k chunk cut in the middle, then the 109k prompt's last chunk on the plan's cut. Its half B
    // runs its last 2526 rows as a second expert call on the release bank's smaller row tile, so B's experts have two
    // gate-up parts.
    for ([_]usize{ 16384, 8192, 10718 }, [_]usize{ 8192, 4096, 6656 }) |rows, cut| {
        o.plan = rows == 10718;
        o.experts = if (o.plan) 384 else 8;
        const in = try Input.of(source, rows);
        defer in.deinit();
        const scatters = splitScatters(o, cut) + splitScatters(o, rows - cut);
        o.seq_hide = false;
        var today_calls: std.ArrayList(Group.Call) = .empty;
        defer today_calls.deinit(gpa);
        var today: [][]f32 = undefined;
        const want = try tpChunkedCalls(gpa, o, in, &.{rows}, scatters, &today, &today_calls);
        defer _ = mlx.mlx_array_free(want);
        defer freeF32s(gpa, today);
        o.seq_hide = true;
        var hide_calls: std.ArrayList(Group.Call) = .empty;
        defer hide_calls.deinit(gpa);
        var hidden: [][]f32 = undefined;
        const got = try tpChunkedCalls(gpa, o, in, &.{rows}, scatters, &hidden, &hide_calls);
        defer _ = mlx.mlx_array_free(got);
        defer freeF32s(gpa, hidden);
        var label: [64]u8 = undefined;
        try std.testing.expect(try sameStream(gpa, try std.fmt.bufPrint(&label, "hidden waits, {d} rows cut at {d}", .{ rows, cut }), want, got));
        try expectSameF32s(today, hidden);
        // Every collective is still issued, in kind, shape and dtype. A's MoE sum now follows B's two router gathers
        // (packed: the MoE input, then the ids with the weights).
        try expectSameCallSet(gpa, today_calls.items, hide_calls.items);
        const moe_rows = 2 * seq_split.Rows.init(cut, dsv41.SPAN, 0).width;
        const first = firstScatter(today_calls.items, moe_rows).?;
        try std.testing.expectEqual(first + 2, firstScatter(hide_calls.items, moe_rows).?);
    }
}

test "dsv41 picks hide: index picks sent ahead of the work before them keep two ranks' stream, mix and caches, with the same collectives in another order" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    // Layer 2 is an index source: each half scores its rows of a span in parts and gathers every rank's picks.
    var o: Opts = .{ .lo = 2, .hi = 4, .ctx = 0, .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_halves = true, .seq_hide = true, .seq_sum_run = 2, .moe_rows = 8192, .out_piece = true, .dense_keep = true };
    const source = try Fixture.init(gpa, o);
    defer source.deinit();
    const rows = 16384;
    const cut = 8192;
    const in = try Input.of(source, rows);
    defer in.deinit();
    const scatters = splitScatters(o, cut) + splitScatters(o, rows - cut);
    // One index group a half, then groups of four spans, as a long prompt's bound cuts them.
    defer dsv41.test_index_group = null;
    for ([_]?usize{ null, 4 }) |group| {
        dsv41.test_index_group = group;
        o.picks_hide = false;
        var today_calls: std.ArrayList(Group.Call) = .empty;
        defer today_calls.deinit(gpa);
        var today: [][]f32 = undefined;
        const want = try tpChunkedCalls(gpa, o, in, &.{rows}, scatters, &today, &today_calls);
        defer _ = mlx.mlx_array_free(want);
        defer freeF32s(gpa, today);
        o.picks_hide = true;
        var hide_calls: std.ArrayList(Group.Call) = .empty;
        defer hide_calls.deinit(gpa);
        var hidden: [][]f32 = undefined;
        const got = try tpChunkedCalls(gpa, o, in, &.{rows}, scatters, &hidden, &hide_calls);
        defer _ = mlx.mlx_array_free(got);
        defer freeF32s(gpa, hidden);
        var label: [64]u8 = undefined;
        try std.testing.expect(try sameStream(gpa, try std.fmt.bufPrint(&label, "hidden picks, index groups of {?d} spans", .{group}), want, got));
        try expectSameF32s(today, hidden);
        // Every collective is still issued; the picks, B's input and A's routes move ahead of the attention sums.
        try expectSameCallSet(gpa, today_calls.items, hide_calls.items);
        try std.testing.expect(!sameCallOrder(today_calls.items, hide_calls.items));
    }
}

/// `a` and `b` hold the same collectives in the same order.
fn sameCallOrder(a: []const Group.Call, b: []const Group.Call) bool {
    if (a.len != b.len) return false;
    for (a, b) |x, y| if (x.kind != y.kind or x.dtype != y.dtype or x.ndim != y.ndim or !std.mem.eql(c_int, &x.shape, &y.shape)) return false;
    return true;
}

test "dsv41 seq ced: an encode pass's halves hand CED its compressor rows in place of the stream, keeping two ranks' caches" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var o: Opts = .{ .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_halves = true, .seq_hide = true, .seq_sum_run = 2, .moe_rows = 8192, .out_piece = true, .dense_keep = true };
    const source = try Fixture.initCedPair(gpa, o);
    defer source.deinit();
    // Halves of 8192 and 4096 rows, and a ragged chunk whose rank 1 holds a short last span. Each also pooled span by
    // span: the CED projection then takes the other mix kernel.
    for ([_]usize{ 16384, 8192, 11350 }) |rows| for ([_]bool{ true, false }) |joined| {
        o.split_runs = joined;
        const in = try Input.of(source, rows);
        defer in.deinit();
        o.seq_ced = false;
        var stream_gathers: usize = 0;
        const want = try tpEncode(gpa, o, in, &stream_gathers);
        defer freeF32s(gpa, want);
        o.seq_ced = true;
        var ced_gathers: usize = 0;
        const got = try tpEncode(gpa, o, in, &ced_gathers);
        defer freeF32s(gpa, got);
        std.debug.print("[seq-ced] {d} rows, joined {}: {d} gathers against {d}\n", .{ rows, joined, ced_gathers, stream_gathers });
        try expectSameF32s(want, got);
        // One gather of CED's rows a half replaces the two of its stream and mix.
        try std.testing.expectEqual(stream_gathers - 2, ced_gathers);
    };
}

test "dsv41 tail hide: a replaying chunk's halves hand over CED's rows and the replayed rows in place of the stream, keeping two ranks' replay and caches" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var o: Opts = .{ .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_halves = true, .seq_hide = true, .seq_ced = true, .seq_sum_run = 2, .moe_rows = 8192, .out_piece = true, .dense_keep = true };
    const source = try Fixture.initCedPair(gpa, o);
    defer source.deinit();
    // A 16k chunk alone; the 44k prompt's shape, a 16k encode chunk then its 11350-row last chunk on the plan's cut;
    // a short last chunk the halves do not take, which runs today's path with the switch on.
    const Case = struct { ends: []const usize, plan: bool, halves: bool };
    for ([_]Case{
        .{ .ends = &.{16384}, .plan = false, .halves = true },
        .{ .ends = &.{ 16384, 16384 + 11350 }, .plan = true, .halves = true },
        .{ .ends = &.{3160}, .plan = false, .halves = false },
    }) |c| {
        o.plan = c.plan;
        const in = try Input.of(source, c.ends[c.ends.len - 1]);
        defer in.deinit();
        o.tail_hide = false;
        var stream_gathers: usize = 0;
        const want = try tpReplay(gpa, o, in, c.ends, &stream_gathers);
        defer freeF32s(gpa, want);
        o.tail_hide = true;
        var tail_gathers: usize = 0;
        const got = try tpReplay(gpa, o, in, c.ends, &tail_gathers);
        defer freeF32s(gpa, got);
        std.debug.print("[tail-hide] chunks ending {any}: {d} gathers against {d}\n", .{ c.ends, tail_gathers, stream_gathers });
        try expectSameF32s(want, got);
        // The halves' two streams and two mixes become one gather of CED's rows a half and one of the replayed rows.
        try std.testing.expectEqual(if (c.halves) stream_gathers - 1 else stream_gathers, tail_gathers);
    }
}

test "dsv41 half wide: a 32768-row chunk and a ragged one past 16384 rows in wide halves match the plain split on two ranks" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var o: Opts = .{ .lo = 2, .hi = 4, .ctx = 0, .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_sum_run = 2, .moe_rows = 8192, .out_piece = true, .dense_keep = true };
    const source = try Fixture.init(gpa, o);
    defer source.deinit();
    // 16384 + 16384 rows, each half one 16384-row expert call. 20480 + 20480 rows: calls wider than any a chunk of up
    // to 32768 rows makes. Then 16384 rows and the 44k prompt's last chunk as one chunk on the plan's cut with the
    // release's 384 experts: 13824 rows, and 13911 rows whose experts pad to 14080.
    const Case = struct { rows: usize, plan: bool, cut: usize };
    for ([_]Case{
        .{ .rows = 32768, .plan = false, .cut = 16384 },
        .{ .rows = 40960, .plan = false, .cut = 20480 },
        .{ .rows = 27735, .plan = true, .cut = 13824 },
    }) |c| {
        o.experts = if (c.plan) 384 else 8;
        const in = try Input.of(source, c.rows);
        defer in.deinit();
        o.seq_halves = false;
        o.seq_hide = false;
        o.half_wide = false;
        o.plan = false;
        o.moe_csort = false;
        var plain: [][]f32 = undefined;
        const want = try tpChunked(gpa, o, in, &.{c.rows}, splitScatters(o, c.rows), &plain);
        defer _ = mlx.mlx_array_free(want);
        defer freeF32s(gpa, plain);
        o.seq_halves = true;
        o.half_wide = true;
        o.plan = c.plan;
        // The halves' experts whole on the argsorts, then in two parts around the other half's work
        // (`Dsv41Model.seq_hide`) on the counting sort, whose 20480-row call counts 122880 routes.
        for ([_]bool{ false, true }) |hide| {
            o.seq_hide = hide;
            o.moe_csort = hide;
            var halves: [][]f32 = undefined;
            const got = try tpChunked(gpa, o, in, &.{c.rows}, splitScatters(o, c.cut) + splitScatters(o, c.rows - c.cut), &halves);
            defer _ = mlx.mlx_array_free(got);
            defer freeF32s(gpa, halves);
            var label: [112]u8 = undefined;
            try std.testing.expect(try sameStream(gpa, try std.fmt.bufPrint(&label, "{d} rows in wide halves {d} + {d}, hidden waits {}, against the plain split", .{ c.rows, c.cut, c.rows - c.cut, hide }), want, got));
            try expectSameF32s(plain, halves);
        }
    }
}

test "dsv41 half wide: a 32768-row chunk in halves of 16384 gives two ranks the stream and caches of two 16384-row chunks" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const half = 16384;
    var o: Opts = .{ .lo = 2, .hi = 4, .ctx = 0, .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_halves = true, .seq_hide = true, .seq_sum_run = 2, .moe_rows = 8192, .out_piece = true, .dense_keep = true };
    const source = try Fixture.init(gpa, o);
    defer source.deinit();
    const in = try Input.of(source, 2 * half);
    defer in.deinit();
    // The switch off: two 16384-row chunks, halves of 8192 rows.
    var off_calls: std.ArrayList(Group.Call) = .empty;
    defer off_calls.deinit(gpa);
    var off: [][]f32 = undefined;
    const want = try tpChunkedCalls(gpa, o, in, &.{ half, 2 * half }, 4 * splitScatters(o, half / 2), &off, &off_calls);
    defer _ = mlx.mlx_array_free(want);
    defer freeF32s(gpa, off);
    o.half_wide = true;
    // The switch leaves chunks of up to 16384 rows as they are: the same collectives in the same order.
    var same_calls: std.ArrayList(Group.Call) = .empty;
    defer same_calls.deinit(gpa);
    var same: [][]f32 = undefined;
    const narrow = try tpChunkedCalls(gpa, o, in, &.{ half, 2 * half }, 4 * splitScatters(o, half / 2), &same, &same_calls);
    defer _ = mlx.mlx_array_free(narrow);
    defer freeF32s(gpa, same);
    try std.testing.expect(try sameStream(gpa, "two 16384-row chunks with wide halves allowed against the switch off", want, narrow));
    try expectSameF32s(off, same);
    try std.testing.expectEqualDeep(off_calls.items, same_calls.items);
    // One 32768-row chunk: halves of 16384 rows, one expert call each.
    var wide: [][]f32 = undefined;
    const got = try tpChunked(gpa, o, in, &.{2 * half}, 2 * splitScatters(o, half), &wide);
    defer _ = mlx.mlx_array_free(got);
    defer freeF32s(gpa, wide);
    try std.testing.expect(try sameStream(gpa, "one 32768-row chunk in halves of 16384 against two 16384-row chunks", want, got));
    try expectSameF32s(off, wide);
}

test "dsv41 combine epi: the shared down projection carrying the MoE's combine keeps two ranks' stream and caches in 16384-row halves and a ragged tail" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var o: Opts = .{ .lo = 2, .hi = 4, .ctx = 0, .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_halves = true, .seq_hide = true, .half_wide = true, .seq_sum_run = 2, .moe_rows = 8192, .out_piece = true, .dense_keep = true, .moe_csort = true };
    const source = try Fixture.init(gpa, o);
    defer source.deinit();
    // The best line's 32768-row chunk (two expert calls of 16384 rows a layer) and the 44k prompt's ragged last chunk
    // on the plan's cut with the release's 384 experts (13824 + 13911 rows, padded expert calls).
    const Case = struct { rows: usize, plan: bool, cut: usize };
    for ([_]Case{ .{ .rows = 32768, .plan = false, .cut = 16384 }, .{ .rows = 27735, .plan = true, .cut = 13824 } }) |c| {
        o.experts = if (c.plan) 384 else 8;
        o.plan = c.plan;
        const in = try Input.of(source, c.rows);
        defer in.deinit();
        const scatters = splitScatters(o, c.cut) + splitScatters(o, c.rows - c.cut);
        o.combine_epi = false;
        var off: [][]f32 = undefined;
        const want = try tpChunked(gpa, o, in, &.{c.rows}, scatters, &off);
        defer _ = mlx.mlx_array_free(want);
        defer freeF32s(gpa, off);
        o.combine_epi = true;
        const calls = dsv41.combine_epi_calls;
        var on: [][]f32 = undefined;
        const got = try tpChunked(gpa, o, in, &.{c.rows}, scatters, &on);
        defer _ = mlx.mlx_array_free(got);
        defer freeF32s(gpa, on);
        try std.testing.expect(dsv41.combine_epi_calls > calls);
        var label: [112]u8 = undefined;
        try std.testing.expect(try sameStream(gpa, try std.fmt.bufPrint(&label, "combine epi, {d} rows in halves {d} + {d}, {d} calls", .{ c.rows, c.cut, c.rows - c.cut, dsv41.combine_epi_calls - calls }), want, got));
        try expectSameF32s(off, on);
    }
}

test "dsv41 digest: a state's lines repeat, name every layer's ring and the blocks of its caches, and move with the input" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const o: Opts = .{ .lo = 2, .hi = 4, .ctx = 0, .experts = 8, .experts_fp4 = true, .dense_keep = true };
    const f = try Fixture.init(gpa, o);
    defer f.deinit();
    // 33 spans: layer 2 pools them to 4224 compressed rows and index keys, a whole block and a short one.
    const rows = 8448;
    const in = try Input.of(f, rows);
    defer in.deinit();
    var lines: [3]std.ArrayList(digest.Entry) = @splat(.empty);
    defer for (&lines) |*l| l.deinit(gpa);
    {
        const out = try in.step(gpa, f.m);
        defer for (out) |x| {
            _ = mlx.mlx_array_free(x);
        };
        const st = &f.m.dec_state.?;
        try dsv41.digestState(gpa, f.m, st, 0, rows, &lines[0]);
        try dsv41.digestState(gpa, f.m, st, 0, rows, &lines[1]);
        try std.testing.expectEqualSlices(digest.Entry, lines[0].items, lines[1].items);
        // One ring line a layer, and each cache of layer 2 in blocks that cover its rows in order.
        var rings: usize = 0;
        for ([_]digest.Kind{ .comp, .keys }, [_]?dsv41.Rows{ st.layers[o.lo].comp, st.layers[o.lo].idx_k }) |kind, cache| {
            const used = (cache orelse return error.TestUnexpectedResult).used;
            try std.testing.expectEqual(rows / 2, used);
            var at: usize = 0;
            var blocks: usize = 0;
            for (lines[0].items) |e| if (e.kind == kind and e.layer == o.lo) {
                try std.testing.expectEqual(at, e.a);
                try std.testing.expect(e.b - e.a <= digest.block_rows);
                at = e.b;
                blocks += 1;
            };
            try std.testing.expectEqual(used, at);
            try std.testing.expectEqual(2, blocks);
        }
        for (lines[0].items) |e| rings += @intFromBool(e.kind == .ring);
        try std.testing.expectEqual(st.layers.len, rings);
    }
    // Another input moves the lines of the layers that ran, and leaves the ring of a layer that did not.
    const neg = try in.negated();
    defer neg.deinit();
    const out = try neg.step(gpa, f.m);
    defer for (out) |x| {
        _ = mlx.mlx_array_free(x);
    };
    try dsv41.digestState(gpa, f.m, &f.m.dec_state.?, 0, rows, &lines[2]);
    try std.testing.expectEqual(lines[0].items.len, lines[2].items.len);
    for (lines[0].items, lines[2].items) |a, b| {
        try std.testing.expectEqual(a.kind, b.kind);
        try std.testing.expectEqual(a.layer, b.layer);
        if (a.layer == o.lo) try std.testing.expect(a.hash != b.hash);
        if (a.layer < o.lo) try std.testing.expectEqual(a.hash, b.hash);
    }
}

/// The scatters two ranks issue for the steps that end at `ends`, each on the cut rank 0's plan gives it (no cut: a
/// plain split). A step whose last span is `region_rows` rows or fewer runs unsplit and issues none.
fn planScatters(gpa: std.mem.Allocator, o: Opts, ends: []const usize) !usize {
    var rank0 = o;
    rank0.tp = .{ .rank = 0, .size = 2 };
    const fx = try Fixture.init(gpa, rank0);
    defer fx.deinit();
    var n: usize = 0;
    var at: usize = 0;
    for (ends) |end| {
        const rows = end - at;
        at = end;
        if (rows % dsv41.SPAN != 0 and rows % dsv41.SPAN <= dsv41.region_rows) continue;
        n += if (dsv41.promptHalfCut(fx.m, rows, dsv41.SPAN)) |cut| splitScatters(o, cut) + splitScatters(o, rows - cut) else splitScatters(o, rows);
    }
    return n;
}

const RideArm = struct { ends: []const usize, ride: bool, differ: bool = false };

/// Runs `rows` rows on two ranks through the plain path over the steps ending at `plain`, then each arm's. An arm with
/// the tail ride (`Opts.tail_ride`) must give the plain path's stream and caches word for word; one without it prints
/// how many stream words it moves (`differ`: it must move some).
fn tailRideArms(gpa: std.mem.Allocator, rows: usize, plain: []const usize, arms: []const RideArm) !void {
    // The release's 384 experts: a short call gives them its own tiles, and the shared expert its quantized kernel.
    var o: Opts = .{ .lo = 2, .hi = 4, .ctx = 0, .experts = 384, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_halves = true, .seq_hide = true, .half_wide = true, .plan = true, .seq_sum_run = 2, .moe_rows = 8192, .out_piece = true, .dense_keep = true, .moe_csort = true };
    const source = try Fixture.init(gpa, o);
    defer source.deinit();
    const in = try Input.of(source, rows);
    defer in.deinit();
    var plain_caches: [][]f32 = undefined;
    const want = try tpChunked(gpa, .{ .lo = o.lo, .hi = o.hi, .ctx = 0, .experts = o.experts, .experts_fp4 = true }, in, plain, 0, &plain_caches);
    defer _ = mlx.mlx_array_free(want);
    defer freeF32s(gpa, plain_caches);
    for (arms) |arm| {
        o.tail_ride = arm.ride;
        var caches: [][]f32 = undefined;
        const got = try tpChunked(gpa, o, in, arm.ends, try planScatters(gpa, o, arm.ends), &caches);
        defer _ = mlx.mlx_array_free(got);
        defer freeF32s(gpa, caches);
        var label: [112]u8 = undefined;
        const same = try sameStream(gpa, try std.fmt.bufPrint(&label, "tail ride {}, {d} rows in {d} steps, against the plain 8192-row chunks", .{ arm.ride, rows, arm.ends.len }), want, got);
        if (arm.ride) {
            try std.testing.expect(same);
            try expectSameF32s(plain_caches, caches);
        }
        if (arm.differ) try std.testing.expect(!same);
    }
}

test "dsv41 tail ride: 8192 * 2 + 50 rows as a wide step whose tail rides its expert call give two ranks the plain path's stream and caches at 8192-row chunks" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    // Two 8192-row chunks and a 50-row tail. At 8192-row chunks the engine merges the tail into
    // the second chunk, which leads with 4096 rows, so the steps are 8192, 4096 and 4146 rows and the tail's experts
    // run inside the 4146-row call.
    const rows = 16434;
    const led = [_]usize{ 8192, 12288, rows };
    // The levers over the same led steps, then the rows as one 16434-row step and as an 8192-row lead and an
    // 8242-row step: a 32768- and a 16384-row chunk's layouts. Without the switch a wide step's last 50 rows take an
    // expert call of their own. With it they ride the wide call.
    try tailRideArms(std.testing.allocator, rows, &led, &.{
        .{ .ends = &led, .ride = false },
        .{ .ends = &.{rows}, .ride = false },
        .{ .ends = &.{rows}, .ride = true },
        .{ .ends = &.{ 8192, rows }, .ride = false },
        .{ .ends = &.{ 8192, rows }, .ride = true },
    });
}

test "dsv41 tail ride: a tail the driver runs alone and an unsplit step's short last group give two ranks the plain path's stream and caches at 8192-row chunks" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    // 8192 * 2 + 1030 rows. The 8192-row chunks run the 1030 rows as a chunk of their own, whose router is MLX's
    // split-K kernel. A wider chunk leads with 8704 rows and runs the other 8710 unsplit (their last span is 6
    // rows), in groups of 8192 and 518 rows: the first 512 rows of the tail take a wide group's router. With the
    // switch the driver stops the chunk at 16384 rows (`wide_tail.alone`), so the steps are 16384 and 1030 rows.
    const alone = 16384 + 1030;
    try tailRideArms(std.testing.allocator, alone, &.{ 8192, 16384, alone }, &.{
        .{ .ends = &.{ dsv41.leadRows(alone, false), alone }, .ride = false },
        .{ .ends = &.{ 16384, alone }, .ride = true },
    });
    // 8192 * 2 + 2054 rows. The tail is past the rows a short chunk has, so it stays in the wider chunk, which
    // leads with 9216 rows and runs the other 9222 unsplit. Without the switch their last group is 1030 rows with a
    // split-K router of its own, where the 8192-row chunks route those rows in the 2054-row tail chunk. With it the
    // 9222 rows run as groups of 4864 and 4358.
    const led = 16384 + 2054;
    try tailRideArms(std.testing.allocator, led, &.{ 8192, 16384, led }, &.{
        .{ .ends = &.{ dsv41.leadRows(led, false), led }, .ride = false },
        .{ .ends = &.{ dsv41.leadRows(led, false), led }, .ride = true },
    });
}

test "dsv41 tail ahead: a 32768-row chunk that merged a 75-row tail gives two ranks the plain path's stream and caches whole and led" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    // The 262k prompt's last chunk. Read ahead at 32768 rows it leads with 16384 rows and runs the rest after them;
    // with `dsv41-tail-ahead` all its rows are read ahead and it runs whole. The 8192-row chunks merge the tail into
    // their last chunk, which leads with 4096 rows. Control: the whole chunk with the tail's experts in a call of their own.
    const rows = 32768 + 75;
    try tailRideArms(std.testing.allocator, rows, &.{ 8192, 16384, 24576, 24576 + dsv41.leadRows(8192 + 75, false), rows }, &.{
        .{ .ends = &.{ dsv41.leadRows(rows, false), rows }, .ride = true },
        .{ .ends = &.{rows}, .ride = true },
        .{ .ends = &.{rows}, .ride = false, .differ = true },
    });
}

test "dsv41 half wide: wide halves hand CED its rows and the replayed rows, keeping two ranks' caches and replay" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var o: Opts = .{ .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_halves = true, .seq_hide = true, .seq_ced = true, .tail_hide = true, .seq_sum_run = 2, .moe_rows = 8192, .out_piece = true, .dense_keep = true };
    const source = try Fixture.initCedPair(gpa, o);
    defer source.deinit();
    // An encoder-only 32768-row chunk: with the switch off it has no halves and its stream crosses.
    {
        const in = try Input.of(source, 32768);
        defer in.deinit();
        o.half_wide = false;
        var stream_gathers: usize = 0;
        const want = try tpEncode(gpa, o, in, &stream_gathers);
        defer freeF32s(gpa, want);
        o.half_wide = true;
        var ced_gathers: usize = 0;
        const got = try tpEncode(gpa, o, in, &ced_gathers);
        defer freeF32s(gpa, got);
        std.debug.print("[half-wide] encode 32768 rows: {d} gathers against {d}\n", .{ ced_gathers, stream_gathers });
        try expectSameF32s(want, got);
    }
    // A replaying 32768-row chunk, then the 44k prompt's shape at 32768-row chunks: 32768 rows, then its last 11350
    // rows on the plan's cut, which are a narrow chunk either way.
    const Case = struct { ends: []const usize, plan: bool };
    for ([_]Case{ .{ .ends = &.{32768}, .plan = false }, .{ .ends = &.{ 32768, 32768 + 11350 }, .plan = true } }) |c| {
        o.plan = c.plan;
        const in = try Input.of(source, c.ends[c.ends.len - 1]);
        defer in.deinit();
        o.half_wide = false;
        var stream_gathers: usize = 0;
        const want = try tpReplay(gpa, o, in, c.ends, &stream_gathers);
        defer freeF32s(gpa, want);
        o.half_wide = true;
        var wide_gathers: usize = 0;
        const got = try tpReplay(gpa, o, in, c.ends, &wide_gathers);
        defer freeF32s(gpa, got);
        std.debug.print("[half-wide] chunks ending {any}: {d} gathers against {d}\n", .{ c.ends, wide_gathers, stream_gathers });
        try expectSameF32s(want, got);
    }
}

/// Two ranks' prompt over `in` in chunks ending at `ends`, the last replaying its tail (`dsv41.workerReplayForTest`):
/// rank 0's replayed stream, then its caches and replayed mix (`cachesOf`; caller frees with `freeF32s`). `gathers`:
/// the all-gathers a rank issued. Both ranks must issue the same collectives and end on the same rows and caches.
fn tpReplay(gpa: std.mem.Allocator, base: Opts, in: Input, ends: []const usize, gathers: *usize) ![][]f32 {
    var ranks: [2]*Fixture = undefined;
    var made: usize = 0;
    defer for (ranks[0..made]) |r| r.deinit();
    for (&ranks, 0..) |*r, i| {
        var o = base;
        o.tp = .{ .rank = @intCast(i), .size = 2 };
        r.* = try Fixture.initCedPair(gpa, o);
        made += 1;
    }
    Group.join(2);
    defer Group.leave();
    var outs: [2][2]A = @splat(.{ none, none });
    defer for (&outs) |*pair| freePair(pair);
    var passes: usize = 1;
    var pass: usize = 0;
    while (pass < passes) : (pass += 1) {
        for (ranks, &outs, 0..) |r, *out, i| {
            Group.begin(i);
            freePair(out);
            var x = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_astype(&x, in.x, r.m.act, mlx.gpuStream()));
            out.* = try dsv41.workerReplayForTest(r.m, gpa, x, in.pre, ends);
        }
        if (pass == 0) passes = Group.parts[0].items.len + 2 else if (try Group.settled()) break;
    }
    try Group.expectSettled();
    try expectSameCaches(ranks[0].m, ranks[1].m);
    for (outs[0], outs[1]) |a, b| try expectSameArray(a, b);
    gathers.* = 0;
    for (Group.calls[0].items) |c| gathers.* += @intFromBool(c.kind == .gather);
    const stream = try dsv41.hostF32(outs[0][0]);
    errdefer gpa.free(stream);
    const caches = try cachesOf(gpa, ranks[0].m.dec_state.?.layers, outs[0][1]);
    defer gpa.free(caches);
    const all = try gpa.alloc([]f32, caches.len + 1);
    all[0] = stream;
    @memcpy(all[1..], caches);
    return all;
}

fn freePair(pair: *[2]A) void {
    for (pair) |*a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a.*);
        a.* = none;
    };
}

/// Two ranks' caches after `in` runs as one encode pass (`dsv41.workerEncodeForTest`), rank 0's (caller frees with
/// `freeF32s`). `gathers`: the all-gathers a rank issued. Both ranks must issue the same collectives and end on the
/// same caches.
fn tpEncode(gpa: std.mem.Allocator, base: Opts, in: Input, gathers: *usize) ![][]f32 {
    var ranks: [2]*Fixture = undefined;
    var made: usize = 0;
    defer for (ranks[0..made]) |r| r.deinit();
    for (&ranks, 0..) |*r, i| {
        var o = base;
        o.tp = .{ .rank = @intCast(i), .size = 2 };
        r.* = try Fixture.initCedPair(gpa, o);
        made += 1;
    }
    Group.join(2);
    defer Group.leave();
    var passes: usize = 1;
    var pass: usize = 0;
    while (pass < passes) : (pass += 1) {
        for (ranks, 0..) |r, i| {
            Group.begin(i);
            var x = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_astype(&x, in.x, r.m.act, mlx.gpuStream()));
            try dsv41.workerEncodeForTest(r.m, gpa, x, in.pre);
        }
        if (pass == 0) passes = Group.parts[0].items.len + 2 else if (try Group.settled()) break;
    }
    try Group.expectSettled();
    try expectSameCaches(ranks[0].m, ranks[1].m);
    gathers.* = 0;
    for (Group.calls[0].items) |c| gathers.* += @intFromBool(c.kind == .gather);
    return cachesOf(gpa, ranks[0].m.dec_state.?.layers, none);
}

/// The index of the first scatter in `calls` over `rows` rows.
fn firstScatter(calls: []const Group.Call, rows: usize) ?usize {
    for (calls, 0..) |c, i| if (c.kind == .scatter and c.shape[0] == rows) return i;
    return null;
}

/// `a` and `b` hold the same collectives, whatever their order.
fn expectSameCallSet(gpa: std.mem.Allocator, a: []const Group.Call, b: []const Group.Call) !void {
    const Order = struct {
        fn less(_: void, x: Group.Call, y: Group.Call) bool {
            if (x.kind != y.kind) return @intFromEnum(x.kind) < @intFromEnum(y.kind);
            if (x.dtype != y.dtype) return @intFromEnum(x.dtype) < @intFromEnum(y.dtype);
            if (x.ndim != y.ndim) return x.ndim < y.ndim;
            return std.mem.order(c_int, &x.shape, &y.shape) == .lt;
        }
    };
    const x = try gpa.dupe(Group.Call, a);
    defer gpa.free(x);
    const y = try gpa.dupe(Group.Call, b);
    defer gpa.free(y);
    std.mem.sort(Group.Call, x, {}, Order.less);
    std.mem.sort(Group.Call, y, {}, Order.less);
    try std.testing.expectEqualDeep(x, y);
}

test "dsv41 chunk plan: a prompt on the plan's chunks and cuts gives two ranks the stream and caches of today's" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    // The 44k prompt's first chunk and its last, at their rows. Today the first runs as 8192 rows then 8192 (nothing
    // read its Engram rows ahead) and the last is cut in the middle, 5632 + 5719. The plan with those Engram rows in
    // the page cache runs the first chunk whole, its halves 8192 + 8192, and cuts the last at 7424 + 3927.
    const first = 16384;
    const last = 11351;
    var o: Opts = .{ .lo = 2, .hi = 4, .ctx = 0, .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_halves = true, .seq_sum_run = 2, .moe_rows = 8192, .out_piece = true, .dense_keep = true };
    const f = try Fixture.init(gpa, o);
    defer f.deinit();
    const in = try Input.of(f, first + last);
    defer in.deinit();
    const halves = struct {
        fn scatters(opts: Opts, rows: usize, cut: usize) usize {
            return splitScatters(opts, cut) + splitScatters(opts, rows - cut);
        }
    }.scatters;
    o.plan = true;
    var caches: [][]f32 = undefined;
    const got = try tpChunked(gpa, o, in, &.{ first, first + last }, halves(o, first, first / 2) + halves(o, last, 7424), &caches);
    defer _ = mlx.mlx_array_free(got);
    defer freeF32s(gpa, caches);
    o.plan = false;
    for ([_]bool{ true, false }) |use_halves| {
        o.seq_halves = use_halves;
        const scatters = if (use_halves) 2 * halves(o, first / 2, first / 4) + halves(o, last, 5632) else 2 * splitScatters(o, first / 2) + splitScatters(o, last);
        var baseline: [][]f32 = undefined;
        const want = try tpChunked(gpa, o, in, &.{ first / 2, first, first + last }, scatters, &baseline);
        defer _ = mlx.mlx_array_free(want);
        defer freeF32s(gpa, baseline);
        try std.testing.expect(try sameStream(gpa, if (use_halves) "original middle cuts" else "plain split", want, got));
        try expectSameF32s(baseline, caches);
    }
}

test "dsv41 chunk plan: tail halves match the plain split's stream, mix and caches on two ranks" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var o: Opts = .{ .lo = 2, .hi = 4, .ctx = 0, .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_sum_run = 2, .out_piece = true, .dense_keep = true, .moe_rows = 8192 };
    const source = try Fixture.init(gpa, o);
    defer source.deinit();
    for ([_]usize{ 10718, 11351, 6656, 6417 }, [_]usize{ 6656, 7424, 3328, 3328 }) |rows, cut| {
        // The 2526-row expert call must exercise the release bank's smaller row tile.
        o.experts = if (rows == 10718) 384 else 8;
        const in = try Input.of(source, rows);
        defer in.deinit();
        o.seq_halves = false;
        o.plan = false;
        var plain: [][]f32 = undefined;
        const want = try tpChunked(gpa, o, in, &.{rows}, splitScatters(o, rows), &plain);
        defer _ = mlx.mlx_array_free(want);
        defer freeF32s(gpa, plain);
        o.seq_halves = true;
        o.plan = true;
        var halves: [][]f32 = undefined;
        const got = try tpChunked(gpa, o, in, &.{rows}, splitScatters(o, cut) + splitScatters(o, rows - cut), &halves);
        defer _ = mlx.mlx_array_free(got);
        defer freeF32s(gpa, halves);
        var label: [64]u8 = undefined;
        try std.testing.expect(try sameStream(gpa, try std.fmt.bufPrint(&label, "{d} tail rows cut at {d}", .{ rows, cut }), want, got));
        try expectSameF32s(plain, halves);
    }
}

test "dsv41 seq collectives: packed gathers and the attention sum in pieces keep the split's stream and caches, bit for bit" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    // Two whole spans over an index layer, then a short odd last span over a pooling layer.
    try expectSeqArms(2 * dsv41.SPAN, 20);
    try expectSeqArms(dsv41.SPAN + 33, 2);
}

test "dsv41 seq collectives: seven spans, where a piece of the sum lacks rank 1's rows, keep the split's stream and caches" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    // Rank 0 holds four spans and rank 1 three, the last one short.
    try expectSeqArms(6 * dsv41.SPAN + 33, 20);
}

/// Two ranks' stream and caches over `rows` rows of layers [lo, lo + 2) with the sequence split's packed gathers, its
/// attention sum in pieces, and both, against the split with neither. Each arm must issue the collectives it is
/// meant to, the same on both ranks.
fn expectSeqArms(rows: usize, lo: usize) !void {
    const gpa = std.testing.allocator;
    var o: Opts = .{ .lo = lo, .hi = lo + 2, .experts = 8, .ctx = 0, .experts_fp4 = true, .seq_split = true };
    const layers = o.hi - o.lo;
    const f = try Fixture.init(gpa, o);
    defer f.deinit();
    const in = try Input.of(f, rows);
    defer in.deinit();
    // The gathers of the compressor's and the indexer's rows, one each a layer that has them; packed, one such a layer.
    var sources: usize = 0;
    var source_layers: usize = 0;
    for (o.lo..o.hi) |li| {
        const comp: usize = @intFromBool(f.layer(li).comp != null);
        const idx: usize = @intFromBool(f.layer(li).idx != null);
        sources += comp + idx;
        source_layers += @intFromBool(comp + idx > 0);
    }
    // The split with neither: two latent/window and three router gathers a layer, the source rows, the pass's last
    // stream and mix, and the index picks' gathers, which are counted here.
    var plain_gathers: usize = 0;
    var plain_caches: [][]f32 = undefined;
    const plain = try tpStreamSeen(gpa, o, in, 2, 8 * layers + 8, &plain_caches, &plain_gathers, null);
    defer freeF32s(gpa, plain_caches);
    defer gpa.free(plain);
    try std.testing.expect(plain_gathers >= 5 * layers + sources + 2);
    const picks = plain_gathers - (5 * layers + sources + 2);
    // The pieced arms also with one `wo_b` a full piece (`Dsv41Model.out_piece`): a piece that lacks rank 1's rows, or
    // holds its short span, then sits beside full ones.
    const Arm = struct { pack: bool, sum_run: usize, piece: bool = false };
    for ([_]Arm{ .{ .pack = true, .sum_run = 0 }, .{ .pack = false, .sum_run = 1 }, .{ .pack = true, .sum_run = 1 }, .{ .pack = true, .sum_run = 3 }, .{ .pack = true, .sum_run = 1, .piece = true }, .{ .pack = true, .sum_run = 3, .piece = true } }) |arm| {
        o.seq_pack = arm.pack;
        o.seq_sum_run = arm.sum_run;
        o.out_piece = arm.piece;
        // Packed: the latent and window rows cross as one gather a layer, the MoE input as one, the router's ids and
        // weights as one, a layer's source rows as one.
        const gathers = if (arm.pack) 3 * layers + source_layers + 2 + picks else plain_gathers;
        var caches: [][]f32 = undefined;
        const got = try tpStreamWithCaches(gpa, o, in, 2, gathers, &caches);
        defer freeF32s(gpa, caches);
        defer gpa.free(got);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(plain), std.mem.sliceAsBytes(got));
        try expectSameF32s(plain_caches, caches);
    }
}

test "dsv41 idx split: tensor ranks that score an index span in parts and gather the picks reach the stream of ranks that each score it whole, bit for bit" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    // Layer 20 is an index source and layer 21 reads its picks.
    const base: Opts = .{ .lo = 20, .hi = 22, .experts = 8, .ctx = 0, .experts_fp4 = true };
    var whole_spans = base;
    whole_spans.idx_split = false;
    const src = try Fixture.init(gpa, base);
    defer src.deinit();
    // From position 0 the first span sees fewer groups than it keeps picks and is scored whole; each later whole span is
    // scored in parts, one gather for the layer's one group; a short last span is scored whole.
    for ([_]usize{ 2, 4 }) |n| for ([_]usize{ 2 * dsv41.SPAN, 4 * dsv41.SPAN + 40 }) |rows| {
        const in = try Input.of(src, rows);
        defer in.deinit();
        const want = try tpStream(gpa, whole_spans, in, n, 0);
        defer gpa.free(want);
        const got = try tpStream(gpa, base, in, n, 1);
        defer gpa.free(got);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
    };
}

/// Two copies of 16 states, prefilled to the same lengths: `want` decodes a launch a state, `got` on
/// `Dsv41Model.dec_batch`. Some end inside the 128-row window and some past it; one is too short for a compressed row,
/// some have fewer than 512 of them, and some have 512 picks at both ratios.
const BatchStates = struct {
    today: [16]dsv41.State = undefined,
    batched: [16]dsv41.State = undefined,
    made: usize = 0,
    want: [16]*dsv41.State = undefined,
    got: [16]*dsv41.State = undefined,

    fn init(p: *BatchStates, m: *dsv41.Dsv41Model, gpa: std.mem.Allocator) !void {
        return p.initLens(m, gpa, .{ 5, 200, 1100, 40, 131, 600, 1030, 17, 300, 1200, 1, 129, 1050, 90, 520, 1024 });
    }

    fn initLens(p: *BatchStates, m: *dsv41.Dsv41Model, gpa: std.mem.Allocator, lens: [16]usize) !void {
        for (lens, 0..) |len, k| {
            const prompt = try gpa.alloc(u32, len);
            defer gpa.free(prompt);
            for (prompt, 0..) |*t, i| t.* = @intCast((i * 7919 + 13 + k * 104729) % 1000);
            p.today[k] = try dsv41.initState(m, gpa);
            p.batched[k] = dsv41.initState(m, gpa) catch |e| {
                p.today[k].deinit();
                return e;
            };
            p.made += 1;
            for ([_]*dsv41.State{ &p.today[k], &p.batched[k] }) |st| _ = mlx.mlx_array_free(try dsv41.extend(m, gpa, st, prompt, .last));
            p.want[k] = &p.today[k];
            p.got[k] = &p.batched[k];
        }
    }

    fn deinit(p: *BatchStates) void {
        for (p.today[0..p.made], p.batched[0..p.made]) |*x, *y| {
            x.deinit();
            y.deinit();
        }
    }

    /// The first `n` states' rows `chunks` on each arm: [a launch a state, `batch`], each `[R, V]` (caller frees).
    fn step(p: *BatchStates, m: *dsv41.Dsv41Model, gpa: std.mem.Allocator, batch: dsv41.DecBatch, chunks: []const []const u32, got_chunks: []const []const u32, verify: bool) ![2]A {
        const gens: [16]u64 = @splat(0);
        const n = chunks.len;
        m.dec_batch = null;
        const want = try dsv41.extendBatched(m, gpa, p.want[0..n], gens[0..n], chunks, verify);
        errdefer _ = mlx.mlx_array_free(want);
        m.dec_batch = batch;
        defer m.dec_batch = null;
        return .{ want, try dsv41.extendBatched(m, gpa, p.got[0..n], gens[0..n], got_chunks, verify) };
    }

    /// `step` with both arms on `batch`: `want` each state's own compressor and index projections, `got` the batch's
    /// (`Dsv41Model.dec_proj`).
    fn stepProj(p: *BatchStates, m: *dsv41.Dsv41Model, gpa: std.mem.Allocator, batch: dsv41.DecBatch, chunks: []const []const u32, verify: bool) ![2]A {
        const gens: [16]u64 = @splat(0);
        const n = chunks.len;
        m.dec_batch = batch;
        defer m.dec_batch = null;
        defer m.dec_proj = true;
        m.dec_proj = false;
        const want = try dsv41.extendBatched(m, gpa, p.want[0..n], gens[0..n], chunks, verify);
        errdefer _ = mlx.mlx_array_free(want);
        m.dec_proj = true;
        return .{ want, try dsv41.extendBatched(m, gpa, p.got[0..n], gens[0..n], chunks, verify) };
    }

    /// Whether every state's rows the next step reads (window, compressed rows, index keys, open group) are the same on
    /// both arms.
    fn sameStates(p: *BatchStates, m: *dsv41.Dsv41Model, gpa: std.mem.Allocator) !bool {
        var sc = dsv41.Scope.init(gpa, m.s);
        defer sc.deinit();
        for (p.want[0..p.made], p.got[0..p.made]) |x, y| for (0..m.n_layers) |li| {
            const a = try dsv41.stateRowsForTest(&sc, m, x, li);
            const b = try dsv41.stateRowsForTest(&sc, m, y, li);
            for (a, b) |u, v| {
                if ((u.ctx == null) != (v.ctx == null)) return false;
                if (u.ctx != null and !try sameWords(u, v)) return false;
            }
        };
        return true;
    }

    /// Each arm's verify kept to its first `keep[k]` rows a state.
    fn finish(p: *BatchStates, m: *dsv41.Dsv41Model, gpa: std.mem.Allocator, keep: []const usize) !void {
        for (p.want[0..keep.len], p.got[0..keep.len], keep) |x, y, n| {
            try dsv41.finishVerify(m, gpa, x, n);
            try dsv41.finishVerify(m, gpa, y, n);
            try std.testing.expectEqual(x.n, y.n);
        }
    }
};

fn freeBoth(xs: [2]A) void {
    for (xs) |x| _ = mlx.mlx_array_free(x);
}

test "dsv41 dec batch: 1, 2, 5 and 16 states at their own positions decode the logits of a launch a state, bit for bit" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    // One rank's widths: an encoder layer that pools pairs and indexes them, then two decoder layers at ratio 1, the
    // first a KV, index and candidate source. Eight experts keep the weights small.
    const fx = try Fixture.initCedRankOf(gpa, 2, 8);
    defer fx.deinit();
    const m = fx.m;
    var batch = try dsv41.DecBatch.build();
    defer batch.deinit();
    defer m.dec_batch = null;
    var p: BatchStates = .{};
    defer p.deinit();
    try p.init(m, gpa);
    // Plain steps, one token a state. Each call leaves its states one position on, so the next call reads the rows
    // this one wrote: a state that moved apart would show in a later call's logits.
    for ([_]usize{ 16, 5, 2, 1, 16 }, 0..) |n, s| {
        var ids: [16][1]u32 = undefined;
        var chunks: [16][]const u32 = undefined;
        for (ids[0..n], chunks[0..n], 0..) |*id, *ch, k| {
            id[0] = @intCast((s * 31 + k * 17 + 3) % 1000);
            ch.* = id;
        }
        const out = try p.step(m, gpa, batch, chunks[0..n], chunks[0..n], false);
        defer freeBoth(out);
        try std.testing.expect(try sameWords(out[0], out[1]));
    }
    // A verify block of three rows a state for four states, two rows of each kept, then a plain step over every state.
    const blocks = [4][3]u32{ .{ 44, 9, 31 }, .{ 7, 70, 3 }, .{ 50, 51, 52 }, .{ 53, 54, 55 } };
    var vchunks: [4][]const u32 = undefined;
    for (&vchunks, &blocks) |*ch, *b| ch.* = b;
    {
        const out = try p.step(m, gpa, batch, &vchunks, &vchunks, true);
        defer freeBoth(out);
        try std.testing.expect(try sameWords(out[0], out[1]));
        try p.finish(m, gpa, &.{ 2, 2, 2, 2 });
    }
    var ids: [16][1]u32 = undefined;
    var chunks: [16][]const u32 = undefined;
    for (&ids, &chunks, 0..) |*id, *ch, k| {
        id[0] = @intCast((k * 29 + 5) % 1000);
        ch.* = id;
    }
    const out = try p.step(m, gpa, batch, &chunks, &chunks, false);
    defer freeBoth(out);
    try std.testing.expect(try sameWords(out[0], out[1]));
}

test "dsv41 dec batch: 16 states verifying 2, 3, 4 and 1 to 4 rows each (up to 64 rows) decode the logits of a launch a state, bit for bit" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.initCedRankOf(gpa, 2, 8);
    defer fx.deinit();
    const m = fx.m;
    var batch = try dsv41.DecBatch.build();
    defer batch.deinit();
    defer m.dec_batch = null;
    var p: BatchStates = .{};
    defer p.deinit();
    try p.init(m, gpa);
    var blocks: [16][4]u32 = undefined;
    var chunks: [16][]const u32 = undefined;
    var keep: [16]usize = undefined;
    // Each round keeps about half of every state's rows, so the next round reads what this one wrote.
    for ([_]usize{ 2, 3, 4, 0 }, 0..) |rows, s| {
        for (&blocks, &chunks, &keep, 0..) |*b, *ch, *kp, k| {
            const w = if (rows > 0) rows else 1 + k % 4;
            for (b[0..w], 0..) |*t, j| t.* = @intCast((s * 131 + k * 17 + j * 7 + 3) % 1000);
            ch.* = b[0..w];
            kp.* = (w + 1) / 2;
        }
        const out = try p.step(m, gpa, batch, &chunks, &chunks, true);
        defer freeBoth(out);
        try std.testing.expect(try sameWords(out[0], out[1]));
        try p.finish(m, gpa, &keep);
    }
    // A plain step over every state: a state the wide rounds left apart would show here.
    var ids: [16][1]u32 = undefined;
    var ones: [16][]const u32 = undefined;
    for (&ids, &ones, 0..) |*id, *ch, k| {
        id[0] = @intCast((k * 29 + 5) % 1000);
        ch.* = id;
    }
    {
        const out = try p.step(m, gpa, batch, &ones, &ones, false);
        defer freeBoth(out);
        try std.testing.expect(try sameWords(out[0], out[1]));
    }
    // Planted control: a batch whose rope launch ropes each query row one position on. A 64-row call takes it, so its
    // logits must differ.
    for (&blocks, &chunks, 0..) |*b, *ch, k| {
        for (b, 0..) |*t, j| t.* = @intCast((k * 23 + j * 11 + 1) % 1000);
        ch.* = b;
    }
    const off_by_one = comptime dsv41.patched(dsv41.ROPE_TAIL_SOURCE, "float(row + off)", "float(off[row] + 1)");
    var broken = batch;
    broken.rope = try dsv41.buildKernel("dsv41_rope_rows_planted", &.{ "x", "periods", "off", "scal" }, &.{"out"}, off_by_one, dsv41.FP8_HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(broken.rope);
    const out = try p.step(m, gpa, broken, &chunks, &chunks, true);
    defer freeBoth(out);
    try std.testing.expect(!(try sameWords(out[0], out[1])));
}

test "dsv41 dec proj: 1, 2, 7 and 16 states, plain and verifying, decode the logits and state of a projection a state with the batch's, bit for bit" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.initCedRankOf(gpa, 2, 8);
    defer fx.deinit();
    const m = fx.m;
    var batch = try dsv41.DecBatch.build();
    defer batch.deinit();
    defer m.dec_batch = null;
    var twin = try @import("qmv_twin.zig").Twin.build();
    defer twin.deinit();
    const wq_b = &m.layers[0].idx.?.wq_b;
    try std.testing.expect(try twin.warm(m.s, wq_b.w, wq_b.s));
    const was_twin = m.qmv_twin;
    defer m.qmv_twin = was_twin;
    m.qmv_twin = twin;
    var p: BatchStates = .{};
    defer p.deinit();
    // Around a pooling pair, the 512 picks at ratio 2 (1024 / 1026 rows) and at ratio 1, and a candidate block's end.
    try p.initLens(m, gpa, .{ 1, 2, 3, 16, 17, 129, 130, 511, 1023, 1024, 1025, 1026, 1100, 40, 600, 5 });
    m.dec_proj_said = false;
    for ([_]usize{ 16, 7, 2, 1, 16 }, 0..) |n, s| {
        var ids: [16][1]u32 = undefined;
        var chunks: [16][]const u32 = undefined;
        for (ids[0..n], chunks[0..n], 0..) |*id, *ch, k| {
            id[0] = @intCast((s * 37 + k * 13 + 1) % 1000);
            ch.* = id;
        }
        const out = try p.stepProj(m, gpa, batch, chunks[0..n], false);
        defer freeBoth(out);
        try std.testing.expect(try sameWords(out[0], out[1]));
    }
    // The batch's projections ran (the engagement line's flag).
    try std.testing.expect(m.dec_proj_said);
    // Verify rounds of one-row and wider states, part of each kept, then a plain step over every state.
    var blocks: [16][4]u32 = undefined;
    var chunks: [16][]const u32 = undefined;
    var keep: [16]usize = undefined;
    for ([_]usize{ 7, 16 }, 0..) |n, s| {
        for (blocks[0..n], chunks[0..n], keep[0..n], 0..) |*b, *ch, *kp, k| {
            const w = if (n == 7) ([7]usize{ 1, 3, 1, 2, 1, 4, 1 })[k] else 1 + k % 4;
            for (b[0..w], 0..) |*t, j| t.* = @intCast((s * 131 + k * 17 + j * 7 + 3) % 1000);
            ch.* = b[0..w];
            kp.* = (w + 1) / 2;
        }
        const out = try p.stepProj(m, gpa, batch, chunks[0..n], true);
        defer freeBoth(out);
        try std.testing.expect(try sameWords(out[0], out[1]));
        try p.finish(m, gpa, keep[0..n]);
    }
    var ids: [16][1]u32 = undefined;
    var ones: [16][]const u32 = undefined;
    for (&ids, &ones, 0..) |*id, *ch, k| {
        id[0] = @intCast((k * 29 + 5) % 1000);
        ch.* = id;
    }
    const out = try p.stepProj(m, gpa, batch, &ones, false);
    defer freeBoth(out);
    try std.testing.expect(try sameWords(out[0], out[1]));
    try std.testing.expect(try p.sameStates(m, gpa));
}

test "dsv41 verify comp batch, idx short, proj verify and hc h first: 16 states verifying 1 to 4 rows decode today's logits and state with every state's groups pooled at once, picks unscored where every key is one, verify rows on the one-row twins, the HC norm beside its mix, and together, bit for bit" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.initCedRankOf(gpa, 2, 8);
    defer fx.deinit();
    const m = fx.m;
    // This rank carries half the heads and half of each expert even without a collective.
    try std.testing.expect(!m.solo_prompt and !m.solo_fp4_gu and !m.solo_whole and !m.moe_csort);
    var batch = try dsv41.DecBatch.build();
    defer batch.deinit();
    m.dec_batch = batch;
    defer m.dec_batch = null;
    defer m.verify_comp_batch = false;
    defer m.idx_short = false;
    defer m.dec_proj_verify = false;
    // The one-row mxfp8 twin on the ratio-1 source's compressor, as a pair's load warms it: a plain step's rows are
    // then each state's own one-row calls.
    var twin = try @import("qmv_twin.zig").Twin.build();
    defer twin.deinit();
    const was_twin = m.qmv_twin;
    defer m.qmv_twin = was_twin;
    const wkv = &m.layers[1].comp.?.wkv;
    const plain_rows = wkv.s.ctx == null or try twin.warm(m.s, wkv.w, wkv.s);
    if (wkv.s.ctx != null and plain_rows) m.qmv_twin = twin;
    std.debug.print("[verify-comp-batch] fixture: ratio-1 compressor {s} bits {d}, one-row words for a plain step {}\n", .{ @tagName(wkv.qp.mode), wkv.qp.bits, plain_rows });
    defer m.hc_h_first = false;
    for ([_]VerifyArm{ .{ .comp = true }, .{ .short = true }, .{ .proj = true }, .{ .hc = true }, .{ .comp = true, .proj = true }, .{ .comp = true, .short = true, .proj = true, .hc = true } }) |arm| try compBatchArm(m, gpa, batch, arm, plain_rows);
}

test "dsv41 solo verify: a 16-state verify keeps the plain expert calls, logits and rollback state" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const unset = env.override(.MLX_SERVE_DIAG, null);
    defer unset.restore();
    const plain = blk: {
        const off = env.override(.MLX_SERVE_DIAG, "dsv41-solo-off");
        defer off.restore();
        break :blk try Fixture.initCed(gpa, 1, 8, .whole);
    };
    defer plain.deinit();
    const fx = try Fixture.initCed(gpa, 1, 8, .whole);
    defer fx.deinit();
    const m = fx.m;
    try std.testing.expect(!plain.m.solo_prompt and m.solo_prompt and m.moe_csort and m.solo_fp4_gu);
    var p: BatchStates = .{};
    defer p.deinit();
    try p.initLens(plain.m, gpa, @splat(5));
    const gens: [16]u64 = @splat(0);
    var blocks: [16][4]u32 = undefined;
    var chunks: [16][]const u32 = undefined;
    for (&blocks, &chunks, 0..) |*b, *ch, k| {
        for (b, 0..) |*t, j| t.* = @intCast(k * 17 + j * 7 + 3);
        ch.* = b;
    }
    const want = try dsv41.extendBatched(plain.m, gpa, &p.want, &gens, &chunks, true);
    defer _ = mlx.mlx_array_free(want);
    const sorts = dsv41.csort_calls;
    const paired = dsv41.paired_gu_calls;
    const got = try dsv41.extendBatched(m, gpa, &p.got, &gens, &chunks, true);
    defer _ = mlx.mlx_array_free(got);
    try std.testing.expectEqual(sorts, dsv41.csort_calls);
    try std.testing.expectEqual(paired, dsv41.paired_gu_calls);
    try std.testing.expect(m.moe_csort and m.solo_fp4_gu and m.solo_whole and m.combine_epi);
    try std.testing.expect(try sameWords(want, got));
    const keep: [16]usize = @splat(2);
    try dsv41.finishVerifyBatch(plain.m, gpa, &p.want, &keep);
    try dsv41.finishVerifyBatch(m, gpa, &p.got, &keep);
    try std.testing.expect(try p.sameStates(m, gpa));
}

/// The switches an arm of the comp batch test turns on.
const VerifyArm = struct {
    comp: bool = false,
    short: bool = false,
    proj: bool = false,
    hc: bool = false,

    fn set(a: VerifyArm, m: *dsv41.Dsv41Model) void {
        m.verify_comp_batch = a.comp;
        m.idx_short = a.short;
        m.dec_proj_verify = a.proj;
        m.hc_h_first = a.hc;
    }
};

/// One arm of the comp batch / idx short / proj verify / hc h first test: fresh states, today's path against the arm's.
fn compBatchArm(m: *dsv41.Dsv41Model, gpa: std.mem.Allocator, batch: dsv41.DecBatch, arm: VerifyArm, plain_rows: bool) !void {
    errdefer std.debug.print("[verify-comp-batch] 16-state arm failed {any}, plain one-row words {}\n", .{ arm, plain_rows });
    const comp = arm.comp;
    const proj = arm.proj;
    m.dec_batch = batch;
    var p: BatchStates = .{};
    defer p.deinit();
    try p.init(m, gpa);
    m.verify_comp_said = false;
    m.verify_rows_said = false;
    const gens: [16]u64 = @splat(0);
    var blocks: [16][4]u32 = undefined;
    var chunks: [16][]const u32 = undefined;
    var keep: [16]usize = undefined;
    // Each round keeps about half of a state's rows, so the open groups and their rollback rows move between rounds.
    for ([_]usize{ 0, 3, 2, 4, 0 }, 0..) |rows, s| {
        errdefer std.debug.print("[verify-comp-batch] 16-state verify round {d} failed\n", .{s});
        for (&blocks, &chunks, &keep, 0..) |*b, *ch, *kp, k| {
            const w = if (rows > 0) rows else 1 + (k + s) % 4;
            for (b[0..w], 0..) |*t, j| t.* = @intCast((s * 131 + k * 17 + j * 7 + 3) % 1000);
            ch.* = b[0..w];
            kp.* = (w + 1) / 2;
        }
        VerifyArm.set(.{}, m);
        const want = try dsv41.extendBatched(m, gpa, &p.want, &gens, &chunks, true);
        defer _ = mlx.mlx_array_free(want);
        arm.set(m);
        const got = try dsv41.extendBatched(m, gpa, &p.got, &gens, &chunks, true);
        defer _ = mlx.mlx_array_free(got);
        try std.testing.expect(try sameWords(want, got));
        try p.finish(m, gpa, &keep);
    }
    try std.testing.expectEqual(comp, m.verify_comp_said);
    try std.testing.expectEqual(comp and proj, m.verify_rows_said);
    // A plain step over every state: one row each, so a ratio-1 source's rows are each state's own call's.
    var ids: [16][1]u32 = undefined;
    var ones: [16][]const u32 = undefined;
    for (&ids, &ones, 0..) |*id, *ch, k| {
        id[0] = @intCast((k * 29 + 5) % 1000);
        ch.* = id;
    }
    VerifyArm.set(.{}, m);
    const want = try dsv41.extendBatched(m, gpa, &p.want, &gens, &ones, false);
    defer _ = mlx.mlx_array_free(want);
    arm.set(m);
    const got = try dsv41.extendBatched(m, gpa, &p.got, &gens, &ones, false);
    defer _ = mlx.mlx_array_free(got);
    try std.testing.expect(try sameWords(want, got));
    try std.testing.expectEqual(comp and (proj or plain_rows), m.verify_rows_said);
    try std.testing.expect(try p.sameStates(m, gpa));
}

test "dsv41 dec proj ubench: 16 states' plain step with a projection a state and with the batch's (DSV41_DEC_UBENCH)" {
    if (!decode.ubenchOn() or !mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.initCedRankOf(gpa, 2, 8);
    defer fx.deinit();
    const m = fx.m;
    var batch = try dsv41.DecBatch.build();
    defer batch.deinit();
    m.dec_batch = batch;
    defer m.dec_batch = null;
    defer m.dec_proj = true;
    var twin = try @import("qmv_twin.zig").Twin.build();
    defer twin.deinit();
    const wq_b = &m.layers[0].idx.?.wq_b;
    try std.testing.expect(try twin.warm(m.s, wq_b.w, wq_b.s));
    const was_twin = m.qmv_twin;
    defer m.qmv_twin = was_twin;
    m.qmv_twin = twin;
    var p: BatchStates = .{};
    defer p.deinit();
    try p.init(m, gpa);
    const gens: [16]u64 = @splat(0);
    const reps = 15;
    var ms: [2][reps]f64 = undefined;
    for (0..3 + reps) |rep| for (0..2) |i| {
        // Alternate the arm that runs first; each arm steps its own copy of the states.
        const arm = (rep + i) % 2;
        m.dec_proj = arm == 1;
        var ids: [16][1]u32 = undefined;
        var chunks: [16][]const u32 = undefined;
        for (&ids, &chunks, 0..) |*id, *ch, k| {
            id[0] = @intCast((rep * 31 + k * 7 + 1) % 1000);
            ch.* = id;
        }
        const t0 = nowUs();
        const out = try dsv41.extendBatched(m, gpa, if (arm == 1) &p.got else &p.want, &gens, &chunks, false);
        defer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_eval(out));
        if (rep >= 3) ms[arm][rep - 3] = @as(f64, @floatFromInt(nowUs() - t0)) / 1000;
    };
    const layers: f64 = @floatFromInt(m.n_layers);
    for (&ms, 0..) |*t, arm| {
        std.mem.sort(f64, t, {}, std.sort.asc(f64));
        std.debug.print("[dec-proj-ubench] states=16 layers={d} proj={s}: {d:.3} ms a step ({d:.3}-{d:.3}, n={d}), {d:.3} ms a layer\n", .{ m.n_layers, if (arm == 1) "batched" else "per-state", t[reps / 2], t[0], t[reps - 1], reps, t[reps / 2] / layers });
    }
}

test "dsv41 tensor parallel: the ranks on the fused decode kernels decode no further from an f32 model than one model's chain" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    // A bf16 rounding can flip a near-tie route and move one seed's stream by percents, the chain's too: the bar is the
    // median over seeds.
    for ([_]usize{ 1, decode.max_rows, dsv41.region_rows }) |rows| {
        var tp: [5]f64 = undefined;
        var chain: [5]f64 = undefined;
        for (&tp, &chain, 1..) |*e_tp, *e_chain, seed| {
            const base: Opts = .{ .lo = 20, .hi = 22, .experts = 8, .ctx = 0, .experts_fp4 = true, .seed = seed };
            var o = base;
            o.act = .float32;
            const truth = try Fixture.init(gpa, o);
            defer truth.deinit();
            const plain = try Fixture.init(gpa, base);
            defer plain.deinit();
            const in = try Input.of(plain, rows);
            defer in.deinit();
            const t = try streamOf(gpa, truth, in);
            defer gpa.free(t);
            const c = try streamOf(gpa, plain, in);
            defer gpa.free(c);
            o = base;
            o.fused = true;
            const g = try tpStream(gpa, o, in, 2, 0);
            defer gpa.free(g);
            if (seed == 1) {
                // The kernels ran: the ranks on the chain alone land elsewhere.
                const g_chain = try tpStream(gpa, base, in, 2, 0);
                defer gpa.free(g_chain);
                try std.testing.expect(!std.mem.eql(f32, g, g_chain));
            }
            e_tp.* = decode.relRms(g, t);
            e_chain.* = decode.relRms(c, t);
        }
        std.mem.sort(f64, &tp, {}, std.sort.asc(f64));
        std.mem.sort(f64, &chain, {}, std.sort.asc(f64));
        std.debug.print("[dec] tensor parallel R={d}: median new-truth {e:.2}, chain-truth {e:.2} (rel rms)\n", .{ rows, tp[2], chain[2] });
        try std.testing.expect(tp[2] <= 1.25 * chain[2] + 1e-4);
    }
}

test "dsv41 tensor parallel: rank 0 holds a DSpark stage at the whole model's widths, and its MoE sums nothing" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const base: Opts = .{ .lo = 20, .hi = 21, .experts = 8, .ctx = 0, .act = .float32, .experts_fp4 = true };
    var tp = base;
    tp.tp = .{ .rank = 0, .size = 2 };
    var fxs: [2]*Fixture = undefined;
    var made: usize = 0;
    defer for (fxs[0..made]) |f| f.deinit();
    for ([_]Opts{ base, tp }, &fxs) |o, *f| {
        f.* = try Fixture.init(gpa, o);
        made += 1;
        // The same draws in both: the stage's tensors as the pack ships them, unsliced.
        var whole = try releaseConfig();
        whole.dsv41_dspark_experts = 8;
        f.*.m.cfg.dsv41_dspark_experts = 8;
        try f.*.putLayer(&whole, "mtp.{d}.", 0, 8, true, null);
        const m = f.*.m;
        const ly = try dsv41.loadLayer(m, &f.*.w, "mtp", 0, null);
        m.layers = try gpa.realloc(m.layers, m.n_layers + 1);
        m.layers[m.n_layers] = ly;
    }
    const whole_m = fxs[0].m;
    const rank0 = fxs[1].m;
    try std.testing.expectEqual(whole_m.cfg.num_attention_heads / 2, rank0.cfg.num_attention_heads);
    const st = &rank0.layers[rank0.n_layers];
    try std.testing.expectEqual(@as(usize, whole_m.cfg.num_attention_heads), @as(usize, @intCast(mlx.getShape(st.sink)[1])));
    try std.testing.expectEqual(@as(usize, whole_m.cfg.dsv4_o_groups), @as(usize, @intCast(mlx.getShape(st.wo_a.w)[0])));

    const Count = struct {
        var n: usize = 0;
        fn sum(x: A) anyerror!A {
            n += 1;
            var out = mlx.mlx_array_new();
            _ = mlx.mlx_array_set(&out, x);
            return out;
        }
    };
    dsv41.clusterHooks().tp_sum = &Count.sum;
    defer dsv41.clusterHooks().tp_sum = null;
    var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    const d: c_int = @intCast(whole_m.cfg.hidden_size);
    const x = try sc.keep(try fxs[0].normal(&.{ 3, d }, .float32, 0, 1));
    var got: [2][]f32 = undefined;
    var heads: [2][]f32 = undefined;
    for ([_]*dsv41.Dsv41Model{ whole_m, rank0 }, &got, &heads) |m, *g, *h| {
        const ly = &m.layers[m.n_layers];
        g.* = try dsv41.hostF32(try dsv41.moe(&sc, m, m.n_layers, x, none));
        // The stage's heads through its own wo_a groups and wo_b.
        const q = (try dsv41.qkvRows(&sc, m, ly, x)).q;
        h.* = try dsv41.hostF32(try dsv41.attnOutRoped(&sc, m, ly, q));
    }
    defer for (got, heads) |g, h| {
        gpa.free(g);
        gpa.free(h);
    };
    try std.testing.expectEqual(@as(usize, 0), Count.n);
    try std.testing.expectEqualSlices(f32, got[0], got[1]);
    try std.testing.expectEqualSlices(f32, heads[0], heads[1]);
}

test "dsv41 tensor parallel and pair workers: a verify chunk rolled back to where the next step starts leaves the state its kept rows build" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const o: Opts = .{ .lo = 20, .hi = 22, .experts = 8, .ctx = 66, .act = .float32, .experts_fp4 = true };
    const a = try Fixture.init(gpa, o);
    defer a.deinit();
    const b = try Fixture.init(gpa, o);
    defer b.deinit();
    const chunk = try Input.of(a, 5);
    defer chunk.deinit();
    const next = try Input.of(a, 1);
    defer next.deinit();
    const p0 = o.ctx;
    const keep = 3; // past a ratio-4 group's start: the open group is re-cut from the chunk's rows
    var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    for (try dsv41.workerStep(a.m, gpa, chunk.x, chunk.pre, p0, false, true)) |r| _ = mlx.mlx_array_free(r);
    for (try dsv41.workerStep(b.m, gpa, try sc.slice(chunk.x, 0, 0, keep), try sc.slice(chunk.pre, 0, 0, keep), p0, false, false)) |r| _ = mlx.mlx_array_free(r);
    var got: [2][]f32 = undefined;
    for ([_]*Fixture{ a, b }, &got) |f, *g| {
        const out = try dsv41.workerStep(f.m, gpa, next.x, next.pre, p0 + keep, false, false);
        defer for (out) |r| {
            _ = mlx.mlx_array_free(r);
        };
        g.* = try dsv41.hostF32(out[0]);
    }
    defer for (got) |g| gpa.free(g);
    try std.testing.expectEqual(a.state().n, b.state().n);
    var peak: f32 = 0;
    for (got[1]) |v| peak = @max(peak, @abs(v));
    for (got[0], got[1]) |u, v| try std.testing.expect(@abs(u - v) <= 1e-4 * peak);
}

test "dsv41 tensor parallel: a worker keeps rank 0's states by gen, the one it steps the module's, a free drops either" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.init(gpa, .{ .lo = 20, .hi = 21, .experts = 8, .ctx = 0, .tp = .{ .rank = 1, .size = 2 } });
    defer fx.deinit();
    const m = fx.m;
    var parked: dsv41.Parked = .init(gpa);
    defer dsv41.dropParked(&parked);
    if (m.dec_state) |*st| st.deinit();
    m.dec_state = null;
    // Gen 5 new here: the module holds none until its step at 0 makes one.
    try dsv41.tpActivate(m, &parked, 5);
    try std.testing.expect(m.dec_state == null);
    m.dec_state = try dsv41.initState(m, gpa);
    m.dec_state.?.n = 50;
    try dsv41.tpActivate(m, &parked, 6);
    try std.testing.expect(m.dec_state == null and parked.get(5).?.n == 50);
    m.dec_state = try dsv41.initState(m, gpa);
    m.dec_state.?.n = 60;
    try dsv41.tpActivate(m, &parked, 5);
    try std.testing.expectEqual(@as(usize, 50), m.dec_state.?.n);
    try std.testing.expectEqual(@as(u64, 5), m.state_gen);
    try std.testing.expectEqual(@as(usize, 60), parked.get(6).?.n);
    dsv41.tpWorkerFree(m, &parked, 6);
    try std.testing.expectEqual(@as(usize, 0), parked.count());
    dsv41.tpWorkerFree(m, &parked, 5);
    try std.testing.expect(m.dec_state == null);
}

test "dsv41 tensor parallel: a worker keeps its copy of rank 0's snapshots by id: take, clone, restore, capture at the boundary and free" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.init(gpa, .{ .lo = 20, .hi = 21, .experts = 8, .ctx = 0, .tp = .{ .rank = 1, .size = 2 } });
    defer fx.deinit();
    const m = fx.m;
    var parked: dsv41.Parked = .init(gpa);
    defer dsv41.dropParked(&parked);
    var snaps: dsv41.Snaps = .init(gpa);
    defer dsv41.dropSnaps(&snaps, gpa);
    if (m.dec_state) |*st| st.deinit();
    m.dec_state = null;
    try dsv41.tpActivate(m, &parked, 5);
    m.dec_state = try dsv41.initState(m, gpa);
    const st = &m.dec_state.?;
    st.n = 50;
    st.snap_at = 50;
    try dsv41.snapshotStateIfDue(st, 5);
    try dsv41.tpWorkerSnap(m, gpa, &parked, &snaps, .take, 5, 1);
    try std.testing.expect(st.snap == null and snaps.get(1).?.n == 50);
    try dsv41.tpWorkerSnap(m, gpa, &parked, &snaps, .clone, 1, 2);
    try dsv41.tpWorkerSnap(m, gpa, &parked, &snaps, .restore, 2, 7);
    try std.testing.expectEqual(@as(u64, 7), m.state_gen);
    try std.testing.expectEqual(@as(usize, 50), m.dec_state.?.n);
    try std.testing.expect(parked.contains(5));
    try dsv41.tpWorkerSnap(m, gpa, &parked, &snaps, .capture, 7, 0);
    try dsv41.tpWorkerSnap(m, gpa, &parked, &snaps, .take, 7, 3);
    try std.testing.expectEqual(@as(usize, 50), snaps.get(3).?.n);
    try dsv41.tpWorkerSnap(m, gpa, &parked, &snaps, .free, 3, 0);
    try dsv41.tpWorkerSnap(m, gpa, &parked, &snaps, .free, 1, 0);
    try dsv41.tpWorkerSnap(m, gpa, &parked, &snaps, .free, 2, 0);
    try std.testing.expectEqual(@as(usize, 0), snaps.count());
    try std.testing.expectError(error.DistPeerDiverged, dsv41.tpWorkerSnap(m, gpa, &parked, &snaps, .restore, 1, 8));
}

test "dsv41 tensor parallel: a capture at the end of a turn closes the worker's open verify chunk at rank 0's position" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const o: Opts = .{ .lo = 20, .hi = 21, .experts = 8, .ctx = 66, .act = .float32 };
    const fx = try Fixture.init(gpa, o);
    defer fx.deinit();
    const m = fx.m;
    var parked: dsv41.Parked = .init(gpa);
    defer dsv41.dropParked(&parked);
    var snaps: dsv41.Snaps = .init(gpa);
    defer dsv41.dropSnaps(&snaps, gpa);
    const chunk = try Input.of(fx, 5);
    defer chunk.deinit();
    for (try dsv41.workerStep(m, gpa, chunk.x, chunk.pre, o.ctx, false, true)) |r| _ = mlx.mlx_array_free(r);
    // Rank 0 kept 3 of the 5 rows and the turn ended: no next step tells the worker.
    const host_n = o.ctx + 3;
    const gen = m.state_gen;
    try dsv41.tpWorkerSnap(m, gpa, &parked, &snaps, .capture, gen, host_n);
    try dsv41.tpWorkerSnap(m, gpa, &parked, &snaps, .take, gen, 1);
    try dsv41.tpWorkerSnap(m, gpa, &parked, &snaps, .restore, 1, gen + 1);
    try std.testing.expectEqual(@as(usize, host_n), m.dec_state.?.n);
}

test "dsv41 tensor parallel: a chunk's image rows, sent alone, splice as the request's rows at their offset" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.init(gpa, .{ .lo = 20, .hi = 21, .experts = 8, .ctx = 0 });
    defer fx.deinit();
    const m = fx.m;
    m.cfg.image_token_id = 7;
    const d = m.cfg.hidden_size;
    var sc = dsv41.Scope.init(gpa, m.s);
    defer sc.deinit();
    const vals = try gpa.alloc(f32, 10 * d);
    defer gpa.free(vals);
    for (vals, 0..) |*v, k| v.* = @floatFromInt(k / d + 1);
    const all = try sc.keep(mlx.mlx_array_new_data(vals.ptr, &[_]c_int{ 10, @intCast(d) }, 2, .float32));
    const ids = [_]u32{ 1, 7, 7, 2, 7, 3 };
    const vr: dsv41.VisionRows = .{ .rows = all, .offset = 4 };
    const sent = (try dsv41.chunkImageRows(&sc, m, &ids, vr)).?;
    const got = (try dsv41.chunkImageRows(&sc, m, &ids, .{ .rows = sent, .offset = 0 })).?;
    const id_arr = try sc.ints(@ptrCast(&ids), &.{ids.len});
    const emb = try sc.zeros(&.{ ids.len, @intCast(d) }, m.act);
    var masks: [2]A = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    defer for (masks) |x| {
        _ = mlx.mlx_array_free(x);
    };
    const a = try dsv41.hostF32(try dsv41.spliceImages(&sc, m, emb, id_arr, &ids, sent, &masks[0]));
    defer gpa.free(a);
    const b = try dsv41.hostF32(try dsv41.spliceImages(&sc, m, emb, id_arr, &ids, got, &masks[1]));
    defer gpa.free(b);
    try std.testing.expectEqualSlices(f32, a, b);
    for ([_]f32{ 0, 5, 6, 0, 7, 0 }, 0..) |want, r| try std.testing.expectEqual(want, a[r * d + d / 2]);
    try std.testing.expectError(error.Dsv41VisionRowsShort, dsv41.chunkImageRows(&sc, m, &ids, .{ .rows = all, .offset = 8 }));
    try std.testing.expect(try dsv41.chunkImageRows(&sc, m, &[_]u32{ 1, 2 }, vr) == null);
}

test "dsv41 tensor parallel: a snapshot read from disk reaches the worker as its cache tensors, which rebuild it bit for bit" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.init(gpa, .{ .lo = 20, .hi = 21, .experts = 8, .ctx = 0 });
    defer fx.deinit();
    const m = fx.m;
    const n = 301;
    const p = try dsv41.tpLoadPlan(m, n);
    var sc = dsv41.Scope.init(gpa, m.s);
    defer sc.deinit();
    const disk = try gpa.alloc(A, p.len);
    defer gpa.free(disk);
    for (p.specs(), disk, 0..) |spec, *x, k| {
        const shape = [_]c_int{ @intCast(spec.rows), @intCast(spec.width) };
        const vals = try sc.astype(try sc.arange(k, k + spec.rows * spec.width), spec.dtype);
        x.* = try sc.reshape(vals, shape[0..spec.rank()]);
    }
    const ids = try gpa.alloc(u32, n);
    defer gpa.free(ids);
    @memset(ids, 3);
    var snaps: dsv41.Snaps = .init(gpa);
    defer dsv41.dropSnaps(&snaps, gpa);
    // Rank 0's import from disk, then what it sends the worker and what the worker rebuilds from that.
    try dsv41.tpWorkerLoad(m, gpa, &snaps, 1, ids, disk);
    const sent = try dsv41.tpLoadTensors(m, gpa, snaps.getPtr(1).?);
    defer dsv41.freeArrays(gpa, sent);
    try dsv41.tpWorkerLoad(m, gpa, &snaps, 2, ids, sent);
    const back = try dsv41.tpLoadTensors(m, gpa, snaps.getPtr(2).?);
    defer dsv41.freeArrays(gpa, back);
    for (disk, sent, back) |a, b, c| {
        try expectSameArray(a, b);
        try expectSameArray(a, c);
    }
    try std.testing.expectEqual(@as(usize, n), snaps.get(2).?.n);
    try std.testing.expectError(error.DistPeerDiverged, dsv41.tpWorkerLoad(m, gpa, &snaps, 3, ids, sent[1..]));
}

/// One step's input rows: a stream and its mix.
const Input = struct {
    x: A,
    pre: A,

    fn of(fx: *Fixture, rows: usize) !Input {
        const x = try fx.stream(rows);
        errdefer _ = mlx.mlx_array_free(x);
        return .{ .x = x, .pre = try fx.cpre(rows) };
    }

    fn deinit(in: Input) void {
        _ = mlx.mlx_array_free(in.x);
        _ = mlx.mlx_array_free(in.pre);
    }

    /// The same shapes with every stream word negated (caller frees).
    fn negated(in: Input) !Input {
        var x = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_negative(&x, in.x, mlx.gpuStream()));
        var pre = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&pre, in.pre));
        return .{ .x = x, .pre = pre };
    }

    /// The same rows with every stream word from row `at` on negated (caller frees).
    fn negatedFrom(in: Input, at: usize) !Input {
        var sc = dsv41.Scope.init(std.testing.allocator, mlx.gpuStream());
        defer sc.deinit();
        const rows: usize = @intCast(mlx.getShape(in.x)[0]);
        const tail = try sc.op1(mlx.mlx_negative, try sc.slice(in.x, 0, at, rows));
        const x = sc.out(try sc.concat(&.{ try sc.slice(in.x, 0, 0, at), tail }, 0));
        errdefer _ = mlx.mlx_array_free(x);
        try dsv41.evalAll(&.{x});
        var pre = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&pre, in.pre));
        return .{ .x = x, .pre = pre };
    }

    /// One step of `m` over these rows, the stream in `m`'s activation dtype (caller frees both).
    fn step(in: Input, gpa: std.mem.Allocator, m: *dsv41.Dsv41Model) ![2]A {
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_astype(&x, in.x, m.act, mlx.gpuStream()));
        return dsv41.workerStep(m, gpa, x, in.pre, 0, false, false);
    }

    /// The same stream and mix as `step`, evaluated at the given chunk boundaries.
    fn steps(in: Input, gpa: std.mem.Allocator, m: *dsv41.Dsv41Model, ends: []const usize) ![2]A {
        std.debug.assert(ends[ends.len - 1] == mlx.getShape(in.x)[0]);
        if (ends.len == 1) return in.step(gpa, m);
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const parts = try gpa.alloc(A, 2 * ends.len);
        defer gpa.free(parts);
        const streams = parts[0..ends.len];
        const mixes = parts[ends.len..];
        var lo: usize = 0;
        for (ends, streams, mixes) |hi, *stream, *mix| {
            const x = try sc.astype(try sc.slice(in.x, 0, lo, hi), m.act);
            const out = try dsv41.workerStep(m, gpa, x, try sc.slice(in.pre, 0, lo, hi), lo, false, false);
            stream.* = sc.keep(out[0]) catch |err| {
                _ = mlx.mlx_array_free(out[1]);
                return err;
            };
            mix.* = try sc.keep(out[1]);
            lo = hi;
        }
        const x = try sc.concat(streams, 0);
        const pre = try sc.concat(mixes, 0);
        try dsv41.evalAll(&.{ x, pre });
        return .{ sc.out(x), sc.out(pre) };
    }
};

/// A one-hot `[1, hidden]` f32 direction at column `col`: an ablation table's one row (caller frees).
fn oneHot(gpa: std.mem.Allocator, hidden: usize, col: usize) !A {
    const v = try gpa.alloc(f32, hidden);
    defer gpa.free(v);
    @memset(v, 0);
    v[col] = 1;
    const shape = [_]c_int{ 1, @intCast(hidden) };
    return mlx.mlx_array_new_data(v.ptr, &shape, shape.len, .float32);
}

fn ablationSpec(dir: A) abl.Spec {
    return .{ .directions = .{ .ctx = dir.ctx }, .strength = 1, .key = 0x5eed };
}

/// `m`'s passes under `spec`'s ablation (`Dsv41Model.ablation`), until `disarmPass`.
fn armPass(m: *dsv41.Dsv41Model, spec: abl.Spec) !void {
    m.ablation = try abl.armed(spec, m.cfg.hidden_size, mlx.gpuStream());
}

fn disarmPass(m: *dsv41.Dsv41Model) void {
    if (m.ablation) |ab| ab.deinit();
    m.ablation = null;
}

/// `fx`'s stream after its layers over `in`, from position 0 (caller frees).
fn streamOf(gpa: std.mem.Allocator, fx: *Fixture, in: Input) ![]f32 {
    const out = try in.step(gpa, fx.m);
    defer for (out) |a| {
        _ = mlx.mlx_array_free(a);
    };
    return dsv41.hostF32(out[0]);
}

/// The stream `n` tensor ranks built from `base` reach over `in`, each on its 1/n of the heads and experts (caller
/// frees), their sums met by `Group`'s fixed point. `gathers`: the all-gathers a rank issues (an index layer's picks
/// made in parts, one gather an index group).
fn tpStream(gpa: std.mem.Allocator, base: Opts, in: Input, n: usize, gathers: usize) ![]f32 {
    return tpStreamWithCaches(gpa, base, in, n, gathers, null);
}

fn tpStreamWithCaches(gpa: std.mem.Allocator, base: Opts, in: Input, n: usize, gathers: usize, caches: ?*[][]f32) ![]f32 {
    return tpStreamSeen(gpa, base, in, n, gathers, caches, null, null);
}

/// `tpStreamWithCaches`; with `seen`, the gathers are counted into it and `gathers` only bounds them (the passes it
/// takes to settle them all); every rank's pass under `spec`'s ablation when there is one.
fn tpStreamSeen(gpa: std.mem.Allocator, base: Opts, in: Input, n: usize, gathers: usize, caches: ?*[][]f32, seen: ?*usize, spec: ?abl.Spec) ![]f32 {
    var ranks: [Group.max]*Fixture = undefined;
    var made: usize = 0;
    defer for (ranks[0..made]) |r| r.deinit();
    defer for (ranks[0..made]) |r| disarmPass(r.m);
    for (ranks[0..n], 0..) |*r, i| {
        var o = base;
        o.tp = .{ .rank = @intCast(i), .size = @intCast(n) };
        r.* = try Fixture.init(gpa, o);
        made += 1;
        if (spec) |a| try armPass(r.*.m, a);
    }
    Group.join(n);
    defer Group.leave();
    var got: [Group.max][]f32 = @splat(&.{});
    defer for (got) |g| gpa.free(g);
    // A pass fixes at least one more collective; the last pass changes none. A wide chunk sums each span's attention.
    const rows: usize = @intCast(mlx.getShape(in.x)[0]);
    // A split layer scatters its attention sum once, or once a piece (`Dsv41Model.seq_sum_run`), and its MoE sum once.
    const cut = if (base.seq_halves and base.lo < (ranks[0].m.ced_split orelse 0)) seq_split.halfCut(rows, dsv41.SPAN) else null;
    var scatters: usize = 0;
    for ([_]usize{ cut orelse rows, if (cut) |a| rows - a else 0 }) |width| {
        if (!base.seq_split or width == 0) continue;
        scatters += splitScatters(base, width);
    }
    const sums = if (base.seq_split) 0 else ((rows + dsv41.SPAN - 1) / dsv41.SPAN + 1) * (base.hi - base.lo);
    var mix: A = none;
    defer if (mix.ctx != null) {
        _ = mlx.mlx_array_free(mix);
    };
    const passes = sums + scatters + gathers + 2;
    for (0..passes) |pass| for (0..n) |r| {
        Group.begin(r);
        const out = try in.step(gpa, ranks[r].m);
        defer for (out) |a| {
            _ = mlx.mlx_array_free(a);
        };
        if (pass + 1 != passes) continue;
        if (caches != null) {
            if (r == 0) {
                mix = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_array_set(&mix, out[1]));
            } else try expectSameArray(mix, out[1]);
        }
        got[r] = try dsv41.hostF32(out[0]);
    };
    for (0..n) |r| {
        var gathered: usize = 0;
        for (Group.calls[r].items) |c| gathered += @intFromBool(c.kind == .gather);
        if (seen) |s| {
            try std.testing.expect(gathered <= gathers);
            s.* = gathered;
        } else try std.testing.expectEqual(gathers, gathered);
        try std.testing.expectEqual(sums + scatters + gathered, Group.parts[r].items.len);
        var scattered: usize = 0;
        for (Group.calls[r].items) |c| scattered += @intFromBool(c.kind == .scatter);
        try std.testing.expectEqual(scatters, scattered);
        if (cut != null and !base.seq_pack and base.seq_sum_run == 0) {
            // B projects and A routes between the attention scatters. A projects again before B's MoE scatter.
            var pos: [4]usize = undefined;
            var count: usize = 0;
            for (Group.calls[r].items, 0..) |call, i| if (call.kind == .scatter) {
                pos[count] = i;
                count += 1;
                if (count == pos.len) break;
            };
            try std.testing.expectEqual(pos.len, count);
            try std.testing.expect(pos[1] - pos[0] > 5);
            try std.testing.expect(pos[3] - pos[2] > 4);
        }
    }
    try Group.expectSettled();
    for (1..n) |r| {
        try std.testing.expectEqualSlices(f32, got[0], got[r]);
        // The ranks' caches come off the same summed stream through whole KV weights: rank 0's snapshot is every worker's.
        try expectSameCaches(ranks[0].m, ranks[r].m);
    }
    if (caches) |dst| dst.* = try cachesOf(gpa, ranks[0].m.dec_state.?.layers[base.lo..base.hi], mix);
    const out = got[0];
    got[0] = &.{};
    return out;
}

fn expectSameArray(a: A, b: A) !void {
    try std.testing.expectEqual(a.ctx == null, b.ctx == null);
    if (a.ctx != null) try std.testing.expect(try sameWords(a, b));
}

// Joined spans grow the backing buffers in fewer appends. Only the used prefix belongs to the state.
fn sameCacheRows(a: dsv41.Rows, b: dsv41.Rows) !bool {
    if (a.used != b.used or a.width != b.width or a.dtype != b.dtype) return false;
    if (a.used == 0) return true;
    if (a.buf.ctx == null or b.buf.ctx == null or a.cap < a.used or b.cap < b.used) return false;
    var sc = dsv41.Scope.init(std.testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    return sameWords(try sc.slice(a.buf, 0, 0, a.used), try sc.slice(b.buf, 0, 0, b.used));
}

fn expectSameCaches(a: *const dsv41.Dsv41Model, b: *const dsv41.Dsv41Model) !void {
    for (a.dec_state.?.layers, b.dec_state.?.layers) |x, y| {
        try expectSameArray(x.win.buf, y.win.buf);
        for ([_]?dsv41.Rows{ x.comp, x.idx_k }, [_]?dsv41.Rows{ y.comp, y.idx_k }) |left, right| {
            try std.testing.expectEqual(left != null, right != null);
            if (left) |c| try std.testing.expect(try sameCacheRows(c, right.?));
        }
        try expectSameArray(x.pend_kv, y.pend_kv);
        try expectSameArray(x.pend_gate, y.pend_gate);
    }
}

/// The cache words by layer, followed by the final mix when requested (caller frees with `freeF32s`).
fn cachesOf(gpa: std.mem.Allocator, layers: []const dsv41.LState, mix: A) ![][]f32 {
    var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    var out: std.ArrayList([]f32) = .empty;
    errdefer {
        for (out.items) |x| gpa.free(x);
        out.deinit(gpa);
    }
    for (layers) |ls| {
        try out.append(gpa, try dsv41.hostF32(ls.win.buf));
        for ([_]?dsv41.Rows{ ls.comp, ls.idx_k }) |rows| if (rows) |c| {
            if (c.used > 0) try out.append(gpa, try dsv41.hostF32(try sc.slice(c.buf, 0, 0, c.used)));
        };
        if (ls.pend_kv.ctx != null) try out.append(gpa, try dsv41.hostF32(ls.pend_kv));
        if (ls.pend_gate.ctx != null) try out.append(gpa, try dsv41.hostF32(ls.pend_gate));
    }
    if (mix.ctx != null) try out.append(gpa, try dsv41.hostF32(mix));
    return out.toOwnedSlice(gpa);
}

/// Whether `a` and `b` hold the same bits in the same shape and dtype, compared on the GPU.
pub fn sameWords(a: A, b: A) !bool {
    if (mlx.mlx_array_dtype(a) != mlx.mlx_array_dtype(b) or !std.mem.eql(c_int, mlx.getShape(a), mlx.getShape(b))) return false;
    var sc = dsv41.Scope.init(std.testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const bits: mlx.mlx_dtype = switch (mlx.mlx_array_itemsize(a)) {
        1 => .uint8,
        2 => .uint16,
        4 => .uint32,
        else => .uint64,
    };
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_array_equal(&eq, try sc.view(a, bits), try sc.view(b, bits), false, mlx.gpuStream()));
    var same = false;
    try mlx.check(mlx.mlx_array_item_bool(&same, eq));
    return same;
}

/// `sameWords` of two streams, with one line under `label`: the words that differ and their widest gap in bf16 steps.
fn sameStream(gpa: std.mem.Allocator, label: []const u8, want: A, got: A) !bool {
    const words = mlx.mlx_array_size(want);
    if (try sameWords(want, got)) {
        std.debug.print("[wide-chunk] {s}: 0 of {d} stream words moved\n", .{ label, words });
        return true;
    }
    if (words != mlx.mlx_array_size(got)) return false;
    const u = try dsv41.hostF32(want);
    defer gpa.free(u);
    const v = try dsv41.hostF32(got);
    defer gpa.free(v);
    var moved: usize = 0;
    var worst: u32 = 0;
    for (u, v) |x, y| {
        const d = bf16Ulps(x, y);
        moved += @intFromBool(d != 0);
        worst = @max(worst, d);
    }
    std.debug.print("[wide-chunk] {s}: {d} of {d} stream words moved, at most {d} bf16 steps\n", .{ label, moved, words, worst });
    return false;
}

/// The scatters a rank issues for a split chunk of `rows` rows: one a piece of each layer's attention sum and one for
/// its MoE, however many calls the MoE takes.
fn splitScatters(o: Opts, rows: usize) usize {
    const pieces = if (o.seq_sum_run > 0) seq_split.Pieces.init(rows, dsv41.SPAN, seq_split.Rows.init(rows, dsv41.SPAN, 0).width, o.seq_sum_run).count() else 1;
    return (pieces + 1) * (o.hi - o.lo);
}

/// Two ranks' stream over `in`, run as the chunks that end at `ends` (`Input.steps`), and rank 0's caches after them
/// (`cachesOf`); the caller frees both. `Group`'s fixed point meets the ranks' collectives. Both ranks must issue
/// the same ones, `scatters` of them scatters (the chunks that run split), and end on the same stream and caches.
fn tpChunked(gpa: std.mem.Allocator, base: Opts, in: anytype, ends: []const usize, scatters: usize, caches: *[][]f32) !A {
    return tpChunkedCalls(gpa, base, in, ends, scatters, caches, null);
}

/// `tpChunked`; with `calls`, rank 0's collectives in the order it issued them are added there.
fn tpChunkedCalls(gpa: std.mem.Allocator, base: Opts, in: anytype, ends: []const usize, scatters: usize, caches: *[][]f32, calls: ?*std.ArrayList(Group.Call)) !A {
    var ranks: [2]*Fixture = undefined;
    var made: usize = 0;
    defer for (ranks[0..made]) |r| r.deinit();
    for (&ranks, 0..) |*r, i| {
        var o = base;
        o.tp = .{ .rank = @intCast(i), .size = 2 };
        r.* = try Fixture.init(gpa, o);
        made += 1;
    }
    Group.join(2);
    defer Group.leave();
    var got: [2][2]A = @splat(.{ none, none });
    defer for (got) |outputs| {
        for (outputs) |x| _ = mlx.mlx_array_free(x);
    };
    // Each pass fixes at least one more collective. Stop once both ranks' inputs are stable.
    var passes: usize = 1;
    var pass: usize = 0;
    while (pass < passes) : (pass += 1) {
        for (0..2) |r| {
            Group.begin(r);
            const out = try in.steps(gpa, ranks[r].m, ends);
            for (got[r]) |x| _ = mlx.mlx_array_free(x);
            got[r] = out;
        }
        if (pass == 0) passes = Group.parts[0].items.len + 2 else if (try Group.settled()) break;
    }
    try Group.expectSettled();
    var scattered: usize = 0;
    for (Group.calls[0].items) |c| scattered += @intFromBool(c.kind == .scatter);
    try std.testing.expectEqual(scatters, scattered);
    for (got[0], got[1]) |a, b| try std.testing.expect(try sameWords(a, b));
    try expectSameCaches(ranks[0].m, ranks[1].m);
    if (calls) |c| try c.appendSlice(gpa, Group.calls[0].items);
    caches.* = try cachesOf(gpa, ranks[0].m.dec_state.?.layers[base.lo..base.hi], got[0][1]);
    const out = got[0][0];
    got[0][0] = none;
    return out;
}

fn csortStream(gpa: std.mem.Allocator, o: Opts, in: Input, rows: usize, pair: bool, caches: *[][]f32) !A {
    if (pair) {
        const cut = seq_split.halfCut(rows, dsv41.SPAN).?;
        return tpChunked(gpa, o, in, &.{rows}, splitScatters(o, cut) + splitScatters(o, rows - cut), caches);
    }
    const f = try Fixture.init(gpa, o);
    defer f.deinit();
    const out = try in.step(gpa, f.m);
    errdefer _ = mlx.mlx_array_free(out[0]);
    defer _ = mlx.mlx_array_free(out[1]);
    caches.* = try cachesOf(gpa, f.m.dec_state.?.layers[o.lo..o.hi], out[1]);
    return out[0];
}

test "dsv41 HC tiles keep a prompt layer stream, mix and caches word for word" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const opts: Opts = .{ .lo = 2, .hi = 3, .ctx = 0, .experts = 8, .experts_fp4 = true, .dense_keep = true };
    const base = try Fixture.init(gpa, opts);
    defer base.deinit();
    const in = try Input.of(base, 2051);
    defer in.deinit();
    const want = try in.step(gpa, base.m);
    defer for (want) |v| {
        _ = mlx.mlx_array_free(v);
    };

    const tiles = @import("../prompt/hc_tiles.zig");
    const saved = tiles.engaged;
    defer tiles.engaged = saved;
    {
        tiles.engaged = .initFill(.{});
        var o = opts;
        o.hc_t = .r8;
        const trial = try Fixture.init(gpa, o);
        defer trial.deinit();
        const got = try in.step(gpa, trial.m);
        defer for (got) |v| {
            _ = mlx.mlx_array_free(v);
        };
        const stages = tiles.engaged.get(trial.m.hc_t);
        try std.testing.expect(stages.mix and stages.norm);
        for (want, got) |w, v| try std.testing.expect(try sameWords(w, v));
        try expectSameCaches(base.m, trial.m);
    }
}

test "dsv41 attn win: a tensor rank's prompt layers keep their stream, mix and caches word for word on each attention variant" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const acore = @import("../prompt/attn_core.zig");
    // Rank 0 of a pair alone (32 heads; a sum is its own part): layer 2 an index source, layer 3 reads its picks.
    const opts: Opts = .{ .lo = 2, .hi = 4, .ctx = 0, .experts = 8, .experts_fp4 = true, .dense_keep = true, .tp = .{ .rank = 0, .size = 2 } };
    Group.join(2);
    defer Group.leave();
    const base = try Fixture.init(gpa, opts);
    defer base.deinit();
    // Full spans and a ragged last one, past the rows a prompt's first windows are short in.
    const in = try Input.of(base, 2051);
    defer in.deinit();
    Group.begin(0);
    const want = try in.step(gpa, base.m);
    defer for (want) |v| {
        _ = mlx.mlx_array_free(v);
    };
    for ([_]acore.Win{ .{ .qk = true, .pv32 = true }, .{ .qk = true, .pv = true, .pv32 = true }, .{ .frag = true }, .{ .frag = true, .plant = true }, .{ .frag4 = true }, .{ .frag4 = true, .plant = true } }) |win| {
        const trial = try Fixture.init(gpa, opts);
        defer trial.deinit();
        trial.m.attn_gather.?.deinit();
        trial.m.attn_gather = null;
        trial.m.attn_gather = try dsv41.GatherAttn.initWin(win);
        Group.begin(0);
        const got = try in.step(gpa, trial.m);
        defer for (got) |v| {
            _ = mlx.mlx_array_free(v);
        };
        var same = true;
        for (want, got) |w, v| same = same and try sameWords(w, v);
        std.debug.print("\n[attn-win] a rank's two layers over 2051 rows: scores direct {} heads direct {} heads 32 a call {} fragments {} frag4 {} plant {}: same stream and mix {}\n", .{ win.qk, win.pv, win.pv32, win.frag, win.frag4, win.plant, same });
        try std.testing.expectEqual(!win.plant, same);
        if (!win.plant) try expectSameCaches(base.m, trial.m);
    }
}

test "dsv41 attn win: two ranks' split chunk keeps its stream and caches with a piece's attention committed stage by stage, on today's and the fragment kernels" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    // The pair's split with pieced sums and a piece's `wo_a` as one launch: 16 spans, 4 full pieces.
    var o: Opts = .{ .lo = 2, .hi = 4, .ctx = 0, .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_sum_run = 2, .out_piece = true, .dense_keep = true };
    const source = try Fixture.init(gpa, o);
    defer source.deinit();
    const rows = 4096;
    const in = try Input.of(source, rows);
    defer in.deinit();
    const scatters = splitScatters(o, rows);
    var base: [][]f32 = undefined;
    const want = try tpChunked(gpa, o, in, &.{rows}, scatters, &base);
    defer _ = mlx.mlx_array_free(want);
    defer freeF32s(gpa, base);
    for ([_]Opts.Attn{ .{ .order = true }, .{ .win = .{ .frag = true } }, .{ .win = .{ .frag = true }, .order = true }, .{ .win = .{ .frag4 = true }, .order = true }, .{ .win = .{ .qk = true, .pv32 = true }, .order = true } }) |attn| {
        o.attn = attn;
        var caches: [][]f32 = undefined;
        const commits = dsv41.attn_order_commits;
        const got = try tpChunked(gpa, o, in, &.{rows}, scatters, &caches);
        // The order engages where asked, and only there.
        try std.testing.expectEqual(attn.order, dsv41.attn_order_commits > commits);
        defer _ = mlx.mlx_array_free(got);
        defer freeF32s(gpa, caches);
        const same = try sameWords(want, got);
        std.debug.print("\n[attn-win] two ranks, {d} rows split: fragments {} frag4 {} scores direct {} heads 32 a call {} stage order {}: same stream {}\n", .{ rows, attn.win.frag, attn.win.frag4, attn.win.qk, attn.win.pv32, attn.order, same });
        try std.testing.expect(same);
        try expectSameF32s(base, caches);
    }
}

test "dsv41 dense variants keep a prompt layer stream, mix and caches word for word" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const opts: Opts = .{ .lo = 2, .hi = 3, .ctx = 0, .experts = 8, .experts_fp4 = true, .dense_keep = true };
    const base = try Fixture.init(gpa, opts);
    defer base.deinit();
    const in = try Input.of(base, 2048);
    defer in.deinit();
    const want = try in.step(gpa, base.m);
    defer for (want) |v| {
        _ = mlx.mlx_array_free(v);
    };

    const dense = @import("../prompt/dense_tiles.zig");
    const saved = ggemm.engaged;
    defer ggemm.engaged = saved;
    for ([_]dense.Variant{ .woa4, .wqb2 }) |variant| {
        ggemm.engaged = .empty;
        var o = opts;
        o.dense_t.set(variant.op(), variant);
        const trial = try Fixture.init(gpa, o);
        defer trial.deinit();
        const got = try in.step(gpa, trial.m);
        defer for (got) |v| {
            _ = mlx.mlx_array_free(v);
        };
        try std.testing.expect(ggemm.engaged.contains(variant));
        for (want, got) |w, v| try std.testing.expect(try sameWords(w, v));
        try expectSameCaches(base.m, trial.m);
    }
}

test "dsv41 hc mix g keeps a prompt layer stream, mix and caches word for word" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const opts: Opts = .{ .lo = 2, .hi = 3, .ctx = 0, .experts = 8, .experts_fp4 = true, .dense_keep = true, .hc_t = .r8 };
    const base = try Fixture.init(gpa, opts);
    defer base.deinit();
    const in = try Input.of(base, 2051);
    defer in.deinit();
    const want = try in.step(gpa, base.m);
    defer for (want) |v| {
        _ = mlx.mlx_array_free(v);
    };
    const tiles = @import("../prompt/hc_tiles.zig");
    const saved = tiles.engaged;
    defer tiles.engaged = saved;
    tiles.engaged = .initFill(.{});
    var o = opts;
    o.hc_t = .g;
    const trial = try Fixture.init(gpa, o);
    defer trial.deinit();
    const got = try in.step(gpa, trial.m);
    defer for (got) |v| {
        _ = mlx.mlx_array_free(v);
    };
    const stages = tiles.engaged.get(.g);
    try std.testing.expect(stages.mix and stages.norm);
    for (want, got) |w, v| try std.testing.expect(try sameWords(w, v));
    try expectSameCaches(base.m, trial.m);
}

test "dsv41 dense tiles keep both ranks' prompt stream, mix and caches word for word" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const dense = @import("../prompt/dense_tiles.zig");
    const gpa = std.testing.allocator;
    const rows = 4091;
    const opts: Opts = .{ .lo = 2, .hi = 3, .ctx = 0, .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_sum_run = 2, .out_piece = true, .dense_keep = true };
    const in = blk: {
        const f = try Fixture.init(gpa, opts);
        defer f.deinit();
        break :blk try Input.of(f, rows);
    };
    defer in.deinit();
    const saved = ggemm.engaged;
    defer ggemm.engaged = saved;
    ggemm.engaged = .empty;
    const scatters = splitScatters(opts, rows);
    var reference: [][]f32 = undefined;
    const want = try tpChunked(gpa, opts, in, &.{rows}, scatters, &reference);
    defer _ = mlx.mlx_array_free(want);
    defer freeF32s(gpa, reference);
    try std.testing.expectEqual(0, ggemm.engaged.count());
    const variants = std.enums.values(dense.Variant);
    for (0..variants.len + 1) |i| {
        var o = opts;
        if (i < variants.len) o.dense_t.set(variants[i].op(), variants[i]) else o.dense_t = dense.pair;
        const label = if (i < variants.len) @tagName(variants[i]) else "pair";
        ggemm.engaged = .empty;
        var caches: [][]f32 = undefined;
        const got = try tpChunked(gpa, o, in, &.{rows}, scatters, &caches);
        defer _ = mlx.mlx_array_free(got);
        defer freeF32s(gpa, caches);
        for (o.dense_t.values) |variant| if (variant) |v| try std.testing.expect(ggemm.engaged.contains(v));
        try std.testing.expectEqual(if (i < variants.len) @as(usize, 1) else std.enums.values(dense.Op).len, ggemm.engaged.count());
        try std.testing.expect(try sameStream(gpa, label, want, got));
        try expectSameF32s(reference, caches);
    }
}

test "dsv41 woa group y keeps both ranks' prompt stream, mix and caches word for word; the planted control's next group's weight does not" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const dense = @import("../prompt/dense_tiles.zig");
    const woa = @import("../prompt/woa_piece.zig");
    const gpa = std.testing.allocator;
    defer woa.group_y = null;
    const opts: Opts = .{ .lo = 2, .hi = 3, .ctx = 0, .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_sum_run = 2, .out_piece = true, .dense_keep = true, .dense_t = dense.pair };
    const rows = 8192;
    const in = blk: {
        const f = try Fixture.init(gpa, opts);
        defer f.deinit();
        break :blk try Input.of(f, rows);
    };
    defer in.deinit();
    const scatters = splitScatters(opts, rows);
    woa.group_y = .off;
    var reference: [][]f32 = undefined;
    const want = try tpChunked(gpa, opts, in, &.{rows}, scatters, &reference);
    defer _ = mlx.mlx_array_free(want);
    defer freeF32s(gpa, reference);
    for ([_]woa.GroupY{ .on, .planted }) |gy| {
        woa.group_y = gy;
        var caches: [][]f32 = undefined;
        const got = try tpChunked(gpa, opts, in, &.{rows}, scatters, &caches);
        defer _ = mlx.mlx_array_free(got);
        defer freeF32s(gpa, caches);
        const same = try sameStream(gpa, if (gy == .on) "woa group y" else "woa group y planted", want, got);
        if (gy == .planted) {
            try std.testing.expect(!same);
            continue;
        }
        try std.testing.expect(same);
        try expectSameF32s(reference, caches);
    }
}

test "dsv41 MoE counting sort keeps one and two ranks' prompt stream, mix and caches word for word" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const o: Opts = .{ .lo = 2, .hi = 4, .ctx = 0, .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_halves = true, .seq_sum_run = 2, .moe_rows = 8192 };
    const source = try Fixture.init(gpa, o);
    defer source.deinit();
    for ([_]usize{ 8192, 16384, 7001 }) |rows| {
        const in = try Input.of(source, rows);
        defer in.deinit();
        for ([_]bool{ false, true }) |pair| {
            var plain: [][]f32 = undefined;
            const want = try csortStream(gpa, o, in, rows, pair, &plain);
            defer _ = mlx.mlx_array_free(want);
            defer freeF32s(gpa, plain);
            var counting = o;
            counting.moe_csort = true;
            var counted: [][]f32 = undefined;
            const got = try csortStream(gpa, counting, in, rows, pair, &counted);
            defer _ = mlx.mlx_array_free(got);
            defer freeF32s(gpa, counted);
            try std.testing.expect(try sameWords(want, got));
            try expectSameF32s(plain, counted);
        }
    }
}

test "dsv41 comp mem16 keeps both ranks' prompt stream and caches word for word" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable() or !device.tf32Matmul()) return error.SkipZigTest;
    const csplit = @import("../prompt/comp_split.zig");
    const gpa = std.testing.allocator;
    // Layer 2 pools pairs through its compressor; rank 1's last span is short.
    const rows = 4091;
    const opts: Opts = .{ .lo = 2, .hi = 3, .ctx = 0, .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_sum_run = 2 };
    const in = blk: {
        const f = try Fixture.init(gpa, opts);
        defer f.deinit();
        break :blk try Input.of(f, rows);
    };
    defer in.deinit();
    const scatters = splitScatters(opts, rows);
    var reference: [][]f32 = undefined;
    const want = try tpChunked(gpa, opts, in, &.{rows}, scatters, &reference);
    defer _ = mlx.mlx_array_free(want);
    defer freeF32s(gpa, reference);
    csplit.engaged = false;
    var o = opts;
    o.comp_mem16 = true;
    var caches: [][]f32 = undefined;
    const got = try tpChunked(gpa, o, in, &.{rows}, scatters, &caches);
    defer _ = mlx.mlx_array_free(got);
    defer freeF32s(gpa, caches);
    try std.testing.expect(csplit.engaged);
    try std.testing.expect(try sameStream(gpa, "comp mem16", want, got));
    try expectSameF32s(reference, caches);
}

test "dsv41 pool hold: a prompt chunk over the buffers another chunk left in MLX's pool keeps one and two ranks' stream, mix and caches word for word" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const o: Opts = .{ .lo = 2, .hi = 4, .ctx = 0, .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_halves = true, .seq_hide = true, .seq_sum_run = 2, .moe_rows = 8192, .out_piece = true, .dense_keep = true };
    const source = try Fixture.init(gpa, o);
    defer source.deinit();
    const rows = 16384;
    const in = try Input.of(source, rows);
    defer in.deinit();
    // Its buffers, taken from the pool by the chunk after it, hold other values than that chunk writes.
    const other = try in.negated();
    defer other.deinit();
    for ([_]bool{ false, true }) |pair| {
        _ = mlx.mlx_synchronize(mlx.gpuStream());
        _ = mlx.mlx_clear_cache();
        var cleared: [][]f32 = undefined;
        const want = try csortStream(gpa, o, in, rows, pair, &cleared);
        defer _ = mlx.mlx_array_free(want);
        defer freeF32s(gpa, cleared);
        var left: [][]f32 = undefined;
        _ = mlx.mlx_array_free(try csortStream(gpa, o, other, rows, pair, &left));
        freeF32s(gpa, left);
        var held: [][]f32 = undefined;
        const got = try csortStream(gpa, o, in, rows, pair, &held);
        defer _ = mlx.mlx_array_free(got);
        defer freeF32s(gpa, held);
        try std.testing.expect(try sameWords(want, got));
        try expectSameF32s(cleared, held);
    }
}

test "dsv41 wide chunk: a split chunk of two MoE calls gives two ranks the stream and caches of the two chunks it replaces, bit for bit" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    // Fourteen spans a MoE call: a rank's half of one call's chunk, 1792 rows, still runs MLX's regular GEMM, as a
    // rank's 4096 rows of an 8192-row chunk do. The row-wise stages then run the same kernels at both chunk widths.
    const call = 14 * dsv41.SPAN;
    // Layer 2 pools pairs and indexes them, as a prompt's wide layers do; its later spans' picks are made in parts.
    var o: Opts = .{ .lo = 2, .hi = 4, .experts = 8, .ctx = 0, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_sum_run = 2, .moe_rows = call };
    const f = try Fixture.init(gpa, o);
    defer f.deinit();
    const in = try Input.of(f, 2 * call);
    defer in.deinit();
    var two_caches: [][]f32 = undefined;
    const two = try tpChunked(gpa, o, in, &.{ call, 2 * call }, 2 * splitScatters(o, call), &two_caches);
    defer _ = mlx.mlx_array_free(two);
    defer freeF32s(gpa, two_caches);
    var wide_caches: [][]f32 = undefined;
    const wide = try tpChunked(gpa, o, in, &.{2 * call}, splitScatters(o, 2 * call), &wide_caches);
    defer _ = mlx.mlx_array_free(wide);
    defer freeF32s(gpa, wide_caches);
    try std.testing.expect(try sameStream(gpa, "one chunk of two MoE calls against two chunks", two, wide));
    try expectSameF32s(two_caches, wide_caches);
    // One MoE call over the whole chunk (`moe_rows` past 8192) streams each bank once. Its words are reported here, not
    // asserted.
    o.moe_rows = 2 * call;
    var one_caches: [][]f32 = undefined;
    const one = try tpChunked(gpa, o, in, &.{2 * call}, splitScatters(o, 2 * call), &one_caches);
    defer _ = mlx.mlx_array_free(one);
    defer freeF32s(gpa, one_caches);
    _ = try sameStream(gpa, "one chunk of one MoE call against two chunks", two, one);
}

test "dsv41 wide chunk: a split chunk whose last MoE call is short gives the words of the full chunk and the short chunk it replaces" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    // A full call, then seven spans and a short eighth: the ranks' halves are uneven. The short chunk it replaces runs
    // unsplit today (a rank's half of it would fall under MLX's regular GEMM), each span's attention summed alone.
    const call = 14 * dsv41.SPAN;
    const rows = call + 7 * dsv41.SPAN + 40;
    const o: Opts = .{ .lo = 2, .hi = 4, .experts = 8, .ctx = 0, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_sum_run = 2, .moe_rows = call };
    const f = try Fixture.init(gpa, o);
    defer f.deinit();
    const in = try Input.of(f, rows);
    defer in.deinit();
    var wide_caches: [][]f32 = undefined;
    const wide = try tpChunked(gpa, o, in, &.{rows}, splitScatters(o, rows), &wide_caches);
    defer _ = mlx.mlx_array_free(wide);
    defer freeF32s(gpa, wide_caches);
    var two_caches: [][]f32 = undefined;
    const two = try tpChunked(gpa, o, in, &.{ call, rows }, splitScatters(o, call), &two_caches);
    defer _ = mlx.mlx_array_free(two);
    defer freeF32s(gpa, two_caches);
    try std.testing.expect(try sameStream(gpa, "one chunk with a short last MoE call against the two chunks", two, wide));
    try expectSameF32s(two_caches, wide_caches);
}

test "dsv41 out piece: one wo_b a full piece of a split layer's sum, and wo_a's rows regrouped as words, keep two ranks' stream and caches bit for bit" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    // Fourteen spans: a rank's half still runs MLX's regular GEMM, as in a full chunk. Runs of 2 and 3 give pieces of
    // 1024 and 1536 rows (the dense `wo_b`) and a last piece of 512 (the quantized one). A short fifteenth span leaves
    // the last piece without rank 1's whole spans: it goes span by span. Two spans make one piece of 512 rows; with no
    // pieces only the regroup changes. The last case also keeps the dense weights from the load.
    const wide = 14 * dsv41.SPAN;
    const Case = struct { rows: usize, lo: usize, run: usize, keep: bool = false };
    for ([_]Case{
        .{ .rows = wide, .lo = 2, .run = 2 },
        .{ .rows = wide, .lo = 2, .run = 3 },
        .{ .rows = wide + 40, .lo = 2, .run = 2 },
        .{ .rows = 2 * dsv41.SPAN, .lo = 20, .run = 1 },
        .{ .rows = 2 * dsv41.SPAN, .lo = 20, .run = 0 },
        .{ .rows = wide, .lo = 2, .run = 2, .keep = true },
    }) |c| {
        var o: Opts = .{ .lo = c.lo, .hi = c.lo + 2, .experts = 8, .ctx = 0, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_sum_run = c.run };
        const f = try Fixture.init(gpa, o);
        defer f.deinit();
        const in = try Input.of(f, c.rows);
        defer in.deinit();
        var want_caches: [][]f32 = undefined;
        const want = try tpChunked(gpa, o, in, &.{c.rows}, splitScatters(o, c.rows), &want_caches);
        defer _ = mlx.mlx_array_free(want);
        defer freeF32s(gpa, want_caches);
        o.out_piece = true;
        o.dense_keep = c.keep;
        var got_caches: [][]f32 = undefined;
        const got = try tpChunked(gpa, o, in, &.{c.rows}, splitScatters(o, c.rows), &got_caches);
        defer _ = mlx.mlx_array_free(got);
        defer freeF32s(gpa, got_caches);
        var label: [96]u8 = undefined;
        try std.testing.expect(try sameStream(gpa, try std.fmt.bufPrint(&label, "out piece, {d} rows from layer {d}, sum run {d}{s}", .{ c.rows, c.lo, c.run, if (c.keep) ", dense weights kept" else "" }), want, got));
        try expectSameF32s(want_caches, got_caches);
    }
}

test "dsv41 out piece: a piece that holds rank 0's last span alone, beside full pieces, keeps two ranks' stream and caches, in a whole chunk and in halves" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const S = dsv41.SPAN;
    // `halved`: the last chunk runs as two halves; `tpChunked` holds both ranks to that chunk's scatters.
    const Case = struct { ends: []const usize, hi: usize, run: usize, halves: bool, halved: bool };
    for ([_]Case{
        // A 3072-row chunk, then 12 spans and 122 rows at position 3072: rank 0 owns seven spans, and the last piece
        // of two holds its seventh alone. Too short for halves.
        .{ .ends = &.{ 3072, 3072 + 3194 }, .hi = 4, .run = 2, .halves = true, .halved = false },
        // Two halves of 15 spans, a span a piece: rank 0 owns eight of each, and each half's last piece is its eighth.
        .{ .ends = &.{30 * S}, .hi = 4, .run = 1, .halves = true, .halved = true },
        // Two halves of 21 spans, two spans a piece: rank 0 owns eleven, and each half's last piece is its eleventh.
        .{ .ends = &.{42 * S}, .hi = 4, .run = 2, .halves = true, .halved = true },
        // A 16384-row chunk whole: every piece is full.
        .{ .ends = &.{64 * S}, .hi = 3, .run = 2, .halves = false, .halved = false },
    }) |c| {
        var o: Opts = .{ .lo = 2, .hi = c.hi, .experts = 8, .ctx = 0, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_halves = c.halves, .seq_sum_run = c.run, .moe_rows = 8192 };
        const f = try Fixture.init(gpa, o);
        defer f.deinit();
        const total = c.ends[c.ends.len - 1];
        const last = total - if (c.ends.len > 1) c.ends[c.ends.len - 2] else 0;
        const in = try Input.of(f, total);
        defer in.deinit();
        // Only the last chunk runs split: half of an earlier one's rows falls under MLX's regular GEMM.
        const cut = if (c.halved) seq_split.halfCut(last, S).? else last;
        const scatters = splitScatters(o, cut) + if (c.halved) splitScatters(o, last - cut) else 0;
        var want_caches: [][]f32 = undefined;
        const want = try tpChunked(gpa, o, in, c.ends, scatters, &want_caches);
        defer _ = mlx.mlx_array_free(want);
        defer freeF32s(gpa, want_caches);
        o.out_piece = true;
        o.dense_keep = true;
        var got_caches: [][]f32 = undefined;
        const got = try tpChunked(gpa, o, in, c.ends, scatters, &got_caches);
        defer _ = mlx.mlx_array_free(got);
        defer freeF32s(gpa, got_caches);
        var label: [112]u8 = undefined;
        try std.testing.expect(try sameStream(gpa, try std.fmt.bufPrint(&label, "out piece and dense keep, {d} rows ending a {d}-row prompt, sum run {d}, halves {}", .{ last, total, c.run, c.halved }), want, got));
        try expectSameF32s(want_caches, got_caches);
    }
}

test "dsv41 dense keep: the encoder layers' weights dequantized at load give a wide chunk the stream and caches of weights dequantized a chunk" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    // Layers 2 and 3 are the encoder's; 1024 rows take every dense path: q_kv, wq_b, wo_a, wo_b and the shared expert.
    var o: Opts = .{ .lo = 2, .hi = 4, .experts = 8, .ctx = 0, .experts_fp4 = true };
    const plain = try Fixture.init(gpa, o);
    defer plain.deinit();
    o.dense_keep = true;
    const kept = try Fixture.init(gpa, o);
    defer kept.deinit();
    var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    for (2..4) |li| {
        const a = plain.layer(li);
        const b = kept.layer(li);
        try std.testing.expect(a.q_kv != null and b.q_kv != null and a.shared_gu != null and b.shared_gu != null);
        const pairs = [_][2]*const dsv41.Lin{ .{ &a.q_kv.?, &b.q_kv.? }, .{ &a.wq_b, &b.wq_b }, .{ &a.wo_a, &b.wo_a }, .{ &a.wo_b, &b.wo_b }, .{ &a.shared_gu.?, &b.shared_gu.? }, .{ &a.shared[2], &b.shared[2] } };
        for (pairs) |p| {
            try std.testing.expect(p[0].kept.ctx == null and p[1].kept.ctx != null);
            // The kept weight is the one `dense` hands back, and holds the words a fresh dequantization makes.
            const held = try p[1].dense(&sc, kept.m.act);
            try std.testing.expectEqual(p[1].kept.ctx, held.ctx);
            try std.testing.expect(try sameWords(try p[0].dense(&sc, plain.m.act), held));
        }
    }
    // A decoder layer keeps nothing.
    o.lo = 20;
    o.hi = 21;
    const dec = try Fixture.init(gpa, o);
    defer dec.deinit();
    try std.testing.expect(dec.layer(20).wq_b.kept.ctx == null);
    const in = try Input.of(plain, dsv41.DENSE_ROWS);
    defer in.deinit();
    const want = try in.step(gpa, plain.m);
    defer for (want) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const got = try in.step(gpa, kept.m);
    defer for (got) |a| {
        _ = mlx.mlx_array_free(a);
    };
    try std.testing.expect(try sameWords(want[0], got[0]));
    try std.testing.expect(try sameWords(want[1], got[1]));
    try expectSameCaches(plain.m, kept.m);
}

/// `o` loaded through `init` with `MLX_SERVE_DIAG` = `diag` (null: unset), its prompt paths the load's
/// (`Opts.load_paths`); the caller frees it.
fn loadWith(gpa: std.mem.Allocator, o: Opts, diag: ?[*:0]const u8) !*Fixture {
    const d = env.override(.MLX_SERVE_DIAG, diag);
    defer d.restore();
    var lo = o;
    lo.load_paths = true;
    return Fixture.init(gpa, lo);
}

/// A single Mac's plain load of `o` stepped over `rows` rows: the stream and mix a load under a `dsv41-solo-*` token
/// must give (`lifted`).
const SoloPlain = struct {
    fx: *Fixture,
    in: Input,
    want: [2]A,

    fn init(gpa: std.mem.Allocator, o: Opts, rows: usize) !SoloPlain {
        const fx = try loadWith(gpa, o, "dsv41-solo-off");
        errdefer fx.deinit();
        const in = try Input.of(fx, rows);
        errdefer in.deinit();
        return .{ .fx = fx, .in = in, .want = try in.step(gpa, fx.m) };
    }

    fn deinit(p: SoloPlain) void {
        for (p.want) |v| _ = mlx.mlx_array_free(v);
        p.in.deinit();
        p.fx.deinit();
    }

    /// `o` loaded under `diag` and stepped over the same rows: the plain load's stream, mix and caches word for word
    /// (the caller frees the load).
    fn lifted(p: SoloPlain, gpa: std.mem.Allocator, o: Opts, diag: ?[*:0]const u8) !*Fixture {
        const fx = try loadWith(gpa, o, diag);
        errdefer fx.deinit();
        const got = try p.in.step(gpa, fx.m);
        defer for (got) |v| {
            _ = mlx.mlx_array_free(v);
        };
        for (p.want, got) |w, v| try std.testing.expect(try sameWords(w, v));
        try expectSameCaches(p.fx.m, fx.m);
        return fx;
    }
};

/// Every `dsv41-solo-*` token.
const solo_tokens = "dsv41-solo-hc,dsv41-solo-combine,dsv41-solo-csort,dsv41-solo-fp4-gu,dsv41-solo-whole,dsv41-solo-woa4,dsv41-solo-dense-keep,dsv41-solo-pool,dsv41-solo-pool-cap";

test "dsv41 solo pair: a tensor rank's load takes the same prompt paths with every dsv41-solo token set" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const o: Opts = .{ .lo = 2, .hi = 3, .ctx = 0, .experts = 8, .experts_fp4 = true, .tp = .{ .rank = 0, .size = 2 } };
    const pair = try loadWith(gpa, o, null);
    defer pair.deinit();
    const tokens = try loadWith(gpa, o, solo_tokens ++ ",dsv41-solo-off");
    defer tokens.deinit();
    try std.testing.expect(!pair.m.solo_prompt and !tokens.m.solo_prompt and !pair.m.solo_wide and !tokens.m.solo_wide);
    try std.testing.expectEqual(pair.m.router16, tokens.m.router16);
    try std.testing.expectEqual(pair.m.woa_piece, tokens.m.woa_piece);
    try std.testing.expectEqual(pair.m.rope_pairs, tokens.m.rope_pairs);
    try std.testing.expectEqual(pair.m.comp_mem16, tokens.m.comp_mem16);
    try std.testing.expectEqual(pair.m.engram_run, tokens.m.engram_run);
    try std.testing.expectEqual(pair.m.tail_ahead, tokens.m.tail_ahead);
    try std.testing.expectEqual(pair.m.idx_row_pairs, tokens.m.idx_row_pairs);
    try std.testing.expectEqual(pair.m.hc_t, tokens.m.hc_t);
    try std.testing.expectEqual(pair.m.combine_epi, tokens.m.combine_epi);
    try std.testing.expectEqual(pair.m.moe_csort, tokens.m.moe_csort);
    try std.testing.expect(!pair.m.solo_fp4_gu and !tokens.m.solo_fp4_gu and !pair.m.solo_whole and !tokens.m.solo_whole);
    try std.testing.expectEqualDeep(pair.m.dense_t, tokens.m.dense_t);
    try std.testing.expect(pair.layer(2).wo_a.kept.ctx != null and tokens.layer(2).wo_a.kept.ctx != null);
}

test "dsv41 solo defaults: only the full release widths get the automatic prompt kernels" {
    const Mode = @import("../prompt/solo.zig").Mode;
    const whole = try releaseConfig();
    try std.testing.expectEqual(Mode.all, Mode.all.forWidths(&whole));
    try std.testing.expectEqual(Mode.off, Mode.off.forWidths(&whole));
    inline for (.{ "hidden_size", "num_attention_heads", "moe_intermediate_size" }) |field| {
        var sliced = whole;
        @field(sliced, field) /= 2;
        try std.testing.expectEqual(Mode.off, Mode.all.forWidths(&sliced));
        try std.testing.expectEqual(Mode.isolated, Mode.isolated.forWidths(&sliced));
    }
}

test "dsv41 solo cache: spare capacity can differ but the last live word and row count must match" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var sc = dsv41.Scope.init(std.testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const a: dsv41.Rows = .{ .buf = try sc.ints(&.{ 1, 2 }, &.{ 2, 1 }), .used = 2, .cap = 2, .width = 1, .dtype = .int32 };
    var b = a;
    b.buf = try sc.ints(&.{ 1, 2, 3 }, &.{ 3, 1 });
    b.cap = 3;
    try std.testing.expect(try sameCacheRows(a, b));
    b.used = 1;
    try std.testing.expect(!try sameCacheRows(a, b));
    b.used = 2;
    b.buf = try sc.ints(&.{ 1, 3, 2 }, &.{ 3, 1 });
    try std.testing.expect(!try sameCacheRows(a, b));
}

test "dsv41 solo defaults: the resident prompt takes the fast paths with the plain stream, mix and caches" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const o: Opts = .{ .lo = 2, .hi = 3, .ctx = 0, .experts = 8, .experts_fp4 = true };
    const plain = try SoloPlain.init(gpa, o, 2051);
    defer plain.deinit();
    const nax = @import("../../../sdk/blocks/moe/gather_qmm_nax.zig");
    const calls = nax.fringe_calls;
    const windows = dsv41.solo_window_calls;
    const ropes = dsv41.solo_rope_calls;
    const paired = dsv41.paired_gu_calls;
    const whole = dsv41.whole_calls;
    const piece = @import("../prompt/woa_piece.zig");
    const saved = piece.noted;
    defer piece.noted = saved;
    piece.noted = false;
    const fx = try plain.lifted(gpa, o, null);
    defer fx.deinit();
    try std.testing.expect(nax.fringe_calls > calls);
    try std.testing.expect(!plain.fx.m.attn_gather.?.direct_window and fx.m.attn_gather.?.direct_window);
    try std.testing.expect(dsv41.solo_window_calls > windows and dsv41.solo_rope_calls > ropes);
    try std.testing.expect(dsv41.paired_gu_calls > paired and dsv41.whole_calls > whole);
    try std.testing.expect(piece.noted and fx.m.woa_piece and !plain.fx.m.woa_piece);
    try std.testing.expect(fx.m.dense_t.get(.wq_b) == .wqb2 and plain.fx.m.dense_t.get(.wq_b) == null);
    try std.testing.expect(fx.m.router16 and !plain.fx.m.router16);
    try std.testing.expect(fx.m.compress_run and fx.m.rope_pairs and fx.m.resident_hc_fuse);
    try std.testing.expect(fx.m.eg_early and fx.m.engram_run and fx.m.tail_ahead and edec.ps().pair_line);
    try std.testing.expect(!fx.m.plan and !plain.fx.m.eg_early and !plain.fx.m.engram_run and !plain.fx.m.tail_ahead);
    try std.testing.expect(!plain.fx.m.compress_run and !plain.fx.m.rope_pairs and !plain.fx.m.resident_hc_fuse);
    try std.testing.expectEqual(device.tf32Matmul(), fx.m.comp_mem16);
    try std.testing.expect(fx.m.hc_t == .g and plain.fx.m.hc_t == .off);
    try std.testing.expect(fx.m.moe_csort and fx.m.combine_epi and fx.m.solo_whole and fx.m.solo_fp4_gu);
    try std.testing.expect(!plain.fx.m.moe_csort and !plain.fx.m.combine_epi and !plain.fx.m.solo_whole and !plain.fx.m.solo_fp4_gu);
    try std.testing.expect(fx.m.dense_t.get(.wo_a) == .woa4 and plain.fx.m.dense_t.get(.wo_a) == null);
    try std.testing.expectEqual(@import("../prompt/solo.zig").hasRoom(), fx.layer(2).wo_a.kept.ctx != null);
}

test "dsv41 solo index: two chunks use block picks and the paired int8 scorer with plain words" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const o: Opts = .{ .lo = 2, .hi = 3, .ctx = 0, .experts = 8, .experts_fp4 = true, .fused = true };
    const plain = try loadWith(gpa, o, "dsv41-solo-off");
    defer plain.deinit();
    const fx = try loadWith(gpa, o, null);
    defer fx.deinit();
    try std.testing.expect(fx.m.tp == null and !fx.m.idx_split and fx.m.idx_row_pairs and fx.m.idx_direct_kernel != null);
    try std.testing.expect(plain.m.idx_nax_wide_i8_kernel == null);
    const csplit = @import("../prompt/comp_split.zig");
    const saved = csplit.engaged;
    defer csplit.engaged = saved;
    csplit.engaged = false;
    const gather = fx.m.attn_gather;
    const plain_gather = plain.m.attn_gather;
    defer fx.m.attn_gather = gather;
    defer plain.m.attn_gather = plain_gather;
    for ([_]usize{ 0, 2048 }) |pos| {
        // Force the f16 fallback on the second chunk so it reads the shared cast.
        if (pos != 0) {
            plain.m.attn_gather = null;
            fx.m.attn_gather = null;
        }
        const casts = dsv41.solo_cast_calls;
        const in = try Input.of(plain, if (pos == 0) 2048 else 2051);
        defer in.deinit();
        const want = try dsv41.workerStep(plain.m, gpa, in.x, in.pre, pos, false, false);
        defer for (want) |v| {
            _ = mlx.mlx_array_free(v);
        };
        // Exercise the coded launch even on a seed whose previous tally would decline it.
        if (pos != 0) {
            const share = &fx.state().layers[2].idx8;
            try std.testing.expect(share.end == pos and share.n_qe != 0 and share.ke.ctx != null);
            share.chunk = pos;
            share.use8 = true;
        }
        const picks = dsv41.solo_block_calls;
        const coded = dsv41.solo_coded_calls;
        const got = try dsv41.workerStep(fx.m, gpa, in.x, in.pre, pos, false, false);
        defer for (got) |v| {
            _ = mlx.mlx_array_free(v);
        };
        if (pos == 0) try std.testing.expectEqual(fx.m.comp_mem16, csplit.engaged);
        if (pos != 0) try std.testing.expect(dsv41.solo_cast_calls > casts);
        try std.testing.expect(dsv41.solo_block_calls > picks);
        try std.testing.expectEqual(pos != 0, dsv41.solo_coded_calls > coded);
        for (want, got) |w, v| try std.testing.expect(try sameWords(w, v));
        try expectSameCaches(plain.m, fx.m);
    }
}

fn soloJoined(gpa: std.mem.Allocator, rows: usize) !void {
    const o: Opts = .{ .lo = 2, .hi = 3, .ctx = 0, .experts = 8, .experts_fp4 = true, .fused = true };
    const plain = try loadWith(gpa, o, "dsv41-solo-off");
    defer plain.deinit();
    const in = try Input.of(plain, rows);
    defer in.deinit();
    const want = try in.steps(gpa, plain.m, &.{ rows / 2, rows });
    defer for (want) |v| {
        _ = mlx.mlx_array_free(v);
    };
    const fx = try loadWith(gpa, o, null);
    defer fx.deinit();
    const got = try in.step(gpa, fx.m);
    defer for (got) |v| {
        _ = mlx.mlx_array_free(v);
    };
    for (want, got) |w, v| try std.testing.expect(try sameWords(w, v));
    const a = try cachesOf(gpa, plain.state().layers, none);
    defer freeF32s(gpa, a);
    const b = try cachesOf(gpa, fx.state().layers, none);
    defer freeF32s(gpa, b);
    try expectSameF32s(a, b);
}

test "dsv41 solo lead: an 8192-row warm step keeps both cold halves' words" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    try soloJoined(std.testing.allocator, 8192);
}

test "dsv41 solo wide: one 16384-row expert call preserves two 8192-row streams, mixes and caches" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable() or !@import("../prompt/solo.zig").hasRoom()) return error.SkipZigTest;
    const calls = dsv41.solo_wide_calls;
    try soloJoined(std.testing.allocator, 16384);
    try std.testing.expectEqual(calls + 1, dsv41.solo_wide_calls);
}

test "dsv41 solo hc: dsv41-solo-hc gives a single Mac's load the HC tiles, with dsv41-hc-mix-g the simdgroup mixes; its prompt layer's stream, mix and caches word for word" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const tiles = @import("../prompt/hc_tiles.zig");
    const o: Opts = .{ .lo = 2, .hi = 3, .ctx = 0, .experts = 8, .experts_fp4 = true };
    const plain = try SoloPlain.init(gpa, o, 2051);
    defer plain.deinit();
    try std.testing.expectEqual(tiles.Plan.off, plain.fx.m.hc_t);
    const saved = tiles.engaged;
    defer tiles.engaged = saved;
    for ([_][*:0]const u8{ "dsv41-solo-hc", "dsv41-solo-hc,dsv41-hc-mix-g" }, [_]tiles.Plan{ .r8, .g }) |diag, plan| {
        tiles.engaged = .initFill(.{});
        const fx = try plain.lifted(gpa, o, diag);
        defer fx.deinit();
        try std.testing.expectEqual(plan, fx.m.hc_t);
        const stages = tiles.engaged.get(plan);
        try std.testing.expect(stages.mix and stages.norm);
    }
}

test "dsv41 solo combine: dsv41-solo-combine gives a single Mac's prompt MoE the combine in its shared down GEMM at K 2304; its prompt layer's stream, mix and caches word for word" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const o: Opts = .{ .lo = 2, .hi = 3, .ctx = 0, .experts = 8, .experts_fp4 = true };
    const plain = try SoloPlain.init(gpa, o, 2051);
    defer plain.deinit();
    try std.testing.expect(!plain.fx.m.combine_epi and plain.fx.m.cfg.moe_intermediate_size == 2304);
    const calls = dsv41.combine_epi_calls;
    const fx = try plain.lifted(gpa, o, "dsv41-solo-combine");
    defer fx.deinit();
    try std.testing.expect(fx.m.combine_epi and dsv41.combine_epi_calls > calls);
}

test "dsv41 solo csort: dsv41-solo-csort gives a single Mac's prompt MoE the counting sort; its prompt layer's stream, mix and caches word for word" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const o: Opts = .{ .lo = 2, .hi = 3, .ctx = 0, .experts = 8, .experts_fp4 = true };
    const plain = try SoloPlain.init(gpa, o, 2051);
    defer plain.deinit();
    try std.testing.expect(!plain.fx.m.moe_csort);
    const calls = dsv41.csort_calls;
    const fx = try plain.lifted(gpa, o, "dsv41-solo-csort");
    defer fx.deinit();
    try std.testing.expect(fx.m.moe_csort and dsv41.csort_calls > calls);
}

test "dsv41 solo fp4 gu: dsv41-solo-fp4-gu gives a single Mac's mxfp4 gate/up bank the paired kernel and its f32 epilogue; its prompt layer's stream, mix and caches word for word" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !@import("../../../sdk/blocks/linear/verify_qmm_nax.zig").verifyQmmNaxAvailable()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const o: Opts = .{ .lo = 2, .hi = 3, .ctx = 0, .experts = 8, .experts_fp4 = true };
    // The plain load's bank takes the split gathers and moe_act.
    const calls = dsv41.paired_gu_calls;
    const plain = try SoloPlain.init(gpa, o, 2051);
    defer plain.deinit();
    try std.testing.expectEqual(calls, dsv41.paired_gu_calls);
    const fx = try plain.lifted(gpa, o, "dsv41-solo-fp4-gu");
    defer fx.deinit();
    try std.testing.expect(fx.m.solo_fp4_gu and dsv41.paired_gu_calls > calls);
}

test "dsv41 solo whole: dsv41-solo-whole runs a single Mac's mapped gathers whole, an affine bank's paired kernel and with dsv41-solo-fp4-gu an mxfp4 one's; each prompt layer's stream, mix and caches word for word" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !@import("../../../sdk/blocks/linear/verify_qmm_nax.zig").verifyQmmNaxAvailable()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    for ([_]bool{ false, true }, [_][*:0]const u8{ "dsv41-solo-whole", "dsv41-solo-fp4-gu,dsv41-solo-whole" }) |fp4, diag| {
        const o: Opts = .{ .lo = 2, .hi = 3, .ctx = 0, .experts = 8, .experts_fp4 = fp4 };
        const calls = dsv41.whole_calls;
        const plain = try SoloPlain.init(gpa, o, 2051);
        defer plain.deinit();
        try std.testing.expectEqual(calls, dsv41.whole_calls);
        const fx = try plain.lifted(gpa, o, diag);
        defer fx.deinit();
        try std.testing.expect(fx.m.solo_whole and dsv41.whole_calls > calls);
    }
}

test "dsv41 solo memfed: moe-nax-memfed, alone and with moe-nax-fringe, keeps a single Mac's prompt layer stream, mix and caches word for word; its planted control moves the stream" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !@import("../../../sdk/blocks/linear/verify_qmm_nax.zig").verifyQmmNaxAvailable()) return error.SkipZigTest;
    const nax = @import("../../../sdk/blocks/moe/gather_qmm_nax.zig");
    const gpa = std.testing.allocator;
    // Past 96 pairs an expert: the down gather (K 2304) and the split gate/up take the memory-fed seg plan.
    const o: Opts = .{ .lo = 2, .hi = 3, .ctx = 0, .experts = 8, .experts_fp4 = true };
    const plain = try SoloPlain.init(gpa, o, 2051);
    defer plain.deinit();
    defer {
        nax.calls = null;
        nax.dropKernels();
    }
    try std.testing.expectEqualDeep(nax.memfed_plan, blk: {
        const d = env.override(.MLX_SERVE_DIAG, "moe-nax-memfed");
        defer d.restore();
        break :blk nax.plan(2051 * 6, 8, 2304, 5120, false);
    });
    // The switches are read where the kernels are built: each arm builds its own. The planted control runs on the
    // canaries the memory-fed arms passed.
    for ([_][*:0]const u8{ "dsv41-solo-off,moe-nax-memfed", "dsv41-solo-off,moe-nax-memfed,moe-nax-fringe", "dsv41-solo-off,moe-nax-memfed" }, [_]?nax.Calls{ null, null, .memfed_swapped }) |diag, plant| {
        const d = env.override(.MLX_SERVE_DIAG, diag);
        defer d.restore();
        nax.calls = plant;
        nax.dropKernels();
        if (plant == null) {
            (try plain.lifted(gpa, o, diag)).deinit();
            continue;
        }
        const fx = try loadWith(gpa, o, diag);
        defer fx.deinit();
        const got = try plain.in.step(gpa, fx.m);
        defer for (got) |v| {
            _ = mlx.mlx_array_free(v);
        };
        try std.testing.expect(!try sameWords(plain.want[0], got[0]));
    }
}

test "dsv41 solo woa4: dsv41-solo-woa4 gives a single Mac's wo_a (8 groups) the column bands and leaves wq_b; its prompt layer's stream, mix and caches word for word" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const o: Opts = .{ .lo = 2, .hi = 3, .ctx = 0, .experts = 8, .experts_fp4 = true };
    const plain = try SoloPlain.init(gpa, o, 2051);
    defer plain.deinit();
    try std.testing.expect(plain.fx.m.dense_t.get(.wo_a) == null and plain.fx.m.cfg.dsv4_o_groups == 8);
    const saved = ggemm.engaged;
    defer ggemm.engaged = saved;
    ggemm.engaged = .empty;
    const fx = try plain.lifted(gpa, o, "dsv41-solo-woa4");
    defer fx.deinit();
    try std.testing.expect(fx.m.dense_t.get(.wo_a) == .woa4 and fx.m.dense_t.get(.wq_b) == null);
    try std.testing.expect(ggemm.engaged.contains(.woa4) and !ggemm.engaged.contains(.wqb2));
}

test "dsv41 solo dense keep: dsv41-solo-dense-keep keeps a single Mac's encoder weights dense from the load; its prompt layer's stream, mix and caches word for word" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    if (!@import("../prompt/solo.zig").hasRoom()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const o: Opts = .{ .lo = 2, .hi = 3, .ctx = 0, .experts = 8, .experts_fp4 = true };
    const plain = try SoloPlain.init(gpa, o, 2051);
    defer plain.deinit();
    try std.testing.expect(plain.fx.layer(2).wo_a.kept.ctx == null);
    const fx = try plain.lifted(gpa, o, "dsv41-solo-dense-keep");
    defer fx.deinit();
    // Each linear a wide chunk runs dense is kept, and is the weight `dense` hands the chunk.
    var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    const ly = fx.layer(2);
    for ([_]*const dsv41.Lin{ &ly.q_kv.?, &ly.wq_b, &ly.wo_a, &ly.wo_b, &ly.shared_gu.?, &ly.shared[2] }) |l| {
        try std.testing.expect(l.kept.ctx != null);
        try std.testing.expectEqual(l.kept.ctx, (try l.dense(&sc, fx.m.act)).ctx);
    }
}

test "dsv41 solo pool cap: dsv41-solo-pool-cap raises a single Mac's MLX pool cap to the pair's 16 GiB for its load and puts it back; its prompt layer's stream, mix and caches word for word" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    if (!@import("../prompt/solo.zig").hasRoom()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const pair_pool = @import("../../../mlx/state.zig").pair_pool_bytes;
    const limit = env.override(.MLX_SERVE_CACHE_LIMIT, null);
    defer limit.restore();
    // The process default under the pair's cap: min(8 GB, RAM / 16) on a Mac of 128 GB or more.
    const default_cap: u64 = 8 << 30;
    var was: usize = 0;
    _ = mlx.mlx_set_cache_limit(&was, @intCast(default_cap));
    defer _ = mlx.mlx_set_cache_limit(&was, was);
    const o: Opts = .{ .lo = 2, .hi = 3, .ctx = 0, .experts = 8, .experts_fp4 = true };
    const plain = try SoloPlain.init(gpa, o, 2051);
    defer plain.deinit();
    try std.testing.expectEqual(@as(?u64, null), plain.fx.m.pool_cap_was);
    var live: usize = 0;
    {
        const fx = try plain.lifted(gpa, o, "dsv41-solo-pool-cap");
        defer fx.deinit();
        try std.testing.expectEqual(@as(?u64, default_cap), fx.m.pool_cap_was);
        _ = mlx.mlx_set_cache_limit(&live, @intCast(pair_pool));
        try std.testing.expectEqual(pair_pool, @as(u64, live));
    }
    // Its unload put the cap back.
    _ = mlx.mlx_set_cache_limit(&live, @intCast(default_cap));
    try std.testing.expectEqual(default_cap, @as(u64, live));
}

fn freeF32s(gpa: std.mem.Allocator, xs: [][]f32) void {
    for (xs) |x| gpa.free(x);
    gpa.free(xs);
}

fn expectSameF32s(a: []const []f32, b: []const []f32) !void {
    try std.testing.expectEqual(a.len, b.len);
    for (a, b) |x, y| try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(x), std.mem.sliceAsBytes(y));
}

test "dsv41 seq split: gather of the rank slices restores every summed row" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    Group.join(2);
    defer Group.leave();
    var sc = dsv41.Scope.init(std.testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const x = try sc.reshape(try sc.astype(try sc.arange(0, 12), .bfloat16), &.{ 6, 2 });
    const y = try sc.add(x, try sc.astype(try sc.i(32), .bfloat16));
    var got: A = none;
    for (0..3) |_| for ([_]A{ x, y }, 0..) |part, rank| {
        Group.begin(rank);
        const mine = try sc.keep(try Group.scatter(part));
        try std.testing.expectEqualSlices(c_int, &.{ 3, 2 }, mlx.getShape(mine));
        got = try sc.keep(try Group.gather(mine));
    };
    try Group.expectSettled();
    try expectSameArray(try sc.add(x, y), got);
}

/// Tensor ranks in one process: a collective meets the other ranks' parts from their latest run of the same program,
/// and each pass reruns every rank's whole program until no part changes (a part depends only on those before it, so a
/// pass fixes at least one more). A part not yet shaped as the caller's stands as zeros. Sums add in rank order, as
/// every rank sums, so the ranks agree to the bit.
pub const Group = struct {
    pub const max = 4;
    pub const Kind = enum { sum, gather, scatter };
    pub const Call = struct { kind: Kind, shape: [8]c_int = @splat(0), ndim: usize, dtype: mlx.mlx_dtype };
    var rank: usize = 0;
    var size: usize = max;
    var parts: [max]std.ArrayList(A) = @splat(.empty);
    var prev: [max]std.ArrayList(A) = @splat(.empty);
    var calls: [max]std.ArrayList(Call) = @splat(.empty);

    pub fn join(n: usize) void {
        size = n;
        dsv41.clusterHooks().tp_sum = &sum;
        dsv41.clusterHooks().tp_scatter = &scatter;
        dsv41.clusterHooks().tp_gather = &gather;
    }

    pub fn leave() void {
        dsv41.clusterHooks().tp_sum = null;
        dsv41.clusterHooks().tp_scatter = null;
        dsv41.clusterHooks().tp_gather = null;
        for (&parts, &prev, &calls) |*a, *b, *c| {
            clear(a);
            clear(b);
            a.deinit(std.testing.allocator);
            b.deinit(std.testing.allocator);
            c.deinit(std.testing.allocator);
            a.* = .empty;
            b.* = .empty;
            c.* = .empty;
        }
    }

    /// The collectives rank `r` issued since its last `begin`, in order.
    pub fn issued(r: usize) []const Call {
        return calls[r].items;
    }

    /// Rank `r` starts its program again.
    pub fn begin(r: usize) void {
        rank = r;
        clear(&prev[r]);
        std.mem.swap(std.ArrayList(A), &prev[r], &parts[r]);
        calls[r].clearRetainingCapacity();
        wait_us = 0;
        meet_us = 0;
    }

    fn clear(l: *std.ArrayList(A)) void {
        for (l.items) |a| _ = mlx.mlx_array_free(a);
        l.clearRetainingCapacity();
    }

    /// Microseconds the hooks spent since `begin`: waiting for a part (`wait_us`, the GPU work before it), and meeting
    /// it with the other ranks' (`meet_us`: what stands in for the wire here).
    pub var wait_us: i64 = 0;
    pub var meet_us: i64 = 0;
    var t_kept: i64 = 0;

    fn met(o: A) !A {
        try mlx.check(mlx.mlx_array_eval(o));
        meet_us += nowUs() - t_kept;
        return o;
    }

    fn keep(x: A, kind: Kind) !usize {
        const t0 = nowUs();
        try mlx.check(mlx.mlx_array_eval(x));
        t_kept = nowUs();
        wait_us += t_kept - t0;
        var kept = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(&kept, x);
        try parts[rank].append(std.testing.allocator, kept);
        const sh = mlx.getShape(x);
        var c: Call = .{ .kind = kind, .ndim = sh.len, .dtype = mlx.mlx_array_dtype(x) };
        @memcpy(c.shape[0..sh.len], sh);
        try calls[rank].append(std.testing.allocator, c);
        return parts[rank].items.len - 1;
    }

    fn partOf(r: usize, k: usize, like: A) ?A {
        if (r == rank) return like;
        if (k >= parts[r].items.len) return null;
        const p = parts[r].items[k];
        if (mlx.mlx_array_dtype(p) != mlx.mlx_array_dtype(like) or !std.mem.eql(c_int, mlx.getShape(p), mlx.getShape(like))) return null;
        return p;
    }

    fn sum(x: A) anyerror!A {
        return met(try reduce(x, .sum));
    }

    fn scatter(x: A) anyerror!A {
        const cpu = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(cpu);
        var sc = dsv41.Scope.init(std.testing.allocator, cpu);
        defer sc.deinit();
        const all = try sc.keep(try reduce(x, .scatter));
        const rows: usize = @intCast(mlx.getShape(x)[0]);
        const width = @divExact(rows, size);
        return met(sc.out(try sc.slice(all, 0, rank * width, (rank + 1) * width)));
    }

    fn reduce(x: A, kind: Kind) !A {
        const k = try keep(x, kind);
        var acc: A = none;
        for (0..size) |r| {
            const p = partOf(r, k, x) orelse continue;
            if (acc.ctx == null) {
                acc = mlx.mlx_array_new();
                _ = mlx.mlx_array_set(&acc, p);
                continue;
            }
            var next = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_add(&next, acc, p, mlx.gpuStream()));
            _ = mlx.mlx_array_free(acc);
            acc = next;
        }
        return acc;
    }

    pub fn gather(x: A) anyerror!A {
        const k = try keep(x, .gather);
        var xs: [max]A = undefined;
        var zeros: [max]A = @splat(none);
        defer for (zeros) |z| if (z.ctx != null) {
            _ = mlx.mlx_array_free(z);
        };
        for (xs[0..size], zeros[0..size], 0..) |*o, *z, r| o.* = partOf(r, k, x) orelse blk: {
            const sh = mlx.getShape(x);
            z.* = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_zeros(z, sh.ptr, sh.len, mlx.mlx_array_dtype(x), mlx.gpuStream()));
            break :blk z.*;
        };
        const vec = mlx.mlx_vector_array_new_data(&xs, size);
        defer _ = mlx.mlx_vector_array_free(vec);
        var o = mlx.mlx_array_new();
        const cpu = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(cpu);
        try mlx.check(mlx.mlx_concatenate_axis(&o, vec, 0, cpu));
        return met(o);
    }

    /// Whether no rank's part moved in the last pass.
    pub fn settled() !bool {
        for (0..size) |r| {
            if (parts[r].items.len != prev[r].items.len) return false;
            for (parts[r].items, prev[r].items) |a, b| {
                if (!try sameWords(a, b)) return false;
            }
        }
        return true;
    }

    /// The group settled, and every rank issued the same collectives (kind, shape and dtype) in the same order.
    pub fn expectSettled() !void {
        try std.testing.expect(try settled());
        for (1..size) |r| try std.testing.expectEqualDeep(calls[0].items, calls[r].items);
    }
};

/// What rank 0 hands the other ranks in order (its `tp_step` and `tp_pipe` hooks), for them to replay, and the state
/// they last stepped as distributed.zig keeps it (`TpLive`).
const Ops = struct {
    const Step = struct { ids: []u32, p0: usize, snap: bool, want: dsv41.Want, replay: bool, verify: bool, gen: u64, next_rows: ?usize };
    const Arm = struct { gen: u64, wire: ?abl.Wire };
    const Op = union(enum) { step: Step, pipe, arm: Arm };
    var list: std.ArrayList(Op) = .empty;
    var live: ?struct { gen: u64, n: usize } = null;

    fn step(ids: []const u32, p0: usize, snap: bool, want: dsv41.Want, replay: bool, verify: bool, gen: u64, vision: bool, images: ?A, next_rows: ?usize) anyerror!void {
        if (vision or images != null) return error.TestUnexpectedResult;
        const own = try std.testing.allocator.dupe(u32, ids);
        errdefer std.testing.allocator.free(own);
        try list.append(std.testing.allocator, .{ .step = .{ .ids = own, .p0 = p0, .snap = snap, .want = want, .replay = replay, .verify = verify, .gen = gen, .next_rows = next_rows } });
        live = if (verify) null else .{ .gen = gen, .n = p0 + ids.len };
    }

    fn pipe(gen: u64, n: usize) anyerror!bool {
        const l = live orelse return false;
        if (l.gen != gen or l.n != n) return false;
        try list.append(std.testing.allocator, .pipe);
        live = .{ .gen = gen, .n = n + 1 };
        return true;
    }

    /// Its own handles on the wire's tables (`tpArm` frees its own); any message but a step clears the pipe, as `sendMsg` does.
    fn arm(gen: u64, w: ?*const abl.Wire) anyerror!void {
        var own: ?abl.Wire = null;
        if (w) |x| {
            var r = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&r, x.r));
            var q = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&q, x.q));
            own = x.*;
            own.?.r = r;
            own.?.q = q;
        }
        errdefer if (own) |o| {
            for ([_]mlx.mlx_array{ o.r, o.q }) |a| _ = mlx.mlx_array_free(a);
        };
        try list.append(std.testing.allocator, .{ .arm = .{ .gen = gen, .wire = own } });
        live = null;
    }

    fn count(tag: std.meta.Tag(Op)) usize {
        var c: usize = 0;
        for (list.items) |op| c += @intFromBool(op == tag);
        return c;
    }

    fn reset() void {
        for (list.items) |op| switch (op) {
            .step => |st| std.testing.allocator.free(st.ids),
            .arm => |a| if (a.wire) |w| {
                for ([_]mlx.mlx_array{ w.r, w.q }) |x| _ = mlx.mlx_array_free(x);
            },
            .pipe => {},
        };
        list.clearRetainingCapacity();
        live = null;
    }

    fn deinit() void {
        reset();
        list.deinit(std.testing.allocator);
        list = .empty;
    }
};

fn argmaxOf(logits: A) !A {
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_argmax_axis(&o, logits, -1, false, mlx.gpuStream()));
    return o;
}

fn readToken(t: A) !u32 {
    try mlx.check(mlx.mlx_array_eval(t));
    return (mlx.mlx_array_data_uint32(t) orelse return error.NoData)[0];
}

fn asyncEval(xs: []const A) !void {
    const vec = mlx.mlx_vector_array_new_data(xs.ptr, xs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_async_eval(vec));
}

/// Rank 0 as the engine's pipelined greedy decode drives it (`generate/step.zig` `next`): each step's forward is built
/// on the still-lazy argmax of the last logits before the token before it is read, so a stop (`eos`, the last of `max`
/// tokens) leaves the forwards already built. `snap_after`: a snapshot armed that many tokens past the prompt.
fn leadDecode(m: *dsv41.Dsv41Model, prompt: []const u32, max: usize, eos: ?u32, snap_after: ?usize, dir: ?A, out: *std.ArrayList(u32)) !void {
    const gpa = std.testing.allocator;
    try dsv41.reset(m, gpa);
    if (dir) |d| try abl.stateArm(&m.dec_state.?, ablationSpec(d), m.cfg.hidden_size, m.s);
    m.dec_state.?.snap_at = if (snap_after) |k| prompt.len + k else null;
    const first = try dsv41.extendResumable(m, gpa, prompt, null);
    defer _ = mlx.mlx_array_free(first);
    const t1 = try argmaxOf(first);
    defer _ = mlx.mlx_array_free(t1);
    var logits = try dsv41.extendResumableGpu(m, gpa, t1);
    var pending: A = none;
    defer {
        _ = mlx.mlx_array_free(logits);
        if (pending.ctx != null) _ = mlx.mlx_array_free(pending);
    }
    try asyncEval(&.{ t1, logits });
    var next = try readToken(t1);
    while (out.items.len + 1 < max) {
        const t = try argmaxOf(logits);
        const nl = dsv41.extendResumableGpu(m, gpa, t) catch |e| {
            _ = mlx.mlx_array_free(t);
            return e;
        };
        _ = mlx.mlx_array_free(logits);
        logits = nl;
        try asyncEval(&.{ t, logits });
        if (pending.ctx != null) {
            next = try readToken(pending);
            _ = mlx.mlx_array_free(pending);
        }
        pending = t;
        if (eos != null and next == eos.?) return;
        try out.append(gpa, next);
    }
    if (pending.ctx != null) next = try readToken(pending);
    if (eos == null or next != eos.?) try out.append(gpa, next);
}

/// A worker replaying what rank 0 handed it, from a fresh state.
fn followDecode(m: *dsv41.Dsv41Model) !void {
    const gpa = std.testing.allocator;
    if (m.dec_state) |*st| st.deinit();
    m.dec_state = null;
    var parked: dsv41.Parked = .init(gpa);
    defer dsv41.dropParked(&parked);
    for (Ops.list.items) |op| switch (op) {
        .step => |s| try dsv41.tpWorkerStep(m, gpa, &parked, s.gen, s.ids, s.p0, s.snap, s.want, s.replay, s.verify, false, null, s.next_rows),
        .pipe => try dsv41.tpWorkerPipe(m, gpa),
        .arm => |a| try dsv41.tpWorkerArm(m, a.gen, if (a.wire) |*w| w else null),
    };
}

const Decoded = struct {
    tokens: []u32,
    /// Where every rank's state ends.
    n: usize,
    /// Rank 0's steps with their header, those it piped, and its ablation arms.
    steps: usize,
    pipes: usize,
    arms: usize,
    /// Rank 0's caches at the end.
    caches: [][]f32,

    fn deinit(d: Decoded, gpa: std.mem.Allocator) void {
        gpa.free(d.tokens);
        freeF32s(gpa, d.caches);
    }
};

/// `ranks` (rank 0 first) decoding `prompt` as one tensor group, rank 0 piping its steps when `pipes` lets it, its state
/// under `dir`'s ablation when there is one; every rank meets every collective in the same order and shape, and ends
/// where rank 0 does with its caches.
fn decodeGroup(ranks: []const *Fixture, prompt: []const u32, max: usize, eos: ?u32, snap_after: ?usize, pipes: bool, dir: ?A) !Decoded {
    const gpa = std.testing.allocator;
    dsv41.clusterHooks().tp_step = &Ops.step;
    dsv41.clusterHooks().tp_pipe = if (pipes) &Ops.pipe else null;
    dsv41.clusterHooks().tp_arm = &Ops.arm;
    Group.join(ranks.len);
    defer {
        dsv41.clusterHooks().tp_step = null;
        dsv41.clusterHooks().tp_pipe = null;
        dsv41.clusterHooks().tp_arm = null;
        Group.leave();
        Ops.deinit();
    }
    var tokens: std.ArrayList(u32) = .empty;
    defer tokens.deinit(gpa);
    var pass: usize = 0;
    while (true) : (pass += 1) {
        if (pass == 300) return error.TestNoFixedPoint;
        for (ranks, 0..) |r, i| {
            Group.begin(i);
            if (i == 0) {
                Ops.reset();
                tokens.clearRetainingCapacity();
                try leadDecode(r.m, prompt, max, eos, snap_after, dir, &tokens);
            } else try followDecode(r.m);
        }
        if (pass > 0 and try Group.settled()) break;
    }
    try Group.expectSettled();
    const lead = ranks[0].m;
    for (ranks[1..]) |r| {
        try std.testing.expectEqual(lead.dec_state.?.n, r.m.dec_state.?.n);
        try expectSameCaches(lead, r.m);
    }
    const caches = try cachesOf(gpa, lead.dec_state.?.layers, none);
    errdefer freeF32s(gpa, caches);
    return .{ .tokens = try gpa.dupe(u32, tokens.items), .n = lead.dec_state.?.n, .steps = Ops.count(.step), .pipes = Ops.count(.pipe), .arms = Ops.count(.arm), .caches = caches };
}

test "dist N-rank: four ranks decode with the token on the GPU as with its id in a header each step, bit for bit, and end where rank 0 stops" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var ranks: [4]*Fixture = undefined;
    var made: usize = 0;
    defer for (ranks[0..made]) |r| r.deinit();
    for (&ranks, 0..) |*r, i| {
        r.* = try Fixture.initWhole(gpa, .{ .rank = @intCast(i), .size = 4 });
        made += 1;
    }
    const prompt = [_]u32{ 11, 400, 7, 901, 55 };
    const max = 6;
    const ref = try decodeGroup(&ranks, &prompt, max, null, null, false, null);
    defer ref.deinit(gpa);
    try std.testing.expectEqual(@as(usize, max), ref.tokens.len);
    try std.testing.expectEqual(@as(usize, 0), ref.pipes);
    // The last of `max` tokens: every decode step after the prompt's goes by bell alone.
    const piped = try decodeGroup(&ranks, &prompt, max, null, null, true, null);
    defer piped.deinit(gpa);
    try std.testing.expectEqualSlices(u32, ref.tokens, piped.tokens);
    try std.testing.expectEqual(ref.n, piped.n);
    try std.testing.expectEqual(@as(usize, 1), piped.steps);
    try std.testing.expectEqual(ref.steps - 1, piped.pipes);
    try expectSameF32s(ref.caches, piped.caches);
    // An EOS mid-stream (the first id not seen before it); piped, a snapshot armed mid-stream sends its step's header.
    const k = for (ref.tokens[1..], 1..) |t, i| {
        if (std.mem.indexOfScalar(u32, ref.tokens[0..i], t) == null) break i;
    } else return error.TestUnexpectedResult;
    const ref_eos = try decodeGroup(&ranks, &prompt, k + 4, ref.tokens[k], null, false, null);
    defer ref_eos.deinit(gpa);
    try std.testing.expectEqualSlices(u32, ref.tokens[0..k], ref_eos.tokens);
    const piped_eos = try decodeGroup(&ranks, &prompt, k + 4, ref.tokens[k], 2, true, null);
    defer piped_eos.deinit(gpa);
    try std.testing.expectEqualSlices(u32, ref_eos.tokens, piped_eos.tokens);
    try std.testing.expectEqual(ref_eos.n, piped_eos.n);
    try std.testing.expectEqual(@as(usize, 2), piped_eos.steps);
    try std.testing.expectEqual(ref_eos.steps - 2, piped_eos.pipes);
    try expectSameF32s(ref_eos.caches, piped_eos.caches);
}

test "dsv41 prefill ubench: one tensor rank's 8192-row chunk with its decoder replay and encoder-only (DSV41_DEC_UBENCH)" {
    if (!decode.ubenchOn() or !mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const dec = 4;
    const fx = try Fixture.initCedRank(gpa, dec);
    defer fx.deinit();
    const m = fx.m;
    const L = 8192;
    const ids = try gpa.alloc(u32, 2 * L);
    defer gpa.free(ids);
    for (ids, 0..) |*t, k| t.* = @intCast((k * 7919 + 13) % m.vocab);
    // Each run a fresh state: its first chunk encoder-only off the clock, the buffer cache released after each chunk as
    // the engine does, then the second chunk timed with the replay or without, the arms in turn; the first run warms.
    const reps = 15;
    var ms: [2][reps]f64 = undefined;
    for (0..reps + 1) |rep| for (0..2) |k| {
        const arm = (rep + k) % 2;
        var st = try dsv41.initState(m, gpa);
        defer st.deinit();
        _ = try dsv41.extend(m, gpa, &st, ids[0..L], .encode);
        _ = mlx.mlx_synchronize(mlx.gpuStream());
        _ = mlx.mlx_clear_cache();
        const t0 = nowUs();
        const out = try dsv41.extend(m, gpa, &st, ids[L..], if (arm == 0) .last else .encode);
        if (out.ctx != null) {
            defer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_array_eval(out));
        }
        _ = mlx.mlx_synchronize(mlx.gpuStream());
        if (rep > 0) ms[arm][rep - 1] = @as(f64, @floatFromInt(nowUs() - t0)) / 1e3;
        _ = mlx.mlx_clear_cache();
        try std.testing.expectEqual(arm == 1, st.decoder_stale);
    };
    // A run's two arms ran back to back: the median of their differences.
    var diff: [reps]f64 = undefined;
    for (&diff, ms[0], ms[1]) |*o, a, b| o.* = a - b;
    std.mem.sort(f64, &diff, {}, std.sort.asc(f64));
    for (&ms, [_][]const u8{ "with the replay", "encoder-only" }) |*arm, name| {
        std.mem.sort(f64, arm, {}, std.sort.asc(f64));
        std.debug.print("[prefill-ubench] {s}: median {d:.1} ms (min {d:.1}, max {d:.1}) of {d}\n", .{ name, arm[reps / 2], arm[0], arm[reps - 1], reps });
    }
    std.debug.print("[prefill-ubench] one rank of two, 1 encoder + {d} decoder layers, {d} experts, an {d}-row chunk at {d}: the replay {d:.1} ms (run differences {d:.1}..{d:.1}), {d:.2} ms a decoder layer\n", .{ dec, m.cfg.num_experts, L, L, diff[reps / 2], diff[0], diff[reps - 1], diff[reps / 2] / dec });
}

fn nowUs() i64 {
    return @import("../../../sdk/util/io_util.zig").nowUsMonotonic(std.Io.Threaded.global_single_threaded.io());
}

/// Release-shape MXFP8 projection and gate over the four-row fixture table.
pub fn makeEngramLayer(f: *Fixture, sc: *dsv41.Scope, dir: []const u8, layer: usize) !dsv41.EngramLayer {
    const w = try f.normal(&.{ 25600, 6144 }, .bfloat16, 0, 0.01);
    defer _ = mlx.mlx_array_free(w);
    const qk = try sc.keep(try f.normal(&.{ 4, 5120 }, .float32, 1, 0.1));
    var table = try engram.Table.open(sc.a, dir, 0, 1, 4, 64);
    errdefer table.close();
    const codes = try quantize(w, 32, 8, "mxfp8");
    defer for (codes) |v| if (v.ctx != null) {
        _ = mlx.mlx_array_free(v);
    };
    return .{
        .layer = layer,
        .wkv = .{
            .w = try sc.keep(sc.out(codes[0])),
            .s = try sc.keep(sc.out(codes[1])),
            .qp = .{ .mode = .mxfp8, .group_size = 32, .bits = 8 },
        },
        .qk = qk,
        .table = table,
    };
}

const EngramInput = struct {
    input: Input,
    layer: *[1]dsv41.EngramLayer,
    ids: []const u32,
    on: bool,

    fn run(in: EngramInput, gpa: std.mem.Allocator, o: Opts, rows: usize, scatters: usize, caches: *[][]f32) !A {
        var runs = o;
        runs.split_runs = in.on;
        return tpChunked(gpa, runs, in, &.{rows}, scatters, caches);
    }

    /// A fresh rank-local grid and state for each pass of the simulated pair.
    fn steps(in: EngramInput, gpa: std.mem.Allocator, m: *dsv41.Dsv41Model, ends: []const usize) ![2]A {
        try std.testing.expectEqual(in.on, m.engram_run);
        try std.testing.expectEqual(in.on, m.compress_run);
        try std.testing.expectEqual(@as(usize, 1), ends.len);
        const rows = ends[0];
        const nc = in.ids.len / rows;
        const n = (rows + m.span - 1) / m.span;
        const r = seq_split.Rows.init(rows, m.span, m.tp.?.rank);
        const ids = try gpa.dupe(u32, in.ids);
        defer gpa.free(ids);
        const spec = dsv41.engramSpec(m, 0, rows, ids, nc, m.span, m.tp.?.rank, r);
        const pf = try engram.Prefetch.start(gpa, &.{&in.layer[0].table}, &.{spec}, nc, m.span);
        defer pf.finish();
        const slots = try gpa.alloc(A, 4 * n + 2);
        defer gpa.free(slots);
        @memset(slots, none);
        defer for (slots) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
        var sp = dsv41.spansOf(slots, n, 0, m.span, rows, 0);
        sp.whole = slots[4 * n ..];
        sp.ncols = nc;
        sp.prefetch = pf;
        sp.grid = .{ .at = 0, .first = r.start / m.span };
        var sc = dsv41.Scope.init(gpa, m.s);
        defer sc.deinit();
        for (sp.xs, sp.pres, 0..) |*x, *pre, k| {
            const lo = k * m.span;
            const hi = @min(lo + m.span, rows);
            x.* = sc.out(try sc.slice(in.input.x, 0, lo, hi));
            pre.* = sc.out(try sc.slice(in.input.pre, 0, lo, hi));
        }
        m.dec_state.?.deinit();
        m.dec_state = null;
        m.dec_state = try dsv41.initState(m, gpa);
        m.engrams = in.layer;
        defer m.engrams = &.{};
        try dsv41.runLayers(m, gpa, &m.dec_state.?, &sp, slots, m.pair.?.lo, m.pair.?.hi);
        const x = try sc.concat(sp.xs, 0);
        const pre = try sc.concat(sp.pres, 0);
        try dsv41.evalAll(&.{ x, pre });
        return .{ sc.out(x), sc.out(pre) };
    }
};

test "dsv41 joined prefill: both switches preserve two ranks' streams and caches at 8192 and 16384 with and without halves" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var o: Opts = .{ .lo = 2, .hi = 4, .ctx = 0, .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_sum_run = 2, .out_piece = true, .dense_keep = true };
    const f = try Fixture.init(gpa, o);
    defer f.deinit();
    var sc = dsv41.Scope.init(gpa, f.m.s);
    defer sc.deinit();
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    try engram.writeRawFp8Fixture(std.testing.io, td.dir);
    var path: [512]u8 = undefined;
    // Layer 2 pools and indexes the rows. Layer 3 reads those caches and applies Engram to each rank's stream.
    var layer = [_]dsv41.EngramLayer{try makeEngramLayer(f, &sc, path[0..try td.dir.realPath(std.testing.io, &path)], 3)};
    defer layer[0].table.close();
    for ([_]usize{ 8192, 16384, 7001 }) |rows| {
        const input = try Input.of(f, rows);
        defer input.deinit();
        const ids = try gpa.alloc(u32, rows * 96);
        defer gpa.free(ids);
        var rng = std.Random.DefaultPrng.init(123);
        for (ids) |*id| id.* = rng.random().uintLessThan(u32, 4);
        for ([_]bool{ false, true }) |halves| {
            o.seq_halves = halves;
            const cut = if (halves) seq_split.halfCut(rows, dsv41.SPAN).? else rows;
            const scatters = splitScatters(o, cut) + if (cut < rows) splitScatters(o, rows - cut) else 0;
            var prompt: EngramInput = .{ .input = input, .layer = &layer, .ids = ids, .on = false };
            var baseline: [][]f32 = undefined;
            const want = try prompt.run(gpa, o, rows, scatters, &baseline);
            defer _ = mlx.mlx_array_free(want);
            defer freeF32s(gpa, baseline);
            prompt.on = true;
            var caches: [][]f32 = undefined;
            const got = try prompt.run(gpa, o, rows, scatters, &caches);
            defer _ = mlx.mlx_array_free(got);
            defer freeF32s(gpa, caches);
            try std.testing.expect(try sameWords(want, got));
            try expectSameF32s(baseline, caches);
        }
    }
    // chunk_plan.zig: the 44k prompt's last chunk cut in the middle with both switches off, against the plan's cut
    // with both on. The plan's first half is an odd count of spans, so rank 1 holds one span fewer than rank 0.
    const rows = 11351;
    const input = try Input.of(f, rows);
    defer input.deinit();
    const ids = try gpa.alloc(u32, rows * 96);
    defer gpa.free(ids);
    var rng = std.Random.DefaultPrng.init(123);
    for (ids) |*id| id.* = rng.random().uintLessThan(u32, 4);
    o.seq_halves = true;
    var prompt: EngramInput = .{ .input = input, .layer = &layer, .ids = ids, .on = false };
    var baseline: [][]f32 = undefined;
    const want = try prompt.run(gpa, o, rows, splitScatters(o, 5632) + splitScatters(o, rows - 5632), &baseline);
    defer _ = mlx.mlx_array_free(want);
    defer freeF32s(gpa, baseline);
    o.plan = true;
    prompt.on = true;
    var caches: [][]f32 = undefined;
    const got = try prompt.run(gpa, o, rows, splitScatters(o, 7424) + splitScatters(o, rows - 7424), &caches);
    defer _ = mlx.mlx_array_free(got);
    defer freeF32s(gpa, caches);
    try std.testing.expect(try sameWords(want, got));
    try expectSameF32s(baseline, caches);
}

/// A split prompt of `ends.len` passes whose layers all run in halves (layers 2 and 3: no replay follows them).
const pass_rows: usize = 7168;
const pass_ends = [_][]const usize{ &.{ pass_rows, 2 * pass_rows }, &.{ pass_rows, 2 * pass_rows, 3 * pass_rows } };

test "dsv41 pass end: two and three passes of a split prompt keep two ranks' stream and caches whether each pass's last layer is waited for or committed" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const o: Opts = .{ .lo = 2, .hi = 4, .ctx = 0, .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_halves = true, .seq_sum_run = 2, .moe_rows = 8192, .out_piece = true, .dense_keep = true };
    const source = try Fixture.init(gpa, o);
    defer source.deinit();
    const was = dsv41.test_pass_waits;
    defer dsv41.test_pass_waits = was;
    const cut = seq_split.halfCut(pass_rows, dsv41.SPAN).?;
    for (pass_ends) |ends| {
        const in = try Input.of(source, ends[ends.len - 1]);
        defer in.deinit();
        const scatters = ends.len * (splitScatters(o, cut) + splitScatters(o, pass_rows - cut));
        dsv41.test_pass_waits = true;
        var waited: [][]f32 = undefined;
        const want = try tpChunked(gpa, o, in, ends, scatters, &waited);
        defer _ = mlx.mlx_array_free(want);
        defer freeF32s(gpa, waited);
        dsv41.test_pass_waits = false;
        const before = dsv41.passes_committed;
        var committed: [][]f32 = undefined;
        const got = try tpChunked(gpa, o, in, ends, scatters, &committed);
        defer _ = mlx.mlx_array_free(got);
        defer freeF32s(gpa, committed);
        // Each rank ran the prompt at least once: every one of its passes ended committed.
        try std.testing.expect(dsv41.passes_committed - before >= 2 * ends.len);
        var label: [80]u8 = undefined;
        try std.testing.expect(try sameStream(gpa, try std.fmt.bufPrint(&label, "{d} passes, each last layer committed against waited for", .{ends.len}), want, got));
        try expectSameF32s(waited, committed);
        // Planted control: the last pass's rows negated move the stream, or the comparison above proves nothing.
        const ctl = try in.negatedFrom(ends[ends.len - 2]);
        defer ctl.deinit();
        var ctl_caches: [][]f32 = undefined;
        const moved = try tpChunked(gpa, o, ctl, ends, scatters, &ctl_caches);
        defer _ = mlx.mlx_array_free(moved);
        defer freeF32s(gpa, ctl_caches);
        try std.testing.expect(!try sameWords(want, moved));
    }
}

/// The plugin shim's probe (csrc/mlx_alloc_shim.cpp), on the macOS graphs that compile the shims.
const sched_shim: ?type = if (builtin.os.tag == .macos) struct {
    extern "c" fn dsv41_array_scheduled(a: A) c_int;
} else null;

/// One tensor rank that meets its own parts. A collective is a CPU-stream op over what the rank sends, built without
/// evaluating it, as the link's collectives are; `Group` evaluates a part before its collective, so no stream waits
/// for one there. The values are not a pair's. The streams, the waits and the collectives' order are.
pub const Loop = struct {
    /// The collectives issued, and those whose rows an evaluation had taken before the collective was built: the CPU
    /// stream waits for such rows on that evaluation's shared event (`seqGatherStart`).
    pub var calls: usize = 0;
    pub var committed: usize = 0;

    pub fn join() void {
        calls = 0;
        committed = 0;
        dsv41.clusterHooks().tp_sum = &sum;
        dsv41.clusterHooks().tp_scatter = &scatter;
        dsv41.clusterHooks().tp_gather = &gather;
    }

    pub fn leave() void {
        dsv41.clusterHooks().tp_sum = null;
        dsv41.clusterHooks().tp_scatter = null;
        dsv41.clusterHooks().tp_gather = null;
    }

    fn note(x: A) void {
        calls += 1;
        if (sched_shim) |shim| committed += @intFromBool(shim.dsv41_array_scheduled(x) == 1);
    }

    fn sum(x: A) anyerror!A {
        note(x);
        const cpu = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(cpu);
        var sc = dsv41.Scope.init(std.testing.allocator, cpu);
        defer sc.deinit();
        return sc.out(try sc.add(x, x));
    }

    /// Rank 0's half of the two parts' sum.
    fn scatter(x: A) anyerror!A {
        note(x);
        const cpu = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(cpu);
        var sc = dsv41.Scope.init(std.testing.allocator, cpu);
        defer sc.deinit();
        const rows: usize = @intCast(mlx.getShape(x)[0]);
        return sc.out(try sc.slice(try sc.add(x, x), 0, 0, @divExact(rows, 2)));
    }

    fn gather(x: A) anyerror!A {
        note(x);
        const cpu = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(cpu);
        var sc = dsv41.Scope.init(std.testing.allocator, cpu);
        defer sc.deinit();
        return sc.out(try sc.concat(&.{ x, x }, 0));
    }
};

/// The split arms the looped rank runs: `expectSeqArms`' packed ones, over an index layer and over a pooling layer.
const LoopArm = struct { rows: usize, lo: usize, sum_run: usize, piece: bool = false };
const loop_arms = [_]LoopArm{
    .{ .rows = 2 * dsv41.SPAN, .lo = 20, .sum_run = 0 },
    .{ .rows = 2 * dsv41.SPAN, .lo = 20, .sum_run = 1 },
    .{ .rows = 2 * dsv41.SPAN, .lo = 20, .sum_run = 1, .piece = true },
    .{ .rows = dsv41.SPAN + 33, .lo = 2, .sum_run = 0 },
    .{ .rows = dsv41.SPAN + 33, .lo = 2, .sum_run = 3 },
    .{ .rows = 6 * dsv41.SPAN + 33, .lo = 20, .sum_run = 0 },
    .{ .rows = 6 * dsv41.SPAN + 33, .lo = 20, .sum_run = 3, .piece = true },
};

/// Rank 0 of a pair on `arm`'s packed sequence split, and the chunk it steps.
const LoopRank = struct {
    source: *Fixture,
    rank: *Fixture,
    in: Input,

    fn init(gpa: std.mem.Allocator, arm: LoopArm) !LoopRank {
        var o: Opts = .{ .lo = arm.lo, .hi = arm.lo + 2, .experts = 8, .ctx = 0, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_sum_run = arm.sum_run, .out_piece = arm.piece };
        const source = try Fixture.init(gpa, o);
        errdefer source.deinit();
        const in = try Input.of(source, arm.rows);
        errdefer in.deinit();
        o.tp = .{ .rank = 0, .size = 2 };
        return .{ .source = source, .rank = try Fixture.init(gpa, o), .in = in };
    }

    fn deinit(l: LoopRank) void {
        l.rank.deinit();
        l.in.deinit();
        l.source.deinit();
    }

    /// One step of the chunk from position 0, its stream and mix waited for.
    fn step(l: LoopRank, gpa: std.mem.Allocator) !void {
        const out = try l.in.step(gpa, l.rank.m);
        defer for (out) |a| {
            _ = mlx.mlx_array_free(a);
        };
        try dsv41.evalAll(&out);
    }
};

/// A lone 6-row verify on a tensor rank whose collectives `Loop` serves, its first layer committed early at `at`
/// (`SoloWait.commit`): its logits (caller frees), the collectives that took rows an evaluation had committed, and the
/// early commits.
fn soloVerify(gpa: std.mem.Allocator, m: *dsv41.Dsv41Model, at: @TypeOf(m.solo.commit), vocab: u32) !struct { logits: []f32, committed: usize, commits: u64 } {
    m.solo.commit = at;
    defer m.solo.commit = .proj;
    var prompt: [40]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 7919 + 13) % vocab);
    const chunk = [_]u32{ 11, 222, 3333, 4444, 555, 66 };
    var st = try dsv41.initState(m, gpa);
    defer st.deinit();
    _ = mlx.mlx_array_free(try dsv41.extend(m, gpa, &st, &prompt, .last));
    try dsv41.armVerify(&st, m.n_layers);
    Loop.calls = 0;
    Loop.committed = 0;
    const c0 = m.solo.commits;
    const l = try dsv41.extend(m, gpa, &st, &chunk, .all);
    defer _ = mlx.mlx_array_free(l);
    const logits = try dsv41.hostF32(l);
    errdefer gpa.free(logits);
    try dsv41.finishVerify(m, gpa, &st, chunk.len);
    try std.testing.expect(Loop.calls > 0);
    return .{ .logits = logits, .committed = Loop.committed, .commits = m.solo.commits - c0 };
}

test "dsv41 solo wait: a verify's first layer committed at its projections gives the same logits, and no collective takes rows it committed" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or sched_shim == null) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const vocab = 32768;
    const fx = try Fixture.initPairRank(gpa, .{ .rank = 1, .size = 2 }, 16, vocab);
    defer fx.deinit();
    Loop.join();
    defer Loop.leave();
    const off = try soloVerify(gpa, fx.m, .none, vocab);
    defer gpa.free(off.logits);
    const on = try soloVerify(gpa, fx.m, .proj, vocab);
    defer gpa.free(on.logits);
    for (off.logits, on.logits) |a, b| try std.testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
    try std.testing.expectEqual(@as(u64, 0), off.commits);
    try std.testing.expectEqual(@as(u64, 1), on.commits);
    try std.testing.expectEqual(@as(usize, 0), off.committed);
    try std.testing.expectEqual(@as(usize, 0), on.committed);
}

test "dsv41 solo wait: control: a verify's first layer committed at the attention sum's own rows is caught" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or sched_shim == null) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const vocab = 32768;
    const fx = try Fixture.initPairRank(gpa, .{ .rank = 1, .size = 2 }, 16, vocab);
    defer fx.deinit();
    Loop.join();
    defer Loop.leave();
    const planted = try soloVerify(gpa, fx.m, .sum_rows, vocab);
    defer gpa.free(planted.logits);
    try std.testing.expectEqual(@as(u64, 1), planted.commits);
    try std.testing.expect(planted.committed > 0);
}

/// One 1-row decode pass over a fresh state of `fx`'s layers (`runLayers`), marked the first pass after a token's
/// read-back where `plain` (`SoloWait.plain_next`), its first layer committing early at `at`: the stream and mix it
/// leaves (caller frees), the collectives that took rows an evaluation had committed, and the plain early commits.
fn plainStep(gpa: std.mem.Allocator, fx: *Fixture, x: A, pre: A, plain: bool, at: @TypeOf(fx.m.solo.commit)) !struct { out: []f32, mix: []f32, committed: usize, commits: u64 } {
    const m = fx.m;
    m.solo.commit = at;
    defer m.solo.commit = .proj;
    m.solo.plain_next = plain;
    defer m.solo.plain_next = false;
    var st = try dsv41.initState(m, gpa);
    defer st.deinit();
    const slots = try gpa.alloc(A, 4 + 2);
    defer gpa.free(slots);
    @memset(slots, none);
    defer for (slots) |v| if (v.ctx != null) {
        _ = mlx.mlx_array_free(v);
    };
    var sp = dsv41.spansOf(slots, 1, 0, m.span, 1, 0);
    sp.whole = slots[4..];
    var sc = dsv41.Scope.init(gpa, m.s);
    defer sc.deinit();
    sp.xs[0] = sc.out(x);
    sp.pres[0] = sc.out(pre);
    Loop.calls = 0;
    Loop.committed = 0;
    const c0 = m.solo.plain_commits;
    try dsv41.runLayers(m, gpa, &st, &sp, slots, m.pair.?.lo, m.pair.?.hi);
    try std.testing.expect(Loop.calls > 0);
    const out = try dsv41.hostF32(sp.xs[0]);
    errdefer gpa.free(out);
    return .{ .out = out, .mix = try dsv41.hostF32(sp.pres[0]), .committed = Loop.committed, .commits = m.solo.plain_commits - c0 };
}

test "dsv41 plain early: a tensor rank's 1-row step committed at its first layer's projections keeps its stream and mix, and no collective takes rows it committed" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or sched_shim == null) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.init(gpa, .{ .lo = 20, .hi = 22, .experts = 16, .ctx = 0, .experts_fp4 = true, .fused = true, .tp = .{ .rank = 1, .size = 2 } });
    defer fx.deinit();
    Loop.join();
    defer Loop.leave();
    const x = try fx.stream(1);
    defer _ = mlx.mlx_array_free(x);
    const pre = try fx.cpre(1);
    defer _ = mlx.mlx_array_free(pre);
    const off = try plainStep(gpa, fx, x, pre, false, .proj);
    defer gpa.free(off.out);
    defer gpa.free(off.mix);
    const on = try plainStep(gpa, fx, x, pre, true, .proj);
    defer gpa.free(on.out);
    defer gpa.free(on.mix);
    try std.testing.expectEqualSlices(u32, @ptrCast(off.out), @ptrCast(on.out));
    try std.testing.expectEqualSlices(u32, @ptrCast(off.mix), @ptrCast(on.mix));
    try std.testing.expectEqual(@as(u64, 0), off.commits);
    try std.testing.expectEqual(@as(u64, 1), on.commits);
    try std.testing.expectEqual(@as(usize, 0), off.committed);
    try std.testing.expectEqual(@as(usize, 0), on.committed);
}

test "dsv41 plain early: control: a 1-row step's first layer committed at the attention sum's own rows is caught" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or sched_shim == null) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.init(gpa, .{ .lo = 20, .hi = 22, .experts = 16, .ctx = 0, .experts_fp4 = true, .fused = true, .tp = .{ .rank = 1, .size = 2 } });
    defer fx.deinit();
    Loop.join();
    defer Loop.leave();
    const x = try fx.stream(1);
    defer _ = mlx.mlx_array_free(x);
    const pre = try fx.cpre(1);
    defer _ = mlx.mlx_array_free(pre);
    const planted = try plainStep(gpa, fx, x, pre, true, .sum_rows);
    defer gpa.free(planted.out);
    defer gpa.free(planted.mix);
    try std.testing.expectEqual(@as(u64, 1), planted.commits);
    try std.testing.expect(planted.committed > 0);
}

/// `n` 1-row steps over a fresh state of `fx`'s layers, pipelined as a lone plain tick on a GPU token runs
/// (`extendChunk`): each step's first layer is committed on the previous step's output, the host then waits for that
/// output (the token's read-back), and builds the other layers, committing each as it is built; `plain` marks the
/// pass after the wait (`dsv41-plain-early`). Returns the median us a step over the last `n - 3`.
fn plainPipeUs(gpa: std.mem.Allocator, fx: *Fixture, x0: A, pre0: A, n: usize, plain: bool, eng: ?*const engram.Table) !f64 {
    const m = fx.m;
    const lo = m.pair.?.lo;
    const hi = m.pair.?.hi;
    var st = try dsv41.initState(m, gpa);
    defer st.deinit();
    var x = try retain(x0);
    defer _ = mlx.mlx_array_free(x);
    var pre = try retain(pre0);
    defer _ = mlx.mlx_array_free(pre);
    const times = try gpa.alloc(f64, n);
    defer gpa.free(times);
    var t_prev = nowUs();
    for (0..n) |k| {
        const slots = try gpa.alloc(A, 4 + 2);
        defer gpa.free(slots);
        @memset(slots, none);
        defer for (slots) |v| if (v.ctx != null) {
            _ = mlx.mlx_array_free(v);
        };
        var sp = dsv41.spansOf(slots, 1, 0, m.span, 1, k);
        sp.whole = slots[4..];
        sp.xs[0] = try retain(x);
        sp.pres[0] = try retain(pre);
        try dsv41.runLayers(m, gpa, &st, &sp, slots, lo, lo + 1);
        var ev: std.ArrayList(A) = .empty;
        defer ev.deinit(gpa);
        try ev.appendSlice(gpa, &.{ sp.xs[0], sp.pres[0] });
        const ls = &st.layers[lo];
        try ev.append(gpa, ls.win.buf);
        inline for (.{ ls.comp, ls.idx_k }) |r| if (r) |ring| if (ring.buf.ctx != null) try ev.append(gpa, ring.buf);
        try asyncEval(ev.items);
        // The token's read-back: the previous step's output, which this step's first layer took.
        try dsv41.evalAll(&.{ x, pre });
        // `eng`: the host's Engram work after the read-back, as a plain tick's (a 1-row read-ahead of 2 tables at 24
        // columns, the first table taken before the next layer is built); the rows are not used.
        if (eng) |t| {
            var ids: [2 * 24]u32 = undefined;
            for (&ids, 0..) |*id, i| id.* = @intCast((i * 7 + k) % 4);
            const pf = try engram.Prefetch.start(gpa, &.{ t, t }, &.{.{ .at = 0, .len = 1, .ids = &ids }}, 24, 64);
            defer pf.finish();
            const raw = try pf.take(0, 0, 0);
            raw.deinit(gpa);
        }
        m.solo.plain_next = plain;
        defer m.solo.plain_next = false;
        try dsv41.runLayers(m, gpa, &st, &sp, slots, lo + 1, hi);
        try asyncEval(&.{ sp.xs[0], sp.pres[0] });
        st.n = k + 1;
        _ = mlx.mlx_array_free(x);
        _ = mlx.mlx_array_free(pre);
        x = try retain(sp.xs[0]);
        pre = try retain(sp.pres[0]);
        const t = nowUs();
        times[k] = @floatFromInt(t - t_prev);
        t_prev = t;
    }
    try dsv41.evalAll(&.{ x, pre });
    const tail = times[3..];
    std.mem.sort(f64, tail, {}, std.sort.asc(f64));
    return tail[tail.len / 2];
}

fn retain(x: A) !A {
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_set(&o, x));
    return o;
}

test "dsv41 plain pipe ubench: a tensor rank's pipelined 1-row steps over 20 release-width layers, the layer after the token's wait committed whole and at its projections (DSV41_DEC_UBENCH)" {
    if (!decode.ubenchOn() or !mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    if (env.get(.MLX_METAL_FAST_SYNCH) == null) env.set(.MLX_METAL_FAST_SYNCH, "1");
    Loop.join();
    defer Loop.leave();
    const fx = try Fixture.init(gpa, .{ .lo = 20, .hi = 40, .experts = 64, .ctx = 0, .experts_fp4 = true, .fused = true, .tp = .{ .rank = 0, .size = 2 } });
    defer fx.deinit();
    const x = try fx.stream(1);
    defer _ = mlx.mlx_array_free(x);
    const pre = try fx.cpre(1);
    defer _ = mlx.mlx_array_free(pre);
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    try engram.writeRawFp8Fixture(std.testing.io, td.dir);
    var path: [512]u8 = undefined;
    var table = try engram.Table.open(gpa, path[0..try td.dir.realPath(std.testing.io, &path)], 0, 1, 4, 64);
    defer table.close();
    const gcd_was = edec.ps().decode_gcd;
    defer edec.ps().decode_gcd = gcd_was;
    const Arm = struct { name: []const u8, plain: bool, eng: bool, gcd: bool };
    const arms = [_]Arm{
        .{ .name = "no Engram, the layer after the wait committed whole", .plain = false, .eng = false, .gcd = false },
        .{ .name = "no Engram, at its projections (dsv41-plain-early)", .plain = true, .eng = false, .gcd = false },
        .{ .name = "an Engram read on its own thread, committed whole", .plain = false, .eng = true, .gcd = false },
        .{ .name = "an Engram read on its own thread, at its projections", .plain = true, .eng = true, .gcd = false },
        .{ .name = "an Engram read as a GCD work item (dsv41-engram-gcd), at its projections", .plain = true, .eng = true, .gcd = true },
    };
    for (0..2) |_| for (arms) |arm| {
        edec.ps().decode_gcd = arm.gcd and builtin.os.tag.isDarwin();
        const us = try plainPipeUs(gpa, fx, x, pre, 40, arm.plain, if (arm.eng) &table else null);
        std.debug.print("[plain-pipe] 20 layers, 1 row, {s}: {d:.1} us a step ({d:.1} a layer)\n", .{ arm.name, us, us / 20 });
    };
}

test "dsv41 fence race: no collective of a split prompt chunk takes rows an evaluation had committed" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or sched_shim == null) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    for (loop_arms) |arm| {
        const l = try LoopRank.init(gpa, arm);
        defer l.deinit();
        Loop.join();
        defer Loop.leave();
        try l.step(gpa);
        if (Loop.committed != 0) std.debug.print("[fence-race] {d} rows over layers {d}..{d}, sum run {d}, piece {}: {d} of {d} collectives took rows an evaluation had committed\n", .{ arm.rows, arm.lo, arm.lo + 2, arm.sum_run, arm.piece, Loop.committed, Loop.calls });
        try std.testing.expect(Loop.calls > 0);
        try std.testing.expectEqual(@as(usize, 0), Loop.committed);
    }
}

test "dsv41 fence race: a split prompt's later passes take no more committed rows with each pass's last layer committed" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or sched_shim == null) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var o: Opts = .{ .lo = 2, .hi = 4, .experts = 8, .ctx = 0, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_halves = true, .seq_sum_run = 2, .moe_rows = 8192, .out_piece = true };
    const source = try Fixture.init(gpa, o);
    defer source.deinit();
    o.tp = .{ .rank = 0, .size = 2 };
    const rank = try Fixture.init(gpa, o);
    defer rank.deinit();
    const was = dsv41.test_pass_waits;
    defer dsv41.test_pass_waits = was;
    for (pass_ends) |ends| {
        const in = try Input.of(source, ends[ends.len - 1]);
        defer in.deinit();
        // Arm 0 waits for each pass's last layer, arm 1 commits it; the looped rank's collectives are its own.
        var streams: [2]A = .{ none, none };
        defer for (streams) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
        var taken: [2]usize = undefined;
        var issued: [2]usize = undefined;
        for (0..2) |arm| {
            dsv41.test_pass_waits = arm == 0;
            Loop.join();
            defer Loop.leave();
            const out = try in.steps(gpa, rank.m, ends);
            _ = mlx.mlx_array_free(out[1]);
            streams[arm] = out[0];
            taken[arm] = Loop.committed;
            issued[arm] = Loop.calls;
        }
        std.debug.print("[fence-race] {d} passes: {d} / {d} of {d} / {d} collectives took rows an evaluation had committed (last layers waited for / committed)\n", .{ ends.len, taken[0], taken[1], issued[0], issued[1] });
        try std.testing.expectEqual(issued[0], issued[1]);
        try std.testing.expectEqual(taken[0], taken[1]);
        try std.testing.expect(try sameWords(streams[0], streams[1]));
    }
}

test "dsv41 fringe pair: two ranks keep the stream and caches when grouping four spans and loading full fragments" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const gather = @import("../../../sdk/blocks/moe/gather_qmm_nax.zig");
    const woa = @import("../prompt/woa_piece.zig");
    const gpa = std.testing.allocator;
    defer {
        gather.calls = null;
        gather.dropKernels();
        woa.group_y = null;
    }
    var o: Opts = .{ .lo = 2, .hi = 3, .ctx = 0, .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_sum_run = 2, .seq_halves = true, .seq_hide = true, .half_wide = true, .moe_rows = 8192, .out_piece = true, .dense_keep = true, .combine_epi = true, .moe_csort = true, .dense_t = @import("../prompt/dense_tiles.zig").pair };
    const source = try Fixture.init(gpa, o);
    defer source.deinit();
    for ([_]usize{ 32768, 16384, 11350 }, [_]usize{ 16384, 8192, 5632 }) |rows, cut| {
        const in = try Input.of(source, rows);
        defer in.deinit();
        woa.group_y = .on;
        gather.calls = .memfed;
        gather.dropKernels();
        o.seq_sum_run = 2;
        const scatters = splitScatters(o, cut) + splitScatters(o, rows - cut);
        var reference: [][]f32 = undefined;
        const want = try tpChunked(gpa, o, in, &.{rows}, scatters, &reference);
        defer _ = mlx.mlx_array_free(want);
        defer freeF32s(gpa, reference);
        o.seq_sum_run = 4;
        const grouped = if (rows == 11350) scatters else splitScatters(o, cut) + splitScatters(o, rows - cut);
        for ([_]woa.GroupY{ .on, .planted }) |gy| {
            if (gy == .planted and rows != 16384) continue;
            woa.group_y = gy;
            gather.calls = .fringe;
            gather.dropKernels();
            var caches: [][]f32 = undefined;
            const got = try tpChunked(gpa, o, in, &.{rows}, grouped, &caches);
            defer _ = mlx.mlx_array_free(got);
            defer freeF32s(gpa, caches);
            const same = try sameStream(gpa, "fragments and projection groups", want, got);
            try std.testing.expectEqual(gy == .on, same);
            if (gy == .on) try expectSameF32s(reference, caches);
        }
    }
}

test "dist N-rank: an ablated state decodes on every rank as one, rank 0 arming its workers once, piped or not" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var ranks: [2]*Fixture = undefined;
    var made: usize = 0;
    defer for (ranks[0..made]) |r| r.deinit();
    for (&ranks, 0..) |*r, i| {
        r.* = try Fixture.initWhole(gpa, .{ .rank = @intCast(i), .size = 2 });
        made += 1;
    }
    const dir = try oneHot(gpa, ranks[0].m.cfg.hidden_size, 3);
    defer _ = mlx.mlx_array_free(dir);
    const prompt = [_]u32{ 11, 400, 7, 901, 55 };
    const max = 6;
    const plain = try decodeGroup(&ranks, &prompt, max, null, null, false, null);
    defer plain.deinit(gpa);
    // A worker that skipped the arm would part from rank 0's stream: `decodeGroup` holds every rank to its caches.
    const ablated = try decodeGroup(&ranks, &prompt, max, null, null, false, dir);
    defer ablated.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), plain.arms);
    try std.testing.expectEqual(@as(usize, 1), ablated.arms);
    var parts = false;
    for (plain.caches, ablated.caches) |u, v| parts = parts or !std.mem.eql(u8, std.mem.sliceAsBytes(u), std.mem.sliceAsBytes(v));
    try std.testing.expect(parts);
    // Once armed, the decode steps go by bell alone and the workers keep wearing it.
    const piped = try decodeGroup(&ranks, &prompt, max, null, null, true, dir);
    defer piped.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), piped.arms);
    try std.testing.expect(piped.pipes > 0);
    try std.testing.expectEqualSlices(u32, ablated.tokens, piped.tokens);
    try expectSameF32s(ablated.caches, piped.caches);
}
