//! One GLM FP8 tensor rank. The two branches rejoin before either mHC expansion.
const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const prefill = @import("../../sdk/bases/kda_hybrid/pair_prefill.zig");
const Options = prefill.Options;
const Profile = prefill.Profile;
const moe = @import("moe_fused.zig");
const device = @import("../../mlx/device.zig");
const Graph = @import("../../mlx/ops.zig").Graph;
const host = @import("../../sdk/bases/kda_hybrid/host.zig");
const trunk = @import("../../sdk/bases/kda_hybrid/trunk.zig");
const fp = @import("../../sdk/quant/fp8_dynamic.zig");
const fwd = @import("table_forward.zig");
const Array = mlx.mlx_array;

const router = @import("router.zig");
const log = @import("../../sdk/util/log.zig");

fn nowNs() i96 {
    return std.Io.Timestamp.now(std.Io.Threaded.global_single_threaded.io(), .boot).toNanoseconds();
}

fn canFuse(m: *const trunk.Model, layer: *const trunk.Layer, row: Array) bool {
    if (!m.pair_options.route_fuse) return false;
    const raw = layer.pair_router orelse return false;
    // Stock F32 matmul uses a different reduction when TF32 is disabled.
    return router.eligible(mlx.getShape(row)[0], m.c.hidden_size, m.c.num_experts, m.c.num_experts_per_tok, mlx.mlx_array_dtype(row), mlx.mlx_array_dtype(raw)) and
        device.tf32Matmul() and mlx.streamIsGpu(m.s);
}

pub fn warmPrompt(m: *trunk.Model) !usize {
    const variants = try warmVariants(m);
    if (m.pair_rotation.len == 0 and !m.pair_options.set) return variants;
    const saved = m.pair_options;
    defer m.pair_options = saved;
    prefill.Rotation.off(&m.pair_options);
    return variants + try warmVariants(m);
}

fn warmVariants(m: *trunk.Model) !usize {
    const glm = @import("glm5_next.zig");
    const ops = @import("../../mlx/ops.zig");
    const opts = m.pair_options;
    const nax = device.naxAvailable();
    const rows = 17;
    const top: c_int = @intCast(m.c.num_experts_per_tok);
    const dt = transport(opts, rows);
    const short = opts.gemm(rows, nax);
    var count = try fp.warmPrompt(m.s, @intCast(m.c.num_experts), top, short, opts.gemm(fp.max_rows, nax), opts.tiled, opts.pairedDown(short));
    if (opts.kda_single) {
        const kda = @import("../../sdk/blocks/kda/recurrence.zig");
        const heads = m.c.linear_num_value_heads;
        if (kda.pairPlan(heads, @import("../../sdk/util/system.zig").gpuCoreCount(), opts.kda_single)) |plan| {
            if (try kda.probe(m.s, @intCast(heads), .bfloat16, plan)) {
                m.kda.pair_plan = plan;
                count += 1;
            }
        }
    }
    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    if (opts.dsa_select) {
        const scores = try g.zeros(&.{ 1, rows, 513 }, .float32);
        try ops.eval(try g.adopt(try glm.selectPools(m.s, scores)));
        count += 1;
    }
    if (opts.kda_window) {
        const h: c_int = @intCast(m.c.linear_num_value_heads);
        const ch = 3 * h * 128;
        const zero = try g.zeros(&.{ 1, rows, h }, .bfloat16);
        const scalar = try g.scalar(1, .bfloat16);
        const pre = (try @import("../../sdk/blocks/gdn/decode_fused.zig").gdnPreworkFused(m.s, .{
            .qkv = try g.zeros(&.{ 1, rows, ch }, .bfloat16),
            .qkv_off = 0,
            .qkv_stride = ch,
            .b = zero,
            .b_off = 0,
            .b_stride = h,
            .a = zero,
            .a_off = 0,
            .a_stride = h,
            .A_log = try g.zeros(&.{h}, .float32),
            .dt_bias = try g.zeros(&.{h * 128}, .float32),
            .conv_state = try g.zeros(&.{ 1, 3, ch }, .bfloat16),
            .conv_w = try g.zeros(&.{ ch, 4, 1 }, .bfloat16),
            .q_scale = scalar,
            .k_scale = scalar,
            .hk = h,
            .hv = h,
            .dk = 128,
            .dv = 128,
            .seq = rows,
            .gate = false,
            .g_dtype = .float32,
            .window = true,
        })) orelse return error.GlmWindowDeclined;
        defer for ([_]Array{ pre.q, pre.k, pre.v, pre.conv_state, pre.g, pre.beta }) |a| {
            _ = mlx.mlx_array_free(a);
        };
        try ops.eval(pre.q);
        count += @intFromBool(pre.windowed);
    }
    const layer = &m.layers[m.c.first_k_dense_replace];
    if (opts.route_fuse and layer.pair_router != null) {
        const input = try g.zeros(&.{ rows, @intCast(m.c.hidden_size) }, .bfloat16);
        if (canFuse(m, layer, input)) {
            const route = layer.mlp.moe.route.sigmoid_bias;
            const selected = try router.fused(&g, input, layer.pair_router.?, route.expert_bias, route.scale, short, opts.pairedDown(short), false);
            try ops.evalMany(&.{ selected.weights, selected.routes.?.order.? });
            count += 3;
        }
    }
    if (opts.combine(rows)) {
        const slots = try g.zeros(&.{ rows * top, 128 }, .float32);
        const weights = try g.zeros(&.{ rows, top }, .float32);
        const shared = try g.zeros(&.{ rows, 128 }, .float32);
        try ops.eval(try g.adopt(try moe.combine(m.s, slots, weights, shared, dt)));
        count += 1;
    }
    const w = m.layers[0].attn_hc.?;
    const d: c_int = @intCast(m.c.hidden_size);
    const stream = try g.zeros(&.{ 1, rows, glm.HC, d }, .bfloat16);
    const x = try g.zeros(&.{ 1, rows, d }, dt);
    const mix = try g.adopt(try glm.mixes(m.s, stream, w.fn_rows, m.c.rms_norm_eps, true));
    var c = try glm.collapseMixed(m.s, stream, mix, w.scale, w.base, m.c.dsv4_hc_sinkhorn_iters, m.c.dsv4_hc_eps);
    defer c.deinit();
    const mhc = [_]Array{ mix, c.x, try g.adopt(try glm.expandPair(m.s, x, stream, &c)) };
    try ops.evalMany(&mhc);
    count += mhc.len;
    if (opts.oneMhc(fp.max_rows, m.c.hidden_size, false) and mlx.mlx_array_dtype(m.layers[0].input_norm) == .bfloat16) {
        var next: ?glm.Collapsed = null;
        defer if (next) |*v| v.deinit();
        try ops.eval(try g.adopt(try glm.expandNorm(m.s, x, stream, &c, w.pair_fn orelse return error.GlmDtype, m.c.rms_norm_eps, .{
            .scale = w.scale,
            .base = w.base,
            .nw = m.layers[0].input_norm,
            .iters = m.c.dsv4_hc_sinkhorn_iters,
            .hc_eps = m.c.dsv4_hc_eps,
            .next = &next,
        })));
        count += 1;
    } else if (opts.fuseMhc(fp.max_rows, m.c.hidden_size)) {
        var next: ?Array = null;
        defer if (next) |v| {
            _ = mlx.mlx_array_free(v);
        };
        try ops.eval(try g.adopt(try glm.expandMixes(m.s, x, stream, &c, w.fn_rows, m.c.rms_norm_eps, &next)));
        count += 1;
    }
    try mlx.check(mlx.mlx_synchronize(m.s));
    try mlx.checkError();
    return count;
}

fn collective(g: *Graph, dist: *const abi.DistOps, x: Array, comptime gather: bool) !Array {
    var out: abi.Array = .{};
    const op = if (gather) dist.all_gather else dist.all_sum;
    const v = op(dist.ctx, .{ .ctx = x.ctx }, &out);
    if (!v.isOk() or out.ctx == null) return error.GlmCollectiveFailed;
    return g.adopt(.{ .ctx = out.ctx });
}

pub fn transport(opts: Options, rows: c_int) mlx.mlx_dtype {
    return if (opts.narrow(@intCast(rows))) .bfloat16 else .float32;
}

fn expandF32(opts: Options, rows: c_int) bool {
    return rows > 16 and transport(opts, rows) == .float32;
}

fn sharedQuant(rows: c_int) bool {
    return rows > 16;
}

pub fn sum(g: *Graph, m: *const trunk.Model, part: Array, rows: c_int) !Array {
    const dist = &m.dist.?;
    const dt = transport(m.pair_options, rows);
    const input = if (mlx.mlx_array_dtype(part) == dt) part else try g.astype(part, dt);
    if (m.profile) |p| {
        try p.mark(.sum_cast, &.{input});
        // Rendezvous on a scalar after both GPU inputs are ready. The payload timing then excludes peer skew.
        const zero = try g.adopt(mlx.mlx_array_new_float(0));
        try p.mark(.sum_wait, &.{try collective(g, dist, zero, false)});
        p.bytes += mlx.mlx_array_size(input) * mlx.mlx_array_itemsize(input);
    }
    const full = try collective(g, dist, input, false);
    if (m.profile) |p| {
        try p.mark(.sum_transfer, &.{full});
    } else if (m.pair_options.overlap and rows > 16) {
        // Queue the CPU result alone. Enqueueing its GPU consumer here would block the next span.
        try @import("../../mlx/ops.zig").asyncMany(&.{full});
    }
    // Wide mHC rounds a full F32 sum in the expand load. Deferred hcPre still needs BF16.
    const result = if (dt == .bfloat16 or expandF32(m.pair_options, rows)) full else try g.astype(full, .bfloat16);
    if (m.profile) |p| try p.mark(.sum_cast, &.{result});
    return result;
}

fn weight(l: anytype) fp.Weight {
    return .{ .codes = l.w, .grid = l.s };
}

/// The column-split DSA output is already the rank partial.
pub fn dsaOut(m: *const trunk.Model, o: *const trunk.Linear, x: Array) !Array {
    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    const rows = mlx.getShape(x)[1];
    const row = try g.reshape(x, &.{ rows, -1 });
    const q = try g.adopt(try fp.quantizeGrouped(row, false, if (m.pair_options.direct) .direct else .baseline, m.wide_quant, m.s));
    const part = try g.adopt(try fp.project(q, weight(o), null, null, 0, transport(m.pair_options, rows), m.s));
    return g.escape(try g.reshape(part, &.{ 1, rows, -1 }));
}

pub fn attention(m: *const trunk.Model, part: Array) !Array {
    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    return g.escape(try sum(&g, m, part, mlx.getShape(part)[1]));
}

pub fn partials(g: *Graph, row: Array, ids: ?Array, w: anytype, prompt: moe.Prompt) !Array {
    return g.adopt(try moe.fp8PartialsTimed(g.s, row, ids, weight(w.gate), weight(w.up), weight(w.down), prompt));
}

pub fn select(g: *Graph, m: *trunk.Model, lw: *const trunk.Layer, row: Array, mode: fp.Gemm) !router.Result {
    const w = &lw.mlp.moe;
    const route = w.route.sigmoid_bias;
    if (canFuse(m, lw, row)) {
        const picked = try router.fused(g, row, lw.pair_router.?, route.expert_bias, route.scale, mode, m.pair_options.pairedDown(mode), false);
        m.pair_fused_routes += 1;
        return picked;
    }
    return router.stock(g, row, w.router.w, route.expert_bias, @intCast(w.top_k), route.scale);
}

pub fn ffn(m: *trunk.Model, lw: *const trunk.Layer, x: Array) !Array {
    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    const rows = mlx.getShape(x)[1];
    const row = try g.reshape(x, &.{ rows, -1 });
    const mode = if (sharedQuant(rows)) m.pair_options.gemm(@intCast(rows), device.naxAvailable()) else .baseline;
    const dense = mode.dense();
    const y = switch (lw.mlp) {
        .dense => |*w| blk: {
            const local = try partials(&g, row, null, w, .{ .wide_quant = m.wide_quant, .mode = dense, .dtype = transport(m.pair_options, rows) });
            if (m.profile) |p| try p.mark(.dense_mlp, &.{local});
            break :blk try sum(&g, m, local, rows);
        },
        .moe => |*w| blk: {
            const k: c_int = @intCast(w.top_k);
            const selected = try select(&g, m, lw, row, mode);
            const ids = selected.ids;
            const weights = selected.weights;
            if (m.profile) |p| try p.mark(.moe_router, &.{ ids, weights });
            // The shared and routed gate inputs have identical packed blocks above GEMV width.
            const q = if (sharedQuant(rows)) try g.adopt(try fp.quantizeGrouped(row, true, mode, m.wide_quant, m.s)) else null;
            if (q) |input| if (m.profile) |p| try p.mark(.moe_quant, &.{input});
            const routed = try partials(&g, row, ids, w, .{ .routes = selected.routes, .profile = m.profile, .quant = q, .wide_quant = m.wide_quant, .mode = mode, .paired_down = m.pair_options.pairedDown(mode) });
            const shared = try partials(&g, row, null, &w.shared.?, .{ .profile = m.profile, .quant = q, .wide_quant = m.wide_quant, .mode = dense });
            if (rows > 1) {
                // Weight the F32 slots locally before narrowing the combined vector for transport.
                const local = if (m.pair_options.combine(@intCast(rows)))
                    try g.adopt(try moe.combine(m.s, routed, weights, shared, transport(m.pair_options, rows)))
                else
                    try moe.combineOps(&g, routed, weights, shared);
                if (m.profile) |p| try p.mark(.moe_combine, &.{local});
                break :blk try sum(&g, m, local, rows);
            }
            const down = try sum(&g, m, try g.concat(&.{ routed, shared }, 0), rows);
            const slots = try g.astype(try g.sliceAxis(down, 0, 0, k), .float32);
            const weighted = try g.mul(slots, try g.reshape(weights, &.{ k, 1 }));
            const total = try g.astype(try g.sum(weighted, 0, true), .bfloat16);
            break :blk try g.add(total, try g.sliceAxis(down, 0, k, k + 1));
        },
    };
    return g.escape(try g.reshape(y, mlx.getShape(x)));
}

fn head(g: *Graph, m: *const trunk.Model, h: Array) !Array {
    const rows = mlx.getShape(h)[1];
    const local = try g.adopt(try m.lmHead(h));
    if (m.profile) |p| try p.mark(.head, &.{local});
    const vocab = try collective(g, &m.dist.?, local, true);
    if (m.profile) |p| try p.mark(.gather, &.{vocab});
    // Gather concatenates [rank, row, half-vocab]. Each sampler row needs both halves.
    const ordered = if (rows == 1) vocab else try g.transpose(vocab, &.{ 1, 0, 2 });
    return g.reshape(ordered, &.{ rows, @intCast(m.c.vocab_size) });
}

pub fn forward(m: *trunk.Model, f: *const abi.Forward, out: *abi.ForwardOut) !void {
    const start_ns = if (m.pair_rotation.len != 0 and f.rows > 16) nowNs() else 0;
    if (f.mode != .decode and f.mode != .prefill) return error.GlmPairMode;
    if (f.media.ctx != null or f.embeds.ctx != null or f.capture_layers.len != 0) return error.GlmPairTextOnly;
    if (f.caches.len != 1 or f.positions.len != 1 or f.rows == 0 or f.rows > fp.max_rows or f.tokens.len != f.rows) return error.GlmPairRows;
    const ops = f.cache_ops orelse return error.GlmPairCache;
    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    const st: fwd.Step = .{
        .slots = .{ .ops = ops, .caches = f.caches.slice(), .positions = f.positions.slice() },
        .eval_every = f.eval_every,
    };
    const pos = st.slots.positions[0];
    const fixed = m.pair_options;
    defer if (m.pair_rotation.len == 0 and f.rows > 16) {
        m.pair_options = fixed;
    };
    const rotated = m.pair_rotation.start(pos, f.rows, &m.pair_options);
    const suffix = m.pair_rotation.suffix;
    if (rotated) |arm| {
        log.info("[glm5-rotate] rank={d} n={d} arm={s}{s} rows={d}\n", .{
            m.dist.?.rank, m.pair_rotation.n, @tagName(arm), suffix, f.rows,
        });
    }
    defer if (rotated) |arm| {
        log.info("[glm5-chunk] rank={d} pos={d} rows={d} arm={s}{s} start_ns={d} end_ns={d}\n", .{
            m.dist.?.rank, pos, f.rows, @tagName(arm), suffix, start_ns, nowNs(),
        });
    };
    var profile: Profile = undefined;
    const pipelined = m.pair_options.pipelined(f.rows);
    if (f.rows > 1 and m.pair_options.profile) {
        profile = .{};
        try profile.start(m.s);
        m.profile = &profile;
    }
    defer if (m.profile) |p| {
        p.deinit();
        m.profile = null;
    };
    const ids = try g.adopt(try host.hostIds(f.tokens.slice()));
    const prompt: ?abi.Logits = if (pipelined) (if (f.want_hidden) .all_rows else f.logits) else null;
    m.pair_fused_routes = 0;
    m.pair_calls = .{};
    if (m.pair_options.wide_groups and f.rows > 16) m.wide_quant = &m.pair_calls.wide_quant;
    defer m.wide_quant = null;
    const result = try fwd.hiddenRows(m, &st, ids, prompt);
    if (f.rows > 1) {
        const opts = m.pair_options;
        const split = opts.split(f.rows);
        const span = if (split == 0) f.rows else split;
        const mode = opts.gemm(span, device.naxAvailable());
        const row_mode = opts.rowMode(f.rows, prompt);
        const local = if (row_mode == .split) (span + 1) / 2 else span;
        log.info("[glm5-prefill] rank={d} pos={d} rows={d} bf16={} split={d} profile={} nax={} tile={d} routed={s} combine={} down={s} dense={s} mhc={} tiled={} no_drain={} ckpt_order={} kda160={} down_2x2={} kda_single={} route={} mhc_one={} groups={} single={} select={} last_rows={s} row_split={s} hold={s}\n", .{
            m.dist.?.rank,
            st.slots.positions[0],
            f.rows,
            opts.bf16,
            split,
            opts.profile,
            device.naxAvailable(),
            mode.tile(),
            @tagName(mode),
            opts.combine(span),
            @tagName(mode.kernel(0)),
            @tagName(mode.dense()),
            !opts.oneMhc(local, m.c.hidden_size, false) and opts.fuseMhc(local, m.c.hidden_size) and mlx.streamIsGpu(m.s),
            opts.tiled,
            pipelined,
            pipelined and opts.checkpoint_order,
            m.pair_calls.single,
            opts.pairedDown(mode),
            m.pair_calls.single,
            m.pair_fused_routes != 0,
            m.pair_calls.mhc_one != 0,
            m.pair_calls.wide_quant != 0 or m.pair_calls.wide_norm != 0,
            m.pair_calls.single,
            m.pair_calls.dsa_select != 0,
            opts.lastRows(f.rows, prompt, m.layers[m.c.num_hidden_layers - 1].mixer == .kda).label(),
            row_mode.label(),
            if (m.pair_calls.holds == 0) "off" else @tagName(opts.hold),
        });
    }
    if (f.rows > 1) log.info("[glm5-prefill-reuse] rank={d} pos={d} rows={d} wide_groups={} wide_quant={d} wide_norm={d} keep_lift={} kept_lifts={d}\n", .{
        m.dist.?.rank,          st.slots.positions[0],    f.rows,                  m.pair_options.wide_groups, m.pair_calls.wide_quant,
        m.pair_calls.wide_norm, m.pair_options.keep_lift, m.pair_calls.kept_lifts,
    });
    if (f.rows > 1 and (m.pair_rotation.len != 0 or m.pair_options.kda_window or m.pair_options.mhc_one)) {
        const calls = m.pair_calls;
        log.info("[glm5-prefill-calls] rank={d} pos={d} rows={d} kda_window={d} mhc_one={d}\n", .{
            m.dist.?.rank, st.slots.positions[0], f.rows, calls.kda_window, calls.mhc_one,
        });
    }
    if (f.rows > 1) log.info("[glm5-router] rank={d} pos={d} rows={d} enabled={} fused_calls={d}\n", .{
        m.dist.?.rank, st.slots.positions[0], f.rows, m.pair_options.route_fuse, m.pair_fused_routes,
    });
    const h = try g.adopt(result orelse return);
    if (m.profile) |p| try p.mark(.final_norm, &.{h});
    if (f.logits != .none) {
        const rows: c_int = if (prompt == .last_row) 1 else @intCast(f.rows);
        const input = if (f.logits == .last_row and rows > 1) try g.sliceAxis(h, 1, rows - 1, rows) else h;
        out.logits = .{ .ctx = g.escape(try head(&g, m, input)).ctx };
    } else if (!f.want_hidden) try mlx.check(mlx.mlx_array_eval(h));
    if (m.profile) |p| p.report(m.dist.?.rank, st.slots.positions[0], f.rows);
    if (f.want_hidden) out.hidden = .{ .ctx = g.escape(h).ctx };
}

test "glm5_next pair: only 17+ row spans reuse packed inputs and consume F32 sums in expand" {
    const t = std.testing;
    for ([_]u32{ 1, 2, 16, 17, 2048 }) |rows| {
        const f32_sum = Options{};
        const bf16_sum = Options{ .bf16 = true };
        try t.expectEqual(rows > 16, sharedQuant(@intCast(rows)));
        try t.expectEqual(sharedQuant(@intCast(rows)), std.meta.eql(fp.activation(@intCast(rows), true, 32), fp.activation(@intCast(rows), false, 32)));
        try t.expectEqual(rows > 16, expandF32(f32_sum, @intCast(rows)));
        try t.expect(!expandF32(bf16_sum, @intCast(rows)));
        try t.expectEqual(mlx.mlx_dtype.float32, transport(f32_sum, @intCast(rows)));
        try t.expectEqual(if (rows == 1) mlx.mlx_dtype.float32 else mlx.mlx_dtype.bfloat16, transport(bf16_sum, @intCast(rows)));
    }
}

test {
    _ = router;
    _ = @import("row_split.zig");
    _ = @import("rank_weights.zig");
}

test "glm5_next pair: a warmed single-head plan only runs on selected prompts" {
    var m: trunk.Model = undefined;
    m.pair_options = .{};
    m.kda.pair_plan = .{ .ntg = 160, .rows = 26, .single = true };
    const flag = @import("../../env.zig").override(.GLM5_TP_ROTATE, "single,off,all,route");
    defer flag.restore();
    m.pair_rotation = try prefill.Rotation.read();
    for ([_]bool{ true, false, true, false }) |active| {
        _ = m.pair_rotation.start(0, 4096, &m.pair_options);
        try std.testing.expectEqual(active, m.pairPlan() != null);
    }
}
