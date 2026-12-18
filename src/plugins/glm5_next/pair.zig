//! One GLM FP8 tensor rank. The two branches rejoin before either mHC expansion.
const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const log = @import("../../sdk/util/log.zig");
const decode = @import("decode_moe.zig");
const prefetch = @import("prefetch.zig");
const prefill = @import("../../sdk/bases/kda_hybrid/pair_prefill.zig");
const Options = prefill.Options;
const Profile = prefill.Profile;
const moe = @import("moe_fused.zig");
const device = @import("../../mlx/device.zig");
const Graph = @import("../../mlx/ops.zig").Graph;
const host = @import("../../sdk/bases/kda_hybrid/host.zig");
const trunk = @import("../../sdk/bases/kda_hybrid/trunk.zig");
const Dense = @import("verify_rows.zig").Dense;
const fp = @import("../../sdk/quant/fp8_dynamic.zig");
const fwd = @import("table_forward.zig");
const probe = @import("mtp_probe.zig");
const Array = mlx.mlx_array;
const max_rows = @import("../../sdk/bases/kda_hybrid/pair_state.zig").max_rows;
const SumKind = enum { kda, attention, dense, expert };
var sum16_engaged = false;
var prefetch_engaged = false;
var decode_engaged: Options.Decode = .{};

const router = @import("router.zig");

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

pub const Trace = struct {
    const Kind = enum { attention, ffn, submit, prefetch, router1, route1, combine1, kda_tail };
    pub const Event = struct { layer: usize, kind: Kind };
    pub var record: ?*[2]Trace = null;
    events: [8 * 45]Event = undefined,
    len: usize = 0,

    pub fn add(trace: *Trace, layer: usize, kind: Kind) void {
        trace.events[trace.len] = .{ .layer = layer, .kind = kind };
        trace.len += 1;
    }

    pub fn eql(a: *const Trace, b: *const Trace) bool {
        if (a.len != b.len) return false;
        for (a.events[0..a.len], b.events[0..b.len]) |x, y| if (!std.meta.eql(x, y)) return false;
        return true;
    }

    pub fn note(m: *const trunk.Model, li: usize, kind: Kind) void {
        if (@import("builtin").is_test) if (record) |r| r[m.dist.?.rank].add(li, kind);
    }
};

fn engaged(m: *const trunk.Model, li: usize, comptime kind: Trace.Kind) void {
    const logged = &@field(decode_engaged, @tagName(kind));
    if (!logged.*) {
        logged.* = true;
        log.info("[glm5-decode] rank={d} " ++ @tagName(kind) ++ " engaged\n", .{m.dist.?.rank});
    }
    Trace.note(m, li, kind);
}

pub fn collective(g: *Graph, dist: *const abi.DistOps, x: Array, comptime gather: bool) !Array {
    var out: abi.Array = .{};
    const op = if (gather) dist.all_gather else dist.all_sum;
    const v = op(dist.ctx, .{ .ctx = x.ctx }, &out);
    if (!v.isOk() or out.ctx == null) return error.GlmCollectiveFailed;
    return g.adopt(.{ .ctx = out.ctx });
}

fn transport(opts: Options, rows: c_int) mlx.mlx_dtype {
    return if (opts.narrow(@intCast(rows))) .bfloat16 else .float32;
}

fn sumDtype(opts: Options, rows: c_int, comptime kind: SumKind, dtype: mlx.mlx_dtype) mlx.mlx_dtype {
    if (kind == .kda and opts.kda_sum16 and (rows == 1 or opts.verifying) and dtype == .bfloat16) return .bfloat16;
    return transport(opts, rows);
}

fn expandF32(opts: Options, rows: c_int) bool {
    return rows > 16 and transport(opts, rows) == .float32;
}

fn sharedQuant(rows: c_int) bool {
    return rows > 16;
}

fn withRead(g: *Graph, m: *const trunk.Model, li: usize, input: Array, full: Array) !Array {
    if (li + 1 >= m.layers.len or m.layers[li + 1].mixer != .kda) return full;
    const w = m.layers[li + 1].mixer.kda.qkv.w;
    if (w.ctx == null or mlx.mlx_array_dtype(w) != .bfloat16) return full;
    const n = prefetch.groups(m.pair_options.prefetch_mb, mlx.mlx_array_size(w) * 2);
    if (n == 0) return full;
    // The extra kernel input orders the read after the producer's fence update even on a wide tape.
    // Depends returns the sum unchanged and holds its GPU consumer until both branches are encoded.
    const read = try g.adopt(try prefetch.read(g.s, w, input, n));
    if (!prefetch_engaged) {
        prefetch_engaged = true;
        log.info("[glm5-decode] KDA prefetch engaged groups={d}\n", .{n});
    }
    Trace.note(m, li, .prefetch);
    return g.adopt(try @import("glm5_next.zig").withDependency(full, read));
}

fn sum(g: *Graph, m: *const trunk.Model, part: Array, rows: c_int, li: usize, comptime kind: SumKind) !Array {
    const dist = &m.dist.?;
    const dtype = mlx.mlx_array_dtype(part);
    const dt = sumDtype(m.pair_options, rows, kind, dtype);
    const kda_sum16 = kind == .kda and (rows == 1 or m.pair_options.verifying) and dt == .bfloat16;
    if (kda_sum16 and !sum16_engaged) {
        sum16_engaged = true;
        log.info("[glm5-decode] rank={d} kda_sum16 engaged\n", .{dist.rank});
    }
    const input = if (dtype == dt) part else try g.astype(part, dt);
    if (m.profile) |p| {
        try p.mark(.sum_cast, &.{input});
        // Rendezvous on a scalar after both GPU inputs are ready. The payload timing then excludes peer skew.
        const zero = try g.adopt(mlx.mlx_array_new_float(0));
        try p.mark(.sum_wait, &.{try collective(g, dist, zero, false)});
        p.bytes += mlx.mlx_array_size(input) * mlx.mlx_array_itemsize(input);
    }
    Trace.note(m, li, if (kind == .attention or kind == .kda) .attention else .ffn);
    var full = try collective(g, dist, input, false);
    if (kind == .expert and (rows == 1 or m.pair_options.verifying) and m.pair_options.prefetch_mb != 0)
        full = try withRead(g, m, li, input, full);
    if (m.profile) |p| {
        try p.mark(.sum_transfer, &.{full});
    } else if (m.pair_options.overlap and rows > 16) {
        // Queue the CPU result alone. Enqueueing its GPU consumer here would block the next span.
        try @import("../../mlx/ops.zig").asyncMany(&.{full});
    }
    // A single row rounds the nine F32 expert sums inside the combine.
    if (kind == .expert and (rows == 1 or m.pair_options.verifying)) return full;
    // Wide mHC rounds a full F32 sum in the expand load. Deferred hcPre still needs BF16.
    const result = if (kda_sum16)
        try prefill.finishKdaSum16(g, full)
    else if (dt == .bfloat16 or expandF32(m.pair_options, rows))
        full
    else
        try g.astype(full, .bfloat16);
    if (m.profile) |p| try p.mark(.sum_cast, &.{result});
    return result;
}

fn weight(l: anytype) fp.Weight {
    return .{ .codes = l.w, .grid = l.s };
}

var tiles_logged = false;
var expert_logged = false;
var router_logged = false;

fn useTiles(m: *const trunk.Model, rows: c_int) bool {
    if (!m.pair_options.fp8_tiles or rows < 2 or rows > max_rows or m.dist == null) return false;
    if (!tiles_logged) {
        tiles_logged = true;
        log.info("[glm5-decode] rank={d} fp8_tiles engaged\n", .{m.dist.?.rank});
    }
    return true;
}

pub fn dsaInput(m: *const trunk.Model, l: *const trunk.Linear, x: Array) !Array {
    const sh = mlx.getShape(x);
    if (m.dist == null or sh.len != 3 or sh[0] != 1 or !useTiles(m, sh[1]) or l.ext != null or
        l.s.ctx == null or l.lora_count != 0 or !fp.claims(l.w, l.s)) return m.mm(l, x);
    const rows = sh[1];
    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    const c: Dense = .{ .s = m.s, .w = weight(l), .dtype = .bfloat16 };
    const y = try g.adopt(try c.project(try g.reshape(x, &.{ rows, -1 })));
    return g.escape(try g.reshape(y, &.{ 1, rows, -1 }));
}

/// The column-split DSA output is already the rank partial.
pub fn dsaOut(m: *const trunk.Model, o: *const trunk.Linear, x: Array) !Array {
    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    const rows = mlx.getShape(x)[1];
    const row = try g.reshape(x, &.{ rows, -1 });
    const c: Dense = .{ .s = m.s, .w = weight(o), .dtype = transport(m.pair_options, rows) };
    const part = if (useTiles(m, rows)) try g.adopt(try c.project(row)) else blk: {
        const q = try g.adopt(try fp.quantizeGrouped(row, false, if (m.pair_options.direct) .direct else .baseline, m.wide_quant, m.s));
        break :blk try g.adopt(try fp.project(q, c.w, null, null, 0, c.dtype, m.s));
    };
    return g.escape(try g.reshape(part, &.{ 1, rows, -1 }));
}

pub fn attention(m: *const trunk.Model, part: Array, li: usize) !Array {
    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    const rows = mlx.getShape(part)[1];
    if (li < m.layers.len and m.layers[li].mixer == .kda)
        return g.escape(try sum(&g, m, part, rows, li, .kda));
    return g.escape(try sum(&g, m, part, rows, li, .attention));
}

fn partials(g: *Graph, row: Array, ids: ?Array, w: anytype, prompt: moe.Prompt) !Array {
    return g.adopt(try moe.fp8PartialsTimed(g.s, row, ids, weight(w.gate), weight(w.up), weight(w.down), prompt));
}

fn densePartials(g: *Graph, m: *const trunk.Model, row: Array, w: anytype, prompt: moe.Prompt) !Array {
    if (!useTiles(m, mlx.getShape(row)[0])) return partials(g, row, null, w, prompt);
    const c: Dense = .{ .s = g.s, .w = weight(w.gate), .up = weight(w.up), .down = weight(w.down), .dtype = prompt.dtype };
    return g.adopt(try c.project(row));
}

fn expertVectors(g: *Graph, routed: Array, shared: Array, rows: c_int, k: c_int) !Array {
    return g.reshape(try g.concat(&.{
        try g.reshape(routed, &.{ rows, k, -1 }),
        try g.reshape(shared, &.{ rows, 1, -1 }),
    }, 1), &.{ rows * (k + 1), -1 });
}

fn verifyExperts(g: *Graph, m: *const trunk.Model, li: usize, w: anytype, x: Array, ids: Array, rows: c_int, k: c_int) !Array {
    const cut = m.pair_options.verifyCut(rows);
    if (!expert_logged and rows >= 8 and m.pair_options.expert_rows) {
        expert_logged = true;
        log.info("[glm5-decode] rank={d} expert_rows engaged\n", .{m.dist.?.rank});
    }
    const shared = try densePartials(g, m, x, &w.shared.?, .{});
    if (cut == 0) {
        const routed = try partials(g, x, ids, w, .{});
        return sum(g, m, try expertVectors(g, routed, shared, rows, k), rows, li, .expert);
    }
    // Submit only the first F32 sum on the CPU stream. Its GPU consumer waits until both halves are in flight.
    const left = try partials(g, try g.sliceAxis(x, 0, 0, cut), try g.sliceAxis(ids, 0, 0, cut), w, .{});
    const first = try expertVectors(g, left, try g.sliceAxis(shared, 0, 0, cut), cut, k);
    const a = try collective(g, &m.dist.?, first, false);
    try @import("../../mlx/ops.zig").asyncMany(&.{a});
    const right = try partials(g, try g.sliceAxis(x, 0, cut, rows), try g.sliceAxis(ids, 0, cut, rows), w, .{});
    const last = try expertVectors(g, right, try g.sliceAxis(shared, 0, cut, rows), rows - cut, k);
    const b = try sum(g, m, last, rows - cut, li, .expert);
    return g.concat(&.{ a, b }, 0);
}

pub fn ffn(m: *trunk.Model, mlp: *const @FieldType(trunk.Layer, "mlp"), x: Array, li: usize, routes: ?*probe.Routes) !Array {
    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    const rows = mlx.getShape(x)[1];
    const row = try g.reshape(x, &.{ rows, -1 });
    const mode = if (sharedQuant(rows)) m.pair_options.gemm(@intCast(rows), device.naxAvailable()) else .baseline;
    const dense = mode.dense();
    const y = switch (mlp.*) {
        .dense => |*w| blk: {
            const local = try densePartials(&g, m, row, w, .{ .wide_quant = m.wide_quant, .mode = dense, .dtype = transport(m.pair_options, rows) });
            if (m.profile) |p| try p.mark(.dense_mlp, &.{local});
            break :blk try sum(&g, m, local, rows, li, .dense);
        },
        .moe => |*w| blk: {
            const route = w.route.sigmoid_bias;
            const k: c_int = @intCast(w.top_k);
            const exact = m.pair_options.verifying and rows > 1;
            if (rows > 1 and !exact) {
                const selected = if (li < m.layers.len and canFuse(m, &m.layers[li], row)) pick: {
                    const picked = try router.fused(&g, row, m.layers[li].pair_router.?, route.expert_bias, route.scale, mode, m.pair_options.pairedDown(mode), false);
                    m.pair_fused_routes += 1;
                    break :pick picked;
                } else try router.stock(&g, row, w.router.w, route.expert_bias, k, route.scale);
                const ids = selected.ids;
                const weights = selected.weights;
                if (routes) |r| try r.record(ids);
                if (m.profile) |p| try p.mark(.moe_router, &.{ ids, weights });
                // The shared and routed gate inputs have identical packed blocks above GEMV width.
                const q = if (sharedQuant(rows)) try g.adopt(try fp.quantizeGrouped(row, true, mode, m.wide_quant, m.s)) else null;
                if (q) |input| if (m.profile) |p| try p.mark(.moe_quant, &.{input});
                const routed = try partials(&g, row, ids, w, .{ .routes = selected.routes, .profile = m.profile, .quant = q, .wide_quant = m.wide_quant, .mode = mode, .paired_down = m.pair_options.pairedDown(mode) });
                const shared = try densePartials(&g, m, row, &w.shared.?, .{ .profile = m.profile, .quant = q, .wide_quant = m.wide_quant, .mode = dense });
                // Weight the F32 slots locally before narrowing the combined vector for transport.
                const local = if (m.pair_options.combine(@intCast(rows)))
                    try g.adopt(try moe.combine(m.s, routed, weights, shared, transport(m.pair_options, rows)))
                else
                    try moe.combineOps(&g, routed, weights, shared);
                if (m.profile) |p| try p.mark(.moe_combine, &.{local});
                break :blk try sum(&g, m, local, rows, li, .expert);
            }
            const opts = m.pair_options.oneRow(if (exact) 1 else rows, m.c.hidden_size, m.c.num_experts, k);
            const all_logits = if (exact and m.pair_options.router_rows)
                try decode.router(&g, row, w.router.w)
            else
                null;
            if (all_logits != null and !router_logged) {
                router_logged = true;
                log.info("[glm5-decode] rank={d} router_rows engaged\n", .{m.dist.?.rank});
            }
            var choices: [max_rows]Array = undefined;
            var scores: [max_rows]Array = undefined;
            const calls: usize = if (exact) @intCast(rows) else 1;
            for (0..calls) |i| {
                const r: c_int = @intCast(i);
                const logits = if (all_logits) |all| try g.sliceAxis(all, 0, r, r + 1) else single: {
                    const input = if (exact) try g.sliceAxis(row, 0, r, r + 1) else row;
                    break :single if (opts.router1)
                        try decode.router(&g, input, w.router.w)
                    else
                        try g.matmul(try g.astype(input, .float32), w.router.w);
                };
                const selected = if (opts.route1)
                    try decode.route(&g, logits, route.expert_bias, k, route.scale)
                else
                    try decode.routeOps(&g, logits, route.expert_bias, k, route.scale);
                choices[i] = selected.ids;
                scores[i] = selected.weights;
            }
            if (opts.router1 and all_logits == null) engaged(m, li, .router1);
            if (opts.route1) engaged(m, li, .route1);
            const ids = if (exact) try g.concat(choices[0..calls], 0) else choices[0];
            if (routes) |r| try r.record(ids);
            if (m.profile) |p| try p.mark(.moe_router, &.{ ids, scores[0] });
            const down = if (exact) try verifyExperts(&g, m, li, w, row, ids, rows, k) else normal: {
                const routed = try partials(&g, row, ids, w, .{});
                const shared = try densePartials(&g, m, row, &w.shared.?, .{});
                break :normal try sum(&g, m, try g.concat(&.{ routed, shared }, 0), rows, li, .expert);
            };
            var outputs: [max_rows]Array = undefined;
            for (0..calls) |i| {
                const start = @as(c_int, @intCast(i)) * (k + 1);
                const vectors = if (exact) try g.sliceAxis(down, 0, start, start + k + 1) else down;
                outputs[i] = if (opts.combine1) try decode.combine(&g, vectors, scores[i]) else try decode.combineOps(&g, vectors, scores[i]);
            }
            if (opts.combine1) engaged(m, li, .combine1);
            break :blk if (exact) try g.concat(outputs[0..calls], 0) else outputs[0];
        },
    };
    return g.escape(try g.reshape(y, mlx.getShape(x)));
}

pub fn head(g: *Graph, m: *const trunk.Model, h: Array) !Array {
    const rows = mlx.getShape(h)[1];
    const local = try g.adopt(if (m.pair_options.verifying and rows > 1)
        try @import("bf16_rows.zig").matmul(m, h, try g.transpose(m.head.w, &.{ 1, 0 }))
    else
        try m.lmHead(h));
    return gatherHead(g, m, rows, local);
}

pub fn gatherHead(g: *Graph, m: *const trunk.Model, rows: c_int, local: Array) !Array {
    if (m.profile) |p| try p.mark(.head, &.{local});
    const vocab = try collective(g, &m.dist.?, local, true);
    if (m.profile) |p| try p.mark(.gather, &.{vocab});
    // Gather concatenates [rank, row, half-vocab]. Each sampler row needs both halves.
    const ordered = if (rows == 1) vocab else try g.transpose(vocab, &.{ 1, 0, 2 });
    return g.reshape(ordered, &.{ rows, @intCast(m.c.vocab_size) });
}

fn promptOutput(opts: Options, f: *const abi.Forward) ?abi.Logits {
    if (!opts.pipelined(f.rows)) return null;
    // Layer 45 needs every hidden row to build its shifted prompt history.
    if (f.want_hidden or (f.mode == .prefill and (opts.mtp_depth != 0 or opts.mtp_probe))) return .all_rows;
    return f.logits;
}

pub fn forward(m: *trunk.Model, f: *const abi.Forward, out: *abi.ForwardOut) !void {
    const start_ns = if (m.pair_rotation.len != 0 and f.rows > 16) nowNs() else 0;
    if (f.mode != .decode and f.mode != .prefill) return error.GlmPairMode;
    if (f.media.ctx != null or f.embeds.ctx != null or f.capture_layers.len != 0) return error.GlmPairTextOnly;
    if (f.caches.len != 1 or f.positions.len != 1 or f.rows == 0 or f.rows > fp.max_rows) return error.GlmPairRows;
    const queued = f.ids.ctx != null;
    if (queued) {
        const id: Array = .{ .ctx = f.ids.ctx };
        if (f.rows != 1 or f.mode != .decode or f.logits != .all_rows or f.tokens.len != 0 or m.pair_options.submit == 0 or
            mlx.mlx_array_dtype(id) != .int32 or !std.mem.eql(c_int, mlx.getShape(id), &.{ 1, 1 })) return error.GlmPairRows;
    } else if (f.tokens.len != f.rows) return error.GlmPairRows;
    const ops = f.cache_ops orelse return error.GlmPairCache;
    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    const probing = m.pair_options.mtp_probe and f.mode == .prefill;
    var routes = probe.Routes{ .g = &g };
    defer routes.deinit();
    const st: fwd.Step = .{
        .routes = if (probing and m.dist.?.rank == 0) &routes else null,
        .slots = .{ .ops = ops, .caches = f.caches.slice(), .positions = f.positions.slice() },
        .eval_every = f.eval_every,
    };
    if (m.pair_options.mtp_depth != 0) {
        if (st.slots.positions[0] == 0) m.pair_state.deinit() else try m.pair_state.settle(st.slots);
        if (f.mode != .prefill) m.pair_state.clearInputs();
    }
    m.pair_lossy = m.pair_options.lossy.span(f.mode == .prefill, f.rows);
    defer m.pair_lossy = .{};
    const pos = st.slots.positions[0];
    const fixed = m.pair_options;
    defer if (m.pair_rotation.len == 0 and f.rows > 16) {
        m.pair_options = fixed;
    };
    const rotated = m.pair_rotation.start(pos, f.rows, &m.pair_options);
    const suffix = if (rotated != null) m.pair_rotation.suffix else "";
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
    const local = try g.adopt(try host.tokenIds(f));
    // Keep the CPU sum and its GPU embedding consumer in the same layer-zero submission.
    const ids = if (queued) try collective(&g, &m.dist.?, local, false) else local;
    const prompt = promptOutput(m.pair_options, f);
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
        log.info("[glm5-prefill] rank={d} pos={d} rows={d} bf16={} split={d} profile={} nax={} tile={d} routed={s} combine={} down={s} dense={s} mhc={} tiled={} no_drain={} ckpt_order={} kda160={} down_2x2={} kda_single={} route={} mhc_one={} groups={} single={} select={} last_rows={s} arm={s}{s} index_split={d} output={s}\n", .{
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
            !opts.oneMhc(span, m.c.hidden_size, false) and opts.fuseMhc(span, m.c.hidden_size) and mlx.streamIsGpu(m.s),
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
            if (rotated) |arm| @tagName(arm) else if (f.rows > 16) prefill.Rotation.fixedName(fixed) else "none",
            suffix,
            m.pair_calls.index_split,
            if (prompt) |output| @tagName(output) else "full",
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
    if (m.pair_options.mtp_depth != 0 and f.mode == .prefill)
        try @import("mtp_live.zig").prefill(&g, m, st.slots.positions[0], ids, h);
    if (probing) try probe.run(m, ids, h, st.slots.positions[0], &routes);
    if (f.logits != .none) {
        const rows: c_int = if (prompt == .last_row) 1 else @intCast(f.rows);
        const input = if (f.logits == .last_row and rows > 1) try g.sliceAxis(h, 1, rows - 1, rows) else h;
        out.logits = .{ .ctx = g.escape(try head(&g, m, input)).ctx };
    } else if (!f.want_hidden) try mlx.check(mlx.mlx_array_eval(h));
    if (m.profile) |p| p.report(m.dist.?.rank, st.slots.positions[0], f.rows);
    if (f.rows == 1 and pos > 0 and std.math.isPowerOfTwo(pos) and @import("../../env.zig").on(.STEP_TRACE)) {
        var peak: usize = 0;
        if (mlx.mlx_get_peak_memory(&peak) == 0)
            log.info("[glm5-decode] rank={d} pos={d} peak_bytes={d}\n", .{ m.dist.?.rank, pos, peak });
    }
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
test "glm5_next pair: KDA prefetch uses only complete 64 KiB groups" {
    const t = std.testing;
    const bytes = 12288 * 4096 * 2;
    for ([_]u32{ 0, 24, 32, 40 }) |mb| try t.expectEqual(@as(c_int, @intCast(mb * 16)), prefetch.groups(mb, bytes));
    try t.expectEqual(1, prefetch.groups(40, 98304));
    try t.expectEqual(0, prefetch.groups(40, 65535));
    try t.expectEqual(1536, prefetch.groups(std.math.maxInt(u32), bytes));
}

test "glm5_next pair: sum16 sends only a one-row BF16 KDA partial unchanged" {
    const t = std.testing;
    for ([_]bool{ false, true }) |enabled| {
        const o: Options = .{ .kda_sum16 = enabled };
        inline for (std.enums.values(SumKind)) |kind| {
            for ([_]c_int{ 1, 2, 17 }) |n| {
                try t.expectEqual(mlx.mlx_dtype.float32, sumDtype(o, n, kind, .float32));
                const narrow = enabled and kind == .kda and n == 1;
                try t.expectEqual(if (narrow) mlx.mlx_dtype.bfloat16 else .float32, sumDtype(o, n, kind, .bfloat16));
            }
        }
    }
}

test "glm5_next pair: sum16 matches the wide KDA path at every signed subnormal" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const Peer = struct {
        fn add(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
            if (mlx.mlx_array_dtype(.{ .ctx = x.ctx }) != mlx.mlx_array_dtype(.{ .ctx = ctx })) return .named(.failed, "wire dtype");
            const cs = mlx.mlx_default_cpu_stream_new();
            defer _ = mlx.mlx_stream_free(cs);
            var y = mlx.mlx_array_new();
            if (mlx.mlx_add(&y, .{ .ctx = x.ctx }, .{ .ctx = ctx }, cs) != 0) {
                _ = mlx.mlx_array_free(y);
                return .named(.failed, "add");
            }
            out.ctx = y.ctx;
            return .ok;
        }
    };
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(std.testing.allocator, s);
    defer g.deinit();
    // Cancel two normals down to 0..127 units of 2^-133 with either sign.
    var a: [4096]u16 = undefined;
    var b: [4096]u16 = undefined;
    for (&a, &b, 0..) |*x, *y, i| {
        const sign: u16 = if (i & 128 == 0) 0 else 0x8000;
        x.* = sign | 0x0080 | @as(u16, @intCast(i % 128));
        y.* = sign ^ 0x8080;
    }
    const part = try g.adopt(mlx.mlx_array_new_data(&a, &.{ 1, 1, a.len }, 3, .bfloat16));
    const peer = try g.adopt(mlx.mlx_array_new_data(&b, &.{ 1, 1, b.len }, 3, .bfloat16));
    var m = trunk.Model{
        .c = undefined,
        .s = s,
        .caps = .{},
        .embed = .{},
        .head = .{},
        .final_norm = .{},
        .dist = .{ .world_size = 2, .all_sum = Peer.add, .all_gather = undefined },
    };
    m.dist.?.ctx = (try g.astype(peer, .float32)).ctx;
    const wide = try sum(&g, &m, part, 1, 0, .kda);
    const saved = sum16_engaged;
    defer sum16_engaged = saved;
    m.pair_options.kda_sum16 = true;
    m.dist.?.ctx = peer.ctx;
    const narrow = try sum(&g, &m, part, 1, 0, .kda);
    try @import("../../mlx/ops.zig").evalMany(&.{ wide, narrow });
    try std.testing.expectEqualSlices(u16, mlx.mlx_array_data_bfloat16(wide).?[0..a.len], mlx.mlx_array_data_bfloat16(narrow).?[0..a.len]);
}

test {
    _ = probe;
    _ = Dense;
    _ = @import("../../sdk/bases/kda_hybrid/pair_state.zig");
}

test "glm5_next pair: live MTP commits exactly the greedy prefix, leaves stops pending and rejects split votes" {
    const t = std.testing;
    const live = @import("mtp_live.zig");
    for (0..max_rows) |d| for (0..d + 1) |a| {
        var votes: [2 * max_rows - 1]u32 = undefined;
        for (&votes, 2..) |*id, n| id.* = @intCast(n);
        for (0..a) |i| votes[d + i] = votes[i];
        const ids = votes[0 .. 2 * d + 1];
        const r = try live.decide(10, 1, ids, ids, ids[d..], &.{});
        try t.expectEqual(a + 1, r.n);
        try t.expectEqual(11 + a, r.position);
        try t.expectEqual(a, r.accepted);
        try t.expectEqualSlices(u32, votes[0..a], r.tokens[1..r.n]);
        try t.expectEqual(votes[d + a], r.next_token);
        if (a > 0) {
            const stop = try live.decide(10, 1, ids, ids, ids[d..], &.{2});
            try t.expectEqual(1, stop.n);
            try t.expectEqual(2, stop.next_token);
        }
        var changed = votes;
        for (0..ids.len) |i| {
            changed[i] ^= 1;
            try t.expectError(error.GlmPairIdMismatch, live.decide(10, 1, ids, changed[0..ids.len], ids[d..], &.{}));
            changed[i] ^= 1;
        }
    };
}

test "glm5_next pair: live MTP transports each row before rounding even with BF16 prefill" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(t.allocator, s);
    defer g.deinit();
    const x = try g.adopt(mlx.mlx_array_new_data(&[_]f32{ 1.003, -1.003, 1, -1 }, &.{ 4, 1 }, 2, .float32));
    const y = try g.adopt(mlx.mlx_array_new_data(&[_]f32{ -1, 1, 0, 0 }, &.{ 4, 1 }, 2, .float32));
    var opts: Options = .{ .bf16 = true, .kda_sum16 = true, .verifying = true };
    for (2..max_rows + 1) |n| {
        const rows: c_int = @intCast(n);
        inline for (.{ SumKind.expert, SumKind.attention, SumKind.dense }) |kind|
            try t.expectEqual(mlx.mlx_dtype.float32, sumDtype(opts, rows, kind, .float32));
        try t.expectEqual(mlx.mlx_dtype.bfloat16, sumDtype(opts, rows, .kda, .bfloat16));
    }
    const wide = try g.add(x, y);
    opts.verifying = false;
    const dt = sumDtype(opts, 4, .expert, .float32);
    const wrong = try g.astype(try g.add(try g.astype(x, dt), try g.astype(y, dt)), .float32);
    try @import("../../mlx/ops.zig").evalMany(&.{ wide, wrong });
    try t.expect(mlx.mlx_array_data_float32(wide).?[0] != mlx.mlx_array_data_float32(wrong).?[0]);
}

test "glm5_next pair: live MTP dense projections preserve one-row matrix products" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(t.allocator, s);
    defer g.deinit();
    var m: trunk.Model = undefined;
    m.s = s;
    m.pair_options = .{};
    const x = try g.adopt(mlx.mlx_array_new_data(&[_]f32{ 1, 3, 5, 7, 9, 11, 13, 15 }, &.{ 1, 4, 2 }, 3, .float32));
    const w = try g.adopt(mlx.mlx_array_new_data(&[_]f32{ 2, -1, 1, 2 }, &.{ 2, 2 }, 2, .float32));
    for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }) |dtype| {
        const wt = try g.transpose(try g.astype(w, dtype), &.{ 1, 0 });
        const input = try g.astype(x, dtype);
        for (2..5) |n| {
            const rows = try g.sliceAxis(input, 1, 0, @intCast(n));
            const out = try g.adopt(try @import("bf16_rows.zig").matmul(&m, rows, wt));
            const read = try g.astype(out, .float32);
            try mlx.check(mlx.mlx_array_eval(read));
            const want = [_]f32{ -1, 7, 3, 19, 7, 31, 11, 43 };
            try t.expectEqualSlices(f32, want[0 .. n * 2], mlx.mlx_array_data_float32(read).?[0 .. n * 2]);
        }
    }
}

test "glm5_next pair: copy rounds keep greedy IDs up to a stop and refuse one wrong worker ID" {
    const t = std.testing;
    const live = @import("mtp_live.zig");
    var votes: [31]u32 = undefined;
    for (0..16) |i| votes[15 + i] = @intCast(100 + i);
    @memcpy(votes[0..15], votes[15..30]);
    const stopped = try live.decide(10, 99, &votes, &votes, votes[15..], &.{108});
    try t.expectEqual(9, stopped.n);
    try t.expectEqual(108, stopped.next_token);
    try t.expectEqualSlices(u32, votes[15..23], stopped.tokens[1..stopped.n]);
    var worker = votes;
    worker[14] ^= 1;
    try t.expectError(error.GlmPairIdMismatch, live.decide(10, 99, &votes, &worker, votes[15..], &.{}));
}

test "glm5_next pair: live drafts and the probe keep every prompt row on both ranks" {
    const t = std.testing;
    var opts: Options = .{ .no_drain = true, .overlap = true, .last_rows = true };
    for ([_]abi.Logits{ .none, .last_row }) |logits| {
        const f: abi.Forward = .{ .mode = .prefill, .rows = 4096, .tokens = .{}, .logits = logits };
        for ([_]u8{ 0, 1, 2, 3 }) |depth| {
            opts.mtp_depth = depth;
            const output = promptOutput(opts, &f);
            try t.expectEqual(if (depth == 0) logits else abi.Logits.all_rows, output.?);
            try t.expectEqual(depth != 0, opts.lastRows(f.rows, output, true) == .all);
        }
        opts.mtp_depth = 0;
        opts.mtp_probe = true;
        try t.expectEqual(.all_rows, promptOutput(opts, &f).?);
        opts.mtp_probe = false;
    }
}
