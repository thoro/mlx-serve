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
        const q = try g.adopt(try fp.quantizeFor(row, false, if (m.pair_options.direct) .direct else .baseline, m.s));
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

pub fn ffn(m: *const trunk.Model, mlp: *const @FieldType(trunk.Layer, "mlp"), x: Array, li: usize, routes: ?*probe.Routes) !Array {
    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    const rows = mlx.getShape(x)[1];
    const row = try g.reshape(x, &.{ rows, -1 });
    const mode = if (sharedQuant(rows)) m.pair_options.gemm(@intCast(rows), device.naxAvailable()) else .baseline;
    const dense: fp.Gemm = if (mode == .direct) .direct else .baseline;
    const y = switch (mlp.*) {
        .dense => |*w| blk: {
            const local = try densePartials(&g, m, row, w, .{ .mode = dense, .dtype = transport(m.pair_options, rows) });
            if (m.profile) |p| try p.mark(.dense_mlp, &.{local});
            break :blk try sum(&g, m, local, rows, li, .dense);
        },
        .moe => |*w| blk: {
            const route = w.route.sigmoid_bias;
            const k: c_int = @intCast(w.top_k);
            const exact = m.pair_options.verifying and rows > 1;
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
            const weights = scores[0];
            if (routes) |r| try r.record(ids);
            if (m.profile) |p| try p.mark(.moe_router, &.{ ids, weights });
            const down = if (exact) try verifyExperts(&g, m, li, w, row, ids, rows, k) else normal: {
                // The shared and routed gate inputs have identical packed blocks above GEMV width.
                const q = if (sharedQuant(rows)) try g.adopt(try fp.quantizeFor(row, true, mode, m.s)) else null;
                if (q) |input| if (m.profile) |p| try p.mark(.moe_quant, &.{input});
                const routed = try partials(&g, row, ids, w, .{ .profile = m.profile, .quant = q, .mode = mode });
                const shared = try densePartials(&g, m, row, &w.shared.?, .{ .profile = m.profile, .quant = q, .mode = dense });
                if (rows > 1) {
                    // Weight the F32 slots locally before narrowing the combined vector for transport.
                    const local = if (m.pair_options.combine(@intCast(rows)))
                        try g.adopt(try moe.combine(m.s, routed, weights, shared, transport(m.pair_options, rows)))
                    else
                        try moe.combineOps(&g, routed, weights, shared);
                    if (m.profile) |p| try p.mark(.moe_combine, &.{local});
                    break :blk try sum(&g, m, local, rows, li, .expert);
                }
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

pub fn forward(m: *trunk.Model, f: *const abi.Forward, out: *abi.ForwardOut) !void {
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
    var profile: Profile = undefined;
    if (f.rows > 1) {
        const opts = m.pair_options;
        const mode = opts.gemm(f.rows, device.naxAvailable());
        log.info("[glm5-prefill] rank={d} pos={d} rows={d} bf16={} split={d} profile={} nax={} tile={d} routed={s} combine={}\n", .{
            m.dist.?.rank, st.slots.positions[0], f.rows, opts.bf16, opts.split(f.rows), opts.profile, device.naxAvailable(), mode.tile(), @tagName(mode), opts.combine(f.rows),
        });
        if (opts.profile) {
            profile = .{};
            try profile.start(m.s);
            m.profile = &profile;
        }
    }
    defer if (m.profile) |p| {
        p.deinit();
        m.profile = null;
    };
    const local = try g.adopt(try host.tokenIds(f));
    // Keep the CPU sum and its GPU embedding consumer in the same layer-zero submission.
    const ids = if (queued) try collective(&g, &m.dist.?, local, false) else local;
    const h = try g.adopt(try fwd.hidden(m, &st, ids));
    if (m.profile) |p| try p.mark(.final_norm, &.{h});
    if (m.pair_options.mtp_depth != 0 and f.mode == .prefill)
        try @import("mtp_live.zig").prefill(&g, m, st.slots.positions[0], ids, h);
    if (probing) try probe.run(m, ids, h, st.slots.positions[0], &routes);
    if (f.logits != .none) {
        const rows: c_int = @intCast(f.rows);
        const input = if (f.logits == .last_row and rows > 1) try g.sliceAxis(h, 1, rows - 1, rows) else h;
        out.logits = .{ .ctx = g.escape(try head(&g, m, input)).ctx };
    } else if (!f.want_hidden) try mlx.check(mlx.mlx_array_eval(h));
    if (m.profile) |p| p.report(m.dist.?.rank, st.slots.positions[0], f.rows);
    const pos = st.slots.positions[0];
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
