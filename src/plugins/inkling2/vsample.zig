//! Fast GPU verify-tree sampling for Inkling 2:
//! 1. Inline softcap (`softcap * precise::tanh(raw / softcap)`) directly over raw bf16/f16/f32 LM-head logits.
//! 2. 2-launch all-greedy path (`sample_tree_mass` -> `vsample_tree_accept`), eliminating `search` and `draw`.
//! 3. Single-pass certified top-K sampled path (`sample_tree_mass` -> `vsample_tree_fast_draw`) with exact full-vocab
//!    fallback (`sample_tree_search` -> `sample_tree_draw` with `FAST=1`) for wide distributions.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const log = @import("../../sdk/util/log.zig");
const kernelSource = @import("../../mlx/kernels.zig").source;
const kernels = @import("kernels.zig");

const Graph = ops.Graph;
const Array = ops.Array;
const Dtype = ops.Dtype;
const Kernel = kernels.Kernel;

pub const num_shards: c_int = 16;
pub const topk_cap: c_int = 32;

pub var vsample_fast_draw_kernel: Kernel = .{
    .name = "msv_inkling2_vsample_fast_draw",
    .ins = &.{ "LPARAMS", "PMASS", "PCAND_VAL", "PCAND_ID", "SEEDS", "TMETA", "CANDS", "NEXT_Q", "DRAWS" },
    .outs = &.{ "SELECTED_FAST", "RSTATS" },
    .source = kernelSource("plugins/inkling2/kernels/vsample_tree_fast_draw.metal"),
};

pub var vsample_accept_kernel: Kernel = .{
    .name = "msv_inkling2_vsample_accept",
    .ins = &.{ "TOKENS", "PARENT", "PMASS", "ACCEPT_CAP", "STOPS", "N_STOPS" },
    .outs = &.{"RESULT"},
    .source = kernelSource("plugins/inkling2/kernels/vsample_tree_accept.metal"),
};

var vsample_engaged: bool = false;

pub fn allGreedy(lanes: []const kernels.SampleLane) bool {
    for (lanes) |l| {
        if (l.temperature > 0.0 and l.top_k != 1) return false;
    }
    return true;
}

/// Fused GPU-side token selection + tree walk with optional inline softcap (`softcap > 0`).
/// `suppress_mask`: unset, `[vocab]` for every lane, or `[B, 1, vocab]`, each lane's own.
/// Returns `RESULT [B, 2 + 2 * w]` int32: `{ accepted, next_token, path_rows[0..w-1], emitted_tokens[0..w-1] }`.
pub fn sampleAndAcceptTree(
    g: *Graph,
    logits: Array,
    vocab: c_int,
    softcap: f32,
    suppress_mask: Array,
    tokens: Array,
    parent: Array,
    lanes: []const kernels.SampleLane,
    w: c_int,
    stops: []const u32,
    tree_in: ?kernels.SampleTreeIn,
) !Array {
    const b: c_int = @intCast(lanes.len);
    const total_rows: c_int = b * w;
    const flat_logits = try g.reshape(logits, &.{ total_rows, -1 });
    const stride = ops.shape(flat_logits)[1];
    const dt = ops.dtype(flat_logits);
    const has_mask = suppress_mask.ctx != null;
    const mask = if (has_mask) suppress_mask else try g.zeros(&.{1}, .bool_);
    // The kernels' MASK: 0 = none, 1 = one for every lane, else the width of a lane's own.
    const mask_sh = if (has_mask) ops.shape(suppress_mask) else &[_]c_int{};
    const mask_arg: c_int = if (mask_sh.len < 2) @intFromBool(has_mask) else mask_sh[mask_sh.len - 1];
    const has_scap = softcap > 0.0;
    const sc_vals = [2]f32{ if (has_scap) softcap else 1.0, if (has_scap) 1.0 / softcap else 1.0 };
    const sc_param = try g.fromSlice(f32, &sc_vals, &.{2});

    var lp: [kernels.max_slots * 4]f32 = undefined;
    var seeds: [kernels.max_slots * 2]u32 = undefined;
    var caps: [kernels.max_slots]u32 = undefined;
    for (lanes, 0..) |l, i| {
        lp[i * 4 + 0] = l.temperature;
        lp[i * 4 + 1] = @floatFromInt(l.top_k);
        lp[i * 4 + 2] = l.top_p;
        lp[i * 4 + 3] = l.min_p;
        seeds[i * 2 + 0] = @truncate(l.seed);
        seeds[i * 2 + 1] = @truncate(l.seed >> 32);
        caps[i] = l.accept_cap;
    }
    const lparams = try g.fromSlice(f32, lp[0 .. lanes.len * 4], &.{ b, 4 });
    const cap_arr = try g.fromSlice(u32, caps[0..lanes.len], &.{b});

    var stop_buf: [16]i32 = @splat(-1);
    const n_stops: usize = @min(stops.len, stop_buf.len);
    for (stops[0..n_stops], stop_buf[0..n_stops]) |s_id, *dst| dst.* = @intCast(s_id);
    const stop_arr = try g.fromSlice(i32, &stop_buf, &.{@intCast(stop_buf.len)});
    const nstop_arr = try g.fromSlice(u32, &.{@intCast(n_stops)}, &.{1});

    const is_greedy = allGreedy(lanes);
    if (!vsample_engaged) {
        vsample_engaged = true;
        log.info("[vsample] inkling2 vsample engaged: dtype={s} scap={} greedy={} B={d} W={d} V={d} stride={d}\n", .{ @tagName(dt), has_scap, is_greedy, b, w, vocab, stride });
    }

    if (is_greedy) {
        const mass = try kernels.launchGrid(g, &kernels.sample_mass_kernel, &.{ flat_logits, mask, lparams, sc_param }, 3, .{
            .{ .shape = &.{ total_rows, num_shards, 5 }, .dtype = .float32 },
            kernels.unused,
            .{ .shape = &.{1}, .dtype = .int32 },
        }, .{ num_shards * 256, total_rows, 1 }, .{ 256, 1, 1 }, &.{
            .{ "T", .{ .dtype = dt } },
            .{ "V", .{ .int = vocab } },
            .{ "STRIDE", .{ .int = stride } },
            .{ "SHARDS", .{ .int = num_shards } },
            .{ "W", .{ .int = w } },
            .{ "MASK", .{ .int = mask_arg } },
            .{ "SCAP", .{ .int = @intFromBool(has_scap) } },
            .{ "FAST", .{ .int = 1 } },
            .{ "GREEDY", .{ .int = 1 } },
            .{ "TOPK_CAP", .{ .int = topk_cap } },
        });
        return (try kernels.launchGrid(g, &vsample_accept_kernel, &.{ tokens, parent, mass[0], cap_arr, stop_arr, nstop_arr }, 1, .{.{ .shape = &.{ b, 2 + 2 * w }, .dtype = .int32 }}, .{ b, 1, 1 }, .{ 1, 1, 1 }, &.{
            .{ "W", .{ .int = w } },
            .{ "SHARDS", .{ .int = num_shards } },
        }))[0];
    }

    const seed_arr = try g.fromSlice(u32, seeds[0 .. lanes.len * 2], &.{ b, 2 });
    const has_tree = tree_in != null;
    const ti: kernels.SampleTreeIn = tree_in orelse .{
        .tmeta = try g.zeros(&.{ total_rows, 2 }, .int32),
        .cands = try g.zeros(&.{ 1, 1, 1 }, .int32),
        .next_q = try g.zeros(&.{ 1, 1, 1 }, .float32),
        .draws = try g.zeros(&.{ total_rows, 4 }, .uint8),
        .r = 1,
        .k = 1,
    };

    const mass = try kernels.launchGrid(g, &kernels.sample_mass_kernel, &.{ flat_logits, mask, lparams, sc_param }, 3, .{
        .{ .shape = &.{ total_rows, num_shards, 5 }, .dtype = .float32 },
        .{ .shape = &.{ total_rows, num_shards, topk_cap }, .dtype = .float32 },
        .{ .shape = &.{ total_rows, num_shards, topk_cap }, .dtype = .int32 },
    }, .{ num_shards * 256, total_rows, 1 }, .{ 256, 1, 1 }, &.{
        .{ "T", .{ .dtype = dt } },
        .{ "V", .{ .int = vocab } },
        .{ "STRIDE", .{ .int = stride } },
        .{ "SHARDS", .{ .int = num_shards } },
        .{ "W", .{ .int = w } },
        .{ "MASK", .{ .int = mask_arg } },
        .{ "SCAP", .{ .int = @intFromBool(has_scap) } },
        .{ "FAST", .{ .int = 1 } },
        .{ "GREEDY", .{ .int = 0 } },
        .{ "TOPK_CAP", .{ .int = topk_cap } },
    });

    const fast = try kernels.launchGrid(g, &vsample_fast_draw_kernel, &.{ lparams, mass[0], mass[1], mass[2], seed_arr, ti.tmeta, ti.cands, ti.next_q, ti.draws }, 2, .{
        .{ .shape = &.{total_rows}, .dtype = .int32 },
        .{ .shape = &.{ total_rows, 4 }, .dtype = .float32 },
    }, .{ 256, total_rows, 1 }, .{ 256, 1, 1 }, &.{
        .{ "V", .{ .int = vocab } },
        .{ "SHARDS", .{ .int = num_shards } },
        .{ "W", .{ .int = w } },
        .{ "TOPK_CAP", .{ .int = topk_cap } },
        .{ "TREE", .{ .int = @intFromBool(has_tree) } },
        .{ "R", .{ .int = ti.r } },
        .{ "K", .{ .int = ti.k } },
    });

    const vrow = (try kernels.launchGrid(g, &kernels.sample_search_kernel, &.{ flat_logits, mask, lparams, fast[1], sc_param, fast[0] }, 1, .{.{ .shape = &.{ total_rows, 4 }, .dtype = .float32 }}, .{ 256, total_rows, 1 }, .{ 256, 1, 1 }, &.{
        .{ "T", .{ .dtype = dt } },
        .{ "V", .{ .int = vocab } },
        .{ "STRIDE", .{ .int = stride } },
        .{ "SHARDS", .{ .int = 1 } },
        .{ "W", .{ .int = w } },
        .{ "MASK", .{ .int = mask_arg } },
        .{ "SCAP", .{ .int = @intFromBool(has_scap) } },
        .{ "FAST", .{ .int = 1 } },
    }))[0];

    const selected = (try kernels.launchGrid(g, &kernels.sample_draw_kernel, &.{ flat_logits, mask, lparams, vrow, seed_arr, ti.tmeta, ti.cands, ti.next_q, ti.draws, sc_param, fast[0] }, 1, .{.{ .shape = &.{total_rows}, .dtype = .int32 }}, .{ 256, total_rows, 1 }, .{ 256, 1, 1 }, &.{
        .{ "T", .{ .dtype = dt } },
        .{ "V", .{ .int = vocab } },
        .{ "STRIDE", .{ .int = stride } },
        .{ "W", .{ .int = w } },
        .{ "MASK", .{ .int = mask_arg } },
        .{ "SCAP", .{ .int = @intFromBool(has_scap) } },
        .{ "FAST", .{ .int = 1 } },
        .{ "TREE", .{ .int = @intFromBool(has_tree) } },
        .{ "R", .{ .int = ti.r } },
        .{ "K", .{ .int = ti.k } },
    }))[0];

    return (try kernels.launchGrid(g, &kernels.accept_tree_kernel, &.{ tokens, parent, selected, cap_arr, stop_arr, nstop_arr }, 1, .{.{ .shape = &.{ b, 2 + 2 * w }, .dtype = .int32 }}, .{ b, 1, 1 }, .{ 1, 1, 1 }, &.{
        .{ "W", .{ .int = w } },
    }))[0];
}

// ── tests ──

const testing = std.testing;

// Bar: raw bf16 logits + inline softcap match f32 pre-softcapped logits on greedy argmax, certified top-k/top-p/min-p
// support, and flat-distribution full-vocab fallback.
test "inkling2 vsample: inline bf16 softcap, 2-launch greedy, certified fast-path, and wide fallback parity" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    var g = Graph.init(a, s);
    defer g.deinit();

    const V: c_int = 4096;
    const STRIDE: c_int = 4128; // padded like 200058 -> 201024
    const W: c_int = 6;
    const softcap: f32 = 30.0;

    var raw_f32 = try a.alloc(f32, @intCast(W * STRIDE));
    defer a.free(raw_f32);
    var prng = std.Random.DefaultPrng.init(0x7319);
    const rng = prng.random();
    for (raw_f32) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 6.0;
    // Plant strong peaks on each row (plus a decoy in the padded tail >= V that must be ignored).
    const peaks = [6]usize{ 17, 1029, 2048, 3333, 512, 4095 };
    for (0..W) |r| {
        raw_f32[r * @as(usize, @intCast(STRIDE)) + peaks[r]] = 42.0;
        raw_f32[r * @as(usize, @intCast(STRIDE)) + @as(usize, @intCast(V)) + 5] = 99.0;
    }
    const raw_bf16 = try g.astype(try g.fromSlice(f32, raw_f32, &.{ W, STRIDE }), .bfloat16);
    const capped_f32 = try g.mulScalar(try g.tanh(try g.mulScalar(try g.astype(try g.sliceAxis(raw_bf16, 1, 0, V), .float32), 1.0 / softcap)), softcap);

    const toks = try g.fromSlice(i32, &.{ 5, @intCast(peaks[0]), @intCast(peaks[1]), @intCast(peaks[2]), @intCast(peaks[3]), 99 }, &.{ 1, W });
    const pars = try g.fromSlice(i32, &.{ -1, 0, 1, 2, 3, 4 }, &.{ 1, W });

    // 1. 2-launch greedy with raw bf16 + inline softcap vs f32 pre-softcapped.
    {
        const lane = [_]kernels.SampleLane{.{ .temperature = 0.0, .accept_cap = 5 }};
        const got = try sampleAndAcceptTree(&g, raw_bf16, V, softcap, .{}, toks, pars, &lane, W, &.{}, null);
        const ref = try sampleAndAcceptTree(&g, capped_f32, V, 0.0, .{}, toks, pars, &lane, W, &.{}, null);
        try ops.evalMany(&.{ got, ref });
        const gd = mlx.mlx_array_data_int32(got).?;
        const rd = mlx.mlx_array_data_int32(ref).?;
        const n_out: usize = @intCast(2 + 2 * W);
        for (0..n_out) |i| try testing.expectEqual(rd[i], gd[i]);
        try testing.expectEqual(@as(i32, 4), gd[0]);
        try testing.expectEqual(@as(i32, @intCast(peaks[4])), gd[1]);
    }

    // 2. Certified fast-path sampled (top_k=20, top_p=0.95, temp=0.7) vs f32 pre-softcapped:
    //    must land strictly inside the exact top-20 support and never pick padded tail >= V.
    {
        try ops.eval(capped_f32);
        const cap_data = mlx.mlx_array_data_float32(capped_f32).?;
        const lane = [_]kernels.SampleLane{.{ .temperature = 0.7, .top_k = 20, .top_p = 0.95, .min_p = 0.0, .seed = 0x12345678, .accept_cap = 5 }};
        const got = try sampleAndAcceptTree(&g, raw_bf16, V, softcap, .{}, toks, pars, &lane, W, &.{}, null);
        try ops.eval(got);
        const gd = mlx.mlx_array_data_int32(got).?;
        const acc_n: usize = @intCast(gd[0]);
        const last_row: usize = @intCast(gd[2 + acc_n]);
        try testing.expect(gd[1] >= 0 and gd[1] < V);
        // Verify gd[1] is strictly within the exact top-20 logits of `last_row`.
        const row_slice = cap_data[last_row * @as(usize, @intCast(V)) .. (last_row + 1) * @as(usize, @intCast(V))];
        const picked_val = row_slice[@intCast(gd[1])];
        var higher: usize = 0;
        for (row_slice) |lv| {
            if (lv > picked_val + 1e-4) higher += 1;
        }
        try testing.expect(higher < 20);
    }

    // 3. Flat distribution forcing fallback (temp=5.0, top_k=0, top_p=0.99 over V=4096):
    //    fast_draw must emit -1 (engaging fallback), and sampleAndAcceptTree must resolve in [0, V).
    {
        const flat_buf = try a.alloc(f32, @intCast(W * STRIDE));
        defer a.free(flat_buf);
        for (flat_buf, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.01;
        const flat_bf16 = try g.astype(try g.fromSlice(f32, flat_buf, &.{ W, STRIDE }), .bfloat16);
        const mask = try g.zeros(&.{1}, .bool_);
        const lp = try g.fromSlice(f32, &.{ 5.0, 0.0, 0.99, 0.0 }, &.{ 1, 4 });
        const sc = try g.fromSlice(f32, &.{ softcap, 1.0 / softcap }, &.{2});
        const fmass = try kernels.launchGrid(&g, &kernels.sample_mass_kernel, &.{ flat_bf16, mask, lp, sc }, 3, .{
            .{ .shape = &.{ W, num_shards, 5 }, .dtype = .float32 },
            .{ .shape = &.{ W, num_shards, topk_cap }, .dtype = .float32 },
            .{ .shape = &.{ W, num_shards, topk_cap }, .dtype = .int32 },
        }, .{ num_shards * 256, W, 1 }, .{ 256, 1, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } }, .{ "V", .{ .int = V } }, .{ "STRIDE", .{ .int = STRIDE } },
            .{ "SHARDS", .{ .int = num_shards } }, .{ "W", .{ .int = W } }, .{ "MASK", .{ .int = 0 } },
            .{ "SCAP", .{ .int = 1 } }, .{ "FAST", .{ .int = 1 } }, .{ "GREEDY", .{ .int = 0 } }, .{ "TOPK_CAP", .{ .int = topk_cap } },
        });
        const ffast = try kernels.launchGrid(&g, &vsample_fast_draw_kernel, &.{
            lp, fmass[0], fmass[1], fmass[2], try g.fromSlice(u32, &.{ 0xdeadbeef, 0 }, &.{ 1, 2 }),
            try g.zeros(&.{ W, 2 }, .int32), try g.zeros(&.{ 1, 1, 1 }, .int32),
            try g.zeros(&.{ 1, 1, 1 }, .float32), try g.zeros(&.{ W, 4 }, .uint8),
        }, 2, .{
            .{ .shape = &.{W}, .dtype = .int32 },
            .{ .shape = &.{ W, 4 }, .dtype = .float32 },
        }, .{ 256, W, 1 }, .{ 256, 1, 1 }, &.{
            .{ "V", .{ .int = V } }, .{ "SHARDS", .{ .int = num_shards } }, .{ "W", .{ .int = W } },
            .{ "TOPK_CAP", .{ .int = topk_cap } }, .{ "TREE", .{ .int = 0 } }, .{ "R", .{ .int = 1 } }, .{ "K", .{ .int = 1 } },
        });
        const lane = [_]kernels.SampleLane{.{ .temperature = 5.0, .top_k = 0, .top_p = 0.99, .min_p = 0.0, .seed = 0xdeadbeef, .accept_cap = 5 }};
        const got = try sampleAndAcceptTree(&g, flat_bf16, V, softcap, .{}, toks, pars, &lane, W, &.{}, null);
        try ops.evalMany(&.{ ffast[0], got });
        const sf = mlx.mlx_array_data_int32(ffast[0]).?;
        for (0..@intCast(W)) |r| try testing.expectEqual(@as(i32, -1), sf[r]);
        const gd = mlx.mlx_array_data_int32(got).?;
        try testing.expect(gd[1] >= 0 and gd[1] < V);
    }

    // 4. 200k-vocab realistic LLM logits (temp=0.7, top_p=0.95, top_k=0) MUST hit the certified fast path
    //    (SELECTED_FAST >= 0 on every row, proving binary-search tight floor eliminates TOPK_CAP overflow).
    {
        const V200: c_int = 200058;
        const S200: c_int = 201024;
        const buf200 = try a.alloc(f32, @intCast(W * S200));
        defer a.free(buf200);
        for (buf200, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 251)) - 125)) * 0.04;
        for (0..W) |r| {
            const base = r * @as(usize, @intCast(S200));
            for (0..12) |k| buf200[base + k * 15000 + 7] = 16.0 - @as(f32, @floatFromInt(k)) * 0.4;
        }
        const lg200 = try g.astype(try g.fromSlice(f32, buf200, &.{ W, S200 }), .bfloat16);
        const mask = try g.zeros(&.{1}, .bool_);
        const lp = try g.fromSlice(f32, &.{ 0.7, 0.0, 0.95, 0.0 }, &.{ 1, 4 });
        const sc = try g.fromSlice(f32, &.{ 30.0, 1.0 / 30.0 }, &.{2});
        const mass = try kernels.launchGrid(&g, &kernels.sample_mass_kernel, &.{ lg200, mask, lp, sc }, 3, .{
            .{ .shape = &.{ W, num_shards, 5 }, .dtype = .float32 },
            .{ .shape = &.{ W, num_shards, topk_cap }, .dtype = .float32 },
            .{ .shape = &.{ W, num_shards, topk_cap }, .dtype = .int32 },
        }, .{ num_shards * 256, W, 1 }, .{ 256, 1, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } }, .{ "V", .{ .int = V200 } }, .{ "STRIDE", .{ .int = S200 } },
            .{ "SHARDS", .{ .int = num_shards } }, .{ "W", .{ .int = W } }, .{ "MASK", .{ .int = 0 } },
            .{ "SCAP", .{ .int = 1 } }, .{ "FAST", .{ .int = 1 } }, .{ "GREEDY", .{ .int = 0 } }, .{ "TOPK_CAP", .{ .int = topk_cap } },
        });
        const seeds = try g.fromSlice(u32, &.{ 1234, 5678 }, &.{ 1, 2 });
        const fast = try kernels.launchGrid(&g, &vsample_fast_draw_kernel, &.{
            lp, mass[0], mass[1], mass[2], seeds,
            try g.zeros(&.{ W, 2 }, .int32), try g.zeros(&.{ 1, 1, 1 }, .int32),
            try g.zeros(&.{ 1, 1, 1 }, .float32), try g.zeros(&.{ W, 4 }, .uint8),
        }, 2, .{
            .{ .shape = &.{W}, .dtype = .int32 },
            .{ .shape = &.{ W, 4 }, .dtype = .float32 },
        }, .{ 256, W, 1 }, .{ 256, 1, 1 }, &.{
            .{ "V", .{ .int = V200 } }, .{ "SHARDS", .{ .int = num_shards } }, .{ "W", .{ .int = W } },
            .{ "TOPK_CAP", .{ .int = topk_cap } }, .{ "TREE", .{ .int = 0 } }, .{ "R", .{ .int = 1 } }, .{ "K", .{ .int = 1 } },
        });
        try ops.eval(fast[0]);
        const sf = mlx.mlx_array_data_int32(fast[0]).?;
        for (0..W) |r| try testing.expect(sf[r] >= 0 and sf[r] < V200);
    }
}

// Bar: lanes with masks of their own pick each under its own, greedy, by the certified draw and by the full scan of a flat row.
test "inkling2 vsample: each lane picks under its own mask" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const a = testing.allocator;
    var g = Graph.init(a, mlx.gpuStream());
    defer g.deinit();
    const V = 4096;
    const W = 2;
    // Lane 0 never says the lower half of the words, lane 1 never the upper half.
    const off = try a.alloc(bool, 2 * V);
    defer a.free(off);
    for (off, 0..) |*x, i| x.* = (i / V == 0) == (i % V < V / 2);
    const masks = try g.fromSlice(bool, off, &.{ 2, 1, V });
    const peaks = [2]usize{ 3000, 100 };
    const rows = try a.alloc(f32, 2 * W * V);
    defer a.free(rows);
    // Greedy; drawn where a lane has one likely word; drawn where all words are alike.
    for ([_]kernels.SampleLane{ .{ .accept_cap = 1 }, .{ .temperature = 0.7, .top_p = 0.95, .accept_cap = 1 }, .{ .temperature = 5, .top_p = 0.99, .accept_cap = 1 } }, 0..) |way, i| {
        for (rows, 0..) |*x, k| x.* = if (i < 2 and std.mem.indexOfScalar(usize, &peaks, k % V) != null) 16 else @as(f32, @floatFromInt(k % 7)) * 0.01;
        const logits = try g.fromSlice(f32, rows, &.{ 2 * W, V });
        const ids = try g.fromSlice(i32, &.{ 5, 1, 5, 4000 }, &.{ 2, W });
        const parent = try g.fromSlice(i32, &.{ -1, 0, -1, 0 }, &.{ 2, W });
        for (0..8) |seed| {
            var lanes = [2]kernels.SampleLane{ way, way };
            for (&lanes, 0..) |*l, k| l.seed = 2 * seed + k + 1;
            const got = try sampleAndAcceptTree(&g, logits, V, 0, masks, ids, parent, &lanes, W, &.{}, null);
            try ops.eval(got);
            const r = mlx.mlx_array_data_int32(got).?;
            for (0..2, peaks) |k, peak| {
                // Its one draft is a word it never says.
                try testing.expectEqual(@as(i32, 0), r[k * (2 + 2 * W)]);
                const next: usize = @intCast(r[k * (2 + 2 * W) + 1]);
                try testing.expect(!off[k * V + next]);
                if (i < 2) try testing.expectEqual(peak, next);
            }
        }
    }
}

// Bar: a drawing lane with a mask of its own, the group's first or last, walks its draft tree as if its words had no logit, by the
// certified draw and by the full scan, and every other lane, one of them greedy, walks as in a group without a mask.
test "inkling2 vsample: a lane's own mask holds in a sampled draft tree" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const a = testing.allocator;
    var g = Graph.init(a, mlx.gpuStream());
    defer g.deinit();
    const V = 4096;
    const B = 4;
    const W = 6;
    const K = 16;
    const n_out = 2 + 2 * W;
    const parent = [W]i32{ -1, 0, 0, 1, 1, 2 };
    const depth = [W]usize{ 0, 1, 1, 2, 2, 2 };
    // The likelier of the plain words and some of the candidates: a cut that reads another lane's mask falls elsewhere.
    var never: [V]bool = undefined;
    for (&never, 0..) |*x, v| x.* = v % 7 > 3;
    // The drafter's candidates by depth, in every shard, and its odds for them.
    var cands: [B * 2 * K]i32 = undefined;
    for (&cands, 0..) |*id, i| id.* = @intCast(i % K * (V / K) + 3 * (i / K % 2) + 1);
    var odds: [B * W * K]f32 = undefined;
    var odds_sum: f32 = 0;
    for (0..K) |k| odds_sum += 1 / @as(f32, @floatFromInt(k + 2));
    for (&odds, 0..) |*q, i| q.* = 1 / (@as(f32, @floatFromInt(i % K + 2)) * odds_sum);
    var meta: [B * W * 2]i32 = @splat(0);
    var parents: [B * W]i32 = undefined;
    for (0..B * W) |r| {
        meta[2 * r] = @intCast(depth[r % W]);
        parents[r] = parent[r % W];
    }
    const plain = try a.alloc(f32, B * W * V);
    defer a.free(plain);
    const cut = try a.alloc(f32, B * W * V);
    defer a.free(cut);
    const lane_masks = try a.alloc(bool, B * V);
    defer a.free(lane_masks);
    // The candidates hold nearly all the mass; or two thirds, and the cut lies among thousands of like words.
    for ([_]kernels.SampleLane{ .{ .temperature = 0.7, .top_p = 0.95 }, .{ .temperature = 5, .top_p = 0.9 } }, [_]f32{ 12, 28 }) |way, high| for ([_]usize{ 0, B - 1 }) |own| {
        for (plain, cut, 0..) |*x, *y, i| {
            const v = i % V;
            const lane = i / (W * V);
            x.* = @as(f32, @floatFromInt(v % 7)) * 0.01;
            if (v % (V / K) == 1 or v % (V / K) == 4) x.* += high + @as(f32, @floatFromInt(v / (V / K) % 5)) * 0.3;
            y.* = if (lane == own and never[v]) -std.math.inf(f32) else x.*;
        }
        for (lane_masks, 0..) |*x, i| x.* = i / V == own and never[i % V];
        const masks = try g.fromSlice(bool, lane_masks, &.{ B, 1, V });
        const whole = try g.fromSlice(f32, plain, &.{ B * W, V });
        const without = try g.fromSlice(f32, cut, &.{ B * W, V });
        var kept: usize = 0;
        var moved: usize = 0;
        for (0..48) |seed| {
            var sg = g.scope();
            defer sg.deinit();
            var tokens: [B * W]i32 = undefined;
            var draws: [B * W * 4]u8 = @splat(255);
            var lanes: [B]kernels.SampleLane = @splat(way);
            for (0..B) |b| {
                const s = 11 * seed + 5 * b;
                const picks = [W - 1]usize{ s % K, (5 * s + 3) % K, (s + 7) % K, (5 * s + 4) % K, (3 * s + 1) % K };
                tokens[b * W] = 5;
                for (picks, 1..) |k, r| {
                    const from: usize = @intCast(parent[r]);
                    tokens[b * W + r] = cands[(b * 2 + depth[from]) * K + k];
                    draws[(b * W + from) * 4 + @intFromBool(r == 2 or r == 4)] = @intCast(k);
                }
                lanes[b].seed = 97 * seed + b + 1;
                lanes[b].accept_cap = W - 1;
            }
            lanes[1].temperature = 0;
            const tree: kernels.SampleTreeIn = .{
                .tmeta = try sg.fromSlice(i32, &meta, &.{ B * W, 2 }),
                .cands = try sg.fromSlice(i32, &cands, &.{ B, 2, K }),
                .next_q = try sg.fromSlice(f32, &odds, &.{ B, W, K }),
                .draws = try sg.adopt(mlx.mlx_array_new_data(&draws, &[_]c_int{ B, W, 4 }, 3, .uint8)),
                .r = 2,
                .k = K,
            };
            const ids = try sg.fromSlice(i32, &tokens, &.{ B, W });
            const up = try sg.fromSlice(i32, &parents, &.{ B, W });
            var said: [3][]const i32 = undefined;
            for (&said, [_]Array{ whole, without, whole }, [_]Array{ masks, .{}, .{} }) |*out, logits, mask| {
                const got = try sampleAndAcceptTree(&sg, logits, V, 0, mask, ids, up, &lanes, W, &.{}, tree);
                try ops.eval(got);
                out.* = mlx.mlx_array_data_int32(got).?[0 .. B * n_out];
            }
            try testing.expectEqualSlices(i32, said[1], said[0]);
            kept += @intCast(said[0][own * n_out]);
            moved += @intFromBool(!std.mem.eql(i32, said[2][own * n_out ..][0..n_out], said[0][own * n_out ..][0..n_out]));
        }
        // The masked lane keeps drafts of its tree, and its mask changes what it says.
        try testing.expect(kept > 0 and moved > 0);
    };
}
