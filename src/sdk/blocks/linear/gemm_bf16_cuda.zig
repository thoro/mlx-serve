//! BF16 GEMM y = x . W^T on MLX's CUDA backend through `mlx_fast_cuda_kernel` (no MLX rebuild): mma.sync
//! m16n8k16 with FP32 accumulation, cp.async multistage, CTA tiles grouped for L2 reuse. Written for GB10 (sm_121a)
//! prefill/embedding shapes: many rows, N % 256 == 0, K % 32 == 0.
//! Three epilogues:
//!   `.store`:    y = x . W^T.
//!   `.swiglu`:   silu(gate) * up as [rows, I] directly, from an 8-row interleaved gate_up weight (`interleaveGateUp`),
//!                bit for bit MLX's Sigmoid -> Multiply -> Multiply chain: the sigmoid is looked up in mlx_sigmoid's
//!                table of every bf16 pattern (`sigmoidTableFor`), whose rounding no re-implementation reproduces.
//!   `.swiglu_torch`: the same in PyTorch's order (silu in f32, rounded once, times up), looked up in a silu table.
//!                RMS error against f32 no larger than MLX's bf16 chain's on its test tensor (docs/CUDA.md).
//! And `qkvNormRope`: the joined q|k|v projection with q/k RMS norm + RoPE in the epilogue (MLX's rope arithmetic, the
//! norm summed in its own order).
//! The weight may carry a padded row stride (a [N, K] view of a [N, K + 64] buffer): the kernel reads it, so padding
//! costs no copy.
const std = @import("std");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../util/log.zig");
const embed_device = @import("../embed_device.zig");

const HEADER = kernelSource("kernels/linear/gemm_bf16_cuda_header.cu");
const SOURCE = kernelSource("kernels/linear/gemm_bf16_cuda.cu");
const SOURCE_SWIGLU = kernelSource("kernels/linear/gemm_bf16_cuda_swiglu.cu");
const SOURCE_QKROPE = kernelSource("kernels/linear/gemm_bf16_cuda_qkrope.cu");
const SOURCE_ROPE_CS = kernelSource("kernels/linear/gemm_bf16_cuda_rope_cs.cu");
const SOURCE_SILU_TABLE = kernelSource("kernels/linear/gemm_bf16_cuda_silu_table.cu");
const sigmoidTableFor = @import("../mlp/fused_activations.zig").sigmoidTableFor;

pub const Epilogue = enum(u2) {
    store = 0,
    swiglu = 1,
    /// `.swiglu` in PyTorch's order: silu in f32, rounded once, times up.
    swiglu_torch = 3,

    pub fn isSwiglu(e: Epilogue) bool {
        return e == .swiglu or e == .swiglu_torch;
    }
};

/// One CTA tile shape. Shared memory = stages * (bm + bn) * 32 * 2 bytes. raster 0 walks groups of group_n column
/// tiles (a weight panel stays in L2 while x streams); raster 1 walks groups of group_n row tiles across all N, with x
/// loaded evict_last and the weights evict_first (a block of x stays in L2 while the weights stream through once).
const Tile = struct { bm: c_int, bn: c_int, warps_m: c_int, warps_n: c_int, stages: c_int, group_n: c_int, raster: c_int };

/// 256x128 with four stages; the row-block raster for the wide K = 4,096 projections, the column-group raster for
/// narrow outputs and K = 12,288; SwiGLU takes 128x256 where 256-row tiles would pad more than 2 % of the rows.
const tiles = [_]Tile{
    .{ .bm = 256, .bn = 128, .warps_m = 4, .warps_n = 2, .stages = 4, .group_n = 8, .raster = 0 },
    .{ .bm = 256, .bn = 128, .warps_m = 4, .warps_n = 2, .stages = 4, .group_n = 8, .raster = 1 },
    .{ .bm = 128, .bn = 256, .warps_m = 2, .warps_n = 4, .stages = 4, .group_n = 16, .raster = 1 },
};

fn pick(epi: Epilogue, n: c_int, k: c_int, rows: c_int) usize {
    if (k > 4096 or n < 6144) return 0;
    const pad256 = @divFloor(rows + 255, 256) * 256 - rows;
    if (epi.isSwiglu() and pad256 * 50 > rows) return 2;
    return 1;
}

fn smemBytes(t: Tile) c_int {
    return t.stages * (t.bm + t.bn) * 32 * 2;
}
fn threads(t: Tile) c_int {
    return t.warps_m * t.warps_n * 32;
}

var kernels: [4][tiles.len]?mlx.mlx_fast_cuda_kernel = @splat(@splat(null));

fn kernel(epi: Epilogue, ti: usize) !mlx.mlx_fast_cuda_kernel {
    const slot = &kernels[@intFromEnum(epi)][ti];
    if (slot.*) |k| return k;
    const in_names = [_][*:0]const u8{ "x", "w", "sig" };
    const out_names = [_][*:0]const u8{"y"};
    const in_vec = mlx.mlx_vector_string_new_data(&in_names, if (epi == .store) 2 else 3);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&out_names, out_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const name: [*:0]const u8 = switch (epi) {
        .store => "msv_gemm_bf16_tn",
        .swiglu => "msv_gemm_bf16_tn_swiglu",
        .swiglu_torch => "msv_gemm_bf16_tn_swiglu_torch",
    };
    const source: [*:0]const u8 = switch (epi) {
        .store => SOURCE,
        .swiglu, .swiglu_torch => SOURCE_SWIGLU,
    };
    const k = mlx.mlx_fast_cuda_kernel_new(name, in_vec, out_vec, source, HEADER, false, smemBytes(tiles[ti]));
    if (k.ctx == null) return error.CudaKernelCreateFailed;
    slot.* = k;
    return k;
}

/// Fewer rows than this leave most SMs idle; MLX's own GEMM keeps those.
pub const MIN_ROWS = 1024;

/// The GPU the kernels were measured on (GB10, sm_121); elsewhere MLX's own GEMM serves.
pub fn deviceOk(s: mlx.mlx_stream) bool {
    return embed_device.measured(s);
}

/// Whether the kernel takes these operands: bf16, x [.., K] with >= MIN_ROWS rows, w [N, K] with N % 256 == 0 and
/// K % 32 == 0, whose real strides `wst` (an evaluated array's, or the swap of one's for its transpose) have a unit
/// inner stride and a row stride % 8 == 0. A lazy view's strides are provisional until eval, so they never decide.
/// x's layout and both operands' alignment are known only at eval: the kernel checks them there (`rows_ok` in the
/// header) and fills its outputs with NaN on any other. Every in-tree producer gives one: op outputs and the padded-row
/// kernels' views (`add_rms_cuda`, `swiglu_cuda`).
pub fn eligible(x: mlx.mlx_array, w: mlx.mlx_array, wst: [2]usize) bool {
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w) != .bfloat16) return false;
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(w);
    if (xs.len < 2 or ws.len != 2) return false;
    const k = ws[1];
    if (xs[xs.len - 1] != k or @rem(k, 32) != 0 or @rem(ws[0], 256) != 0) return false;
    if (wst[1] != 1 or wst[0] % 8 != 0 or wst[0] < @as(usize, @intCast(k))) return false;
    var rows: usize = 1;
    for (xs[0 .. xs.len - 1]) |d| rows *= @intCast(d);
    return rows >= MIN_ROWS;
}

/// `w`'s real strides: an evaluated array's; null (not taken) for a lazy one.
pub fn realStrides(w: mlx.mlx_array) ?[2]usize {
    if (mlx.getShape(w).len != 2) return null;
    const st = mlx.arrayStridesIfAvailable(w) orelse return null;
    return .{ st[0], st[1] };
}

/// x . w^T as [.., N] (`.store`) or silu(gate) * up as [.., N/2] (`.swiglu` / `.swiglu_torch`, w from `interleaveGateUp`);
/// null when not `eligible` or not on the measured GPU. `wst`: w's real strides (`realStrides`).
pub fn matmulT(x: mlx.mlx_array, w: mlx.mlx_array, wst: [2]usize, epi: Epilogue, s: mlx.mlx_stream) !?mlx.mlx_array {
    return run(x, w, wst, epi, s);
}

fn run(x: mlx.mlx_array, w: mlx.mlx_array, wst: [2]usize, epi: Epilogue, s: mlx.mlx_stream) !?mlx.mlx_array {
    if (!deviceOk(s)) return null;
    if (!eligible(x, w, wst)) return null;
    const xs = mlx.getShape(x);
    const n = mlx.getShape(w)[0];
    const k = mlx.getShape(w)[1];
    var rows: c_int = 1;
    for (xs[0 .. xs.len - 1]) |d| rows *= d;
    const out_n = if (epi.isSwiglu()) @divExact(n, 2) else n;

    var out_shape: [8]c_int = undefined;
    if (xs.len > out_shape.len) return null;
    @memcpy(out_shape[0..xs.len], xs);
    out_shape[xs.len - 1] = out_n;

    const ti = pick(epi, n, k, rows);
    const t = tiles[ti];
    const ntiles = @divFloor(rows + t.bm - 1, t.bm) * @divExact(n, t.bn);
    const config = mlx.mlx_fast_cuda_kernel_config_new();
    defer mlx.mlx_fast_cuda_kernel_config_free(config);
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(config, &out_shape, xs.len, .bfloat16));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(config, ntiles * threads(t), 1, 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(config, threads(t), 1, 1));
    const tmpl = [_]struct { [*:0]const u8, c_int }{
        .{ "N_", n },                .{ "K_", k },
        .{ "BM_", t.bm },            .{ "BN_", t.bn },
        .{ "WARPS_M_", t.warps_m },  .{ "WARPS_N_", t.warps_n },
        .{ "STAGES_", t.stages },    .{ "GROUP_N_", t.group_n },
        .{ "RASTER_", t.raster },    .{ "EPI_", @intFromEnum(epi) },
    };
    for (tmpl) |a| try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(config, a[0], a[1]));

    const third = switch (epi) {
        .store => x,
        .swiglu => try sigmoidTableFor(s, .bfloat16),
        .swiglu_torch => try siluTorchTable(s),
    };
    const ins = [_]mlx.mlx_array{ x, w, third };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, if (epi == .store) 2 else 3);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outs, try kernel(epi, ti), in_vec, config, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, outs, 0));
    if (!engaged_logged[@intFromEnum(epi)]) {
        engaged_logged[@intFromEnum(epi)] = true;
        log.info("[gemm-bf16-cuda] GEMM engaged: first call rows={d} N={d} K={d} epilogue={s} tile={d}x{d}\n", .{ rows, n, k, @tagName(epi), t.bm, t.bn });
    }
    return y;
}

/// Indexed by the epilogue; enum(u2) keeps every value below 4.
var engaged_logged: [4]bool = @splat(false);

/// The SwiGLU epilogue's weight: gate [I, K] and up [I, K] as [2I, K] with rows 16i..16i+7 = gate 8i..8i+7 and
/// 16i+8..16i+15 = up 8i..8i+7 (so one thread holds gate and up of the same output column). I % 128 == 0.
/// Pad the result's rows afterwards if wanted; the kernel reads w's row stride.
pub fn interleaveGateUp(gate: mlx.mlx_array, up: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    const gs = mlx.getShape(gate);
    if (gs.len != 2 or !std.mem.eql(c_int, gs, mlx.getShape(up)) or @rem(gs[0], 128) != 0) return error.BadGateUpShape;
    const shape3 = [_]c_int{ @divExact(gs[0], 8), 8, gs[1] };
    var gate3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate3);
    var up3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(up3);
    try mlx.check(mlx.mlx_reshape(&gate3, gate, &shape3, 3, s));
    try mlx.check(mlx.mlx_reshape(&up3, up, &shape3, 3, s));
    const parts = [_]mlx.mlx_array{ gate3, up3 };
    const v = mlx.mlx_vector_array_new_data(&parts, 2);
    defer _ = mlx.mlx_vector_array_free(v);
    var cat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cat);
    try mlx.check(mlx.mlx_concatenate_axis(&cat, v, 1, s)); // [I/8, 16, K]
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, cat, &[_]c_int{ gs[0] * 2, gs[1] }, 2, s));
    return out;
}

/// The outputs of `qkvNormRope`, each [B, S, heads, 128] (the caller views them head-major).
pub const QkvHeads = struct { q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array };

var qkrope_kernel: ?mlx.mlx_fast_cuda_kernel = null;
var rope_cs_kernel: ?mlx.mlx_fast_cuda_kernel = null;

fn makeKernel(name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, source: [*:0]const u8, smem: c_int) !mlx.mlx_fast_cuda_kernel {
    const in_vec = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_cuda_kernel_new(name, in_vec, out_vec, source, HEADER, false, smem);
    if (k.ctx == null) return error.CudaKernelCreateFailed;
    return k;
}

/// q, k, v from x [B, S, K] and the joined weight wqkv [(hq + 2 hk) * 128, K] (q rows, then k, then v): q and k
/// RMS-normed per 128-wide head with qw / kw [128] and `eps`, then roped (non-traditional, positions 0..S-1 per
/// text, `base`, `scale`), v as projected. Its norm sums in its own order: no further from f32 truth than MLX's matmul -> rms_norm -> rope chain.
pub fn qkvNormRope(x: mlx.mlx_array, wqkv: mlx.mlx_array, wst: [2]usize, qw: mlx.mlx_array, kw: mlx.mlx_array, eps: f32, base: f32, scale: f32, hq: c_int, hk: c_int, s: mlx.mlx_stream) !?QkvHeads {
    if (!deviceOk(s)) return null;
    const xs = mlx.getShape(x);
    if (xs.len != 3 or hq < 1 or hk < 1) return null;
    const n = mlx.getShape(wqkv)[0];
    if (n != (hq + 2 * hk) * 128 or !eligible(x, wqkv, wst)) return null;
    // The epilogue reads the norm vectors 16 bytes at a time: evaluated, unit stride (`normVector`; the kernel also
    // checks their alignment).
    for ([_]mlx.mlx_array{ qw, kw }) |a| {
        const sh = mlx.getShape(a);
        if (sh.len != 1 or sh[0] != 128 or mlx.mlx_array_dtype(a) != .bfloat16) return null;
        const st = mlx.arrayStridesIfAvailable(a) orelse return null;
        if (st[0] != 1) return null;
    }
    const b = xs[0];
    const seq = xs[1];
    const k = xs[2];
    const t = tiles[1]; // 256x128 row-block raster: a 128-column tile is one head

    const prm_host = [3]f32{ eps, std.math.log2(base), scale };
    const prm = mlx.mlx_array_new_data(&prm_host, &[_]c_int{3}, 1, .float32);
    defer _ = mlx.mlx_array_free(prm);

    // (cos, sin) [S, 64]
    if (rope_cs_kernel == null) rope_cs_kernel = try makeKernel("msv_rope_cs", &.{ "x", "prm" }, &.{"cs"}, SOURCE_ROPE_CS, 0);
    const cs = blk: {
        const config = mlx.mlx_fast_cuda_kernel_config_new();
        defer mlx.mlx_fast_cuda_kernel_config_free(config);
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(config, &[_]c_int{ seq, 64, 2 }, 3, .float32));
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(config, seq * 64, 1, 1));
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(config, 256, 1, 1));
        const ins = [_]mlx.mlx_array{ x, prm };
        const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        var outs = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(outs);
        try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outs, rope_cs_kernel.?, in_vec, config, s));
        var c = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&c, outs, 0));
        break :blk c;
    };
    defer _ = mlx.mlx_array_free(cs);

    if (qkrope_kernel == null) qkrope_kernel = try makeKernel("msv_gemm_bf16_tn_qkrope", &.{ "x", "w", "qw", "kw", "prm", "cs" }, &.{ "q", "k", "v" }, SOURCE_QKROPE, smemBytes(t));
    const config = mlx.mlx_fast_cuda_kernel_config_new();
    defer mlx.mlx_fast_cuda_kernel_config_free(config);
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(config, &[_]c_int{ b, seq, hq, 128 }, 4, .bfloat16));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(config, &[_]c_int{ b, seq, hk, 128 }, 4, .bfloat16));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(config, &[_]c_int{ b, seq, hk, 128 }, 4, .bfloat16));
    const ntiles = @divFloor(b * seq + t.bm - 1, t.bm) * @divExact(n, t.bn);
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(config, ntiles * threads(t), 1, 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(config, threads(t), 1, 1));
    const tmpl = [_]struct { [*:0]const u8, c_int }{
        .{ "N_", n },                .{ "K_", k },
        .{ "BM_", t.bm },            .{ "BN_", t.bn },
        .{ "WARPS_M_", t.warps_m },  .{ "WARPS_N_", t.warps_n },
        .{ "STAGES_", t.stages },    .{ "GROUP_N_", t.group_n },
        .{ "RASTER_", t.raster },    .{ "HQ_", hq },
        .{ "HK_", hk },
    };
    for (tmpl) |a| try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(config, a[0], a[1]));
    const ins = [_]mlx.mlx_array{ x, wqkv, qw, kw, prm, cs };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outs, qkrope_kernel.?, in_vec, config, s));
    var res: QkvHeads = .{ .q = mlx.mlx_array_new(), .k = mlx.mlx_array_new(), .v = mlx.mlx_array_new() };
    errdefer {
        _ = mlx.mlx_array_free(res.q);
        _ = mlx.mlx_array_free(res.k);
        _ = mlx.mlx_array_free(res.v);
    }
    try mlx.check(mlx.mlx_vector_array_get(&res.q, outs, 0));
    try mlx.check(mlx.mlx_vector_array_get(&res.k, outs, 1));
    try mlx.check(mlx.mlx_vector_array_get(&res.v, outs, 2));
    if (!qkrope_logged) {
        qkrope_logged = true;
        log.info("[gemm-bf16-cuda] qkv + q/k norm + rope engaged: first call B={d} S={d} heads={d}/{d}\n", .{ b, seq, hq, hk });
    }
    return res;
}

var qkrope_logged = false;

/// `qkvNormRope` shaped as a drop-in for `qk_norm_rope_cuda.heads`: takes x [B, S, K] and the pre-transposed
/// dense join `w_in_out` [K, (hq + 2 hk) * 128] (a `Linear.w`), and returns q, k, v viewed head-major
/// [B, heads, S, 128]. Null when the kernel does not serve (then run the GEMM and `heads`).
pub fn qkvNormRopeHeads(s: mlx.mlx_stream, x: mlx.mlx_array, w_in_out: mlx.mlx_array, qw: mlx.mlx_array, kw: mlx.mlx_array, hq: c_int, hk: c_int, eps: f32, rope_base: f32, rope_scale: f32) !?QkvHeads {
    if (mlx.mlx_array_dtype(w_in_out) != .bfloat16) return null;
    const st = realStrides(w_in_out) orelse return null;
    var wt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wt);
    try mlx.check(mlx.mlx_transpose(&wt, w_in_out, s));
    var r = (try qkvNormRope(x, wt, .{ st[1], st[0] }, qw, kw, eps, rope_base, rope_scale, hq, hk, s)) orelse return null;
    errdefer {
        _ = mlx.mlx_array_free(r.q);
        _ = mlx.mlx_array_free(r.k);
        _ = mlx.mlx_array_free(r.v);
    }
    const perm = [_]c_int{ 0, 2, 1, 3 };
    inline for (.{ &r.q, &r.k, &r.v }) |p| {
        var t = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_transpose_axes(&t, p.*, &perm, 4, s));
        _ = mlx.mlx_array_free(p.*);
        p.* = t;
    }
    return r;
}

var silu_table: ?mlx.mlx_array = null;
var silu_table_kernel: ?mlx.mlx_fast_cuda_kernel = null;

/// PyTorch's bf16 silu of every bf16 bit pattern ([65536] bf16), evaluated once on the GPU and kept: the
/// `.swiglu_torch` epilogue's lookup. Its only input is a host scalar, so evaluating it waits on no graph.
fn siluTorchTable(s: mlx.mlx_stream) !mlx.mlx_array {
    if (silu_table) |t| return t;
    if (silu_table_kernel == null) silu_table_kernel = try makeKernel("msv_silu_table", &.{"x"}, &.{"silu"}, SOURCE_SILU_TABLE, 0);
    const config = mlx.mlx_fast_cuda_kernel_config_new();
    defer mlx.mlx_fast_cuda_kernel_config_free(config);
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(config, &[_]c_int{65536}, 1, .bfloat16));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(config, 65536, 1, 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(config, 256, 1, 1));
    const dummy = mlx.mlx_array_new_float(0);
    defer _ = mlx.mlx_array_free(dummy);
    const ins = [_]mlx.mlx_array{dummy};
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outs, silu_table_kernel.?, in_vec, config, s));
    var t = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(t);
    try mlx.check(mlx.mlx_vector_array_get(&t, outs, 0));
    // Materialize now: the table outlives every graph that reads it.
    try mlx.check(mlx.mlx_array_eval(t));
    silu_table = t;
    return t;
}

test "gemm_bf16_cuda: the gate decides on real strides only; a lazy, stepped, unaligned-stride or short operand declines" {
    const testing = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ 2, 600, 1024 }, 3, .bfloat16, s));
    var short = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(short);
    try mlx.check(mlx.mlx_zeros(&short, &[_]c_int{ 2, 300, 1024 }, 3, .bfloat16, s));
    var buf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(buf);
    try mlx.check(mlx.mlx_zeros(&buf, &[_]c_int{ 512, 2048 }, 2, .bfloat16, s));
    var stepped = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(stepped);
    try mlx.check(mlx.mlx_slice(&stepped, buf, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 512, 2048 }, 2, &[_]c_int{ 1, 2 }, 2, s));
    try testing.expect(realStrides(stepped) == null); // lazy: provisional strides never decide
    try mlx.check(mlx.mlx_array_eval(stepped));
    const st = realStrides(stepped).?;
    try testing.expectEqual([2]usize{ 2048, 2 }, st);
    try testing.expect(!eligible(x, stepped, st));
    try testing.expect(eligible(x, stepped, .{ 1088, 1 }));
    try testing.expect(!eligible(x, stepped, .{ 1027, 1 }));
    try testing.expect(!eligible(short, stepped, .{ 1088, 1 }));
}

test "gemm_bf16_cuda: the store equals MLX's matmul, padded weight or not; the SwiGLU epilogue is no further from f32 truth than MLX's chain" {
    const testing = std.testing;
    const hc = @import("../hc/hc_cuda.zig");
    const s = mlx.gpuStream();
    if (!deviceOk(s)) return error.SkipZigTest;
    var b: hc.Bag = .{};
    defer b.free();
    var prng = std.Random.DefaultPrng.init(3);
    const r = prng.random();
    const x = b.keep(try hc.randArr(r, &.{ 2, 600, 1024 }, 2.0, 0.0, .bfloat16, s));
    const w = b.keep(try hc.randArr(r, &.{ 512, 1088 }, 0.1, 0.0, .bfloat16, s));
    for ([_]c_int{ 1024, 1088 }) |cols| {
        var view = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&view, w, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 512, 1024 }, 2, &[_]c_int{ 1, 1 }, 2, s));
        var wv = b.keep(view);
        if (cols == 1024) {
            var tight = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_contiguous(&tight, view, false, s));
            wv = b.keep(tight);
        }
        try mlx.check(mlx.mlx_array_eval(wv));
        var wt = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_transpose(&wt, wv, s));
        var want = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_matmul(&want, x, b.keep(wt), s));
        const got = b.keep((try matmulT(x, wv, realStrides(wv).?, .store, s)) orelse return error.GemmDeclined);
        try testing.expectEqual(@as(f32, 0), try hc.rmsDiff(&b, s, got, b.keep(want)));
    }
    var halves: [2]mlx.mlx_array = undefined;
    for (&halves, 0..) |*h, i| {
        const lo: c_int = @intCast(i * 256);
        h.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(h, w, &[_]c_int{ lo, 0 }, 2, &[_]c_int{ lo + 256, 1024 }, 2, &[_]c_int{ 1, 1 }, 2, s));
        _ = b.keep(h.*);
    }
    const gu = b.keep(try interleaveGateUp(halves[0], halves[1], s));
    try mlx.check(mlx.mlx_array_eval(gu));
    const act = b.keep((try matmulT(x, gu, realStrides(gu).?, .swiglu_torch, s)) orelse return error.GemmDeclined);
    var chain: [2]mlx.mlx_array = undefined;
    for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }, 0..) |dt, ci| {
        var p: [2]mlx.mlx_array = undefined;
        for (&p, halves) |*pp, h| {
            var ht = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_transpose(&ht, h, s));
            var y = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_matmul(&y, x, b.keep(ht), s));
            var c = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&c, b.keep(y), dt, s));
            pp.* = b.keep(c);
        }
        var sig = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_sigmoid(&sig, p[0], s));
        var silu = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_multiply(&silu, p[0], b.keep(sig), s));
        var out = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_multiply(&out, b.keep(silu), p[1], s));
        chain[ci] = b.keep(out);
    }
    try testing.expect(try hc.rmsDiff(&b, s, act, chain[0]) <= try hc.rmsDiff(&b, s, chain[1], chain[0]));
}

test "gemm_bf16_cuda: the 256x128 and 128x256 tiles of a wide gate|up are no further from f32 truth than MLX's chain" {
    const testing = std.testing;
    const hc = @import("../hc/hc_cuda.zig");
    const s = mlx.gpuStream();
    if (!deviceOk(s)) return error.SkipZigTest;
    var b: hc.Bag = .{};
    defer b.free();
    var prng = std.Random.DefaultPrng.init(11);
    const r = prng.random();
    var halves: [2]mlx.mlx_array = undefined;
    for (&halves) |*h| h.* = b.keep(try hc.randArr(r, &.{ 3072, 1024 }, 0.1, 0.0, .bfloat16, s));
    const gu = b.keep(try interleaveGateUp(halves[0], halves[1], s));
    try mlx.check(mlx.mlx_array_eval(gu));
    // Gate|up N = 6,144 at K = 1,024: 1,280 rows (no 256-row padding) take tile 1, 1,100 rows (180 of padding, over
    // 2 %) tile 2.
    for ([_]c_int{ 1280, 1100 }, [_]usize{ 1, 2 }) |rows, tile| {
        try testing.expectEqual(tile, pick(.swiglu_torch, 6144, 1024, rows));
        const x = b.keep(try hc.randArr(r, &.{ rows, 1024 }, 2.0, 0.0, .bfloat16, s));
        const act = b.keep((try matmulT(x, gu, realStrides(gu).?, .swiglu_torch, s)) orelse return error.GemmDeclined);
        var chain: [2]mlx.mlx_array = undefined;
        for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }, 0..) |dt, ci| {
            var p: [2]mlx.mlx_array = undefined;
            for (&p, halves) |*pp, h| {
                var ht = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_transpose(&ht, h, s));
                var y = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_matmul(&y, x, b.keep(ht), s));
                var c = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_astype(&c, b.keep(y), dt, s));
                pp.* = b.keep(c);
            }
            var sig = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_sigmoid(&sig, p[0], s));
            var silu = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_multiply(&silu, p[0], b.keep(sig), s));
            var out = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_multiply(&out, b.keep(silu), p[1], s));
            chain[ci] = b.keep(out);
        }
        try testing.expect(try hc.rmsDiff(&b, s, act, chain[0]) <= try hc.rmsDiff(&b, s, chain[1], chain[0]));
    }
}

test "gemm_bf16_cuda: qkvNormRopeHeads is no further from f32 truth than the projection, rms_norm and rope chain" {
    const testing = std.testing;
    const hc = @import("../hc/hc_cuda.zig");
    const qk = @import("../rope/qk_norm_rope_cuda.zig");
    const s = mlx.gpuStream();
    if (!deviceOk(s)) return error.SkipZigTest;
    var b: hc.Bag = .{};
    defer b.free();
    var prng = std.Random.DefaultPrng.init(9);
    const r = prng.random();
    const x = b.keep(try hc.randArr(r, &.{ 4, 300, 1024 }, 2.0, 0.0, .bfloat16, s));
    const wbuf = b.keep(try hc.randArr(r, &.{ 3 * 512, 1024 }, 0.1, 0.0, .bfloat16, s)); // hq 8, hk 2
    var wt = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_transpose(&wt, wbuf, s));
    const w = b.keep(wt); // the pre-transposed [in, out] view a dense Linear holds, evaluated at load
    try mlx.check(mlx.mlx_array_eval(w));
    const qw = b.keep(try hc.randArr(r, &.{128}, 1.0, 1.0, .bfloat16, s));
    const kw = b.keep(try hc.randArr(r, &.{128}, 1.0, 1.0, .bfloat16, s));
    // Evaluated, as the load leaves them (the epilogue declines a lazy norm vector).
    for ([_]mlx.mlx_array{ qw, kw }) |a| try mlx.check(mlx.mlx_array_eval(a));
    const got = (try qkvNormRopeHeads(s, x, w, qw, kw, 8, 2, 1e-6, 1000000.0, 1.0)) orelse return error.GemmDeclined;
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_matmul(&y, x, w, s));
    // qk.heads is MLX's rms_norm + rope chain bit for bit (its own test).
    const chain = (try qk.heads(s, b.keep(y), qw, kw, 8, 2, 1e-6, 1000000.0, 1.0)) orelse return error.HeadsDeclined;
    var truth: [2]mlx.mlx_array = undefined;
    const starts = [_]c_int{ 0, 8 * 128 };
    const counts = [_]c_int{ 8, 2 };
    var xf = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&xf, x, .float32, s));
    var wf = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&wf, w, .float32, s));
    var yf = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_matmul(&yf, b.keep(xf), b.keep(wf), s));
    _ = b.keep(yf);
    for (0..2) |i| {
        var part = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&part, yf, &[_]c_int{ 0, 0, starts[i] }, 3, &[_]c_int{ 4, 300, starts[i] + counts[i] * 128 }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        var r4 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&r4, b.keep(part), &[_]c_int{ 4, 300, counts[i], 128 }, 4, s));
        var nwf = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&nwf, if (i == 0) qw else kw, .float32, s));
        var n = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_fast_rms_norm(&n, b.keep(r4), b.keep(nwf), 1e-6, s));
        var t = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_transpose_axes(&t, b.keep(n), &[_]c_int{ 0, 2, 1, 3 }, 4, s));
        var ro = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_fast_rope(&ro, b.keep(t), 128, false, .{ .value = 1000000.0, .has_value = true }, 1.0, 0, .{ .ctx = null }, s));
        truth[i] = b.keep(ro);
    }
    const fused = [_]mlx.mlx_array{ b.keep(got.q), b.keep(got.k) };
    const composed = [_]mlx.mlx_array{ b.keep(chain.q), b.keep(chain.k) };
    for (0..2) |i| try testing.expect(try hc.rmsDiff(&b, s, fused[i], truth[i]) <= try hc.rmsDiff(&b, s, composed[i], truth[i]) * 1.05);
    try testing.expectEqual(@as(f32, 0), try hc.rmsDiff(&b, s, b.keep(got.v), b.keep(chain.v)));
}
