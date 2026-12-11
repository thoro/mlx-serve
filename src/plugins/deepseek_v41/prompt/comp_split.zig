//! A ratio-2 compressor's kv and gate projections of a wide layer's spans in one launch (`Dsv41Model.comp_mem16`,
//! `DSV41_COMP_MEM16`). The chain projects each span apart (`compressorProjection`: the span cast to f32, MLX's matmul by
//! each bf16 weight, so MLX widens the weight at every call), and at the release's shape (256 x 512 x 5120) MLX takes
//! its large-K NAX split (matmul.cpp `steel_gemm_splitk_axpby_nax`, MLX 0.32.3): K cut in partitions, each through
//! gemm_loop into its own f32 tile, then summed from 0 in partition order (`gemm_splitk_accum`).
//! kernels/comp_split_nt.metal runs every span's tiles in one launch, each threadgroup its tile's partitions in turn
//! with the same sum, reading the bf16 rows and weights as stored: widened to f32 as they load (`.f32`, the chain's
//! values) or straight into the unit (`.mem16`: gate_gemm_loop.metal's 16-bit memory-fed calls, whose words are the
//! f32 calls'). A row's words depend on the partition size alone (not the tile, not the rows beside it), which
//! `partSize` takes from MLX's dispatch.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const ggemm = @import("gate_gemm.zig");

const A = mlx.mlx_array;

pub const body: [:0]const u8 = ggemm.sentinel(kernelSource("plugins/deepseek_v41/kernels/comp_split_nt.metal") ++ "\n#undef kernel\n");

pub const Kind = enum { f32, mem16 };
var kernels: [2]?mlx.mlx_fast_metal_kernel = @splat(null);

/// The first launch logs once (the engagement line).
pub var engaged: bool = false;

/// MLX's K partition for its f32 NAX matmul of m x n x k (`steel_gemm_splitk_axpby_nax`, `ultra`: a GPU whose
/// architecture ends in `d`); null where MLX takes another kernel (`mlxRegular`). Its thin kernel never takes an f32
/// output, and its SIMD split needs MLX off the NAX path (the caller's check).
pub fn partSize(ultra: bool, m: u32, n: u32, k: u32) ?u32 {
    if (ggemm.mlxRegular(m, n, k)) return null;
    var part: u32 = 4096;
    if (ultra and m <= 2048 and n <= 2048) part = 2048;
    if (k <= 1024) {
        part = k / 2;
    } else if (k <= 2048) {
        part = 1024;
    } else if (k <= 4096) {
        part = 2048;
    }
    return part;
}

fn kernel(kind: Kind) !mlx.mlx_fast_metal_kernel {
    const slot = &kernels[@intFromEnum(kind)];
    if (slot.*) |k| return k;
    const ins = [_][*:0]const u8{ "a", "b", "c" };
    const outs = [_][*:0]const u8{"y"};
    const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const name: [*:0]const u8 = if (kind == .f32) "dsv41_comp_split" else "dsv41_comp16_split";
    const hdr: [*:0]const u8 = if (kind == .f32) ggemm.header.ptr else ggemm.gate16_header.ptr;
    const k = mlx.mlx_fast_metal_kernel_new(name, iv, ov, body.ptr, hdr, true, false);
    if (k.ctx == null) return error.CompSplitKernel;
    slot.* = k;
    return k;
}

/// Whether the launch takes x [M, K] by wkv and wgate [N, K], all bf16: N a multiple of the tile's columns.
pub fn shapeServes(x: A, wkv: A, wgate: A) bool {
    for ([_]A{ x, wkv, wgate }) |a| if (mlx.mlx_array_dtype(a) != .bfloat16 or mlx.mlx_array_ndim(a) != 2) return false;
    const n = mlx.getShape(wkv)[0];
    const k = mlx.getShape(x)[1];
    return mlx.getShape(wgate)[0] == n and mlx.getShape(wkv)[1] == k and mlx.getShape(wgate)[1] == k and n > 0 and
        @as(u32, @intCast(n)) % ggemm.tile.bn == 0 and mlx.getShape(x)[0] > 0;
}

/// y [M, 2N] f32: x by wkv in columns 0..N, by wgate in N..2N, K in partitions of `part` summed in order (lazy, the
/// caller owns it). `shapeServes` first.
pub fn launch(s: mlx.mlx_stream, x: A, wkv: A, wgate: A, kind: Kind, part: u32) !A {
    const t = ggemm.tile;
    const m: u32 = @intCast(mlx.getShape(x)[0]);
    const n2: u32 = 2 * @as(u32, @intCast(mlx.getShape(wkv)[0]));
    const swz: u32 = @as(u32, 1) << @intCast(t.swz);
    const tiles_m = (m + t.bm - 1) / t.bm;
    const tiles_n = (n2 + t.bn - 1) / t.bn;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const ys = [_]c_int{ @intCast(m), @intCast(n2) };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &ys, ys.len, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @intCast(tiles_n * swz * 32), @intCast(((tiles_m + swz - 1) / swz) * t.wn), @intCast(t.wm)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, @intCast(t.wn), @intCast(t.wm)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "TA", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "TB", .bfloat16));
    const ints = [_]struct { [*:0]const u8, u32 }{
        .{ "BM", t.bm }, .{ "BN", t.bn },   .{ "BK", t.bk },                         .{ "WM", t.wm },
        .{ "WN", t.wn }, .{ "SWZ", t.swz }, .{ "AM", @intFromBool(m % t.bm == 0) }, .{ "PART", part },
    };
    for (ints) |p| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, p[0], @intCast(p[1])));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ x, wkv, wgate }, 3);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, try kernel(kind), iv, cfg, s));
    var y = mlx.mlx_array_new();
    mlx.check(mlx.mlx_vector_array_get(&y, ov, 0)) catch |e| {
        _ = mlx.mlx_array_free(y);
        return e;
    };
    if (!engaged) {
        engaged = true;
        @import("../../../sdk/util/log.zig").info("[dsv41] compressor spans in one launch ({s}, K partitions of {d}, dsv41-comp-mem16)\n", .{ @tagName(kind), part });
    }
    return y;
}

test "dsv41 comp mem16 partSize: MLX's large-K NAX split partitions" {
    // The release's span: 256 x 512 x 5120 (three partitions on an Ultra, two elsewhere).
    try std.testing.expectEqual(@as(?u32, 2048), partSize(true, 256, 512, 5120));
    try std.testing.expectEqual(@as(?u32, 4096), partSize(false, 256, 512, 5120));
    // A short last span takes the same split.
    try std.testing.expectEqual(@as(?u32, 2048), partSize(true, 7, 512, 5120));
    // K at most 4096, 2048, 1024: MLX's own sizes whatever the GPU.
    try std.testing.expectEqual(@as(?u32, 2048), partSize(false, 256, 512, 4096));
    try std.testing.expectEqual(@as(?u32, 1024), partSize(true, 128, 256, 2048));
    try std.testing.expectEqual(@as(?u32, 512), partSize(true, 64, 64, 1024));
    // MLX's regular kernel: no split.
    try std.testing.expectEqual(@as(?u32, null), partSize(true, 2048, 512, 5120));
}
