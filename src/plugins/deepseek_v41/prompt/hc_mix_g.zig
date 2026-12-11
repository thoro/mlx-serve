//! A wide layer's 24 HC mixes by the stock launch's simdgroups (`hc_tiles.Plan.g`: `MLX_SERVE_DIAG=dsv41-hc-mix-g` on
//! a tensor pair's NAX load). The stock kernel (hc_mix.metal, hc_mix_tiled.metal's rows) reads a row's stream once for
//! every block of mixes and the 24 mixes' f32 weights (1.97 MB) once for every 4 or 8 rows. Here a threadgroup is one
//! stock simdgroup g (its 32 threads' columns) over a run of rows, its columns of the weights in registers. Each chain,
//! simd sum and the sum over g are the stock kernel's statements in the stock order (`hc_mix_part.metal`,
//! `hc_mix_sum.metal`), so the mixes are the stock words: -24 to -38% a launch at a rank's 8192 rows (M5 Ultra).

const std = @import("std");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");
const dz = @import("../deepseek_v41.zig");

pub const part_source = kernelSource("plugins/deepseek_v41/kernels/hc_mix_part.metal");
pub const sum_source = kernelSource("plugins/deepseek_v41/kernels/hc_mix_sum.metal");

/// A launch's shape: `ms` mixes a simdgroup (24 / ms simdgroups a threadgroup), `rt` rows a threadgroup, `rs`: at 2, 4
/// or 8 mixes a simdgroup their simd sums as one reduce-scatter in `simd_sum`'s own tree (M5: xor 1, 2, 4, 8, 16).
/// The default is the fastest measured at a rank's 8192 rows.
pub const Geo = struct { ms: usize = 4, rt: usize = 64, rs: bool = true };

/// Columns a stock thread adds (N = TG x NI): the release stream, 4 x 5120 at 1024 threads.
pub const ni: usize = 20;

pub fn serves(tg: usize, rows: usize, hc: usize, d: usize, mixes: usize, dtype: mlx.mlx_dtype) bool {
    return tg == 1024 and hc * d == tg * ni and mixes == 24 and rows >= 256 and dtype == .bfloat16;
}

var part_kernel: ?mlx.mlx_fast_metal_kernel = null;
var part_norm_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sum_kernels: [4]?mlx.mlx_fast_metal_kernel = @splat(null);

/// The sums by g (`norm`: with the attention side's norm threadgroups).
pub fn partKernel(norm: bool) !mlx.mlx_fast_metal_kernel {
    const slot = if (norm) &part_norm_kernel else &part_kernel;
    if (slot.* == null) slot.* = if (norm)
        try dz.buildKernel("dsv41_hc_mix_part_norm", &.{ "x", "fn", "eps", "cpre", "w", "w2" }, &.{ "part", "pss", "h_out", "h2" }, part_source, "#define HC_NORM 1\n")
    else
        try dz.buildKernel("dsv41_hc_mix_part", &.{ "x", "fn" }, &.{ "part", "pss" }, part_source, "");
    return slot.*.?;
}

/// The sum over g; `split`: with hc_split's statements after it (pre, post, comb); `plant`: a test's control that adds
/// from the last g (other words on data that rounds).
pub fn sumKernel(plant: bool, split: bool) !mlx.mlx_fast_metal_kernel {
    const slot = &sum_kernels[@as(usize, @intFromBool(plant)) * 2 + @intFromBool(split)];
    if (slot.* == null) {
        const names = [_][*:0]const u8{ "dsv41_hc_mix_sum", "dsv41_hc_mix_sum_split", "dsv41_hc_mix_sum_plant", "dsv41_hc_mix_sum_split_plant" };
        const headers = [_][*:0]const u8{ "", "#define HC_SPLIT 1\n", "#define HC_MIX_G_PLANT 1\n", "#define HC_SPLIT 1\n#define HC_MIX_G_PLANT 1\n" };
        const outs: []const [*:0]const u8 = if (split) &.{ "z", "pre", "post", "comb" } else &.{"z"};
        const k = @as(usize, @intFromBool(plant)) * 2 + @intFromBool(split);
        slot.* = try dz.buildKernel(names[k], &.{ "part", "pss", "scale", "base", "eps" }, outs, sum_source, headers[k]);
    }
    return slot.*.?;
}

/// The threads of a part launch's threadgroup: 24 / ms simdgroups. The norm threadgroups run the stock threads in
/// stripes of that many (a last stripe past the stock count sits out whole simdgroups).
pub fn threads(mixes: usize, ms: usize) usize {
    return mixes / ms * 32;
}

pub fn normFits(tg: usize, mixes: usize, ms: usize) bool {
    return mixes % ms == 0 and tg % 32 == 0 and threads(mixes, ms) <= tg;
}

test "hc_mix_g serves the release stream at the stock 1024 threads only" {
    try std.testing.expect(normFits(1024, 24, 3) and normFits(1024, 24, 4) and normFits(1024, 24, 6) and !normFits(1024, 24, 5));
    try std.testing.expect(serves(1024, 8192, 4, 5120, 24, .bfloat16));
    try std.testing.expect(!serves(512, 8192, 4, 5120, 24, .bfloat16));
    try std.testing.expect(!serves(1024, 128, 4, 5120, 24, .bfloat16));
    try std.testing.expect(!serves(1024, 8192, 4, 6144, 24, .bfloat16));
    try std.testing.expect(!serves(1024, 8192, 4, 5120, 24, .float32));
}
