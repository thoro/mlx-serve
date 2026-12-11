//! A split layer's full piece (`seq_split.Pieces.full`) runs its grouped `wo_a` as one launch of MLX's fused NAX GEMM
//! body, stored as the rows its `wo_b` reads.
//!
//! Span by span, each 256-row span ran `wo_a` alone (`attnOutGrouped`: 4 groups x [256, 1024] over K 4096, 128
//! threadgroups, the whole weight read again) and the piece then joined its spans' outputs into `wo_b`'s rows with a
//! copy (`regroupRows`). Here one launch reads the piece's spans' grouped heads where they are (`[og, rows, in]`, one
//! input a span) and the kept dense weight `[og, n, in]`, and writes `[spans x rows, og x n]`: at the release's four
//! spans 512 threadgroups, the weight read once a piece, no copy.
//! Exact: every output keeps MLX's statements (gate_gemm_loop.metal: one f32 accumulator, 16 x 32 x 16 MMAs from k = 0
//! in SK 32 steps, one bf16 store), which MLX's regular kernel runs at each NAX device's tile (32 x 32 a simdgroup);
//! only the tile, the grid and where an output lands change.

const std = @import("std");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");
const ggemm = @import("gate_gemm.zig");

const A = mlx.mlx_array;
pub const Tile = ggemm.Tile;

/// The most spans one launch reads (woa_piece.metal's inputs): a piece of up to four spans a rank; a longer piece keeps
/// a matmul a span.
pub const max_parts = 8;
pub const wide_parts = 16;

/// MLX's own pick on the Ultra at a piece's 1,024 rows by 1,024 columns (`steel_matmul_regular_axpby_nax`).
pub const tile: Tile = .{ .bm = 64, .bn = 128, .bk = 512, .wm = 2, .wn = 4, .swz = 2 };

/// The tiles `DSV41_DEC_UBENCH` times (`dsv41 woa piece`); the words do not depend on the pick.
pub const sweep = [_]Tile{
    tile,
    .{ .bm = 128, .bn = 64, .bk = 512, .wm = 4, .wn = 2, .swz = 2 },
    .{ .bm = 128, .bn = 128, .bk = 512, .wm = 4, .wn = 4, .swz = 2 },
    .{ .bm = 64, .bn = 64, .bk = 512, .wm = 2, .wn = 2, .swz = 2 },
    .{ .bm = 64, .bn = 128, .bk = 256, .wm = 2, .wn = 4, .swz = 0 },
};

/// Exact by construction: MLX's 32 x 32 simdgroup tile and BK whole SK 32 steps.
pub fn exact(t: Tile) bool {
    return ggemm.admitted(t) and t.bm / t.wm == 32 and t.bn / t.wn == 32;
}

comptime {
    for (sweep) |t| if (!exact(t)) @compileError("invalid wo_a piece tile");
}

/// The kernel text, its eight part inputs, the weight and `meta` (`[1]` uint32: the parts read). The count is an
/// input, never a template constant: a piece of two spans (a ragged half) and one of four share one pipeline, so a
/// prompt's first ragged tail compiles nothing.
pub const body: [:0]const u8 = ggemm.sentinel(kernelSource("plugins/deepseek_v41/kernels/woa_piece.metal") ++ "\n#undef kernel\n");
pub const inputs = [_][*:0]const u8{ "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "w", "meta" };
const wider_inputs = inputs[0..8].* ++ [_][*:0]const u8{ "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15", "w", "meta" };
pub const header = ggemm.dense_header;

var wide_cache: ?mlx.mlx_fast_metal_kernel = null;
var cached: ?mlx.mlx_fast_metal_kernel = null;
/// The first launch's line in the log, the engagement a pair's arm is checked by.
var noted = false;

/// Frees the launch's kernel: the next launch builds it for `ggemm.memfed`.
pub fn dropKernel() void {
    if (cached) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
    cached = null;
    if (wide_cache) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
    wide_cache = null;
}

fn kernel(wide: bool) !mlx.mlx_fast_metal_kernel {
    const slot = if (wide) &wide_cache else &cached;
    if (slot.*) |k| return k;
    const names: []const [*:0]const u8 = if (wide) &wider_inputs else &inputs;
    const outs = [_][*:0]const u8{"y"};
    const iv = mlx.mlx_vector_string_new_data(names.ptr, names.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const code = if (wide) comptime ggemm.sentinel("\n#define DSV41_WIDE_PARTS 1\n" ++ body) else body;
    const k = mlx.mlx_fast_metal_kernel_new(if (wide) "dsv41_woa_piece_16" else "dsv41_woa_piece", iv, ov, code.ptr, ggemm.denseHeader().ptr, true, false);
    if (k.ctx == null) return error.WoaPieceKernel;
    slot.* = k;
    return k;
}

/// Whether one launch serves heads of `rows` rows a span by `w` (`[og, n, in]` bf16) at `t`: rows, n and in whole
/// tiles.
pub fn serves(w: A, rows: usize, t: Tile) bool {
    const ws = mlx.getShape(w);
    if (!exact(t) or ws.len != 3 or mlx.mlx_array_dtype(w) != .bfloat16) return false;
    return rows > 0 and rows % t.bm == 0 and ws[1] > 0 and @rem(ws[1], t.bn) == 0 and ws[2] > 0 and @rem(ws[2], t.bk) == 0;
}

/// `serves`, and `parts` (at most `max_parts`) are grouped heads `[og, rows, in]` alike in bf16.
pub fn fits(parts: []const A, w: A, t: Tile) bool {
    if (parts.len == 0 or parts.len > (if (@import("builtin").is_test) wide_parts else max_parts)) return false;
    const ws = mlx.getShape(w);
    const xs = mlx.getShape(parts[0]);
    if (xs.len != 3 or xs[1] <= 0 or !serves(w, @intCast(xs[1]), t)) return false;
    for (parts) |x| if (mlx.mlx_array_dtype(x) != .bfloat16 or !std.mem.eql(c_int, mlx.getShape(x), &.{ ws[0], xs[1], ws[2] })) return false;
    return true;
}

/// The grid: tiles as MLX lays them out (`swz`), threadgroup z the group; with `gy` the group is the slow part of
/// threadgroup y (woa_piece.metal `GY`).
pub fn grid(t: Tile, rows: usize, n: usize, groups: usize, gy: bool) [3]c_int {
    const swz: usize = @as(usize, 1) << @intCast(t.swz);
    const tiles_m = rows / t.bm;
    const tiles_n = n / t.bn;
    const rows_y = (tiles_m + swz - 1) / swz;
    if (gy) return .{ @intCast(tiles_n * swz * 32), @intCast(rows_y * groups * t.wn), @intCast(t.wm) };
    return .{ @intCast(tiles_n * swz * 32), @intCast(rows_y * t.wn), @intCast(t.wm * groups) };
}

/// `MLX_SERVE_DIAG=dsv41-woa-group-y`: the group is the slow part of threadgroup y (`grid`). Threadgroup z interleaves
/// the groups' tiles across the cores; a group's tiles in a row of y run together. Only where a tile runs moves, so
/// the words are the same. `.planted` is a test's control (the next group's weight).
pub const GroupY = enum { off, on, planted };
/// A test's or a bench's arm; null: the switch.
pub var group_y: ?GroupY = null;

pub fn groupYNow() GroupY {
    return group_y orelse if (@import("../../../env.zig").on(.DSV41_WOA_GROUP_Y)) .on else .off;
}

/// `parts`' grouped `wo_a` by `w` (`fits`): `[parts x rows, og x n]` bf16, lazy, the caller owns it.
pub fn launch(s: mlx.mlx_stream, parts: []const A, w: A, t: Tile) !A {
    if (!fits(parts, w, t)) return error.WoaPieceShape;
    const ws = mlx.getShape(w);
    const groups: usize = @intCast(ws[0]);
    const n: usize = @intCast(ws[1]);
    const rows = parts.len * @as(usize, @intCast(mlx.getShape(parts[0])[1]));
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const ys = [_]c_int{ @intCast(rows), @intCast(groups * n) };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &ys, ys.len, .bfloat16));
    const gy = groupYNow();
    const g = grid(t, rows, n, groups, gy != .off);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, g[0], g[1], g[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, @intCast(t.wn), @intCast(t.wm)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    const ints = [_]struct { [*:0]const u8, u32 }{ .{ "BM", t.bm }, .{ "BN", t.bn }, .{ "BK", t.bk }, .{ "WM", t.wm }, .{ "WN", t.wn }, .{ "SWZ", t.swz }, .{ "GY", @intFromEnum(gy) } };
    for (ints) |p| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, p[0], @intCast(p[1])));
    // The inputs past the piece's parts are bound to its last one and never read.
    const meta = mlx.mlx_array_new_data(&[_]u32{@intCast(parts.len)}, &[_]c_int{1}, 1, .uint32);
    defer _ = mlx.mlx_array_free(meta);
    const wide = parts.len > max_parts;
    const capacity: usize = if (wide) wide_parts else max_parts;
    var ins: [wide_parts + 2]A = undefined;
    for (ins[0..capacity], 0..) |*x, i| x.* = parts[@min(i, parts.len - 1)];
    ins[capacity] = w;
    ins[capacity + 1] = meta;
    const iv = mlx.mlx_vector_array_new_data(&ins, capacity + 2);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, try kernel(wide), iv, cfg, s));
    var y = mlx.mlx_array_new();
    mlx.check(mlx.mlx_vector_array_get(&y, ov, 0)) catch |e| {
        _ = mlx.mlx_array_free(y);
        return e;
    };
    if (!noted) {
        noted = true;
        @import("../../../sdk/util/log.zig").info("[dsv41] woa piece engaged: {d} spans of {d} rows, {d} groups of {d} by {d}\n", .{ parts.len, rows / parts.len, groups, n, ws[2] });
    }
    return y;
}

test "dsv41 woa piece tiles: MLX's tile and the sweep keep 32 x 32 simdgroup tiles; a 64-wide one is refused" {
    for (sweep) |t| try std.testing.expect(exact(t));
    try std.testing.expect(!exact(.{ .bm = 64, .bn = 256, .bk = 512, .wm = 2, .wn = 4, .swz = 2 }));
    try std.testing.expect(!exact(.{ .bm = 128, .bn = 128, .bk = 512, .wm = 2, .wn = 4, .swz = 2 }));
    // A release piece (4 spans of 256 rows, 4 groups of 1,024 by 4,096): 16 row tiles by 8 column tiles a group.
    const g = grid(tile, 1024, 1024, 4, false);
    try std.testing.expectEqual([3]c_int{ 8 * 4 * 32, 4 * 4, 2 * 4 }, g);
    // The group as the slow part of threadgroup y: the same threadgroups.
    try std.testing.expectEqual([3]c_int{ 8 * 4 * 32, 4 * 4 * 4, 2 }, grid(tile, 1024, 1024, 4, true));
}
