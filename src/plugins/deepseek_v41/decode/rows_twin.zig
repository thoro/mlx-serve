//! A batched stretch's projections past 16 rows in one launch each: the twin of the kernels MLX runs a call of 16 rows
//! or fewer on (`dsv41.rowSlices`), each row's words that call's, each weight tile read once a threadgroup.
//!
//! A call of 6 to 16 bf16 rows on a NAX GPU runs an mxfp8 linear (q_kv, wq_b, wo_b) on `fp_qmv_nax` and an affine one
//! (the 8-bit head) on `affine_qmv_nax`, one 16-row MMA tile a threadgroup (quantized.cpp `dispatch_qmm_t`,
//! `use_qmv_mma`), and a grouped mxfp8 linear (wo_a, `[groups, rows, in]`) on batched `fp_qmv_wide` while the rows stay
//! under `qmvBatchLimit`. kernels/rows_twin_nax.metal and rows_twin_affine.metal run the NAX kernels' fragment
//! statements on `Tune.tiles` 16-row tiles a threadgroup from one read of each weight tile; rows_twin_wide.metal runs
//! `fp_qmv_wide`'s on `Tune.nv` vectors. `fp8Serves`, `affineServes` and `wideServes` name where a 16-row call takes
//! those kernels; elsewhere the caller keeps its slices. x may be lazy; the weights must be evaluated, so their layout
//! is known. Every input holds at least 8 elements, so MLX binds each `device` (it binds a smaller one in `constant`).
//! A decline logs the check that failed. MLX only (no import of the model): the MLX-free tests run in `zig build test`.

const std = @import("std");
const builtin = @import("builtin");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");
const device = @import("../../../mlx/device.zig");
const steel = @import("mlx_steel_sources");
const ggemm = @import("../prompt/gate_gemm.zig");
const qtwin = @import("qmv_twin.zig");
const log = @import("../../../sdk/util/log.zig");

const A = mlx.mlx_array;

/// Null, after one line naming the check that failed (the first decline for that check in the process).
pub fn declined(comptime why: []const u8) ?A {
    const Once = struct {
        var said: bool = false;
    };
    if (!Once.said) {
        Once.said = true;
        say("[rows-twin] declined: " ++ why ++ "\n", .{});
    }
    return null;
}

/// A warning, on stderr in a test binary too (where `log` keeps quiet): a test run shows why the twin is off.
pub fn say(comptime fmt: []const u8, args: anytype) void {
    if (builtin.is_test) std.debug.print(fmt, args) else log.warn(fmt, args);
}

/// A launch's free axes. No word depends on them: a 16-row tile runs the kernel's statements whichever threadgroup runs
/// it, and a vector whatever vectors share its threadgroup.
pub const Tune = struct {
    /// 16-row tiles a NAX threadgroup (4 reads each weight tile once for 64 rows); 0 picks them a call (`tilesFor`).
    tiles: u32 = 0,
    /// Vectors a grouped threadgroup, and its blocks of 4 output rows.
    nv: u32 = 16,
    rb: u32 = 1,
    /// The mxfp8 linears on rows_twin_kept.metal at the deal `keptDeal` picks a call; the affine one keeps `tilesFor`.
    kept: bool = false,
    /// wo_a on rows_twin_wide_kept.metal at `wide_sg` simdgroups and `wide_nv` vectors a threadgroup, 0 the vectors
    /// `wideNvFor` picks a call (`nv` and `rb` then idle).
    wide_kept: bool = false,
    wide_nv: u32 = 0,
    wide_sg: u32 = 8,
    /// wo_a on rows_twin_wide_rb.metal at `wide_rb` output rows a lane and `wideRbDealFor` vectors (0: off; it takes
    /// precedence over `wide_kept`).
    wide_rb: u32 = 0,
    /// Output rows a lane on the plain wide projections of kept DSpark rows (0 keeps the ordinary wide launch).
    commit_rb: u32 = 0,

    /// The kept kernel with the short dequant (rows_twin_kept_header.metal): the same word for every code and scale.
    short: bool = false,
    /// The kept kernel's deals of `bareDeal`: one-tile threadgroups with their op outside the tile guard.
    bare: bool = false,
    /// The affine linear (the head) on the kept kernel at `headDeal`'s deals; off, it keeps `tilesFor`.
    head_kept: bool = false,
    /// The kept kernel summing its K partials last to first: the bit test's control, never served.
    plant: bool = false,

    /// The kept grouped kernel's vectors a threadgroup for a call of `m` rows.
    pub fn wideNv(t: Tune, m: usize) u32 {
        return if (t.wide_nv != 0) t.wide_nv else wideNvFor(m);
    }

    /// `tiles`, or where it is 0 the measured choice on the pair at 16 to 64 rows: one tile a threadgroup for a call
    /// with few column tiles (q_kv's 56) or a short K (wq_b's 1280), else the fewest that hold the rows (wo_b, head).
    pub fn tilesFor(t: Tune, m: usize, n: usize, k: usize) u32 {
        if (t.tiles != 0) return t.tiles;
        if (n / 32 < 128 or k <= 2048) return 1;
        return if (m <= 16) 1 else if (m <= 32) 2 else 4;
    }

    /// The deal as the tests and the bench name it ("tN" picks the tiles a call).
    pub fn name(t: Tune, buf: *[32]u8) []const u8 {
        if (t.wide_rb != 0) return std.fmt.bufPrint(buf, "kept{s} wide rb{d}", .{ if (t.short) " short" else "", t.wide_rb }) catch unreachable;
        // At most 24 bytes: the region meter prints a name behind a 5-byte prefix into 32.
        if (t.kept and t.wide_kept) return std.fmt.bufPrint(buf, "kept{s}{s} wide sg{d}", .{ if (t.short) " short" else "", if (t.head_kept) " head" else if (t.bare) " bare" else "", t.wide_sg }) catch unreachable;
        if (t.kept) return std.fmt.bufPrint(buf, "kept{s} nv{d} rb{d}", .{ if (t.short) " short" else "", t.nv, t.rb }) catch unreachable;
        return (if (t.tiles == 0) std.fmt.bufPrint(buf, "tN nv{d} rb{d}", .{ t.nv, t.rb }) else std.fmt.bufPrint(buf, "t{d} nv{d} rb{d}", .{ t.tiles, t.nv, t.rb })) catch unreachable;
    }
};

/// The vector counts `wideNvFor` deals, and what a vector slot costs at each (ns, measured on the pair at 40 to 64
/// rows): the kept grouped kernel's time is its slots (the rows rounded up to whole threadgroups) times this.
pub const wide_nvs = [_]u32{ 13, 12, 14, 11, 10, 9 };
const wide_slot_ns = [_]u32{ 2600, 2630, 2620, 2640, 2720, 2700 };

/// The vectors a threadgroup that cost a call of `m` rows least: few slots past its rows, at a cheap count.
pub fn wideNvFor(m: usize) u32 {
    var best: u32 = wide_nvs[0];
    var best_ns: usize = std.math.maxInt(usize);
    for (wide_nvs, wide_slot_ns) |nv, ns| {
        const cost = (m + nv - 1) / nv * nv * ns;
        if (cost < best_ns) {
            best_ns = cost;
            best = nv;
        }
    }
    return best;
}

/// rows_twin_wide_rb.metal's vectors a threadgroup and words a step, and what a vector slot costs at the deal (ns,
/// measured on the pair at 40 to 64 rows). One word a step spills past 6 vectors; 8 take two words and 16-byte x reads.
pub const WideRbDeal = struct { nv: u32, js: u32, slot_ns: u32 };
pub const wide_rb_deals = [_]WideRbDeal{ .{ .nv = 6, .js = 1, .slot_ns = 2090 }, .{ .nv = 5, .js = 1, .slot_ns = 2120 }, .{ .nv = 8, .js = 2, .slot_ns = 2045 } };

/// rows_twin_wide_rb.metal's deal for a call of `m` rows: the cheapest slots (the rows rounded up to whole threadgroups).
pub fn wideRbDealFor(m: usize) WideRbDeal {
    var best = wide_rb_deals[0];
    var best_ns: usize = std.math.maxInt(usize);
    for (wide_rb_deals) |d| {
        const cost = (m + d.nv - 1) / d.nv * d.nv * d.slot_ns;
        if (cost < best_ns) {
            best_ns = cost;
            best = d;
        }
    }
    return best;
}

/// The kept kernel's deal for a call: simdgroups a threadgroup (each runs 8 / sg of the K partials in turn), 16-row
/// tiles a threadgroup, whether its first two tiles run in one 32-row op, and whether its one tile's op runs outside
/// the tile guard.
pub const Deal = struct { sg: u32, tiles: u32, pairs: bool = false, bare: bool = false };

/// The measured choice on the pair at 17 to 64 rows (the kernel texts under a standalone meter at the release's
/// shapes): a short K (wq_b) a tile pair on one simdgroup, on two up to 32 rows; few column tiles (q_kv) the 16-row
/// kernel's eight, two tiles at 33 to 48 rows; else (wo_b) a pair on eight up to 32 rows, three tiles to 48, a pair
/// on two past that.
pub fn keptDeal(m: usize, n: usize, k: usize) Deal {
    if (k <= 2048) return .{ .sg = if (m <= 32) 2 else 1, .tiles = 2, .pairs = true };
    if (n / 32 < 128) return .{ .sg = 8, .tiles = if (m > 32 and m <= 48) 2 else 1 };
    if (m <= 16) return .{ .sg = 8, .tiles = 1 };
    if (m <= 32) return .{ .sg = 8, .tiles = 2, .pairs = true };
    if (m <= 48) return .{ .sg = 8, .tiles = 3 };
    return .{ .sg = 2, .tiles = 2, .pairs = true };
}

/// `keptDeal` with the bare one-tile deals where the same meter has them ahead: q_kv on eight simdgroups up to 32
/// rows and four past that, a short K (wq_b) on one up to 48 rows, wo_b on two from 33 rows.
pub fn bareDeal(m: usize, n: usize, k: usize) Deal {
    if (k <= 2048) return if (m <= 48) .{ .sg = 1, .tiles = 1, .bare = true } else keptDeal(m, n, k);
    if (n / 32 < 128) return .{ .sg = if (m <= 32) 8 else 4, .tiles = 1, .bare = true };
    if (m <= 32) return keptDeal(m, n, k);
    return .{ .sg = 2, .tiles = 1, .bare = true };
}

/// The affine linear's deal on the kept kernel (the head at one rank's shape under the same meter): a tile pair on
/// two simdgroups up to 32 rows, a pair and a third tile on eight to 40 rows and on one to 48, a pair on one past that.
pub fn headDeal(m: usize) Deal {
    if (m <= 32) return .{ .sg = 2, .tiles = 2, .pairs = true };
    if (m <= 40) return .{ .sg = 8, .tiles = 3, .pairs = true };
    if (m <= 48) return .{ .sg = 1, .tiles = 3, .pairs = true };
    return .{ .sg = 1, .tiles = 2, .pairs = true };
}

pub fn valid(t: Tune) bool {
    if (t.wide_kept and (wideKeptIndex(t.wide_sg) == null or t.wide_nv > 16)) return false;
    if (t.wide_rb != 0 and t.wide_rb != 2) return false;
    return (t.tiles <= 2 or t.tiles == 4) and (t.nv == 8 or t.nv == 16 or t.nv == 32 or t.nv == 64) and (t.rb == 1 or t.rb == 2);
}

/// The deals the twin's tests and bench run: the default first.
pub const tunes = [_]Tune{
    .{},
    .{ .tiles = 4 },
    .{ .tiles = 2 },
    .{ .tiles = 1 },
    .{ .kept = true },
    .{ .kept = true, .short = true, .wide_kept = true },
    .{ .kept = true, .short = true, .bare = true, .wide_kept = true },
    .{ .kept = true, .short = true, .wide_kept = true, .wide_rb = 2 },
    .{ .kept = true, .short = true, .bare = true, .head_kept = true, .wide_kept = true },
};

/// MLX's `get_qmv_batch_limit` (quantized.cpp, MLX 266a9bd0) on the GPU `arch` ("applegpu_g17d"): from this many rows a
/// `k`-in, `n`-out quantized matmul leaves the vector kernels.
pub fn qmvBatchLimit(arch: []const u8, k: usize, n: usize) usize {
    const gen = device.naxArchGeneration(arch).gen;
    const size: u8 = if (arch.len > 0) arch[arch.len - 1] else 0;
    const small = k <= 2048 and n <= 2048;
    const mid = k <= 4096 and n <= 4096;
    if (gen >= 17 and size != 'd') return if (small) 33 else if (mid) 25 else 13;
    if (gen >= 15 and size != 'd') return if (small) 13 else if (mid) 15 else 13;
    if (gen >= 13 and size != 'd') return if (small) 14 else if (mid) 10 else if (gen == 13 and size == 's') 7 else 6;
    if (size == 'd') return if (small) 32 else if (mid) 18 else 12;
    return if (small) 18 else if (mid) 12 else 10;
}

/// Whether MLX runs 6 to 16 bf16 rows of an mxfp8 linear (`k` in, `n` out) on `fp_qmv_nax` (`use_qmv_mma`).
pub fn fp8Serves(nax: bool, k: usize, n: usize) bool {
    return nax and n >= 1024 and k >= 1024 and n % 32 == 0 and k % 128 == 0;
}

/// Whether MLX runs them of an affine linear (`bits`, groups of `gs`) on `affine_qmv_nax`; the twin reads groups of 32
/// to 128.
pub fn affineServes(nax: bool, k: usize, n: usize, bits: u32, gs: u32) bool {
    return nax and bits >= 3 and bits <= 8 and bits != 7 and (gs == 32 or gs == 64 or gs == 128) and n >= 512 and k >= 1024 and n % 32 == 0 and k % 128 == 0;
}

/// Whether MLX runs 2 to 16 rows of a grouped mxfp8 linear (`[groups, rows, k]` against `[groups, n, k]`) on batched
/// `fp_qmv_wide`: under the batch limit, past `qmv_quad`'s widths.
pub fn wideServes(arch: []const u8, k: usize, n: usize) bool {
    return 16 < qmvBatchLimit(arch, k, n) and k != 64 and k != 128 and k % 32 == 0 and n > 0;
}

/// The NAX kernels' header: MLX's steel NAX headers, the fp8 readers, the tile epilogue, then the kernel attribute
/// that makes the compiler fit 256 threads (the body's last line undefines it, so MLX's instantiation keeps a plain
/// `[[kernel]]`).
pub const nax_header: [:0]const u8 = naxHeader(8);
/// `nax_header` at `sg` simdgroups a threadgroup.
pub fn naxHeader(comptime sg: u32) [:0]const u8 {
    return ggemm.sentinel(ggemm.inlined(&.{ steel.defines, steel.type_traits, steel.integral_constant, steel.nax }) ++ "using namespace mlx::steel;\n" ++ qtwin.helpers ++ "\n" ++ kernelSource("plugins/deepseek_v41/kernels/rows_twin_header.metal") ++ std.fmt.comptimePrint("\n#define kernel kernel, max_total_threads_per_threadgroup({d})\n", .{32 * sg}));
}
/// The kept kernel's header at deal `d`: its simdgroups and tiles are text, so a lane declares only its tiles' tensors.
pub fn keptHeader(comptime d: Deal, comptime short: bool) [:0]const u8 {
    return keptHeaderOf(d, short, false);
}
/// The kept kernel's header for an affine weight at deal `d` (the kernel's GS and BITS are a launch's).
pub fn headHeader(comptime d: Deal) [:0]const u8 {
    return keptHeaderOf(d, false, true);
}
fn keptHeaderOf(comptime d: Deal, comptime short: bool, comptime affine_w: bool) [:0]const u8 {
    return ggemm.sentinel(naxHeader(d.sg) ++ kernelSource("plugins/deepseek_v41/kernels/rows_twin_kept_header.metal") ++ std.fmt.comptimePrint("#define DSV41_KEPT_SG {d}\n#define DSV41_KEPT_NT {d}\n#define DSV41_KEPT_SHORT {d}\n#define DSV41_KEPT_PAIRS {d}\n#define DSV41_KEPT_BARE {d}\n#define DSV41_KEPT_AFFINE {d}\n", .{ d.sg, d.tiles, @intFromBool(short), @intFromBool(d.pairs), @intFromBool(d.bare), @intFromBool(affine_w) }));
}
/// The deals `headDeal` hands out, each its own kernel, and their names.
pub const head_deals = [_]Deal{ .{ .sg = 2, .tiles = 2, .pairs = true }, .{ .sg = 8, .tiles = 3, .pairs = true }, .{ .sg = 1, .tiles = 3, .pairs = true }, .{ .sg = 1, .tiles = 2, .pairs = true } };
pub const head_names = [_][*:0]const u8{ "dsv41_rows_affine_kept_sg2_p2", "dsv41_rows_affine_kept_sg8_p3", "dsv41_rows_affine_kept_sg1_p3", "dsv41_rows_affine_kept_sg1_p2" };

/// `d`'s place in `head_deals`.
pub fn headIndex(d: Deal) ?usize {
    for (head_deals, 0..) |k, i| if (std.meta.eql(k, d)) return i;
    return null;
}
/// The dequant pairs test's launch: both dequants over every code, scale byte and place.
pub const pairs_header: [:0]const u8 = ggemm.sentinel(ggemm.inlined(&.{ steel.defines, steel.type_traits, steel.integral_constant, steel.nax }) ++ "using namespace mlx::steel;\n" ++ qtwin.helpers ++ "\n" ++ kernelSource("plugins/deepseek_v41/kernels/rows_twin_header.metal") ++ kernelSource("plugins/deepseek_v41/kernels/rows_twin_kept_header.metal"));
pub const pairs_source: [:0]const u8 = ggemm.sentinel(kernelSource("plugins/deepseek_v41/kernels/rows_twin_pairs.metal"));
pub const kept_source: [:0]const u8 = ggemm.sentinel(kernelSource("plugins/deepseek_v41/kernels/rows_twin_kept.metal") ++ "\n#undef kernel\n");
/// The deals `keptDeal` and `bareDeal` hand out, each its own kernel.
pub const kept_deals = [_]Deal{ .{ .sg = 1, .tiles = 2, .pairs = true }, .{ .sg = 2, .tiles = 2, .pairs = true }, .{ .sg = 8, .tiles = 1 }, .{ .sg = 8, .tiles = 2 }, .{ .sg = 8, .tiles = 2, .pairs = true }, .{ .sg = 8, .tiles = 3 }, .{ .sg = 1, .tiles = 1, .bare = true }, .{ .sg = 2, .tiles = 1, .bare = true }, .{ .sg = 4, .tiles = 1, .bare = true }, .{ .sg = 8, .tiles = 1, .bare = true } };
/// Each deal's kernel name with today's dequant, then with the short one.
pub const kept_names = [2][kept_deals.len][*:0]const u8{
    .{ "dsv41_rows_fp8_kept_sg1_p2", "dsv41_rows_fp8_kept_sg2_p2", "dsv41_rows_fp8_kept_sg8_t1", "dsv41_rows_fp8_kept_sg8_t2", "dsv41_rows_fp8_kept_sg8_p2", "dsv41_rows_fp8_kept_sg8_t3", "dsv41_rows_fp8_kept_sg1_b1", "dsv41_rows_fp8_kept_sg2_b1", "dsv41_rows_fp8_kept_sg4_b1", "dsv41_rows_fp8_kept_sg8_b1" },
    .{ "dsv41_rows_fp8_kept_sg1_p2_short", "dsv41_rows_fp8_kept_sg2_p2_short", "dsv41_rows_fp8_kept_sg8_t1_short", "dsv41_rows_fp8_kept_sg8_t2_short", "dsv41_rows_fp8_kept_sg8_p2_short", "dsv41_rows_fp8_kept_sg8_t3_short", "dsv41_rows_fp8_kept_sg1_b1_short", "dsv41_rows_fp8_kept_sg2_b1_short", "dsv41_rows_fp8_kept_sg4_b1_short", "dsv41_rows_fp8_kept_sg8_b1_short" },
};

/// `d`'s place in `kept_deals`.
pub fn keptIndex(d: Deal) ?usize {
    for (kept_deals, 0..) |k, i| if (std.meta.eql(k, d)) return i;
    return null;
}
pub const fp8_source: [:0]const u8 = ggemm.sentinel(kernelSource("plugins/deepseek_v41/kernels/rows_twin_nax.metal") ++ "\n#undef kernel\n");
pub const affine_source: [:0]const u8 = ggemm.sentinel(kernelSource("plugins/deepseek_v41/kernels/rows_twin_affine.metal") ++ "\n#undef kernel\n");
pub const wide_header: [:0]const u8 = ggemm.sentinel(qtwin.helpers ++ "\n#define kernel kernel, max_total_threads_per_threadgroup(64)\n");
pub const wide_source: [:0]const u8 = ggemm.sentinel(kernelSource("plugins/deepseek_v41/kernels/rows_twin_wide.metal") ++ "\n#undef kernel\n");

/// The kept grouped kernel's header at `sg` simdgroups a threadgroup: the readers, its word decode, its thread count.
pub fn wideKeptHeader(comptime sg: u32) [:0]const u8 {
    return ggemm.sentinel(qtwin.helpers ++ "\n" ++ kernelSource("plugins/deepseek_v41/kernels/rows_twin_wide_kept_header.metal") ++ std.fmt.comptimePrint("\n#define DSV41_WIDE_SG {d}\n#define kernel kernel, max_total_threads_per_threadgroup({d})\n", .{ sg, 32 * sg }));
}
pub const wide_kept_source: [:0]const u8 = ggemm.sentinel(kernelSource("plugins/deepseek_v41/kernels/rows_twin_wide_kept.metal") ++ "\n#undef kernel\n");
/// rows_twin_wide_rb.metal's simdgroups a threadgroup and its word loop's unroll (words a step).
pub const wide_rb_sg = 8;
const wide_rb_ju = 8;
/// rows_twin_wide_rb.metal's header: the readers, the word decode, its simdgroups, unroll and thread count.
pub const wide_rb_header: [:0]const u8 = ggemm.sentinel(qtwin.helpers ++ "\n" ++ kernelSource("plugins/deepseek_v41/kernels/rows_twin_wide_rb_header.metal") ++ std.fmt.comptimePrint("\n#define DSV41_WIDE_SG {d}\n#define DSV41_WIDE_JU {d}\n#define kernel kernel, max_total_threads_per_threadgroup({d})\n", .{ wide_rb_sg, wide_rb_ju, 32 * wide_rb_sg }));
pub const wide_rb_source: [:0]const u8 = ggemm.sentinel(kernelSource("plugins/deepseek_v41/kernels/rows_twin_wide_rb.metal") ++ "\n#undef kernel\n");
/// The simdgroup counts the kept grouped kernel is built at.
pub const wide_kept_sgs = [_]u32{ 2, 4, 8, 16 };
pub const wide_kept_names = [_][*:0]const u8{ "dsv41_rows_wide_kept_sg2", "dsv41_rows_wide_kept_sg4", "dsv41_rows_wide_kept_sg8", "dsv41_rows_wide_kept_sg16" };

pub fn wideKeptIndex(sg: u32) ?usize {
    return std.mem.indexOfScalar(u32, &wide_kept_sgs, sg);
}
/// The codes test's launch: `dsv41_qmv_e4m3` against its four-at-once forms.
pub const codes_header: [:0]const u8 = ggemm.sentinel(qtwin.helpers ++ "\n" ++ kernelSource("plugins/deepseek_v41/kernels/rows_twin_wide_kept_header.metal") ++ kernelSource("plugins/deepseek_v41/kernels/rows_twin_wide_rb_header.metal"));
pub const codes_source: [:0]const u8 = ggemm.sentinel(kernelSource("plugins/deepseek_v41/kernels/rows_twin_codes.metal"));

pub const fp8_ins = [_][*:0]const u8{ "w", "scales", "x" };
pub const affine_ins = [_][*:0]const u8{ "w", "scales", "biases", "x" };
pub const wide_ins = fp8_ins;

fn ci(v: usize) c_int {
    return @intCast(v);
}

fn buildKernel(name: [*:0]const u8, ins: []const [*:0]const u8, source: [:0]const u8, header: [:0]const u8) !mlx.mlx_fast_metal_kernel {
    const outs = [_][*:0]const u8{"y"};
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new(name, iv, ov, source.ptr, header.ptr, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    return k;
}

/// Whether `x` is `dims` dims of bf16 with at least 8 elements. It may be lazy: MLX copies a strided one row-major.
fn actRows(x: A, dims: usize) bool {
    return mlx.getShape(x).len == dims and mlx.mlx_array_dtype(x) == .bfloat16 and mlx.mlx_array_size(x) >= 8;
}

/// Whether weight `a` is evaluated, `dims` dims of `dt`, at least 8 elements and row-major: a view of one would be
/// copied whole at every call, and a lazy one's layout is not known yet.
fn loaded(a: A, dims: usize, dt: mlx.mlx_dtype) bool {
    const sh = mlx.getShape(a);
    if (sh.len != dims or mlx.mlx_array_dtype(a) != dt or mlx.mlx_array_size(a) < 8) return false;
    const st = mlx.arrayStridesIfAvailable(a) orelse return false;
    var want: usize = 1;
    var i = dims;
    while (i > 0) {
        i -= 1;
        if (st[i] != want) return false;
        want *= @intCast(sh[i]);
    }
    return true;
}

/// A launch's grid and threadgroup, as `Rows` makes them (the contract declares the same).
pub const Geometry = struct {
    grid: [3]c_int,
    tg: [3]c_int,
};

/// The NAX twins' geometry for `m` rows and `n` outputs: a threadgroup of 8 simdgroups a 32-column tile and `tiles`
/// 16-row tiles.
pub fn naxGeometry(t: Tune, m: usize, n: usize, k: usize) Geometry {
    const tiles = t.tilesFor(m, n, k);
    const groups = (m + 16 * tiles - 1) / (16 * tiles);
    return .{ .grid = .{ ci(32 * (n / 32)), ci(8 * groups), 1 }, .tg = .{ 32, 8, 1 } };
}

/// The kept grouped kernel's geometry for `m` rows, `groups` groups of `n` outputs: `nv` vectors and `2 sg` output
/// rows a threadgroup.
pub fn wideKeptGeometry(t: Tune, m: usize, n: usize, groups: usize) Geometry {
    const nv = t.wideNv(m);
    return .{ .grid = .{ ci(32 * ((m + nv - 1) / nv)), ci(t.wide_sg * ((n + 2 * t.wide_sg - 1) / (2 * t.wide_sg))), ci(groups) }, .tg = .{ 32, ci(t.wide_sg), 1 } };
}

/// rows_twin_wide_rb.metal's geometry for `m` rows, `groups` groups of `n` outputs at `rb` rows a lane and `nv`
/// vectors: 2 rb outputs a simdgroup, `wide_rb_sg` simdgroups.
pub fn wideRbGeometry(rb: u32, nv: u32, m: usize, n: usize, groups: usize) Geometry {
    const rows_tg = 2 * rb * wide_rb_sg;
    return .{ .grid = .{ ci(32 * ((m + nv - 1) / nv)), ci(wide_rb_sg * ((n + rows_tg - 1) / rows_tg)), ci(groups) }, .tg = .{ 32, wide_rb_sg, 1 } };
}

/// The kept kernel's geometry at deal `d`: `sg` simdgroups a 32-column tile and `tiles` 16-row tiles.
pub fn keptGeometry(d: Deal, m: usize, n: usize) Geometry {
    const groups = (m + 16 * d.tiles - 1) / (16 * d.tiles);
    return .{ .grid = .{ ci(32 * (n / 32)), ci(d.sg * groups), 1 }, .tg = .{ 32, ci(d.sg), 1 } };
}

/// The grouped twin's geometry for `m` rows, `groups` groups of `n` outputs: `nv` vectors and `4 rb` rows a threadgroup.
pub fn wideGeometry(t: Tune, m: usize, n: usize, groups: usize) Geometry {
    return .{ .grid = .{ ci(32 * ((m + t.nv - 1) / t.nv)), ci(2 * ((n + 4 * t.rb - 1) / (4 * t.rb))), ci(groups) }, .tg = .{ 32, 2, 1 } };
}

pub const Rows = struct {
    tune: Tune,
    fp8_k: mlx.mlx_fast_metal_kernel,
    affine_k: mlx.mlx_fast_metal_kernel,
    wide_k: mlx.mlx_fast_metal_kernel,
    /// rows_twin_kept.metal at each of `kept_deals`.
    kept_k: [kept_deals.len]mlx.mlx_fast_metal_kernel,
    /// rows_twin_wide_kept.metal at each of `wide_kept_sgs`.
    wide_kept_k: [wide_kept_sgs.len]mlx.mlx_fast_metal_kernel,
    /// rows_twin_wide_rb.metal.
    wide_rb_k: mlx.mlx_fast_metal_kernel,
    /// rows_twin_kept.metal reading an affine weight, at each of `head_deals`.
    head_k: [head_deals.len]mlx.mlx_fast_metal_kernel,

    pub fn build(tune: Tune) !Rows {
        if (!valid(tune)) return error.RowsTwinTune;
        const f = try buildKernel("dsv41_rows_fp8", &fp8_ins, fp8_source, nax_header);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(f);
        const a = try buildKernel("dsv41_rows_affine", &affine_ins, affine_source, nax_header);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(a);
        var kept: [kept_deals.len]mlx.mlx_fast_metal_kernel = undefined;
        var made: usize = 0;
        errdefer for (kept[0..made]) |k| {
            _ = mlx.mlx_fast_metal_kernel_free(k);
        };
        inline for (kept_deals, 0..) |d, di| {
            kept[made] = try buildKernel(kept_names[@intFromBool(tune.short)][di], &fp8_ins, kept_source, if (tune.short) comptime keptHeader(d, true) else comptime keptHeader(d, false));
            made += 1;
        }
        var wkept: [wide_kept_sgs.len]mlx.mlx_fast_metal_kernel = undefined;
        var wmade: usize = 0;
        errdefer for (wkept[0..wmade]) |k| {
            _ = mlx.mlx_fast_metal_kernel_free(k);
        };
        inline for (wide_kept_sgs, wide_kept_names) |sg, name| {
            wkept[wmade] = try buildKernel(name, &wide_ins, wide_kept_source, comptime wideKeptHeader(sg));
            wmade += 1;
        }
        var hk: [head_deals.len]mlx.mlx_fast_metal_kernel = undefined;
        var hmade: usize = 0;
        errdefer for (hk[0..hmade]) |k| {
            _ = mlx.mlx_fast_metal_kernel_free(k);
        };
        inline for (head_deals, head_names) |d, name| {
            hk[hmade] = try buildKernel(name, &affine_ins, kept_source, comptime headHeader(d));
            hmade += 1;
        }
        const rb = try buildKernel("dsv41_rows_wide_rb", &wide_ins, wide_rb_source, wide_rb_header);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(rb);
        return .{ .tune = tune, .fp8_k = f, .affine_k = a, .kept_k = kept, .wide_kept_k = wkept, .head_k = hk, .wide_rb_k = rb, .wide_k = try buildKernel("dsv41_rows_wide", &wide_ins, wide_source, wide_header) };
    }

    pub fn deinit(r: *Rows) void {
        for (r.kept_k) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
        for (r.wide_kept_k) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
        _ = mlx.mlx_fast_metal_kernel_free(r.wide_rb_k);
        for (r.head_k) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
        _ = mlx.mlx_fast_metal_kernel_free(r.fp8_k);
        _ = mlx.mlx_fast_metal_kernel_free(r.affine_k);
        _ = mlx.mlx_fast_metal_kernel_free(r.wide_k);
    }

    fn launch(k: mlx.mlx_fast_metal_kernel, s: mlx.mlx_stream, g: Geometry, out: [2]c_int, ins: []const A, ints: []const struct { [*:0]const u8, c_int }) !A {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out, 2, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, g.grid[0], g.grid[1], g.grid[2]));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, g.tg[0], g.tg[1], g.tg[2]));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
        for (ints) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], t[1]));
        const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));
        var y = mlx.mlx_array_new();
        mlx.check(mlx.mlx_vector_array_get(&y, ov, 0)) catch |e| {
            _ = mlx.mlx_array_free(y);
            return e;
        };
        return y;
    }

    /// x `[M, K]` bf16 times an mxfp8 weight (w uint32 `[N, K / 4]`, scales uint8 `[N, K / 32]`): y `[M, N]` bf16, each
    /// row `fp_qmv_nax`'s words on its 16-row tile, a new array the caller owns. Null (nothing launched) outside the
    /// shapes, layouts and dtypes the kernel reads.
    pub fn fp8(r: *const Rows, s: mlx.mlx_stream, x: A, w: A, scales: A) !?A {
        if (!mlx.streamIsGpu(s)) return declined("fp8: not a GPU stream");
        if (!actRows(x, 2)) return declined("fp8: x is not [M, K] bf16");
        if (!loaded(w, 2, .uint32)) return declined("fp8: w is not an evaluated row-major [N, K / 4] uint32");
        if (!loaded(scales, 2, .uint8)) return declined("fp8: scales are not an evaluated row-major [N, K / 32] uint8");
        const xs = mlx.getShape(x);
        const ws = mlx.getShape(w);
        const ss = mlx.getShape(scales);
        const m: usize = @intCast(xs[0]);
        const k: usize = @intCast(xs[1]);
        const n: usize = @intCast(ws[0]);
        if (k % 128 != 0 or n % 32 != 0) return declined("fp8: K is not a multiple of 128 or N of 32");
        if (ws[1] * 4 != xs[1] or ss[0] != ws[0] or ss[1] * 32 != xs[1]) return declined("fp8: w, scales and x do not agree on N and K");
        if (r.tune.kept) {
            const d = if (r.tune.bare) bareDeal(m, n, k) else keptDeal(m, n, k);
            return try launch(r.kept_k[keptIndex(d).?], s, keptGeometry(d, m, n), .{ ci(m), ci(n) }, &.{ w, scales, x }, &.{.{ "PLANT", @intFromBool(r.tune.plant) }});
        }
        return try launch(r.fp8_k, s, naxGeometry(r.tune, m, n, k), .{ ci(m), ci(n) }, &.{ w, scales, x }, &.{.{ "TILES", ci(r.tune.tilesFor(m, n, k)) }});
    }

    /// x `[M, K]` bf16 times an affine weight of `bits` over groups of `gs` (w uint32 `[N, K bits / 32]`, scales and
    /// biases bf16 `[N, K / gs]`): each row `affine_qmv_nax`'s words on its 16-row tile.
    pub fn affine(r: *const Rows, s: mlx.mlx_stream, x: A, w: A, scales: A, biases: A, bits: u32, gs: u32) !?A {
        if (!mlx.streamIsGpu(s)) return declined("affine: not a GPU stream");
        if (!actRows(x, 2)) return declined("affine: x is not [M, K] bf16");
        if (!loaded(w, 2, .uint32)) return declined("affine: w is not an evaluated row-major [N, K bits / 32] uint32");
        if (!loaded(scales, 2, .bfloat16) or !loaded(biases, 2, .bfloat16)) return declined("affine: scales or biases are not evaluated row-major [N, K / gs] bf16");
        const xs = mlx.getShape(x);
        const ws = mlx.getShape(w);
        const k: usize = @intCast(xs[1]);
        const n: usize = @intCast(ws[0]);
        if (bits < 3 or bits > 8 or bits == 7 or (gs != 32 and gs != 64 and gs != 128)) return declined("affine: bits outside 3-8 (not 7) or groups other than 32, 64, 128");
        if (k % 128 != 0 or n % 32 != 0) return declined("affine: K is not a multiple of 128 or N of 32");
        if (@as(usize, @intCast(ws[1])) * 32 != k * bits or !std.mem.eql(c_int, mlx.getShape(scales), &.{ ws[0], ci(k / gs) }) or !std.mem.eql(c_int, mlx.getShape(biases), &.{ ws[0], ci(k / gs) })) return declined("affine: w, scales, biases and x do not agree on N and K");
        const m: usize = @intCast(xs[0]);
        if (r.tune.head_kept) {
            const d = headDeal(m);
            return try launch(r.head_k[headIndex(d).?], s, keptGeometry(d, m, n), .{ ci(m), ci(n) }, &.{ w, scales, biases, x }, &.{ .{ "GS", ci(gs) }, .{ "BITS", ci(bits) }, .{ "PLANT", @intFromBool(r.tune.plant) } });
        }
        return try launch(r.affine_k, s, naxGeometry(r.tune, m, n, k), .{ ci(m), ci(n) }, &.{ w, scales, biases, x }, &.{ .{ "GS", ci(gs) }, .{ "BITS", ci(bits) }, .{ "TILES", ci(r.tune.tilesFor(m, n, k)) } });
    }

    /// x `[M, B K]` bf16 (row v's group b at v B K + b K) times a grouped mxfp8 weight (w uint32 `[B, N, K / 4]`, scales
    /// uint8 `[B, N, K / 32]`): y `[M, B N]` bf16, the groups' outputs joined along each row, each word batched
    /// `fp_qmv_wide`'s.
    pub fn grouped(r: *const Rows, s: mlx.mlx_stream, x: A, w: A, scales: A) !?A {
        if (!mlx.streamIsGpu(s)) return declined("grouped: not a GPU stream");
        if (!actRows(x, 2)) return declined("grouped: x is not [M, B K] bf16");
        if (!loaded(w, 3, .uint32)) return declined("grouped: w is not an evaluated row-major [B, N, K / 4] uint32");
        if (!loaded(scales, 3, .uint8)) return declined("grouped: scales are not an evaluated row-major [B, N, K / 32] uint8");
        const xs = mlx.getShape(x);
        const ws = mlx.getShape(w);
        const ss = mlx.getShape(scales);
        const b: usize = @intCast(ws[0]);
        const n: usize = @intCast(ws[1]);
        const k: usize = @as(usize, @intCast(ws[2])) * 4;
        if (k % 32 != 0 or @as(usize, @intCast(xs[1])) != b * k or ss[0] != ws[0] or ss[1] != ws[1] or @as(usize, @intCast(ss[2])) * 32 != k) return declined("grouped: w, scales and x do not agree on B, N and K");
        const m: usize = @intCast(xs[0]);
        return try r.launchWide(s, x, w, scales, m, n, b, r.tune.wide_rb);
    }

    /// x `[M, K]` bf16 times a plain mxfp8 weight (w uint32 `[N, K / 4]`, scales uint8 `[N, K / 32]`): y `[M, N]` bf16,
    /// `grouped` over one group, each row the words MLX's `fp_qmv_wide` gives it in a call of 2 to 5 rows.
    pub fn wide(r: *const Rows, s: mlx.mlx_stream, x: A, w: A, scales: A) !?A {
        if (!mlx.streamIsGpu(s)) return declined("wide: not a GPU stream");
        if (!actRows(x, 2)) return declined("wide: x is not [M, K] bf16");
        if (!loaded(w, 2, .uint32)) return declined("wide: w is not an evaluated row-major [N, K / 4] uint32");
        if (!loaded(scales, 2, .uint8)) return declined("wide: scales are not an evaluated row-major [N, K / 32] uint8");
        const xs = mlx.getShape(x);
        const ws = mlx.getShape(w);
        const ss = mlx.getShape(scales);
        const n: usize = @intCast(ws[0]);
        const k: usize = @as(usize, @intCast(ws[1])) * 4;
        if (k % 32 != 0 or @as(usize, @intCast(xs[1])) != k or ss[0] != ws[0] or @as(usize, @intCast(ss[1])) * 32 != k) return declined("wide: w, scales and x do not agree on N and K");
        // One group: the weight's own buffer under a leading axis of 1.
        var w3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w3);
        var s3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(s3);
        try mlx.check(mlx.mlx_reshape(&w3, w, &[_]c_int{ 1, ws[0], ws[1] }, 3, s));
        try mlx.check(mlx.mlx_reshape(&s3, scales, &[_]c_int{ 1, ss[0], ss[1] }, 3, s));
        return try r.launchWide(s, x, w3, s3, @intCast(xs[0]), n, 1, r.tune.commit_rb);
    }

    fn launchWide(r: *const Rows, s: mlx.mlx_stream, x: A, w: A, scales: A, m: usize, n: usize, b: usize, rb: u32) !A {
        if (rb != 0) {
            const d = wideRbDealFor(m);
            return try launch(r.wide_rb_k, s, wideRbGeometry(rb, d.nv, m, n, b), .{ ci(m), ci(b * n) }, &.{ w, scales, x }, &.{ .{ "NV", ci(d.nv) }, .{ "RB", ci(rb) }, .{ "JS", ci(d.js) } });
        }
        if (r.tune.wide_kept) return try launch(r.wide_kept_k[wideKeptIndex(r.tune.wide_sg).?], s, wideKeptGeometry(r.tune, m, n, b), .{ ci(m), ci(b * n) }, &.{ w, scales, x }, &.{.{ "NV", ci(r.tune.wideNv(m)) }});
        return try launch(r.wide_k, s, wideGeometry(r.tune, m, n, b), .{ ci(m), ci(b * n) }, &.{ w, scales, x }, &.{ .{ "NV", ci(r.tune.nv) }, .{ "RB", ci(r.tune.rb) } });
    }
};

test "rows twin: MLX's batch limit on the pair's M5 Ultra and its neighbours" {
    const t = std.testing;
    // M5 Ultra: wo_a (4096 in, 1024 out) stays on the vector kernels to 17 rows; the projections past 4096 leave at 12.
    try t.expectEqual(@as(usize, 18), qmvBatchLimit("applegpu_g17d", 4096, 1024));
    try t.expectEqual(@as(usize, 12), qmvBatchLimit("applegpu_g17d", 5120, 1792));
    try t.expectEqual(@as(usize, 25), qmvBatchLimit("applegpu_g17s", 4096, 1024));
    try t.expectEqual(@as(usize, 15), qmvBatchLimit("applegpu_g16s", 4096, 1024));
    try t.expectEqual(@as(usize, 10), qmvBatchLimit("applegpu_g14s", 4096, 1024));
    try t.expectEqual(@as(usize, 7), qmvBatchLimit("applegpu_g13s", 5120, 5120));
    try t.expectEqual(@as(usize, 6), qmvBatchLimit("applegpu_g13g", 5120, 5120));
    try t.expect(wideServes("applegpu_g17d", 4096, 1024));
    try t.expect(wideServes("applegpu_g17s", 4096, 1024));
    // An M4 Max runs 16 rows of wo_a on qmm: no twin there.
    try t.expect(!wideServes("applegpu_g16s", 4096, 1024));
}

test "rows twin: the release's projections are the kernels' shapes, and a deal's grid holds every row and column" {
    const t = std.testing;
    // One rank of the pair: q_kv 5120 -> 1792, wq_b 1280 -> 16384, wo_b 4096 -> 5120, the head 5120 -> 64640 at 8 bits.
    try t.expect(fp8Serves(true, 5120, 1792) and fp8Serves(true, 1280, 16384) and fp8Serves(true, 4096, 5120));
    try t.expect(affineServes(true, 5120, 64640, 8, 64));
    try t.expect(!fp8Serves(false, 5120, 1792) and !fp8Serves(true, 5120, 512) and !affineServes(true, 5120, 64640, 7, 64));
    for (tunes) |tune| {
        try t.expect(valid(tune));
        if (tune.kept) continue;
        for ([_]usize{ 16, 17, 24, 32, 48, 64 }) |m| {
            const g = naxGeometry(tune, m, 1792, 5120);
            try t.expectEqual(@as(c_int, 32 * 56), g.grid[0]);
            const groups: usize = @intCast(@divExact(g.grid[1], 8));
            const tiles = tune.tilesFor(m, 1792, 5120);
            try t.expect(groups * 16 * tiles >= m and (groups - 1) * 16 * tiles < m);
            const wg = wideGeometry(tune, m, 1024, 4);
            const vecs: usize = @intCast(@divExact(wg.grid[0], 32));
            const blocks: usize = @intCast(@divExact(wg.grid[1], 2));
            try t.expect(vecs * tune.nv >= m and (vecs - 1) * tune.nv < m);
            try t.expect(blocks * 4 * tune.rb >= 1024 and wg.grid[2] == 4);
        }
    }
    try t.expect(!valid(.{ .tiles = 3 }) and !valid(.{ .nv = 12 }) and !valid(.{ .rb = 4 }));
    // A deal's name fits the meters' line buffers.
    for (tunes) |tune| {
        var nb: [32]u8 = undefined;
        try t.expect(tune.name(&nb).len <= 24);
    }
    // Tiles by the call, as measured: q_kv and wq_b one, wo_b and the head the fewest that hold the rows.
    const by_call: Tune = .{};
    try t.expect(by_call.tilesFor(64, 1792, 5120) == 1 and by_call.tilesFor(64, 16384, 1280) == 1);
    try t.expect(by_call.tilesFor(32, 5120, 4096) == 2 and by_call.tilesFor(48, 5120, 4096) == 4 and by_call.tilesFor(64, 32320, 5120) == 4);
}

test "rows twin: the kept kernel's deal holds every row at each release shape, and is a kernel it builds" {
    const t = std.testing;
    for ([_][2]usize{ .{ 1792, 5120 }, .{ 16384, 1280 }, .{ 5120, 4096 } }) |nk| for (1..65) |m| for ([_]Deal{ keptDeal(m, nk[0], nk[1]), bareDeal(m, nk[0], nk[1]) }) |d| {
        try t.expect(keptIndex(d) != null);
        // The staged partials of every simdgroup past the first fit Metal's 32 KiB of threadgroup memory.
        if (d.sg > 1 and d.sg < 8) try t.expect((8 - 8 / d.sg) * d.tiles * 16 * 32 * 4 <= 32768);
        const g = keptGeometry(d, m, nk[0]);
        const groups: usize = @intCast(@divExact(g.grid[1], g.tg[1]));
        try t.expect(groups * 16 * d.tiles >= m and (groups - 1) * 16 * d.tiles < m);
        try t.expectEqual(@as(c_int, @intCast(nk[0])), g.grid[0]);
    };
    // As measured at 58 rows: wq_b a tile pair on one simdgroup, q_kv the 16-row kernel's deal, wo_b a pair on two.
    try t.expectEqual(Deal{ .sg = 1, .tiles = 2, .pairs = true }, keptDeal(58, 16384, 1280));
    try t.expectEqual(Deal{ .sg = 8, .tiles = 1 }, keptDeal(58, 1792, 5120));
    try t.expectEqual(Deal{ .sg = 2, .tiles = 2, .pairs = true }, keptDeal(58, 5120, 4096));
    try t.expectEqual(Deal{ .sg = 8, .tiles = 3 }, keptDeal(48, 5120, 4096));
    try t.expectEqual(Deal{ .sg = 8, .tiles = 1, .bare = true }, bareDeal(32, 1792, 5120));
    try t.expectEqual(Deal{ .sg = 4, .tiles = 1, .bare = true }, bareDeal(58, 1792, 5120));
    try t.expectEqual(Deal{ .sg = 1, .tiles = 1, .bare = true }, bareDeal(48, 16384, 1280));
    try t.expectEqual(keptDeal(58, 16384, 1280), bareDeal(58, 16384, 1280));
    try t.expectEqual(Deal{ .sg = 2, .tiles = 1, .bare = true }, bareDeal(58, 5120, 4096));
    // A pair is two tiles: the 32-row op takes no other count. A bare op is a one-tile threadgroup's: its guard is dead.
    for (kept_deals) |d| try t.expect((!d.pairs or d.tiles == 2) and (!d.bare or d.tiles == 1));
    // The head's deals: every one a kernel, its rows held, its staged partials inside 32 KiB.
    for (1..65) |m| {
        const d = headDeal(m);
        try t.expect(headIndex(d) != null and d.pairs and (d.tiles == 2 or d.tiles == 3));
        if (d.sg > 1 and d.sg < 8) try t.expect((8 - 8 / d.sg) * d.tiles * 16 * 32 * 4 <= 32768);
        const g = keptGeometry(d, m, 32320);
        const groups: usize = @intCast(@divExact(g.grid[1], g.tg[1]));
        try t.expect(groups * 16 * d.tiles >= m and (groups - 1) * 16 * d.tiles < m);
    }
}

test "rows twin: the kept grouped kernel's vectors a call waste few slots, and every count is one it deals" {
    const t = std.testing;
    for (1..65) |m| {
        const nv = wideNvFor(m);
        try t.expect(std.mem.indexOfScalar(u32, &wide_nvs, nv) != null);
        // Never more than 6 slots past the rows from 17 rows on (16 vectors a threadgroup waste up to 15).
        if (m >= 17) try t.expect((m + nv - 1) / nv * nv - m <= 6);
    }
    // As measured: a count that divides the rows where one is dealt.
    try t.expectEqual(@as(u32, 12), wideNvFor(48));
    try t.expectEqual(@as(u32, 12), wideNvFor(60));
    try t.expectEqual(@as(u32, 13), wideNvFor(52));
    try t.expectEqual(@as(u32, 11), wideNvFor(33));
    try t.expectEqual(@as(u32, 10), wideNvFor(40));
    for (wide_nvs) |nv| try t.expectEqual(nv, wideNvFor(nv));
}

test "rows twin: rows_twin_wide_rb's grid holds every row and output, at a deal it has, with few slots past the rows" {
    const t = std.testing;
    for (1..65) |m| {
        const d = wideRbDealFor(m);
        const nv = d.nv;
        try t.expect(d.js == 1 or d.js == 2);
        if (m >= 17) try t.expect((m + nv - 1) / nv * nv - m <= 4);
        const g = wideRbGeometry(2, nv, m, 1024, 4);
        const vecs: usize = @intCast(@divExact(g.grid[0], 32));
        const blocks: usize = @intCast(@divExact(g.grid[1], g.tg[1]));
        try t.expect(vecs * nv >= m and (vecs - 1) * nv < m);
        try t.expect(blocks * 2 * 2 * wide_rb_sg >= 1024 and (blocks - 1) * 2 * 2 * wide_rb_sg < 1024 and g.grid[2] == 4);
    }
    // The load warms each deal with a call of that many rows; as measured, 6 vectors at 58 rows, 8 at 61 and 64.
    for (wide_rb_deals) |d| try t.expectEqual(d, wideRbDealFor(d.nv));
    try t.expectEqual(@as(u32, 6), wideRbDealFor(58).nv);
    try t.expectEqual(@as(u32, 8), wideRbDealFor(61).nv);
    try t.expectEqual(@as(u32, 8), wideRbDealFor(64).nv);
}

/// The arrays a test makes, freed together.
const Bag = struct {
    items: std.ArrayList(A) = .empty,

    fn add(b: *Bag, a: A) !A {
        try b.items.append(std.testing.allocator, a);
        return a;
    }

    fn deinit(b: *Bag) void {
        for (b.items.items) |a| _ = mlx.mlx_array_free(a);
        b.items.deinit(std.testing.allocator);
    }

    fn normal(b: *Bag, shape: []const c_int, std_: f32, seed: u64) !A {
        var k = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k);
        try mlx.check(mlx.mlx_random_key(&k, seed));
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_normal(&o, shape.ptr, shape.len, .bfloat16, 0, std_, k, mlx.gpuStream()));
        return b.add(o);
    }

    /// `w` quantized: codes, scales and (affine) biases; none where the mode has no biases.
    fn quantize(b: *Bag, w: A, gs: c_int, bits: c_int, mode: [*:0]const u8) ![3]A {
        var qv = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(qv);
        try mlx.check(mlx.mlx_quantize(&qv, w, mlx.mlx_optional_int.some(gs), mlx.mlx_optional_int.some(bits), mode, .{ .ctx = null }, mlx.gpuStream()));
        var out: [3]A = .{ .{ .ctx = null }, .{ .ctx = null }, .{ .ctx = null } };
        for (out[0..mlx.mlx_vector_array_size(qv)], 0..) |*a, i| {
            a.* = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(a, qv, i));
            _ = try b.add(a.*);
        }
        return out;
    }

    fn rows(b: *Bag, x: A, lo: usize, hi: usize) !A {
        const sh = mlx.getShape(x);
        var start: [3]c_int = @splat(0);
        var stop: [3]c_int = undefined;
        @memcpy(stop[0..sh.len], sh);
        start[0] = ci(lo);
        stop[0] = ci(hi);
        const st: [3]c_int = @splat(1);
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&o, x, &start, sh.len, &stop, sh.len, &st, sh.len, mlx.gpuStream()));
        return b.add(o);
    }

    fn op(b: *Bag, comptime f: anytype, args: anytype) !A {
        var o = mlx.mlx_array_new();
        try mlx.check(@call(.auto, f, .{&o} ++ args ++ .{mlx.gpuStream()}));
        return b.add(o);
    }

    /// `x`'s values widened to f32 on the host (bf16 widens exactly), caller frees.
    fn host(b: *Bag, x: A) ![]f32 {
        const f = try b.op(mlx.mlx_astype, .{ x, mlx.mlx_dtype.float32 });
        mlx.check(mlx.mlx_array_eval(f)) catch |e| {
            // The launch's kernels compile here: MLX's message names a kernel that does not.
            var buf: [1024]u8 = undefined;
            std.debug.print("[rows-twin] evaluation failed: {s}: {s}\n", .{ @errorName(e), mlx.takeError(&buf) orelse "" });
            return e;
        };
        const n = mlx.mlx_array_size(f);
        return std.testing.allocator.dupe(f32, (mlx.mlx_array_data_float32(f) orelse return error.NoData)[0..n]);
    }
};

/// The projections a test runs: an mxfp8 linear `[n, k]`, an affine 8-bit one at groups of 64, or wo_a's `groups`
/// mxfp8 groups `[n, k]` each.
const Case = struct {
    kind: enum { fp8, affine, grouped },
    k: usize,
    n: usize,
    groups: usize = 1,

    /// MLX's call over 16 rows of `x16` (the rows today's 16-row call reads): `[16, out]`.
    fn mlxCall(c: Case, b: *Bag, x16: A, q: [3]A) !A {
        const some = mlx.mlx_optional_int.some;
        return switch (c.kind) {
            .fp8 => b.op(mlx.mlx_quantized_matmul, .{ x16, q[0], q[1], q[2], true, some(32), some(8), "mxfp8" }),
            .affine => b.op(mlx.mlx_quantized_matmul, .{ x16, q[0], q[1], q[2], true, some(64), some(8), "affine" }),
            .grouped => blk: {
                // attnOutGrouped and regroupRows: `[groups, rows, k]` against `[groups, n, k]`, then each row's groups joined.
                const r: c_int = @intCast(mlx.getShape(x16)[0]);
                const g = ci(c.groups);
                const ob = try b.op(mlx.mlx_transpose_axes, .{ try b.op(mlx.mlx_reshape, .{ x16, &[_]c_int{ r, g, ci(c.k) }, @as(usize, 3) }), &[_]c_int{ 1, 0, 2 }, @as(usize, 3) });
                const y = try b.op(mlx.mlx_quantized_matmul, .{ ob, q[0], q[1], q[2], true, some(32), some(8), "mxfp8" });
                const t = try b.op(mlx.mlx_transpose_axes, .{ y, &[_]c_int{ 1, 0, 2 }, @as(usize, 3) });
                break :blk b.op(mlx.mlx_reshape, .{ t, &[_]c_int{ r, -1 }, @as(usize, 2) });
            },
        };
    }

    fn twin(c: Case, r: *const Rows, b: *Bag, x: A, q: [3]A) !A {
        const y = switch (c.kind) {
            .fp8 => try r.fp8(mlx.gpuStream(), x, q[0], q[1]),
            .affine => try r.affine(mlx.gpuStream(), x, q[0], q[1], q[2], 8, 64),
            .grouped => try r.grouped(mlx.gpuStream(), x, q[0], q[1]),
        } orelse return error.RowsTwinDeclined;
        return b.add(y);
    }

    /// Random weights and their codes: `[groups, n, k / 4]` codes for the grouped case.
    fn weights(c: Case, b: *Bag, seed: u64) ![3]A {
        const w = try b.normal(&.{ ci(c.groups * c.n), ci(c.k) }, 1 / @sqrt(@as(f32, @floatFromInt(c.k))), seed);
        var q = switch (c.kind) {
            .fp8, .grouped => try b.quantize(w, 32, 8, "mxfp8"),
            .affine => try b.quantize(w, 64, 8, "affine"),
        };
        if (c.kind == .grouped) for (q[0..2]) |*a| {
            a.* = try b.op(mlx.mlx_reshape, .{ a.*, &[_]c_int{ ci(c.groups), ci(c.n), @intCast(mlx.getShape(a.*)[1]) }, @as(usize, 3) });
            a.* = try b.op(mlx.mlx_contiguous, .{ a.*, false });
        };
        // Evaluated, as a load leaves the model's weights: the twin reads only a known layout.
        for (q) |a| if (a.ctx != null) try mlx.check(mlx.mlx_array_eval(a));
        return q;
    }
};

/// One rank of the pair's projections (wq_b and wo_b at the release's widths, q_kv's 1792 outputs), a head's 8-bit
/// rows (8192 of its 64640), and wo_a's four groups.
const cases = [_]Case{
    .{ .kind = .fp8, .k = 5120, .n = 1792 },
    .{ .kind = .fp8, .k = 1280, .n = 16384 },
    .{ .kind = .fp8, .k = 4096, .n = 5120 },
    .{ .kind = .affine, .k = 5120, .n = 8192 },
    .{ .kind = .grouped, .k = 4096, .n = 1024, .groups = 4 },
};

/// Rows of `got` (`[rows, n]`) whose words differ from the 16-row call over their block of 16 (`blocks[r / 16]`).
fn rowsOff(b: *Bag, blocks: []const A, got: A, n: usize) !usize {
    const g = try b.host(got);
    defer std.testing.allocator.free(g);
    const rows = g.len / n;
    var off: usize = 0;
    var lo: usize = 0;
    while (lo < rows) : (lo += 16) {
        const w = try b.host(blocks[lo / 16]);
        defer std.testing.allocator.free(w);
        for (lo..@min(lo + 16, rows)) |r| {
            const want = w[(r - lo) * n ..][0..n];
            for (want, g[r * n ..][0..n]) |a, v| {
                if (!std.math.isFinite(a)) return error.NonFinite;
                if (@as(u32, @bitCast(a)) != @as(u32, @bitCast(v))) {
                    off += 1;
                    break;
                }
            }
        }
    }
    return off;
}

test "dsv41 rows twin: each row of a call of 16 to 64 rows has its 16-row quantized matmul's words, every deal" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    // The kernels copy the ones MLX runs 16 rows on with the matrix units.
    if (!device.naxAvailable()) return error.SkipZigTest;
    var rows_k: [tunes.len]Rows = undefined;
    var made: usize = 0;
    defer for (rows_k[0..made]) |*r| r.deinit();
    for (tunes) |t| {
        rows_k[made] = try Rows.build(t);
        made += 1;
    }
    var bad: usize = 0;
    for (cases, 0..) |c, ci_| {
        var b: Bag = .{};
        defer b.deinit();
        const q = try c.weights(&b, 100 + ci_);
        const x = try b.normal(&.{ 64, ci(c.groups * c.k) }, 1, 200 + ci_);
        var blocks: [4]A = undefined;
        for (&blocks, 0..) |*o, bi| o.* = try c.mlxCall(&b, try b.rows(x, 16 * bi, 16 * bi + 16), q);
        // Every tile count and simdgroup count a deal takes: partial last tiles (17, 33, 49, 58) and full ones.
        for (rows_k[0..made]) |*r| for ([_]usize{ 16, 17, 24, 32, 33, 40, 48, 49, 58, 64 }) |width| {
            const off = try rowsOff(&b, &blocks, try c.twin(r, &b, try b.rows(x, 0, width), q), c.groups * c.n);
            var nb: [32]u8 = undefined;
            if (off > 0) std.debug.print("[rows-twin] {s} k={d} n={d} groups={d} deal {s} width={d}: {d} rows differ\n", .{ @tagName(c.kind), c.k, c.n, c.groups, r.tune.name(&nb), width, off });
            bad += off;
        };
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
}

test "dsv41 rows twin: the row bar catches a moved row, and MLX's own 32-row call (control)" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    if (!device.naxAvailable()) return error.SkipZigTest;
    for ([_]Tune{ .{}, .{ .kept = true, .short = true, .wide_kept = true }, .{ .kept = true, .short = true, .bare = true, .wide_kept = true }, .{ .kept = true, .short = true, .wide_rb = 2 }, .{ .kept = true, .short = true, .bare = true, .head_kept = true, .wide_kept = true } }) |tune| try rowBarControl(tune);
}

fn rowBarControl(tune: Tune) !void {
    var r = try Rows.build(tune);
    defer r.deinit();
    for (cases, 0..) |c, ci_| {
        var b: Bag = .{};
        defer b.deinit();
        const q = try c.weights(&b, 300 + ci_);
        const x = try b.normal(&.{ 32, ci(c.groups * c.k) }, 1, 400 + ci_);
        const blocks = [_]A{ try c.mlxCall(&b, try b.rows(x, 0, 16), q), try c.mlxCall(&b, try b.rows(x, 16, 32), q) };
        // Row 21 takes row 22's input: the bar flags row 21 and no other.
        const parts = [_]A{ try b.rows(x, 0, 21), try b.rows(x, 22, 23), try b.rows(x, 22, 32) };
        const pv = mlx.mlx_vector_array_new_data(&parts, parts.len);
        defer _ = mlx.mlx_vector_array_free(pv);
        const moved = try b.op(mlx.mlx_concatenate_axis, .{ pv, @as(c_int, 0) });
        try std.testing.expectEqual(@as(usize, 1), try rowsOff(&b, &blocks, try c.twin(&r, &b, moved, q), c.groups * c.n));
        // MLX's call over all 32 rows takes another kernel: its rows land elsewhere.
        const whole = try rowsOff(&b, &blocks, try c.mlxCall(&b, x, q), c.groups * c.n);
        std.debug.print("[rows-twin] control {s} n={d}: MLX's 32-row call gives {d} of 32 rows other words\n", .{ @tagName(c.kind), c.n, whole });
        if (c.kind != .affine) try std.testing.expect(whole > 0);
    }
}

test "dsv41 rows twin kept: partials summed last to first give other words where the order shows (planted control)" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    if (!device.naxAvailable()) return error.SkipZigTest;
    for ([_]bool{ false, true }) |bare| try plantedControl(bare);
}

fn plantedControl(bare: bool) !void {
    var kept = try Rows.build(.{ .kept = true, .bare = bare });
    defer kept.deinit();
    var planted = try Rows.build(.{ .kept = true, .bare = bare, .plant = true });
    defer planted.deinit();
    var today = try Rows.build(.{});
    defer today.deinit();
    for (cases[0..3], 0..) |c, ci_| {
        var b: Bag = .{};
        defer b.deinit();
        // Unit weights, and a row whose first four K partials are 2^24, 1, -2^24, 1: summed in order 1, reversed 2.
        const ones = try b.op(mlx.mlx_astype, .{ try b.op(mlx.mlx_ones, .{ &[_]c_int{ ci(c.n), ci(c.k) }, @as(usize, 2), mlx.mlx_dtype.float32 }), mlx.mlx_dtype.bfloat16 });
        const q = try b.quantize(ones, 32, 8, "mxfp8");
        for (q) |a| if (a.ctx != null) try mlx.check(mlx.mlx_array_eval(a));
        const row = try std.testing.allocator.alloc(f32, c.k);
        defer std.testing.allocator.free(row);
        @memset(row, 0);
        row[5] = 16777216;
        row[128 + 5] = 1;
        row[256 + 5] = -16777216;
        row[384 + 5] = 1;
        const one = try b.add(mlx.mlx_array_new_data(row.ptr, &[_]c_int{ 1, ci(c.k) }, 2, .float32));
        const x = try b.op(mlx.mlx_astype, .{ try b.op(mlx.mlx_broadcast_to, .{ one, &[_]c_int{ 64, ci(c.k) }, @as(usize, 2) }), mlx.mlx_dtype.bfloat16 });
        var blocks: [4]A = undefined;
        for (&blocks, 0..) |*o, bi| o.* = try c.mlxCall(&b, try b.rows(x, 16 * bi, 16 * bi + 16), q);
        for ([_]usize{ 17, 32, 48, 58, 64 }) |width| {
            const xw = try b.rows(x, 0, width);
            // The kept kernel and today's twin hold MLX's 16-row words on this input; the planted order moves every row.
            try std.testing.expectEqual(@as(usize, 0), try rowsOff(&b, &blocks, try c.twin(&kept, &b, xw, q), c.n));
            try std.testing.expectEqual(@as(usize, 0), try rowsOff(&b, &blocks, try c.twin(&today, &b, xw, q), c.n));
            const off = try rowsOff(&b, &blocks, try c.twin(&planted, &b, xw, q), c.n);
            std.debug.print("[rows-kept] control case {d} width={d}{s}: planted order moves {d} of {d} rows\n", .{ ci_, width, if (bare) " bare" else "", off, width });
            try std.testing.expectEqual(width, off);
        }
    }
}

test "dsv41 rows twin wide rb: a grouped call of 2 to 16 rows has MLX's own call's words at that width, and a moved row shows (control)" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    if (!device.naxAvailable()) return error.SkipZigTest;
    var r = try Rows.build(.{ .wide_rb = 2 });
    defer r.deinit();
    const c = cases[4];
    var b: Bag = .{};
    defer b.deinit();
    const q = try c.weights(&b, 700);
    const x = try b.normal(&.{ 16, ci(c.groups * c.k) }, 1, 701);
    var bad: usize = 0;
    for (2..17) |width| {
        const xw = try b.rows(x, 0, width);
        const off = try rowsOff(&b, &.{try c.mlxCall(&b, xw, q)}, try c.twin(&r, &b, xw, q), c.groups * c.n);
        if (off > 0) std.debug.print("[rows-twin] wide rb width={d}: {d} rows differ from MLX's call of {d} rows\n", .{ width, off, width });
        bad += off;
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
    // Row 3 of an 8-row call takes row 4's input: the bar flags that row alone.
    const parts = [_]A{ try b.rows(x, 0, 3), try b.rows(x, 4, 5), try b.rows(x, 4, 8) };
    const pv = mlx.mlx_vector_array_new_data(&parts, parts.len);
    defer _ = mlx.mlx_vector_array_free(pv);
    const moved = try b.op(mlx.mlx_concatenate_axis, .{ pv, @as(c_int, 0) });
    try std.testing.expectEqual(@as(usize, 1), try rowsOff(&b, &.{try c.mlxCall(&b, try b.rows(x, 0, 8), q)}, try c.twin(&r, &b, moved, q), c.groups * c.n));
}

test "dsv41 rows twin meter small: wo_a at 2 to 16 rows, MLX's call against rows_twin_wide_rb in a chain of dependent launches (DSV41_DEC_UBENCH)" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    if (!device.naxAvailable() or !@import("../../../env.zig").on(.DSV41_DEC_UBENCH)) return error.SkipZigTest;
    var r = try Rows.build(.{ .wide_rb = 2 });
    defer r.deinit();
    const c = cases[4];
    const steps = 320;
    const sets = 6;
    const io = std.Io.Threaded.global_single_threaded.io();
    const iou = @import("../../../sdk/util/io_util.zig");
    var wb: Bag = .{};
    defer wb.deinit();
    var q: [sets][3]A = undefined;
    for (&q, 0..) |*o, i| o.* = try c.weights(&wb, 800 + i);
    const x = try wb.normal(&.{ 16, ci(c.groups * c.k) }, 1, 810);
    try mlx.check(mlx.mlx_array_eval(x));
    for ([_]usize{ 2, 4, 6, 8, 12, 16 }) |width| {
        const xw = try wb.rows(x, 0, width);
        try mlx.check(mlx.mlx_array_eval(xw));
        // Arm 0 the feeding ops alone, 1 MLX's call, 2 the twin.
        var us: [3]f64 = @splat(std.math.inf(f64));
        for (0..4) |rep| for (&us, 0..) |*best, arm| {
            var b: Bag = .{};
            defer b.deinit();
            var last: ?A = null;
            for (0..steps) |i| {
                const xi = try fedRows(&b, xw, last);
                last = switch (arm) {
                    0 => xi,
                    1 => try c.mlxCall(&b, xi, q[i % sets]),
                    else => try c.twin(&r, &b, xi, q[i % sets]),
                };
            }
            const t0 = iou.nowUsMonotonic(io);
            try mlx.check(mlx.mlx_array_eval(last.?));
            if (rep > 0) best.* = @min(best.*, @as(f64, @floatFromInt(iou.nowUsMonotonic(io) - t0)) / steps);
        };
        std.debug.print("[rows-kept-meter] wo_a small rows={d}: feed {d:.1} us a step; MLX's call {d:.1} us, rb2 nv{d} {d:.1} us (saved {d:.1})\n", .{ width, us[0], us[1] - us[0], wideRbDealFor(width).nv, us[2] - us[0], us[1] - us[2] });
    }
}

test "dsv41 rows twin head kept: the affine head on the kept deals holds MLX's 16-row words, and its partials summed last to first do not (planted control)" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    if (!device.naxAvailable()) return error.SkipZigTest;
    var kept = try Rows.build(.{ .kept = true, .head_kept = true });
    defer kept.deinit();
    var planted = try Rows.build(.{ .kept = true, .head_kept = true, .plant = true });
    defer planted.deinit();
    const c = cases[3];
    var b: Bag = .{};
    defer b.deinit();
    const q = try c.weights(&b, 700);
    const x = try b.normal(&.{ 64, ci(c.k) }, 1, 701);
    var blocks: [4]A = undefined;
    for (&blocks, 0..) |*o, bi| o.* = try c.mlxCall(&b, try b.rows(x, 16 * bi, 16 * bi + 16), q);
    // One width a deal `headDeal` hands out, and a partial last tile of each.
    for ([_]usize{ 17, 32, 33, 40, 41, 48, 49, 58, 64 }) |width| {
        const xw = try b.rows(x, 0, width);
        try std.testing.expectEqual(@as(usize, 0), try rowsOff(&b, &blocks, try c.twin(&kept, &b, xw, q), c.n));
        const off = try rowsOff(&b, &blocks, try c.twin(&planted, &b, xw, q), c.n);
        std.debug.print("[rows-kept] head control width={d}: planted order moves {d} of {d} rows\n", .{ width, off, width });
        // A row moves where one of its 8192 bf16 words crosses a rounding point under the other order: about a third
        // of random rows do (32-64 rows: 12-22), so the bar is that some do.
        try std.testing.expect(off > 0);
    }
}

test "dsv41 rows twin head meter: one rank's 8-bit head in a chain of dependent launches at 17 to 64 rows, today's deal and the kept ones (DSV41_DEC_UBENCH)" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    if (!device.naxAvailable() or !@import("../../../env.zig").on(.DSV41_DEC_UBENCH)) return error.SkipZigTest;
    var deals = [_]Rows{ try Rows.build(.{}), try Rows.build(.{ .kept = true, .head_kept = true }) };
    defer for (&deals) |*r| r.deinit();
    const c: Case = .{ .kind = .affine, .k = 5120, .n = 32320 };
    const steps = 60;
    const sets = 2;
    const io = std.Io.Threaded.global_single_threaded.io();
    const iou = @import("../../../sdk/util/io_util.zig");
    var wb: Bag = .{};
    defer wb.deinit();
    var q: [sets][3]A = undefined;
    for (&q, 0..) |*o, i| o.* = try c.weights(&wb, 800 + i);
    const x = try wb.normal(&.{ 64, ci(c.k) }, 1, 810);
    try mlx.check(mlx.mlx_array_eval(x));
    for ([_]usize{ 17, 32, 40, 48, 58, 64 }) |width| {
        const xw = try wb.rows(x, 0, width);
        try mlx.check(mlx.mlx_array_eval(xw));
        var us: [1 + deals.len]f64 = @splat(std.math.inf(f64));
        for (0..4) |rep| for (&us, 0..) |*best, arm| {
            var b: Bag = .{};
            defer b.deinit();
            var last: ?A = null;
            for (0..steps) |i| {
                const xi = try fedRows(&b, xw, last);
                last = if (arm == 0) xi else try c.twin(&deals[arm - 1], &b, xi, q[i % sets]);
            }
            const t0 = iou.nowUsMonotonic(io);
            try mlx.check(mlx.mlx_array_eval(last.?));
            if (rep > 0) best.* = @min(best.*, @as(f64, @floatFromInt(iou.nowUsMonotonic(io) - t0)) / steps);
        };
        const d = headDeal(width);
        std.debug.print("[rows-kept-meter] head rows={d}: feed {d:.1} us a step; today t{d} {d:.1} us, kept sg{d} t{d} paired {d:.1} us (saved {d:.1})\n", .{ width, us[0], deals[0].tune.tilesFor(width, c.n, c.k), us[1] - us[0], d.sg, d.tiles, us[2] - us[0], us[1] - us[2] });
    }
}

/// A chain's step: x plus a zero made from the last step's first column, so each launch waits for the one before it
/// (MLX runs independent launches at the same time).
fn fedRows(b: *Bag, x: A, last: ?A) !A {
    const y = last orelse return x;
    const col = try b.rows(try b.op(mlx.mlx_transpose, .{y}), 0, 1);
    const zero = try b.op(mlx.mlx_subtract, .{ col, col });
    return b.op(mlx.mlx_add, .{ x, try b.op(mlx.mlx_transpose, .{zero}) });
}

test "dsv41 rows twin meter: each mxfp8 projection in a chain of dependent launches at 17 to 64 rows, today's deal and the kept ones (DSV41_DEC_UBENCH)" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    if (!device.naxAvailable() or !@import("../../../env.zig").on(.DSV41_DEC_UBENCH)) return error.SkipZigTest;
    var deals = [_]Rows{ try Rows.build(.{}), try Rows.build(.{ .kept = true }), try Rows.build(.{ .kept = true, .short = true, .wide_kept = true }), try Rows.build(.{ .kept = true, .short = true, .bare = true, .wide_kept = true }), try Rows.build(.{ .kept = true, .short = true, .wide_rb = 2 }) };
    defer for (&deals) |*r| r.deinit();
    const names = [_][]const u8{ "q_kv", "wq_b", "wo_b", "wo_a" };
    // A chain long enough (tens of ms) that the GPU leaves its slow state early in it, over `sets` weight sets in
    // turn, as a round's layers each bring their own. Arm 0 is the feeding ops alone, taken off the others.
    const steps = 320;
    const sets = 6;
    const io = std.Io.Threaded.global_single_threaded.io();
    const iou = @import("../../../sdk/util/io_util.zig");
    for ([_]Case{ cases[0], cases[1], cases[2], cases[4] }, names, 0..) |c, name, ci_| {
        var wb: Bag = .{};
        defer wb.deinit();
        var q: [sets][3]A = undefined;
        for (&q, 0..) |*o, i| o.* = try c.weights(&wb, 500 + 10 * ci_ + i);
        const x = try wb.normal(&.{ 64, ci(c.groups * c.k) }, 1, 600 + ci_);
        try mlx.check(mlx.mlx_array_eval(x));
        for ([_]usize{ 17, 32, 40, 48, 52, 58, 61, 64 }) |width| {
            const xw = try wb.rows(x, 0, width);
            try mlx.check(mlx.mlx_array_eval(xw));
            var us: [1 + deals.len]f64 = @splat(std.math.inf(f64));
            for (0..4) |rep| for (&us, 0..) |*best, arm| {
                // The last deal differs from the one before only in wo_a.
                if (arm == deals.len and c.kind != .grouped) continue;
                var b: Bag = .{};
                defer b.deinit();
                var last: ?A = null;
                for (0..steps) |i| {
                    const xi = try fedRows(&b, xw, last);
                    last = if (arm == 0) xi else try c.twin(&deals[arm - 1], &b, xi, q[i % sets]);
                }
                const t0 = iou.nowUsMonotonic(io);
                try mlx.check(mlx.mlx_array_eval(last.?));
                // The first pass compiles the pipelines.
                if (rep > 0) best.* = @min(best.*, @as(f64, @floatFromInt(iou.nowUsMonotonic(io) - t0)) / steps);
            };
            const d = keptDeal(width, c.n, c.k);
            if (c.kind == .grouped) {
                std.debug.print("[rows-kept-meter] {s} rows={d}: feed {d:.1} us a step; today {d:.1} us, kept wide nv{d} sg{d} {d:.1} us (saved {d:.1}), rb2 nv{d} {d:.1} us (saved {d:.1} against kept wide)\n", .{ name, width, us[0], us[1] - us[0], deals[2].tune.wideNv(width), deals[2].tune.wide_sg, us[3] - us[0], us[1] - us[3], wideRbDealFor(width).nv, us[5] - us[0], us[3] - us[5] });
                continue;
            }
            const bd = bareDeal(width, c.n, c.k);
            std.debug.print("[rows-kept-meter] {s} rows={d}: feed {d:.1} us a step; today {d:.1} us, kept sg{d} t{d}{s} {d:.1} us (saved {d:.1}), with the short dequant {d:.1} us (saved {d:.1}), bare sg{d} t{d}{s} {d:.1} us (saved {d:.1} more)\n", .{ name, width, us[0], us[1] - us[0], d.sg, d.tiles, if (d.pairs) " paired" else "", us[2] - us[0], us[1] - us[2], us[3] - us[0], us[1] - us[3], bd.sg, bd.tiles, if (bd.pairs) " paired" else if (bd.bare) " bare" else "", us[4] - us[0], us[3] - us[4] });
        }
    }
}

test "dsv41 rows twin dequant pairs: the short dequant gives today's word for every code and scale byte in each place, and another at the next scale (control)" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    if (!device.naxAvailable()) return error.SkipZigTest;
    var b: Bag = .{};
    defer b.deinit();
    const k = try buildKernel("dsv41_rows_pairs", &.{"x"}, pairs_source, pairs_header);
    defer _ = mlx.mlx_fast_metal_kernel_free(k);
    // Three fillers for a word's other bytes: zeros, ones, this pattern.
    const filler: [8]u32 = @splat(0xA55AC33C);
    const x = try b.add(mlx.mlx_array_new_data(&filler, &[_]c_int{8}, 1, .uint32));
    const threads = 3 * 4 * 256 * 256;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ threads, 3 }, 2, .uint16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{x}, 1);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, mlx.gpuStream()));
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    _ = try b.add(y);
    try mlx.check(mlx.mlx_array_eval(y));
    const w = (mlx.mlx_array_data_uint16(y) orelse return error.NoData)[0 .. 3 * threads];
    var off: usize = 0;
    var control: usize = 0;
    for (0..threads) |i| {
        if (w[3 * i] != w[3 * i + 1]) {
            if (off < 8) std.debug.print("[rows-kept] dequant: code 0x{x:0>2} scale {d} place {d} filler {d}: today 0x{x:0>4}, short 0x{x:0>4}\n", .{ i & 255, (i >> 8) & 255, (i >> 16) & 3, i >> 18, w[3 * i], w[3 * i + 1] });
            off += 1;
        }
        control += @intFromBool(w[3 * i] != w[3 * i + 2]);
    }
    std.debug.print("[rows-kept] dequant pairs: {d} of {d} words differ; the next scale byte moves {d}\n", .{ off, threads, control });
    try std.testing.expectEqual(@as(usize, 0), off);
    // Every finite non-zero code at two scales in range lands on another word.
    try std.testing.expect(control > threads / 2);
}

test "dsv41 rows twin wide codes: a word's four e4m3 codes decoded at once (both forms) are the byte decode's floats, every code in each place" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var b: Bag = .{};
    defer b.deinit();
    const k = try buildKernel("dsv41_rows_codes", &.{"x"}, codes_source, codes_header);
    defer _ = mlx.mlx_fast_metal_kernel_free(k);
    const filler: [8]u32 = @splat(0xA55AC33C);
    const x = try b.add(mlx.mlx_array_new_data(&filler, &[_]c_int{8}, 1, .uint32));
    const threads = 3 * 4 * 256;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ threads, 3 }, 2, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{x}, 1);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, mlx.gpuStream()));
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    _ = try b.add(y);
    try mlx.check(mlx.mlx_array_eval(y));
    const w = (mlx.mlx_array_data_uint32(y) orelse return error.NoData)[0 .. 3 * threads];
    var off: usize = 0;
    var off_b: usize = 0;
    var distinct: usize = 0;
    for (0..threads) |i| {
        off += @intFromBool(w[3 * i] != w[3 * i + 1]);
        off_b += @intFromBool(w[3 * i] != w[3 * i + 2]);
        // The bar is not vacuous: a code and its neighbour decode apart (but 0x7e / 0x7f and their negatives' pair rule).
        if (i % 256 != 0) distinct += @intFromBool(w[3 * i] != w[3 * (i - 1)]);
    }
    std.debug.print("[rows-kept] wide codes: {d} (x4) and {d} (x4b) of {d} floats differ; {d} neighbouring codes decode apart\n", .{ off, off_b, threads, distinct });
    try std.testing.expectEqual(@as(usize, 0), off);
    try std.testing.expectEqual(@as(usize, 0), off_b);
    try std.testing.expect(distinct > threads * 9 / 10);
}
