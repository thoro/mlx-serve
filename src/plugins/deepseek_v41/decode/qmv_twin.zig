//! A batched twin of MLX's one-row quantized matmul for an mxfp8 linear's decode rows: y [L, N] = x [L, K] w [N, K]^T
//! (8-bit e4m3 codes, an e8m0 scale per 32 columns), each row's words the words MLX's quantized_matmul gives that row
//! alone, the weight read and dequantized once a chunk of rows.
//!
//! MLX runs x [1, K] on `fp_qmv_fast` where K is a multiple of 256 (quantized.cpp `qmv`, kernels/fp_quantized.h
//! `fp_qmv_fast_impl`), and two or more rows on kernels whose K reduction differs. kernels/qmv_twin.metal is
//! `fp_qmv_fast_impl`'s body over up to `Variant.nr` rows of x a threadgroup: a lane dequantizes its 8 weights and
//! their scale of each output row once a step and multiplies them into every row's own accumulators, so a row's
//! loads, products, sums and roundings are MLX's one-row call's on that row, in its order.
//!
//! An e4m3 weight (4 significant bits) times a bf16 value (8) is exact in f32 and a scale is a power of two, so a
//! fused multiply-add and a rounded multiply then add give the same sum: no contraction choice of either compiler
//! moves a bit. A launch's free axes (`Variant`) move no word: lane l reads the K offsets 8 l + 256 i whatever rows
//! of x share its threadgroup and whatever output rows share its simdgroup.
//! MLX only (no import of the model), so its MLX-free tests run in `zig build test`.

const std = @import("std");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");

const A = mlx.mlx_array;

/// The most rows a call takes: a batched decode call's widest (`dsv41.dec_rows`), past 16 rows in chunks of 16.
pub const max_rows: usize = 64;

/// A launch's free axes: `nr` rows of x a threadgroup (a call's rows past them take another chunk, which reads the
/// weight again) and `rps` output rows a simdgroup (MLX's own is 4).
pub const Variant = struct { nr: u32, rps: u32 };

pub fn valid(v: Variant) bool {
    return (v.nr == 4 or v.nr == 8 or v.nr == 16) and (v.rps == 1 or v.rps == 2 or v.rps == 4);
}

/// The variants `Twin` holds, and the one it serves at `rows` rows: the fewest rows a threadgroup that take the call
/// in one chunk, a thread's accumulators (`nr * rps`) at most 32; past 16 rows the widest, in chunks of 16 rows.
pub const served_variants = [_]Variant{ .{ .nr = 4, .rps = 4 }, .{ .nr = 8, .rps = 4 }, .{ .nr = 16, .rps = 2 } };

pub fn served(rows: usize) usize {
    return servedWith(rows, 2);
}

/// `served` with the variant calls past 8 rows take (`Twin.wide`): 2, the widest in chunks of 16 rows, or 1, 8 rows a
/// threadgroup in chunks of 8. Every variant gives a row the same words.
pub fn servedWith(rows: usize, wide: usize) usize {
    return if (rows <= 4) 0 else if (rows <= 8) 1 else wide;
}

pub const source = kernelSource("plugins/deepseek_v41/kernels/qmv_twin.metal");
pub const helpers = kernelSource("plugins/deepseek_v41/kernels/qmv_twin_header.metal");
const ins: []const [*:0]const u8 = &.{ "w", "scales", "x" };
const outs: []const [*:0]const u8 = &.{"y"};

/// A variant's kernel header, 0-terminated in `buf`: the element type and the variant as the kernel's constants (MLX's
/// MLX_MTL_CONST spelling), then the fp8 readers.
pub fn header(buf: []u8, v: Variant) ![:0]const u8 {
    return std.fmt.bufPrintSentinel(buf, "typedef bfloat16_t T;\n" ++
        "static constant constexpr const int NR = {d};\nstatic constant constexpr const int RPS = {d};\n{s}", .{ v.nr, v.rps, helpers }, 0);
}

fn ci(v: usize) c_int {
    return @intCast(v);
}

/// One variant's kernel. MLX compiles it at its first evaluated launch.
pub const Kernel = struct {
    v: Variant,
    kern: mlx.mlx_fast_metal_kernel,

    pub fn build(v: Variant) !Kernel {
        if (!valid(v)) return error.QmvTwinVariant;
        var hb: [helpers.len + 256]u8 = undefined;
        const h = try header(&hb, v);
        var nb: [48]u8 = undefined;
        const name = try std.fmt.bufPrintSentinel(&nb, "dsv41_qmv_twin_r{d}_t{d}", .{ v.nr, v.rps }, 0);
        const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const kern = mlx.mlx_fast_metal_kernel_new(name.ptr, iv, ov, source, h.ptr, true, false);
        if (kern.ctx == null) return error.MetalKernelCompileFailed;
        return .{ .v = v, .kern = kern };
    }

    pub fn deinit(k: *Kernel) void {
        _ = mlx.mlx_fast_metal_kernel_free(k.kern);
    }

    /// Whether the kernel takes `rows` bf16 rows of `k` columns against `w` (uint32 `[n, k / 4]`) and `scales` (uint8
    /// `[n, k / 32]`), both loaded and row-major (the kernel would copy a view whole at every call).
    fn takes(self: *const Kernel, x: A, w: A, scales: A) bool {
        const xs = mlx.getShape(x);
        const ws = mlx.getShape(w);
        const ss = mlx.getShape(scales);
        if (xs.len != 2 or ws.len != 2 or ss.len != 2) return false;
        if (xs[0] < 1 or xs[0] > max_rows or xs[1] < 256 or @mod(xs[1], 256) != 0) return false;
        if (ws[1] * 4 != xs[1] or ss[1] * 32 != xs[1] or ss[0] != ws[0] or ws[0] < 1) return false;
        if (@mod(ws[0], @as(c_int, @intCast(2 * self.v.rps))) != 0) return false;
        if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w) != .uint32 or mlx.mlx_array_dtype(scales) != .uint8) return false;
        const wst = mlx.arrayStridesIfAvailable(w) orelse return false;
        const sst = mlx.arrayStridesIfAvailable(scales) orelse return false;
        return wst[1] == 1 and wst[0] == @as(usize, @intCast(ws[1])) and sst[1] == 1 and sst[0] == @as(usize, @intCast(ss[1]));
    }

    /// x `[L, K]` times the mxfp8 weight, L of 1..`max_rows`: y `[L, N]` bf16, each row MLX's one-row words, a new
    /// array the caller owns. Null (nothing launched) where it declines: not the GPU, a shape, layout or dtype
    /// outside `takes`.
    pub fn linear(self: *const Kernel, s: mlx.mlx_stream, x: A, w: A, scales: A) !?A {
        if (!mlx.streamIsGpu(s) or !self.takes(x, w, scales)) return null;
        const rows: usize = @intCast(mlx.getShape(x)[0]);
        const n: usize = @intCast(mlx.getShape(w)[0]);
        const chunks = (rows + self.v.nr - 1) / self.v.nr;
        const tiles = n / (2 * self.v.rps);
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(rows), ci(n) }, 2, .bfloat16));
        // MLX's threadgroup (32 lanes, two simdgroups); a tile's chunks of rows side by side along x.
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(32 * tiles * chunks), 2, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 2, 1));
        const iv = mlx.mlx_vector_array_new_data(&[_]A{ w, scales, x }, 3);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, self.kern, iv, cfg, s));
        var y = mlx.mlx_array_new();
        mlx.check(mlx.mlx_vector_array_get(&y, ov, 0)) catch |e| {
            _ = mlx.mlx_array_free(y);
            return e;
        };
        return y;
    }
};

/// The served kernels (`served_variants`), one a row-count band.
pub const Twin = struct {
    kerns: [served_variants.len]Kernel,
    /// The variant a call past 8 rows takes (`servedWith`): 2 unless the model's load picked 1.
    wide: usize = 2,

    pub fn build() !Twin {
        var t: Twin = undefined;
        t.wide = 2;
        var made: usize = 0;
        errdefer for (t.kerns[0..made]) |*k| k.deinit();
        for (served_variants) |v| {
            t.kerns[made] = try Kernel.build(v);
            made += 1;
        }
        return t;
    }

    pub fn deinit(t: *Twin) void {
        for (&t.kerns) |*k| k.deinit();
    }

    /// `Kernel.linear` on the kernel `served` names for x's rows.
    pub fn linear(t: *const Twin, s: mlx.mlx_stream, x: A, w: A, scales: A) !?A {
        const xs = mlx.getShape(x);
        if (xs.len != 2 or xs[0] < 1 or xs[0] > max_rows) return null;
        return t.kerns[servedWith(@intCast(xs[0]), t.wide)].linear(s, x, w, scales);
    }

    /// One evaluated launch of every kernel on zeros against `w`, so each is compiled before a request's first
    /// step. False where a kernel declines the weight; an error where the GPU refuses a launch (a pipeline of under
    /// 64 threads a threadgroup).
    pub fn warm(t: *const Twin, s: mlx.mlx_stream, w: A, scales: A) !bool {
        const ws = mlx.getShape(w);
        if (ws.len != 2 or !mlx.streamIsGpu(s)) return false;
        for (&t.kerns) |*k| {
            var z = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(z);
            try mlx.check(mlx.mlx_zeros(&z, &[_]c_int{ ci(k.v.nr), ws[1] * 4 }, 2, .bfloat16, s));
            const y = (try k.linear(s, z, w, scales)) orelse return false;
            defer _ = mlx.mlx_array_free(y);
            try mlx.check(mlx.mlx_array_eval(y));
        }
        return true;
    }
};

test "qmv_twin: the variant and the element type are the kernel's constants, ahead of the fp8 readers" {
    const t = std.testing;
    var buf: [helpers.len + 256]u8 = undefined;
    const h = try header(&buf, .{ .nr = 8, .rps = 4 });
    const head = "typedef bfloat16_t T;\nstatic constant constexpr const int NR = 8;\nstatic constant constexpr const int RPS = 4;\n";
    try t.expect(std.mem.startsWith(u8, h, head));
    try t.expectEqualStrings(helpers, h[head.len..]);
    try t.expectEqual(@as(u8, 0), buf[h.len]);
}

test "qmv_twin: the variant past 8 rows is the widest unless the load picks 8 rows a threadgroup; up to 8 rows nothing moves" {
    const t = std.testing;
    for (1..max_rows + 1) |rows| {
        try t.expectEqual(served(rows), servedWith(rows, 2));
        if (rows <= 8) try t.expectEqual(served(rows), servedWith(rows, 1)) else try t.expectEqual(@as(usize, 1), servedWith(rows, 1));
    }
    try t.expectEqual(Variant{ .nr = 8, .rps = 4 }, served_variants[servedWith(58, 1)]);
}

test "qmv_twin: a call of up to 16 rows is served in one chunk, a wider one in chunks of 16, by a kernel of at most 32 accumulators a thread" {
    const t = std.testing;
    for (1..max_rows + 1) |rows| {
        const v = served_variants[served(rows)];
        try t.expect(valid(v));
        try t.expect(v.nr * v.rps <= 32);
        // The fewest rows a threadgroup that hold the call, else the most.
        if (rows <= 16) try t.expect(v.nr >= rows) else try t.expectEqual(@as(u32, 16), v.nr);
        for (served_variants) |o| try t.expect(o.nr < @min(rows, 16) or o.nr >= v.nr);
    }
    try t.expect(!valid(.{ .nr = 5, .rps = 4 }));
    try t.expect(!valid(.{ .nr = 8, .rps = 3 }));
}
