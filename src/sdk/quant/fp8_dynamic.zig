//! Dynamic E4M3FN projections on a whole 128 x 128 scale grid.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const device = @import("../../mlx/device.zig");
const runs = @import("gguf/kernels.zig");
const plan = @import("fp8_block128_gemv.zig");
const Array = mlx.mlx_array;
const grid128 = @import("fp8_block128_claim.zig").grid128;
const block = @import("fp8_block128.zig");
const source = @import("../../mlx/kernels.zig").source;
pub const quant_source = source("kernels/linear/fp8_dynamic_quant.metal");
pub const gemm_source = source("kernels/linear/fp8_dynamic_gemm.metal");
pub const direct_source = source("kernels/linear/fp8_dynamic_direct.metal");
pub const split_source = source("kernels/linear/fp8_dynamic_split.metal");
pub const direct_header = source("kernels/linear/fp8_dynamic_direct_header.metal");
pub const sort_source = source("kernels/linear/fp8_dynamic_sort.metal");
pub const sort_inputs: []const [*:0]const u8 = &.{ "x", "order" };
var direct_kernel: ?mlx.mlx_fast_metal_kernel = null;
var split_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sort_kernel: ?mlx.mlx_fast_metal_kernel = null;
pub const gemm_inputs: []const [*:0]const u8 = &.{ "x", "w", "sc", "up", "us", "order", "offs", "tiles" };
pub const nax_header = source("kernels/hc/hc_prefill_nax_header.metal") ++ "\n#define FP8_NAX 1\n" ++ header;
pub const max_rows: c_int = plan.prompt_rows;
var gemm_kernel: ?mlx.mlx_fast_metal_kernel = null;
var nax_kernel: ?mlx.mlx_fast_metal_kernel = null;
pub const gemv_source = source("kernels/linear/fp8_dynamic_gemv.metal");
pub const header = block.header ++ "\n#define kernel kernel, max_total_threads_per_threadgroup(128)\n";
pub const gemv_inputs: []const [*:0]const u8 = &.{ "x", "w", "sc", "up", "us", "ids", "order" };
// Metal specialization keys seen by the pair's warm-up test.
pub const TestVariants = std.AutoHashMap([6]c_int, void);
pub var test_variants: ?*TestVariants = null;
var quant_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gemv_kernel: ?mlx.mlx_fast_metal_kernel = null;

pub const Weight = struct {
    codes: Array,
    grid: Array,

    pub fn deinit(w: Weight) void {
        _ = mlx.mlx_array_free(w.codes);
        _ = mlx.mlx_array_free(w.grid);
    }

    fn shape(w: Weight) !plan.Grid {
        if (w.codes.ctx == null or w.grid.ctx == null or mlx.mlx_array_dtype(w.codes) != .uint8 or
            mlx.mlx_array_dtype(w.grid) != .float32) return error.InvalidFp8Grid;
        const codes = mlx.getShape(w.codes);
        const scales = mlx.getShape(w.grid);
        if (codes.len == 5) return plan.ExpertTiles.grid(codes, scales) orelse error.InvalidFp8Layout;
        return plan.Grid.of(codes, scales) orelse error.InvalidFp8Grid;
    }
};

pub fn claims(w: Array, sc: Array) bool {
    return grid128(w, sc) != null;
}

pub fn directAvailable() bool {
    const d = device.device();
    return d.nax and d.osAtLeast(27, 0);
}

/// Direct gate/up keeps sorted slots through the down quantizer. Down always restores router order.
pub const Routes = struct {
    ids: Array,
    order: ?Array,
    rows: c_int,
    top: c_int,
    starts: ?[2]Array = null,
    paired_tiles: ?Array = null,
    experts: c_int = 0,
    mode: Gemm = .baseline,

    pub fn init(ids: Array, s: mlx.mlx_stream) !Routes {
        return initForBank(ids, 0, s);
    }

    pub fn initForBank(ids: Array, experts: c_int, s: mlx.mlx_stream) !Routes {
        return initMode(ids, experts, .baseline, s);
    }

    pub fn initMode(ids: Array, experts: c_int, mode: Gemm, s: mlx.mlx_stream) !Routes {
        return initPrompt(ids, experts, mode, false, s);
    }

    pub fn initPrompt(ids: Array, experts: c_int, mode: Gemm, paired_down: bool, s: mlx.mlx_stream) !Routes {
        const sh = mlx.getShape(ids);
        if (mlx.mlx_array_dtype(ids) != .uint32 or sh.len != 2 or sh[0] < 1 or sh[0] > max_rows or sh[1] < 1 or sh[1] > 8) return error.InvalidFp8Routes;
        var flat = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_reshape(&flat, ids, &.{sh[0] * sh[1]}, 1, s));
        // A single token has no cross-token expert reuse to sort for.
        if (sh[0] == 1) return .{ .ids = flat, .order = null, .rows = 1, .top = sh[1] };
        var order = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(order);
        try mlx.check(mlx.mlx_argsort_axis(&order, flat, 0, s));
        var r = Routes{ .ids = flat, .order = order, .rows = sh[0], .top = sh[1] };
        if (sh[0] > 16) {
            if (!mlx.streamIsGpu(s) or experts < 1) return error.InvalidFp8Routes;
            var sorted = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sorted);
            try mlx.check(mlx.mlx_take_axis(&sorted, flat, order, 0, s));
            var starts: [2]Array = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
            errdefer for (starts) |v| {
                _ = mlx.mlx_array_free(v);
            };
            r.mode = mode;
            try runs.runStarts(sorted, experts, mode.tile(), &starts, s);
            if (paired_down) {
                if (mode.kernel(0) != .direct) return error.InvalidFp8Routes;
                var pairs: [2]Array = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
                defer _ = mlx.mlx_array_free(pairs[0]);
                errdefer _ = mlx.mlx_array_free(pairs[1]);
                try runs.runStarts(sorted, experts, 64, &pairs, s);
                r.paired_tiles = pairs[1];
            }
            r.starts = starts;
            r.experts = experts;
        }
        return r;
    }
    pub fn deinit(r: Routes) void {
        _ = mlx.mlx_array_free(r.ids);
        if (r.order) |order| _ = mlx.mlx_array_free(order);
        if (r.paired_tiles) |tiles| _ = mlx.mlx_array_free(tiles);
        if (r.starts) |starts| for (starts) |v| {
            _ = mlx.mlx_array_free(v);
        };
    }
};

fn config(l: plan.Launch, shape: []const c_int, dt: mlx.mlx_dtype) !mlx.mlx_fast_metal_kernel_config {
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, shape.ptr, shape.len, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, l.grid[0], l.grid[1], l.grid[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, l.tg[0], l.tg[1], l.tg[2]));
    return c;
}

pub const max_split_blocks = 64;

fn splitBlocks(rows: c_int, top: c_int, blocks: c_int) c_int {
    const min_blocks: c_int = if (top == 0) 16 else 12;
    return if (blocks >= min_blocks and blocks <= max_split_blocks and (top == 0 or rows == 1)) blocks else 0;
}

/// A zero quantizer tile keeps packed codes. Split dense projections reuse the decoded row across output tiles.
pub fn activation(rows: c_int, routed: bool, blocks: c_int) struct { tile: c_int, words: c_int } {
    if (routed or rows > 16 or (rows == 1 and splitBlocks(rows, 0, blocks) == 0)) return .{ .tile = 0, .words = 33 };
    return .{ .tile = rows, .words = 65 };
}

/// Local single rows and routed slots use 32 packed words and a scale per block. Dense tiles store
/// the same codes as exact halves in K-major order, with all F32 scales at the end.
pub fn quantize(x: Array, routed: bool, s: mlx.mlx_stream) !Array {
    return quantizeFor(x, routed, .baseline, s);
}

/// A rank-two buffer marks the direct layout: contiguous E4M3 rows followed by their F32 scales.
pub fn quantizeFor(x: Array, routed: bool, mode: Gemm, s: mlx.mlx_stream) !Array {
    return quantizeGrouped(x, routed, mode, null, s);
}

fn quantLaunch(rows: c_int, blocks: c_int, mode: Gemm, wide: bool) plan.Launch {
    // MLX dispatches threads, so the last group can contain fewer than four complete SIMD groups.
    const height: c_int = if (wide and mode.planes() and rows > 16) 4 else 1;
    return .{ .grid = .{ 32, rows * blocks, 1 }, .tg = .{ 32, height, 1 } };
}

pub fn quantizeGrouped(x: Array, routed: bool, mode: Gemm, wide_calls: ?*u32, s: mlx.mlx_stream) !Array {
    if (!mlx.streamIsGpu(s)) return error.Fp8DynamicNeedsMetal;
    const sh = mlx.getShape(x);
    if (mlx.mlx_array_dtype(x) != .bfloat16 or sh.len != 2 or sh[0] < 1 or sh[0] > (if (routed) 8 * max_rows else max_rows) or sh[1] <= 0 or @rem(sh[1], 128) != 0) return error.InvalidFp8Input;
    const blocks = @divExact(sh[1], 128);
    const layout = activation(sh[0], routed, blocks);
    const direct = mode.planes() and sh[0] > 16;
    if (@import("builtin").is_test) if (test_variants) |keys| try keys.put(.{ layout.tile, -1, @intFromBool(direct), 0, 0, 0 }, {});
    const shape: []const c_int = if (direct) &.{ sh[0], blocks * 33 } else &.{ sh[0], blocks, layout.words };
    const launch = quantLaunch(sh[0], blocks, mode, wide_calls != null);
    const c = try config(launch, shape, .uint32);
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE", layout.tile));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "PLANES", @intFromBool(direct)));
    const k = try block.kernel(&quant_kernel, "fp8_dynamic_quant", &.{"x"}, "y", quant_source, header);
    const result = try block.applyKernel(k, c, &.{x}, s);
    if (launch.tg[1] > 1) wide_calls.?.* += 1;
    return result;
}

pub const Projection = struct {
    launch: plan.Launch,
    tile: c_int,
    cols: c_int,
    /// Number of 128-wide blocks kept in threadgroup memory, or zero for a serial fold.
    split: c_int,
};

pub fn projection(rows: c_int, top: c_int, limit: c_int, n: c_int, blocks: c_int) Projection {
    const split = splitBlocks(rows, top, blocks);
    // At eight rows four outputs fit the same scratch as two at sixteen. Keep at least 2048 SIMD groups.
    const wide = top == 0 and rows == 8 and n >= 4096 and (split != 0 or n >= 8192);
    const base_cols: c_int = if (limit == 0 and (top != 0 or rows >= 4)) 2 else 1;
    const cols = if (wide) 2 * base_cols else base_cols;
    const ks: c_int = if (split != 0) 4 else 1;
    var l = plan.launch(.{ .r = cols, .ks = ks, .rg = @divExact(4, ks) }, n);
    l.grid[2] = @max(1, rows * top);
    return .{ .launch = l, .tile = if (top == 0) rows else 1, .cols = cols, .split = split };
}

pub const prompt_tile = 16;

pub const Gemm = enum(c_int) {
    baseline,
    half,
    reuse,
    direct,
    split,
    staged,

    pub fn planes(mode: Gemm) bool {
        return mode == .direct or mode == .split or mode == .staged;
    }

    pub fn dense(mode: Gemm) Gemm {
        return switch (mode) {
            .split, .staged => .split,
            .direct => .direct,
            else => .baseline,
        };
    }

    pub fn kernel(mode: Gemm, limit: c_int) Gemm {
        return if (mode == .split and limit == 0) .direct else mode;
    }

    pub fn tile(mode: Gemm) c_int {
        return switch (mode) {
            .staged => 64,
            .split, .direct => 32,
            else => prompt_tile,
        };
    }

    /// Each nonempty expert adds at most one short tile. Both projections share the run boundaries.
    pub fn launch(mode: Gemm, jobs: c_int, experts: c_int, n: c_int, limit: c_int) plan.Launch {
        const per = mode.tile();
        const tiles = @divTrunc(jobs + per - 1, per) + @min(jobs, experts);
        const arm = mode.kernel(limit);
        if (arm == .staged or arm == .split) {
            const threads = per * @as(c_int, if (limit == 0) 1 else 2);
            return .{ .grid = .{ threads, @divExact(n, 32), tiles }, .tg = .{ threads, 1, 1 } };
        }
        const cols: c_int = if (limit == 0 or arm == .direct) 32 else 16;
        return .{ .grid = .{ 32, @divExact(n, cols), tiles }, .tg = .{ 32, 4, 1 } };
    }
};

/// Two 32-row tiles of the same expert, each with two 32-column SIMD groups.
pub fn pairedDownLaunch(jobs: c_int, experts: c_int, n: c_int) plan.Launch {
    const pairs = @divTrunc(jobs + 63, 64) + @min(jobs, experts);
    return .{ .grid = .{ 32, @divExact(n, 32), 2 * pairs }, .tg = .{ 32, 2, 2 } };
}

pub fn sortLaunch(jobs: c_int, blocks: c_int) plan.Launch {
    return .{ .grid = .{ blocks * 8, jobs, 1 }, .tg = .{ @min(blocks * 8, 128), 1, 1 } };
}

pub fn sortCodes(x: Array, order: Array, top: c_int, s: mlx.mlx_stream) !Array {
    const sh = mlx.getShape(x);
    const jobs = sh[0] * top;
    const c = try config(sortLaunch(jobs, @divExact(sh[1], 33)), &.{ jobs, sh[1] }, .uint32);
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROUTES", top));
    const k = try block.kernel(&sort_kernel, "fp8_dynamic_sort", sort_inputs, "y", sort_source, header);
    return block.applyKernel(k, c, &.{ x, order }, s);
}

fn gemm(x: Array, w: Weight, up: ?Weight, routes: ?Routes, limit: c_int, dt: mlx.mlx_dtype, s: mlx.mlx_stream, g: plan.Grid, jobs: c_int, mode: Gemm) !Array {
    const top = if (routes) |r| r.top else 0;
    if (routes) |r| if (r.starts == null or r.experts != g.experts.?) return error.InvalidFp8Routes;
    const direct = mode.planes();
    const split = mode == .split or mode == .staged;
    if (g.tiled and (!direct or mode == .staged)) return error.InvalidFp8Layout;
    if (direct and !directAvailable()) return error.Fp8DirectUnavailable;
    const pairs = if (routes != null and limit == 0) routes.?.paired_tiles else null;
    const launch = if (pairs != null) pairedDownLaunch(jobs, g.experts.?, g.n) else mode.launch(jobs, g.experts orelse 0, g.n, limit);
    const c = try config(launch, &.{ jobs, g.n }, dt);
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, if (direct) "PLANT" else "MODE", if (direct) 0 else @backingInt(mode)));
    if (split) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "STAGED", @intFromBool(mode == .staged)));
    if (direct) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILED", @intFromBool(g.tiled)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROUTES", top));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "LIMIT", limit));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
    const k = if (split)
        try block.kernel(&split_kernel, "fp8_dynamic_split", gemm_inputs, "y", split_source, direct_header)
    else if (direct)
        try block.kernel(&direct_kernel, "fp8_dynamic_direct", gemm_inputs, "y", direct_source, direct_header)
    else if (device.naxAvailable())
        try block.kernel(&nax_kernel, "fp8_dynamic_gemm_nax", gemm_inputs, "y", gemm_source, nax_header)
    else
        try block.kernel(&gemm_kernel, "fp8_dynamic_gemm", gemm_inputs, "y", gemm_source, header);
    const u = up orelse w;
    const starts = if (routes) |r| r.starts.? else [2]Array{ x, x };
    return block.applyKernel(k, c, &.{ x, w.codes, w.grid, u.codes, u.grid, if (routes) |r| r.order.? else x, starts[0], pairs orelse starts[1] }, s);
}

/// A positive limit fuses two first projections into BF16 clamped SwiGLU. Routed down returns unweighted F32 slots.
pub fn project(x: Array, w: Weight, up: ?Weight, routes: ?Routes, limit: c_int, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !Array {
    return projectFor(x, w, up, routes, limit, dt, null, s);
}

/// Dense gate/up has no run table to distinguish split banks from ordinary direct planes.
pub fn projectFor(x: Array, w: Weight, up: ?Weight, routes: ?Routes, limit: c_int, dt: mlx.mlx_dtype, requested: ?Gemm, s: mlx.mlx_stream) !Array {
    if (!mlx.streamIsGpu(s)) return error.Fp8DynamicNeedsMetal;
    const g = try w.shape();
    const xs = mlx.getShape(x);
    const blocks = @divExact(g.k, 128);
    if (mlx.mlx_array_dtype(x) != .uint32) return error.InvalidFp8Input;
    if (xs.len == 2) {
        if (xs[1] != blocks * 33 or (if (routes) |r| r.rows else xs[0]) <= 16) return error.InvalidFp8Input;
    } else if (xs.len != 3 or xs[1] != blocks or xs[2] != activation(xs[0], routes != null, blocks).words) return error.InvalidFp8Input;
    if ((g.experts != null) != (routes != null) or (dt != .float32 and dt != .bfloat16)) return error.InvalidFp8Projection;
    const rows = if (routes) |r| r.rows else xs[0];
    const top = if (routes) |r| r.top else 0;
    if (routes) |r| if (rows > 1 and r.order == null) return error.InvalidFp8Routes;
    const jobs = rows * @max(1, top);
    if (rows < 1 or rows > max_rows or xs[0] != (if (up != null) rows else jobs)) return error.InvalidFp8Rows;
    if (up) |u| {
        const ug = try u.shape();
        if (g.tiled != ug.tiled) return error.InvalidFp8Layout;
        if (limit <= 0 or dt != .bfloat16 or !std.meta.eql(g, ug)) return error.InvalidFp8Pair;
    } else if (limit != 0 or (routes != null and dt != .float32)) return error.InvalidFp8Projection;
    if (rows > 16) {
        const mode: Gemm = if (routes) |r| r.mode else if (requested) |m| m.dense() else if (xs.len == 2) .direct else .baseline;
        if (mode.planes() != (xs.len == 2)) return error.InvalidFp8Routes;
        const sorted = if (mode.planes() and top != 0 and up != null) try sortCodes(x, routes.?.order.?, top, s) else null;
        defer if (sorted) |a| {
            _ = mlx.mlx_array_free(a);
        };
        return gemm(sorted orelse x, w, up, routes, limit, dt, s, g, jobs, mode.kernel(limit));
    }
    const p = projection(rows, top, limit, g.n, xs[1]);
    if (@import("builtin").is_test) if (test_variants) |keys| try keys.put(.{ p.tile, top, limit, p.cols, p.split, @backingInt(dt) }, {});
    const c = try config(p.launch, &.{ jobs, g.n }, dt);
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    inline for (.{ .{ "TILE", p.tile }, .{ "ROUTES", top }, .{ "LIMIT", limit }, .{ "COLS", p.cols }, .{ "SPLIT", p.split } }) |arg|
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, arg[0], arg[1]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILED", @intFromBool(g.tiled)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
    const k = try block.kernel(&gemv_kernel, "fp8_dynamic_gemv", gemv_inputs, "y", gemv_source, header);
    const u = up orelse w;
    return block.applyKernel(k, c, &.{ x, w.codes, w.grid, u.codes, u.grid, if (routes) |r| r.ids else x, if (routes) |r| r.order orelse r.ids else x }, s);
}

pub fn linear(x: Array, w: Array, sc: Array, s: mlx.mlx_stream) anyerror!Array {
    return linearFor(x, w, sc, .baseline, s);
}

pub fn linearFor(x: Array, w: Array, sc: Array, mode: Gemm, s: mlx.mlx_stream) anyerror!Array {
    return linearGrouped(x, w, sc, mode, null, s);
}

pub fn linearGrouped(x: Array, w: Array, sc: Array, mode: Gemm, wide_calls: ?*u32, s: mlx.mlx_stream) anyerror!Array {
    const xs = mlx.getShape(x);
    if (xs.len == 0 or xs.len > 8) return error.InvalidFp8Input;
    const weight = Weight{ .codes = w, .grid = sc };
    const g = try weight.shape();
    if (g.experts != null or xs[xs.len - 1] != g.k) return error.InvalidFp8Projection;
    const rows = mlx.mlx_array_size(x) / @as(usize, @intCast(g.k));
    if (rows < 1 or rows > max_rows) return error.InvalidFp8Rows;
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, x, &.{ @intCast(rows), g.k }, 2, s));
    const q = try quantizeGrouped(flat, false, mode, wide_calls, s);
    defer _ = mlx.mlx_array_free(q);
    const y = try project(q, weight, null, null, 0, .bfloat16, s);
    if (xs.len == 2) return y;
    defer _ = mlx.mlx_array_free(y);
    var shape: [8]c_int = undefined;
    @memcpy(shape[0..xs.len], xs);
    shape[xs.len - 1] = g.n;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, y, &shape, xs.len, s));
    return out;
}

/// Use the served expert count for E in runStarts. MLX specializes arrays shorter than eight
/// elements as constant pointers, so even the synthetic dense scale grid needs eight entries.
pub fn warmPrompt(s: mlx.mlx_stream, experts: c_int, top: c_int, short: Gemm, long: Gemm, tiled: bool, paired_down: bool) !usize {
    const ops = @import("../../mlx/ops.zig");
    var g = ops.Graph.init(std.heap.c_allocator, s);
    defer g.deinit();
    const rows = 17;
    const q = try g.adopt(try quantizeFor(try g.zeros(&.{ rows, 128 }, .bfloat16), true, short, s));
    const dense = Weight{
        .codes = try g.zeros(&.{ 1024, 128 }, .uint8),
        .grid = try g.zeros(&.{ 8, 1 }, .float32),
    };
    const common = [_]Array{
        q,
        try g.adopt(try projectFor(q, dense, dense, null, 10, .bfloat16, short, s)),
        try g.adopt(try project(q, dense, null, null, 0, .bfloat16, s)),
        try g.adopt(try project(q, dense, null, null, 0, .float32, s)),
    };
    try ops.evalMany(&common);
    var count: usize = common.len;
    const bank = Weight{
        .codes = try g.zeros(if (tiled) &try plan.ExpertTiles.shape(experts, 128, 128) else &.{ experts, 128, 128 }, .uint8),
        .grid = try g.zeros(&.{ experts, 1, 1 }, .float32),
    };
    const shape = try bank.shape();
    const ids = try g.zeros(&.{ rows, top }, .uint32);
    const jobs = rows * top;
    var sorted: ?Array = null;
    const modes = [_]Gemm{ short, long };
    const n_modes: usize = if (short == long) 1 else 2;
    for (modes[0..n_modes]) |mode| {
        const r = try Routes.initPrompt(ids, experts, mode, paired_down, s);
        defer r.deinit();
        if (mode.planes() and sorted == null) {
            sorted = try g.adopt(try sortCodes(q, r.order.?, top, s));
            count += 1;
        }
        const down = sorted orelse try g.zeros(&.{ jobs, 1, 33 }, .uint32);
        const routed = [_]Array{
            r.starts.?[0],
            try g.adopt(try gemm(sorted orelse q, bank, bank, r, 10, .bfloat16, s, shape, jobs, mode)),
            try g.adopt(try gemm(down, bank, null, r, 0, .float32, s, shape, jobs, mode.kernel(0))),
        };
        try ops.evalMany(&routed);
        count += routed.len;
        if (r.paired_tiles != null) count += 1;
    }
    return count;
}

const t = std.testing;

test {
    _ = @import("fp8_dynamic_ref.zig");
}

test "fp8 dynamic: decode widths 1..16, repeated and disjoint expert slots, dense and rank partials" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const ref = @import("fp8_dynamic_ref.zig");
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const n = 256;
    const e = 4;
    var prng = std.Random.DefaultPrng.init(797);
    const rng = prng.random();
    var x: [16 * n]u16 = undefined;
    for (&x) |*v| v.* = plan.f32ToBf16(rng.floatNorm(f32));
    for ([_]f32{ 448, -0.0, 1.0625, 1.1875, 0x1p-10, -0x3p-10 }, 0..) |v, i| x[i] = plan.f32ToBf16(v);
    @memset(x[128..256], 0);
    var w: [e * n * n]u8 = undefined;
    for (&w) |*v| v.* = rng.uintLessThan(u8, 127) | (rng.int(u8) & 128);
    // Isolate every finite weight code, including the ones that widen from subnormal halves.
    @memset(x[n .. 2 * n], 0);
    x[n] = plan.f32ToBf16(448);
    for (0..256) |i| w[i * n] = if (i & 127 == 127) 0 else @intCast(i);
    var scales: [e * 4]f32 = undefined;
    for (&scales) |*v| v.* = 0.001 + 0.01 * rng.float(f32);
    const bank = Weight{ .codes = mlx.mlx_array_new_data(&w, &.{ e, n, n }, 3, .uint8), .grid = mlx.mlx_array_new_data(&scales, &.{ e, 2, 2 }, 3, .float32) };
    defer bank.deinit();
    const dense = Weight{ .codes = mlx.mlx_array_new_data(&w, &.{ n, n }, 2, .uint8), .grid = mlx.mlx_array_new_data(&scales, &.{ 2, 2 }, 2, .float32) };
    defer dense.deinit();
    try t.expect(claims(bank.codes, bank.grid) and claims(dense.codes, dense.grid));
    try t.expect(!claims(bank.codes, dense.grid) and !claims(bank.codes, bank.codes));
    try t.expect(!block.isBlockScaled(dense.codes, dense.grid));
    const uw = try t.allocator.alloc(u8, w.len);
    defer t.allocator.free(uw);
    for (uw) |*v| v.* = rng.uintLessThan(u8, 127) | (rng.int(u8) & 128);
    var us: [e * 4]f32 = undefined;
    for (&us) |*v| v.* = 0.001 + 0.004 * rng.float(f32);
    const up = Weight{ .codes = mlx.mlx_array_new_data(uw.ptr, &.{ e, n, n }, 3, .uint8), .grid = mlx.mlx_array_new_data(&us, &.{ e, 2, 2 }, 3, .float32) };
    defer up.deinit();
    var ids: [32]u32 = undefined;
    for (&ids, 0..) |*v, i| v.* = ([_]u32{ 3, 1, 0, 2, 1, 3, 2, 3 })[i % 8];
    var q: [16 * n]u8 = undefined;
    var sx: [32]f32 = undefined;
    try ref.quantize(&x, &q, &sx);
    var previous: [32 * n]f32 = undefined;
    var first: [16 * n]f32 = undefined;
    for (1..17) |m| {
        const input = mlx.mlx_array_new_data(&x, &.{ @intCast(m), n }, 2, .bfloat16);
        defer _ = mlx.mlx_array_free(input);
        const route = mlx.mlx_array_new_data(&ids, &.{ @intCast(m), 2 }, 2, .uint32);
        defer _ = mlx.mlx_array_free(route);
        const routes = try Routes.init(route, s);
        defer routes.deinit();
        try t.expectEqual(m == 1, routes.order == null);
        const quant = try quantize(input, true, s);
        defer _ = mlx.mlx_array_free(quant);
        if (m == 2) {
            var missing = routes;
            missing.order = null;
            try t.expectError(error.InvalidFp8Routes, project(quant, bank, up, missing, 10, .bfloat16, s));
        }
        try mlx.check(mlx.mlx_array_eval(quant));
        const words = mlx.mlx_array_data_uint32(quant).?;
        for (0..m * 2) |b| {
            try t.expectEqualSlices(u8, q[b * 128 ..][0..128], std.mem.sliceAsBytes(words[b * 33 ..][0..32]));
            try t.expectEqual(@as(u32, @bitCast(sx[b])), words[b * 33 + 32]);
        }
        const tile = try quantize(input, false, s);
        defer _ = mlx.mlx_array_free(tile);
        if (m == 2) {
            try t.expectError(error.InvalidFp8Input, project(quant, dense, null, null, 0, .float32, s));
            try t.expectError(error.InvalidFp8Input, project(tile, bank, up, routes, 10, .bfloat16, s));
        }
        const partial = try project(tile, dense, null, null, 0, .float32, s);
        defer _ = mlx.mlx_array_free(partial);
        const whole = (try @import("foreign.zig").linear(input, dense.codes, dense.grid, s)) orelse return error.UnclaimedFp8Grid;
        defer _ = mlx.mlx_array_free(whole);
        const mid = try project(quant, bank, up, routes, 10, .bfloat16, s);
        defer _ = mlx.mlx_array_free(mid);
        const down_x = try quantize(mid, true, s);
        defer _ = mlx.mlx_array_free(down_x);
        const down = try project(down_x, bank, null, routes, 0, .float32, s);
        defer _ = mlx.mlx_array_free(down);
        for ([_]Array{ partial, whole, mid, down }) |y| try mlx.check(mlx.mlx_array_eval(y));
        const got = mlx.mlx_array_data_float32(partial).?;
        const rounded = mlx.mlx_array_data_bfloat16(whole).?;
        const h = mlx.mlx_array_data_bfloat16(mid).?;
        const d = mlx.mlx_array_data_float32(down).?;
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(previous[0 .. (m - 1) * 2 * n]), std.mem.sliceAsBytes(d[0 .. (m - 1) * 2 * n]));
        @memcpy(previous[0 .. m * 2 * n], d[0 .. m * 2 * n]);
        const r = m - 1;
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(first[0 .. r * n]), std.mem.sliceAsBytes(got[0 .. r * n]));
        @memcpy(first[r * n ..][0..n], got[r * n ..][0..n]);
        const qr = q[r * n ..][0..n];
        const sr = sx[2 * r ..][0..2];
        for (0..n) |j| {
            const v = ref.dot(qr, w[j * n ..][0..n], sr, scales[j / 128 * 2 ..][0..2]);
            try t.expectEqual(v, got[r * n + j]);
            try t.expectEqual(plan.f32ToBf16(v), rounded[r * n + j]);
        }
        for (2 * r..2 * m) |slot| {
            var hq: [n]u8 = undefined;
            var hs: [2]f32 = undefined;
            try ref.quantize(h[slot * n ..][0..n], &hq, &hs);
            for (0..n) |j| {
                const row = ids[slot] * n + j;
                const wr = w[row * n ..][0..n];
                const at = row / 128 * 2;
                const sw = scales[at..][0..2];
                const gate = ref.dot(qr, wr, sr, sw);
                const u = ref.dot(qr, uw[row * n ..][0..n], sr, us[at..][0..2]);
                const want = ref.swiglu(gate, u, 10);
                const actual = plan.bf16ToF32(h[slot * n + j]);
                try t.expect(@abs(actual - want) <= 0.016 * @abs(want) + 0x1p-120);
                try t.expectEqual(ref.dot(&hq, wr, &hs, sw), d[slot * n + j]);
            }
        }
    }
}

test "fp8 dynamic: 64-block partials and distinct dense gate/up at every width 1..16" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const ref = @import("fp8_dynamic_ref.zig");
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const n = 128;
    const k = 8192;
    const blocks = k / 128;
    var prng = std.Random.DefaultPrng.init(297);
    const rng = prng.random();
    const codes = try t.allocator.alloc(u8, 2 * n * k);
    defer t.allocator.free(codes);
    for (codes) |*v| v.* = rng.uintLessThan(u8, 127) | (rng.int(u8) & 128);
    var sw: [2][blocks]f32 = undefined;
    var weights: [2]Weight = undefined;
    for (&weights, &sw, 0..) |*w, *sc, i| {
        for (sc) |*v| v.* = 0.0001 + 0.0008 * rng.float(f32);
        w.* = .{
            .codes = mlx.mlx_array_new_data(codes[i * n * k ..].ptr, &.{ n, k }, 2, .uint8),
            .grid = mlx.mlx_array_new_data(sc, &.{ 1, blocks }, 2, .float32),
        };
    }
    defer for (weights) |w| w.deinit();
    var x: [16 * k]u16 = undefined;
    for (&x) |*v| v.* = plan.f32ToBf16(rng.floatNorm(f32));
    var want: [16 * n]f32 = undefined;
    var hidden: [16 * n]f32 = undefined;
    for (1..17) |m| {
        var q: [k]u8 = undefined;
        var sx: [blocks]f32 = undefined;
        try ref.quantize(x[(m - 1) * k ..][0..k], &q, &sx);
        for (0..n) |j| {
            const i = (m - 1) * n + j;
            want[i] = ref.dot(&q, codes[j * k ..][0..k], &sx, &sw[0]);
            hidden[i] = ref.swiglu(want[i], ref.dot(&q, codes[(n + j) * k ..][0..k], &sx, &sw[1]), 10);
        }
        const input = mlx.mlx_array_new_data(&x, &.{ @intCast(m), k }, 2, .bfloat16);
        defer _ = mlx.mlx_array_free(input);
        const packed_x = try quantize(input, false, s);
        defer _ = mlx.mlx_array_free(packed_x);
        const partial = try project(packed_x, weights[0], null, null, 0, .float32, s);
        defer _ = mlx.mlx_array_free(partial);
        const mid = try project(packed_x, weights[0], weights[1], null, 10, .bfloat16, s);
        defer _ = mlx.mlx_array_free(mid);
        try mlx.check(mlx.mlx_array_eval(partial));
        try mlx.check(mlx.mlx_array_eval(mid));
        const got_partial = mlx.mlx_array_data_float32(partial).?[0 .. m * n];
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want[0 .. m * n]), std.mem.sliceAsBytes(got_partial));
        for (hidden[0 .. m * n], mlx.mlx_array_data_bfloat16(mid).?[0 .. m * n]) |h, got|
            try t.expect(@abs(plan.bf16ToF32(got) - h) <= 0.016 * @abs(h) + 0x1p-120);
    }
}

test "fp8 dynamic: wide prompt groups keep one SIMD per block and a short final group" {
    for (std.enums.values(Gemm)) |mode| {
        for ([_]c_int{ 1, 16, 17, 35, 1023, 2048, 2049, 8192 }) |rows| {
            const old = quantLaunch(rows, 3, mode, false);
            const wide = quantLaunch(rows, 3, mode, true);
            try t.expectEqual([3]c_int{ 32, rows * 3, 1 }, wide.grid);
            try t.expectEqual(old.grid, wide.grid);
            try t.expectEqual([3]c_int{ 32, 1, 1 }, old.tg);
            try t.expectEqual([3]c_int{ 32, if (mode.planes() and rows > 16) 4 else 1, 1 }, wide.tg);
        }
    }
}

test "fp8 dynamic: wide quantization and sorted planes match every word including zero and nonfinite blocks" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const pending = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(pending);
    const ops = @import("../../mlx/ops.zig");
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var prng = std.Random.DefaultPrng.init(381);
    for ([_]c_int{ 17, 35, 1023, 2048, 2049, 8192, 16384, 65536 }) |rows| {
        var g = ops.Graph.init(t.allocator, s);
        defer g.deinit();
        const width: c_int = switch (rows) {
            35 => 384,
            2049 => 8192,
            16384, 65536 => 1024,
            else => 4096,
        };
        const zero = try g.zeros(&.{ 1, 128 }, .bfloat16);
        const inf = try g.full(&.{ 1, 128 }, try g.scalar(std.math.inf(f32), .bfloat16), .bfloat16);
        const rest = try g.adopt(try @import("../testing/parity.zig").testRandUniformBf16(prng.random(), &.{ 1, rows * width - 256 }, -2, 2, s));
        const x = try g.reshape(try g.concat(&.{ zero, inf, rest }, 1), &.{ rows, width });
        const old = try g.adopt(try quantizeFor(x, true, .split, s));
        var calls: u32 = 0;
        const wide = try g.adopt(try quantizeGrouped(x, true, .split, &calls, s));
        try t.expectEqual(1, calls);
        try ops.expectBitEqual(wide, old);
        if (rows <= 8192) {
            const order = try g.astype(try g.arange(@floatFromInt(rows - 1), -1, -1, .int32), .uint32);
            const a = try g.adopt(try sortCodes(old, order, 1, s));
            const b = try g.adopt(try sortCodes(wide, order, 1, s));
            try ops.expectBitEqual(b, a);
        }
        if (rows == 35) {
            const scaled = try g.mul(x, try g.scalar(2, .bfloat16));
            const bad = try g.adopt(try quantizeGrouped(scaled, true, .split, &calls, s));
            try ops.eval(bad);
            const scale = 32 * 3 * 35 + 2;
            try t.expect(mlx.mlx_array_data_uint32(bad).?[scale] != mlx.mlx_array_data_uint32(old).?[scale]);
        }
    }
}
