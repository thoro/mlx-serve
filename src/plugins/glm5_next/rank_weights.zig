//! A tensor rank's MLX buffers and the block-scaled projections borrowed by its kernels.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const abi = @import("../../abi/plugin.zig");
const host = @import("../../sdk/host.zig");
const Weights = @import("../../sdk/weights/resident.zig").Weights;
const info = if (@import("builtin").is_test) std.debug.print else @import("../../sdk/util/log.zig").info;
const trunk = @import("../../sdk/bases/kda_hybrid/trunk.zig");
const config = @import("config.zig");
const pack = @import("rank_pack.zig");

/// Borrowed from a bound Linear or Bank. A leading expert axis indexes both arrays.
pub const Fp8 = struct {
    codes: mlx.mlx_array,
    grid: mlx.mlx_array,
    shape: []const i32,

    pub fn of(proj: anytype) !Fp8 {
        if (proj.w.ctx == null or proj.s.ctx == null or mlx.mlx_array_dtype(proj.w) != .uint8 or
            mlx.mlx_array_dtype(proj.s) != .float32) return error.GlmDtype;
        const w = mlx.getShape(proj.w);
        const g = mlx.getShape(proj.s);
        if ((w.len != 2 and w.len != 3) or g.len != w.len or (w.len == 3 and w[0] != g[0])) return error.GlmScaleGrid;
        for (w[w.len - 2 ..], g[g.len - 2 ..]) |d, s| if (d <= 0 or @mod(d, 128) != 0 or @divExact(d, 128) != s) return error.GlmScaleGrid;
        return .{ .codes = proj.w, .grid = proj.s, .shape = w };
    }
};

const Sink = struct {
    weights: *Weights,
    gpu: *const host.abi.HostGpu,

    fn create(self: Sink, d: pack.Destination, dt: mlx.mlx_dtype) !mlx.mlx_array {
        var arr = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(arr);
        const v = self.gpu.alloc_uninit(self.gpu.ctx, &d.dims, d.ndim, @backingInt(dt), @ptrCast(&arr));
        if (!v.isOk()) return error.GlmRankAllocation;
        try self.weights.put(d.name, arr);
        return arr;
    }

    /// The array is freshly allocated and evaluated. The reader fills every row before publishing the map.
    pub fn buffer(self: Sink, d: pack.Destination) ![]u8 {
        const dt: mlx.mlx_dtype = switch (d.dtype) {
            .F8_E4M3 => .uint8,
            .F32 => .float32,
            .BF16 => .bfloat16,
        };
        const arr = self.weights.get(d.name) orelse try self.create(d, dt);
        if (!std.mem.eql(i32, mlx.getShape(arr), d.dims[0..d.ndim]) or mlx.mlx_array_dtype(arr) != dt or
            mlx.mlx_array_size(arr) * mlx.mlx_array_itemsize(arr) != d.bytes) return error.GlmBankGeometry;
        const data: [*]const u8 = switch (d.dtype) {
            .F8_E4M3 => mlx.mlx_array_data_uint8(arr) orelse return error.NoData,
            .F32 => @ptrCast(mlx.mlx_array_data_float32(arr) orelse return error.NoData),
            .BF16 => @ptrCast(mlx.mlx_array_data_bfloat16(arr) orelse return error.NoData),
        };
        return @constCast(data[0..d.bytes]);
    }
};

pub fn load(io: std.Io, a: std.mem.Allocator, dir: std.Io.Dir, options: pack.Options, pins: ?[]const pack.Pin) !Weights {
    var weights = Weights.init(a);
    errdefer weights.deinit();
    const sink = Sink{ .weights = &weights, .gpu = (try host.Host.process()).gpu() };
    const b = try pack.read(a, io, dir, options, pins, sink);
    const r = options.sh.?.rank;
    for (std.enums.values(pack.Family)) |f| info("[glm5-rank] rank={d} {s}={d} bytes\n", .{ r, @tagName(f), b.get(f) });
    info("[glm5-rank] rank={d} payload={d} resident={d} load_budget={d} bytes\n", .{ r, b.payload(), b.resident(), b.peak() });
    return weights;
}

pub fn bind(ctx: *const abi.LoadCtx) !*trunk.Model {
    if (ctx.span != null) return error.DistTensorPartMismatch;
    const c = config.of(ctx.parsed);
    const widths = try pack.Widths.init(c, .{ .rank = ctx.tp_rank, .size = ctx.tp_size });
    const local = try std.heap.c_allocator.create(config.Config);
    errdefer std.heap.c_allocator.destroy(local);
    local.* = c.*;
    widths.apply(local);
    var parsed = ctx.parsed.*;
    parsed.private = local;
    var rank_ctx = ctx.*;
    rank_ctx.parsed = &parsed;
    const m = try trunk.load(&rank_ctx, .{});
    errdefer {
        m.deinit();
        std.heap.c_allocator.destroy(m);
    }
    if (m.c.first_k_dense_replace >= m.layers.len or m.layers[m.c.first_k_dense_replace].mlp != .moe)
        return error.GlmRankGeometry;
    const head = mlx.getShape(m.head.w);
    if (head.len != 2 or head[0] != widths.vocab_rows or head[1] != c.hidden_size or mlx.mlx_array_dtype(m.head.w) != .bfloat16)
        return error.GlmRankGeometry;
    if (m.mtp != null) try trunk.readyHead(m);
    for (m.layers) |layer| switch (layer.mlp) {
        .dense => |d| try checkMlp(d),
        .moe => |moe| {
            try checkMlp(moe);
            try checkMlp(moe.shared orelse return error.GlmBankGeometry);
        },
    };
    m.owns_config = true;
    if (!@import("builtin").is_test) report(m, ctx.tp_rank);
    return m;
}

fn checkMlp(mlp: anytype) !void {
    inline for (.{ "gate", "up", "down" }) |key| _ = try Fp8.of(@field(mlp, key));
}

pub fn report(m: *const trunk.Model, rank: u32) void {
    const moe = m.layers[m.c.first_k_dense_replace].mlp.moe;
    inline for (.{ "gate", "up", "down" }) |key| {
        const b = @field(moe, key);
        info("[glm5-rank] rank={d} {s} u8={any} f32={any}\n", .{ rank, key, mlx.getShape(b.w), mlx.getShape(b.s) });
    }
    var active: usize = 0;
    var peak: usize = 0;
    _ = mlx.mlx_get_active_memory(&active);
    _ = mlx.mlx_get_peak_memory(&peak);
    info("[glm5-rank] rank={d} mtp={} active={d} peak={d} bytes\n", .{ rank, m.mtp != null, active, peak });
}
