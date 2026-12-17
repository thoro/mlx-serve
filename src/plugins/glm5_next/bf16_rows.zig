//! Keep MLX's one-row reduction order for the tensor pair's verify window.
const mlx = @import("../../mlx/ffi.zig");
const trunk = @import("../../sdk/bases/kda_hybrid/trunk.zig");
const Array = mlx.mlx_array;

pub fn matmul(m: *const trunk.Model, x: Array, wt: Array) !Array {
    const Call = struct {
        s: mlx.mlx_stream,
        w: Array,
        fn run(c: @This(), row: Array) anyerror!Array {
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_matmul(&out, row, c.w, c.s));
            return out;
        }
    };
    return @import("../../sdk/bases/blocks/linear.zig").eachRows(x, 1, m.s, Call{ .s = m.s, .w = wt }, Call.run);
}
