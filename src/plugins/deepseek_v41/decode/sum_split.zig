const std = @import("std");

const dsv41 = @import("../deepseek_v41.zig");
const mlx = @import("../../../mlx/ffi.zig");
const A = mlx.mlx_array;

pub fn serves(rows: usize, cols: usize) bool {
    return cols == 5120 and rows <= dsv41.dec_rows and rows * cols > 512 * 1024 / @sizeOf(u16);
}

/// An exact power-of-two prefix leaves only the tail subject to JACCL's full-buffer padding.
fn prefix(words: usize) usize {
    return std.math.floorPowerOfTwo(usize, words - 1);
}

/// Returns an owned bf16 array. The dependency orders both collectives on every rank in one evaluation.
pub fn reduce(gpa: std.mem.Allocator, x: A, group: anytype) !A {
    const cs = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cs);
    var sc = dsv41.Scope.init(gpa, cs);
    defer sc.deinit();
    const n = mlx.mlx_array_size(x);
    const cut = prefix(n);
    const flat = try sc.reshape(x, &.{-1});
    const head = try sc.keep(try group.allSum(try sc.slice(flat, 0, 0, cut)));
    const tail = try sc.after(try sc.slice(flat, 0, cut, n), &.{head});
    const rest = try sc.keep(try group.allSum(tail));
    return sc.out(try sc.reshape(try sc.concat(&.{ head, rest }, 0), mlx.getShape(x)));
}

test "dsv41 decode sum split peels the padded tail only at pair verify widths" {
    for ([_]usize{ 48, 51, 52, 53, 58, 64, 65 }, [_]bool{ false, false, true, true, true, true, false }) |rows, want| {
        try std.testing.expectEqual(want, serves(rows, 5120));
        if (want) try std.testing.expectEqual(@as(usize, 262144), prefix(rows * 5120));
    }
    try std.testing.expect(!serves(64, 4096)); // exactly 512 KiB
    try std.testing.expectEqual(@as(usize, 131072), prefix(262144));
}
