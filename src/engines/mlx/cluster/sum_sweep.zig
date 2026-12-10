//! Pair sum sizes for the live probe and the device-free JACCL replay.
const std = @import("std");

pub const sizes_kib = [_]usize{ 64, 256, 448, 480, 512, 520, 545, 580, 600, 640, 768, 1024, 2048, 4096 };

test "dist-probe sum sweep JACCL decode pair replay" {
    const t = std.testing;
    const bin = "lib/.mlx-build/mlx/tests/tests";
    std.Io.Dir.cwd().access(t.io, bin, .{ .execute = true }) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };

    var env = try t.environ.createMap(t.allocator);
    defer env.deinit();
    try env.put("DEVICE", "cpu");
    const settings = .{
        .{ "JACCL_MESH_REDUCE_TAIL", "1" },
        .{ "JACCL_MESH_REDUCE_FEWER_COPIES", "1" },
        .{ "JACCL_MESH_MULTI_WIRE_MIN_BYTES", "262144" },
        .{ "JACCL_MESH_MAX_REDUCE_CHUNK_BYTES", "262144" },
        .{ "JACCL_MESH_MULTI_WIRE_MAX_BYTES", "1048576" },
    };
    for (0..32) |mask| {
        inline for (settings, 0..) |setting, i| {
            if (mask & (1 << i) != 0) {
                try env.put(setting[0], setting[1]);
            } else {
                _ = env.swapRemove(setting[0]);
            }
        }
        // JACCL caches the settings on the first pair sum in each process.
        const r = try std.process.run(t.allocator, t.io, .{
            .argv = &.{ bin, "--test-case=JACCL decode pair replay", "--reporters=xml", "--no-skipped-summary" },
            .environ_map = &env,
            .timeout = .{ .duration = .{ .clock = .awake, .raw = .fromSeconds(60) } },
        });
        defer t.allocator.free(r.stdout);
        defer t.allocator.free(r.stderr);
        if (r.term != .exited or r.term.exited != 0 or std.mem.indexOf(u8, r.stdout, "test_case_success=\"true\"") == null) {
            std.debug.print("JACCL decode pair replay failed with settings mask {x}\n{s}\n{s}", .{ mask, r.stdout, r.stderr });
            return error.ReplayFailed;
        }
    }
}
