//! A DeepSeek-V4.1 tensor pair's tuned launch environment. `main` calls `apply` first, before `env.init` snapshots
//! the environment and before MLX or any thread starts: each variable the launch left unset takes its tuned value,
//! one set at launch keeps its own. Any other process is left alone.

const std = @import("std");
const env = @import("../../env.zig");
const log = @import("../../sdk/util/log.zig");
const gen = @import("../media_jobs/gen.zig");

/// Each variable and the value it takes when the launch leaves it unset. MLX's JACCL reads its four at the group's
/// first bf16 sum, after this.
pub const defaults = [_][2][:0]const u8{
    .{ "MLX_SERVE_DECODE_TRIM", "1" },
    .{ "MLX_SERVE_JOINS_PER_TICK", "8" },
    .{ "MLX_SERVE_TP_STEP_BELL", "1" },
    .{ "JACCL_MESH_REDUCE_TAIL", "1" },
    .{ "JACCL_MESH_REDUCE_FEWER_COPIES", "1" },
    .{ "JACCL_MESH_MULTI_WIRE_MIN_BYTES", "262144" },
    .{ "JACCL_MESH_MULTI_WIRE_MAX_BYTES", "2097152" },
};

/// Whether this process serves a DeepSeek-V4.1 tensor pair: the `worker` subcommand (rank 0's plan names the model), or
/// rank 0 started with `--dist tensor` whose group model (`groupModel`) has DeepSeek-V4.1 in its name or `model_type`
/// `deepseek_v41` (its config's; null when unread).
pub fn servesPair(args: []const []const u8, model_type: ?[]const u8) bool {
    if (args.len >= 2 and std.mem.eql(u8, args[1], "worker")) return true;
    const dir = groupModel(args) orelse return false;
    if (std.mem.indexOf(u8, dir, "DeepSeek-V4.1") != null) return true;
    const t = model_type orelse return false;
    return std.mem.eql(u8, t, "deepseek_v41");
}

/// A `--dist tensor` launch's group model as the server takes it (`--dist-model`, else `--model`); null otherwise.
fn groupModel(args: []const []const u8) ?[]const u8 {
    var tensor = false;
    var dist_model: ?[]const u8 = null;
    var model: ?[]const u8 = null;
    var i: usize = 1;
    while (i + 1 < args.len) : (i += 1) {
        const v = args[i + 1];
        if (std.mem.eql(u8, args[i], "--dist")) {
            tensor = std.mem.eql(u8, v, "tensor");
        } else if (std.mem.eql(u8, args[i], "--dist-model")) {
            dist_model = v;
        } else if (std.mem.eql(u8, args[i], "--model")) {
            model = v;
        } else continue;
        i += 1;
    }
    return if (tensor) dist_model orelse model else null;
}

/// Which of `defaults` this process takes (`set[k]`: the launch set entry k): each one left unset when it serves a
/// DeepSeek-V4.1 tensor pair (`servesPair`), none otherwise.
pub fn taken(args: []const []const u8, model_type: ?[]const u8, set: [defaults.len]bool) [defaults.len]bool {
    var out: [defaults.len]bool = @splat(false);
    if (!servesPair(args, model_type)) return out;
    for (&out, set) |*o, s| o.* = !s;
    return out;
}

/// Sets what `taken` says and logs one line naming it.
pub fn apply(io: std.Io, gpa: std.mem.Allocator, args: []const []const u8) void {
    const model_type = if (groupModel(args)) |dir| gen.peekModelType(io, gpa, dir) else null;
    defer if (model_type) |t| gpa.free(t);
    var set: [defaults.len]bool = undefined;
    for (defaults, &set) |d, *s| s.* = env.byName(d[0].ptr) != null;
    const take = taken(args, model_type, set);
    var buf: [256]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    for (defaults, take) |d, t| {
        if (!t) continue;
        if (!env.setForeign(d[0].ptr, d[1].ptr)) {
            log.warn("[dist] {s} could not be set to the tensor pair's default\n", .{d[0]});
            continue;
        }
        w.print(" {s}", .{d[0]}) catch {};
    }
    if (w.buffered().len > 0) log.info("[dist] DeepSeek-V4.1 tensor pair defaults set:{s} (a variable set at launch keeps its value)\n", .{w.buffered()});
}

test "a DeepSeek-V4.1 tensor pair's rank 0 and worker take each default their launch left unset; other processes none" {
    const none: [defaults.len]bool = @splat(false);
    const all: [defaults.len]bool = @splat(true);
    const rank0 = [_][]const u8{ "mlx-serve", "--model-dir", "/m", "--dist", "tensor", "--dist-model", "/m/ddalcu/DeepSeek-V4.1-Flash-1017-MLX-Serve-Lossless", "--dist-coordinator", "192.168.0.1:7001" };
    const worker = [_][]const u8{ "mlx-serve", "worker", "--coordinator", "192.168.0.1:7001", "--device", "rdma_en3+rdma_en4" };
    for ([_][]const []const u8{ &rank0, &worker }) |args| {
        try std.testing.expectEqual(all, taken(args, null, none));
        // A variable set at launch keeps its value; the others still take theirs.
        var one_set = none;
        one_set[0] = true;
        var rest = all;
        rest[0] = false;
        try std.testing.expectEqual(rest, taken(args, null, one_set));
        try std.testing.expectEqual(none, taken(args, null, all));
    }
    // A folder named otherwise is known by its config's model_type; `--model` is the group model without `--dist-model`.
    const renamed = [_][]const u8{ "mlx-serve", "serve", "--dist", "tensor", "--model", "/m/flash" };
    try std.testing.expectEqual(all, taken(&renamed, "deepseek_v41", none));
    try std.testing.expectEqual(none, taken(&renamed, "qwen3", none));
    try std.testing.expectEqual(none, taken(&renamed, null, none));
    // The models server, a single Mac serving DeepSeek-V4.1, a pipeline pair of it, a group model without `--dist`.
    const others = [_][]const []const u8{
        &.{ "mlx-serve", "--model-dir", "/m", "--port", "11234" },
        &.{ "mlx-serve", "--model", "/m/DeepSeek-V4.1-Flash" },
        &.{ "mlx-serve", "--dist", "pipeline", "--dist-model", "/m/DeepSeek-V4.1-Flash" },
        &.{ "mlx-serve", "--dist-model", "/m/DeepSeek-V4.1-Flash" },
    };
    for (others) |args| try std.testing.expectEqual(none, taken(args, "deepseek_v41", none));
}

test "a DeepSeek-V4.1 tensor pair's own defaults are registered variables" {
    for (defaults) |d| if (std.mem.startsWith(u8, d[0], "MLX_SERVE_")) try std.testing.expect(env.registered(d[0]));
}
