//! A DeepSeek-V4.1 tensor pair's tuned launch environment. `main` calls `apply` first, before `env.init` snapshots
//! the environment and before MLX or any thread starts: each variable the launch left unset takes its tuned value,
//! one set at launch keeps its own. Any other process is left alone.

const std = @import("std");
const env = @import("../../env.zig");
const log = @import("../../sdk/util/log.zig");
const gen = @import("../media_jobs/gen.zig");

/// The diag tokens the pair runs fastest with, as windows wb and wi (decode PW), wh (prefill QT) and wj and wk (card and
/// ladder, on rel1) measured them: wj's decode set, then its prefill set without the prefill trace.
pub const diag = "dsv41-group-costs,dspark-group-block=3,dsv41-head-argmax-gather,dsv41-rows-kept=head,dsv41-hc-mix-decode=pad,dsv41-qmv-twin-r8,dsv41-twin-tune=m9,dsv41-solo-wo-b,dsv41-engram-early=1,dsv41-engram-early-rows=64,dsv41-tp-inline,dsv41-tp-msg-us=256,dsv41-host-gaps=256,dsv41-host-early=all,dsv41-draft-attn-gemm=sm,dsv41-commit-exact,dsv41-commit-early,dsv41-verify-comp-batch,dsv41-idx-short,dsv41-wo-a-rb2,dsv41-moe-act-rows,dsv41-markov-shard,dsv41-ffn-pre-one,dsv41-attn-psg=16,dsv41-attn-fresh,dsv41-draft-ahead,dsv41-draft-free,dsv41-plain-early,dsv41-engram-gcd,dsv41-gap-spin=3000,dsv41-read-cpu,dsv41-route-one-barrier,dsv41-wo-a-deal=8x4,dsv41-plain-commit-late,dsv41-pool-hold=16384,dsv41-verify-whole,dsv41-idx-unit-scale,moe-nax-memfed,dsv41-hc-mix-g,dsv41-router-16,dsv41-woa-group-y,dsv41-attn-win=frag4,dsv41-attn-order,dsv41-idx-keys-direct,dsv41-idx-balance,dsv41-idx-row-pairs,dsv41-woa-run-four,moe-nax-fringe,dsv41-comp-mem16,dsv41-rope-pairs,dsv41-attn-order-from=196608,dsv41-tail-ahead";

/// Each variable and the value it takes when the launch leaves it unset. MLX's JACCL reads its four at the group's
/// first bf16 sum, after this.
pub const defaults = [_][2][:0]const u8{
    .{ "MLX_SERVE_DIAG", diag },
    .{ "JACCL_MESH_REDUCE_TAIL", "1" },
    .{ "JACCL_MESH_REDUCE_FEWER_COPIES", "1" },
    .{ "JACCL_MESH_MULTI_WIRE_MIN_BYTES", "262144" },
    .{ "JACCL_MESH_MULTI_WIRE_MAX_BYTES", "1048576" },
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
        var diag_set = none;
        diag_set[0] = true;
        var rest = all;
        rest[0] = false;
        try std.testing.expectEqual(rest, taken(args, null, diag_set));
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

test "a DeepSeek-V4.1 tensor pair's default diag tokens are each a registered diag variable" {
    var it = std.mem.splitScalar(u8, diag, ',');
    var n: usize = 0;
    while (it.next()) |tok| : (n += 1) {
        const name = tok[0 .. std.mem.indexOfScalar(u8, tok, '=') orelse tok.len];
        var buf: [64]u8 = undefined;
        for (name, buf[0..name.len]) |ch, *o| o.* = if (ch == '-') '_' else std.ascii.toUpper(ch);
        try std.testing.expect(env.registered(buf[0..name.len]));
    }
    try std.testing.expectEqual(@as(usize, 52), n);
}
