//! Two cuts of the same finite four-layer model. The scalar oracle reads the original checkpoint keys.
const std = @import("std");
const t = std.testing;
const fixture = @import("rank_fixture.zig");
const abi = @import("../../abi/plugin.zig");
const fp = @import("../../sdk/quant/fp8_dynamic_ref.zig");
const bf = @import("../../sdk/quant/fp8_block128_gemv.zig");
const cut = @import("../../sdk/weights/dist_cut.zig");
const Options = @import("../../sdk/bases/kda_hybrid/pair_prefill.zig").Options;

const Pack = struct {
    data: std.StringHashMapUnmanaged([]const u8) = .empty,

    fn read(a: std.mem.Allocator, dir: std.Io.Dir) !Pack {
        var pack: Pack = .{};
        for (fixture.names) |name| {
            const file = try dir.readFileAlloc(t.io, name, a, .limited(8 << 20));
            var reader = std.Io.Reader.fixed(file);
            const doc = try cut.readHeader(a, &reader);
            const data = file[reader.seek..];
            for (doc.object.keys(), doc.object.values()) |k, v| {
                if (std.mem.eql(u8, k, "__metadata__")) continue;
                const offsets = v.object.get("data_offsets").?.array.items;
                try pack.data.put(a, k, data[@intCast(offsets[0].integer)..@intCast(offsets[1].integer)]);
            }
        }
        return pack;
    }
};

test "glm5_next pair: replay inputs have finite projection scales and codes" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    _ = try fixture.numeric(tmp.dir);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const p = try Pack.read(arena.allocator(), tmp.dir);
    const key = "model.language_model.layers.0.mlp.down_proj.weight";
    const scales = std.mem.bytesAsSlice(f32, p.data.get(key ++ "_scale_inv").?);
    try fp.validate(p.data.get(key).?, &.{ scales[0], scales[1] });
    try t.expect(scales[0] != scales[1]);
}

const D = 128;
const steps = 4;
const max_rows = 40;
const Scores = [256]f32;
const Row = [D]f32;
const Streams = [4]Row;
const State = struct {
    window: [3][3][3][2 * D]f32,
    matrix: [3][2][D]Row,
    latent: [max_rows]Row,
};

/// F64 accumulates the whole projection, attention and recurrence in double precision.
/// Both precisions retain the checkpoint's BF16 boundaries and dynamic activation quantizer.
fn Scalar(comptime T: type) type {
    return struct {
        const Self = @This();
        pack: Pack,
        state: *State,
        dist: ?abi.DistOps = null,
        layer: usize = 0,
        pos: usize = 0,

        fn raw(m: Self, name: []const u8) []const u8 {
            var buf: [192]u8 = undefined;
            const key = std.fmt.bufPrint(&buf, "model.language_model.layers.{d}.{s}", .{ m.layer, name }) catch unreachable;
            return m.pack.data.get(key).?;
        }

        fn table(m: Self, name: []const u8) []align(1) const f32 {
            return std.mem.bytesAsSlice(f32, m.raw(name));
        }

        fn round(x: T) f32 {
            return fp.bf(@floatCast(x));
        }

        fn dot(x: []const f32, w: []align(1) const u16) T {
            var sum: T = 0;
            for (x, w) |v, code| sum += @as(T, v) * bf.bf16ToF32(code);
            return sum;
        }

        fn dense(x: []const f32, bytes: []const u8, out: []f32) void {
            const w = std.mem.bytesAsSlice(u16, bytes);
            for (out, 0..) |*y, i| y.* = round(dot(x, w[i * x.len ..][0..x.len]));
        }

        fn project(m: Self, x: []const f32, name: []const u8, out: []f32, partial: bool) !void {
            var buf: [192]u8 = undefined;
            const w = m.raw(name);
            const grid = m.table(try std.fmt.bufPrint(&buf, "{s}_scale_inv", .{name}));
            const blocks = x.len / D;
            var a: [512]u16 = undefined;
            var q: [512]u8 = undefined;
            var sx: [4]f32 = undefined;
            for (x, 0..) |v, i| a[i] = bf.f32ToBf16(v);
            try fp.quantize(a[0..x.len], q[0..x.len], sx[0..blocks]);
            for (out, 0..) |*y, i| {
                const codes = w[i * x.len ..][0..x.len];
                var sw: [4]f32 = undefined;
                const scales = sw[0..blocks];
                @memcpy(scales, grid[(i / D) * blocks ..][0..blocks]);
                const v = if (T == f64)
                    fp.dot64(q[0..x.len], codes, sx[0..blocks], scales).sum
                else
                    fp.dot(q[0..x.len], codes, sx[0..blocks], scales);
                y.* = if (partial) @floatCast(v) else round(v);
            }
        }

        fn invRms(x: []const f32, eps: T) T {
            var sq: T = 0;
            for (x) |v| sq += @as(T, v) * v;
            return 1 / @sqrt(sq / @as(T, @floatFromInt(x.len)) + eps);
        }

        fn norm(x: Row, bytes: []const u8) Row {
            var y: Row = undefined;
            const inv = invRms(&x, 1e-6);
            for (x, std.mem.bytesAsSlice(u16, bytes), &y) |v, w, *o| o.* = round(v * inv * bf.bf16ToF32(w));
            return y;
        }

        fn sigmoid(x: T) T {
            return 1 / (1 + @exp(-x));
        }

        fn kda(m: Self, x: Row, out: *Row) void {
            const n = if (m.dist == null) @as(usize, 2) else 1;
            const a = "self_attn.";
            var qkv: [3][2 * D]f32 = undefined;
            inline for (.{ "q", "k", "v" }, 0..) |key, k| {
                const window = &m.state.window[m.layer][k];
                const conv = std.mem.bytesAsSlice(u16, m.raw(a ++ key ++ "_conv1d.weight"));
                dense(&x, m.raw(a ++ key ++ "_proj.weight"), qkv[k][0 .. n * D]);
                for (qkv[k][0 .. n * D], 0..) |*v, i| {
                    var acc: T = @as(T, v.*) * bf.bf16ToF32(conv[4 * i + 3]);
                    for (0..3) |j| acc += @as(T, window[j][i]) * bf.bf16ToF32(conv[4 * i + j]);
                    window[0][i] = window[1][i];
                    window[1][i] = window[2][i];
                    window[2][i] = v.*;
                    v.* = round(acc * sigmoid(acc));
                }
            }
            var gates: [2][2 * D]f32 = undefined;
            inline for (.{ "f", "g" }, 0..) |key, i| {
                var low: Row = undefined;
                dense(&x, m.raw(a ++ key ++ "_a_proj.weight"), &low);
                dense(&low, m.raw(a ++ key ++ "_b_proj.weight"), gates[i][0 .. n * D]);
            }
            var b: [2]f32 = undefined;
            dense(&x, m.raw(a ++ "b_proj.weight"), b[0..n]);
            var merged: [2 * D]f32 = undefined;
            for (0..n) |h| {
                const lo = h * D;
                const q = qkv[0][lo..][0..D];
                const k = qkv[1][lo..][0..D];
                const qi = invRms(q, @as(T, 1e-6) / D) / D;
                const ki = invRms(k, @as(T, 1e-6) / D) / @sqrt(@as(T, D));
                const decay = @exp(@as(T, m.table(a ++ "A_log")[h]));
                const dt = m.table(a ++ "dt_bias");
                var forget: [D]T = undefined;
                for (0..D) |j| {
                    q[j] = round(q[j] * qi);
                    k[j] = round(k[j] * ki);
                    forget[j] = @exp(-5 * sigmoid(decay * (gates[0][lo + j] + dt[lo + j])));
                }
                var y: Row = undefined;
                for (&m.state.matrix[m.layer][h], 0..) |*state, i| {
                    var pred: T = 0;
                    for (0..D) |j| pred += state[j] * forget[j] * k[j];
                    const delta = (qkv[2][lo + i] - pred) * sigmoid(b[h]);
                    var z: T = 0;
                    for (0..D) |j| {
                        const next = state[j] * forget[j] + delta * k[j];
                        state[j] = @floatCast(next);
                        z += next * q[j];
                    }
                    y[i] = round(z);
                }
                for (norm(y, m.raw(a ++ "o_norm.weight")), 0..) |v, i| merged[lo + i] = round(v * sigmoid(gates[1][lo + i]));
            }
            dense(merged[0 .. n * D], m.raw(a ++ "o_proj.weight"), out);
        }

        fn dsa(m: Self, x: Row, out: *Row) !void {
            const a = "self_attn.";
            const n: usize = if (m.dist == null) 2 else 1;
            var q: Row = undefined;
            var latent: Row = undefined;
            try m.project(&x, a ++ "q_a_proj.weight", &q, false);
            try m.project(&x, a ++ "kv_a_proj_with_mqa.weight", &latent, false);
            m.state.latent[m.pos] = norm(latent, m.raw(a ++ "kv_a_layernorm.weight"));
            q = norm(q, m.raw(a ++ "q_a_layernorm.weight"));
            var heads: [2 * D]f32 = undefined;
            try m.project(&q, a ++ "q_b_proj.weight", heads[0 .. n * D], false);
            const kv = m.raw(a ++ "kv_b_proj.weight");
            for (0..n) |h| {
                const w = kv[h * 4 * D * D ..];
                const k = std.mem.bytesAsSlice(u16, w[0 .. 2 * D * D]);
                const query = heads[h * D ..][0..D];
                var lifted: Row = undefined;
                for (&lifted, 0..) |*v, i| {
                    var z: T = 0;
                    for (query, 0..) |u, j| z += @as(T, u) * bf.bf16ToF32(k[j * D + i]);
                    v.* = round(round(z) * round(1 / @sqrt(@as(T, D))));
                }
                var scores: [max_rows]T = undefined;
                var denom: T = 0;
                for (m.state.latent[0 .. m.pos + 1], 0..) |row, i| {
                    var z: T = 0;
                    for (row, lifted) |v, u| z += @as(T, v) * u;
                    scores[i] = @exp(@as(T, round(z)));
                    denom += scores[i];
                }
                for (&latent, 0..) |*v, i| {
                    var z: T = 0;
                    for (m.state.latent[0 .. m.pos + 1], 0..) |row, j| z += @as(T, row[i]) * round(scores[j] / denom);
                    v.* = round(z);
                }
                dense(&latent, w[2 * D * D ..], query);
            }
            try m.project(heads[0 .. n * D], a ++ "o_proj.weight", out, true);
        }

        fn mlp(m: Self, x: Row, prefix: []const u8, out: *Row) !void {
            const width: usize = (if (m.layer == 3) @as(usize, 512) else 256) / (if (m.dist == null) @as(usize, 1) else 2);
            var gate: [512]f32 = undefined;
            var up: [512]f32 = undefined;
            var buf: [128]u8 = undefined;
            try m.project(&x, try std.fmt.bufPrint(&buf, "{s}.gate_proj.weight", .{prefix}), gate[0..width], false);
            try m.project(&x, try std.fmt.bufPrint(&buf, "{s}.up_proj.weight", .{prefix}), up[0..width], false);
            for (gate[0..width], up[0..width]) |*v, u| v.* = fp.swiglu(v.*, u, 10);
            try m.project(gate[0..width], try std.fmt.bufPrint(&buf, "{s}.down_proj.weight", .{prefix}), out, true);
        }

        fn branch(m: Self, x: Row, attn: bool, chunk: bool) !Row {
            var parts: [3]Row = undefined;
            const routed = m.layer == 3 and !attn;
            var weights: [2]T = undefined;
            if (attn) {
                if (m.layer < 3) m.kda(x, &parts[0]) else try m.dsa(x, &parts[0]);
            } else if (routed) {
                const bias = m.table("mlp.gate.e_score_correction_bias");
                const router = std.mem.bytesAsSlice(u16, m.raw("mlp.gate.weight"));
                var scores: [3]T = undefined;
                for (0..3) |i| scores[i] = sigmoid(dot(&x, router[i * D ..][0..D]));
                var ids = [_]usize{ 0, 1, 2 };
                for (0..2) |i| {
                    for (i + 1..3) |j| {
                        if (scores[ids[j]] + bias[ids[j]] > scores[ids[i]] + bias[ids[i]]) std.mem.swap(usize, &ids[i], &ids[j]);
                    }
                    var buf: [32]u8 = undefined;
                    try m.mlp(x, try std.fmt.bufPrint(&buf, "mlp.experts.{d}", .{ids[i]}), &parts[i]);
                }
                for (0..2) |i| weights[i] = 2.5 * scores[ids[i]] / (scores[ids[0]] + scores[ids[1]] + 1e-20);
                try m.mlp(x, "mlp.shared_experts", &parts[2]);
            } else try m.mlp(x, "mlp", &parts[0]);
            if (chunk) {
                if (!routed) return parts[0];
                var partial: Row = undefined;
                for (&partial, 0..) |*v, i| v.* = @floatCast(weights[0] * parts[0][i] + weights[1] * parts[1][i] + parts[2][i]);
                return partial;
            }
            const count: usize = if (routed) 3 else 1;
            if (m.dist) |d| try exchange(d, false, std.mem.asBytes(&parts)[0 .. count * D * 4]);
            var y: Row = undefined;
            for (&y, 0..) |*o, i| {
                o.* = if (routed) round(round(weights[0] * round(parts[0][i]) + weights[1] * round(parts[1][i])) + round(parts[2][i])) else round(parts[0][i]);
            }
            return y;
        }

        const Mix = struct { post: [4]T, comb: [4][4]T };

        fn collapse(m: Self, stream: *Streams, comptime attn: bool, saved: *Mix) Row {
            const prefix = if (attn) "hc_attn_" else "hc_ffn_";
            const scale = m.table(prefix ++ "scale");
            const base = m.table(prefix ++ "base");
            const matrix = std.mem.bytesAsSlice(u16, m.raw(prefix ++ "fn"));
            const flat = std.mem.bytesAsSlice(f32, std.mem.asBytes(stream));
            const inv = invRms(flat, 1e-6);
            var mix: [24]T = undefined;
            for (&mix, 0..) |*v, i| v.* = dot(flat, matrix[i * 512 ..][0..512]) * inv * scale[@min(2, i / 4)] + base[i];
            var comb: [4][4]T = undefined;
            for (&comb, 0..) |*row, i| {
                const z = mix[8 + 4 * i ..][0..4];
                const mx = @reduce(.Max, @as(@Vector(4, T), z.*));
                for (row, z) |*v, u| v.* = @exp(u - mx);
            }
            for (0..20) |iteration| {
                for (&comb) |*row| {
                    const sum = @reduce(.Add, @as(@Vector(4, T), row.*)) + 1e-6;
                    for (row) |*v| v.* = v.* / sum + (if (iteration == 0) @as(T, 1e-6) else 0);
                }
                for (0..4) |j| {
                    var sum: T = 1e-6;
                    for (comb) |row| sum += row[j];
                    for (&comb) |*row| row[j] /= sum;
                }
            }
            var x: Row = undefined;
            for (&x, 0..) |*v, j| {
                var z: T = 0;
                for (stream, 0..) |row, i| z += row[j] * (sigmoid(mix[i]) + 1e-6);
                v.* = round(z);
            }
            saved.comb = comb;
            for (&saved.post, mix[4..8]) |*v, a| v.* = 2 * sigmoid(a);
            return norm(x, m.raw(if (attn) "input_layernorm.weight" else "post_attention_layernorm.weight"));
        }

        fn expand(stream: *Streams, mix: Mix, y: Row) void {
            const before = stream.*;
            for (stream, 0..) |*row, i| {
                for (row, 0..) |*v, j| {
                    var z: T = mix.post[i] * round(y[j]);
                    for (before, 0..) |r, k| z += r[j] * mix.comb[k][i];
                    v.* = round(z);
                }
            }
        }

        fn step(m: *Self, token: u32) !Scores {
            var scores: [1]Scores = undefined;
            try m.run(&.{token}, &scores);
            return scores[0];
        }

        fn run(m: *Self, tokens: []const u32, logits: []Scores) !void {
            const start = m.pos;
            const emb = std.mem.bytesAsSlice(u16, m.pack.data.get("model.language_model.embed_tokens.weight").?);
            var streams: [max_rows]Streams = undefined;
            for (tokens, 0..) |token, i| {
                var x: Row = undefined;
                for (&x, emb[token * D ..][0..D]) |*v, b| v.* = bf.bf16ToF32(b);
                streams[i] = @splat(x);
            }
            for (0..4) |layer| {
                m.layer = layer;
                inline for (.{ true, false }) |attn| {
                    var mixes: [max_rows]Mix = undefined;
                    var parts: [max_rows]Row = undefined;
                    for (0..tokens.len) |i| {
                        m.pos = start + i;
                        const x = m.collapse(&streams[i], attn, &mixes[i]);
                        parts[i] = try m.branch(x, attn, tokens.len > 1);
                    }
                    if (tokens.len > 1) try exchange(m.dist.?, false, std.mem.sliceAsBytes(parts[0..tokens.len]));
                    for (0..tokens.len) |i| expand(&streams[i], mixes[i], parts[i]);
                }
            }
            m.pos = start + tokens.len;
            if (logits.len == 0) return;
            var gathered: [2 * max_rows]Row = undefined;
            for (logits, 0..) |*row, i| {
                const stream = &streams[tokens.len - logits.len + i];
                var x: Row = undefined;
                for (&x, 0..) |*v, j| v.* = round((stream[0][j] + stream[1][j] + stream[2][j] + stream[3][j]) / 4);
                dense(&norm(x, m.pack.data.get("model.language_model.norm.weight").?), m.pack.data.get("lm_head.weight").?, if (m.dist == null) row else &gathered[i]);
            }
            if (m.dist) |d| {
                try exchange(d, true, std.mem.sliceAsBytes(gathered[0 .. 2 * logits.len]));
                for (logits, 0..) |*row, i| row.* = gathered[i] ++ gathered[logits.len + i];
            }
        }
    };
}

fn exchange(d: abi.DistOps, gather: bool, bytes: []align(4) u8) !void {
    var values: []f32 = std.mem.bytesAsSlice(f32, bytes);
    var out: abi.Array = .{};
    const op = if (gather) d.all_gather else d.all_sum;
    const v = op(d.ctx, .{ .ctx = @ptrCast(&values) }, &out);
    if (!v.isOk()) return error.CollectiveFailed;
    @memcpy(values, @as([*]const f32, @ptrCast(@alignCast(out.ctx.?)))[0..values.len]);
}

const Fault = enum { none, missing, late, swapped };
const fiber = std.Io.fiber;

/// The two forwards yield at DistOps calls on one thread. Only the test host reads back partials.
fn Pair(comptime Rank: type) type {
    return struct {
        const Self = @This();
        threadlocal var current: *Self = undefined;
        ranks: [2]Rank,
        stack: []align(16) u8,
        fault: Fault,
        options: Options = .{},
        reverse_rows: bool = false,
        contexts: [2]fiber.Context = undefined,
        pending: ?abi.Array = null,
        pending_gather: bool = false,
        index_gathers: usize = 0,
        index_halves: [2]c_int = @splat(0),
        rank: usize = 0,
        done: bool = false,
        tokens: []const u32 = &.{},
        calls: usize = 0,
        delayed: Row = undefined,
        result: [max_rows * 2 * D]f32 = undefined,
        other_logits: []Scores = &.{},
        device: ?mlx.mlx_stream = null,
        pending_out: *abi.Array = undefined,
        fail_at: ?usize = null,
        other: anyerror!void = undefined,

        fn ops(p: *Self, rank: u32) abi.DistOps {
            return .{ .ctx = p, .rank = rank, .world_size = 2, .all_sum = &sum, .all_gather = &gather };
        }

        // Keep caller-saved registers (including x18 on Linux arm64) out of the fiber switch.
        noinline fn swap(p: *Self) void {
            const from = p.rank;
            p.rank ^= 1;
            _ = fiber.contextSwitch(&.{ .old = &p.contexts[from], .new = &p.contexts[p.rank] });
        }

        fn worker() callconv(.c) noreturn {
            const p = current;
            p.other = p.ranks[1].run(p.tokens, p.other_logits);
            p.done = true;
            p.swap();
            unreachable;
        }

        fn step(p: *Self, token: u32) !Scores {
            return p.last(&.{token});
        }

        fn last(p: *Self, tokens: []const u32) !Scores {
            var scores: [1]Scores = undefined;
            try p.run(tokens, &scores);
            return scores[0];
        }

        fn run(p: *Self, tokens: []const u32, scores: []Scores) !void {
            current = p;
            if (Rank == Metal) for (&p.ranks) |*rank| {
                const m: *@import("../../sdk/bases/kda_hybrid/trunk.zig").Model = @ptrCast(@alignCast(rank.model));
                if (m.pair_rotation.n == 0) m.pair_options = p.options;
            };
            p.other_logits = try t.allocator.alloc(Scores, scores.len);
            defer t.allocator.free(p.other_logits);
            p.tokens = tokens;
            p.done = false;
            p.calls = 0;
            p.index_gathers = 0;
            const end = @intFromPtr(p.stack.ptr) + p.stack.len;
            p.contexts[1] = switch (@import("builtin").cpu.arch) {
                .aarch64 => .{ .sp = end, .fp = 0, .pc = @intFromPtr(&worker) },
                .x86_64 => .{ .rsp = end - 8, .rbp = 0, .rip = @intFromPtr(&worker) },
                else => return error.SkipZigTest,
            };
            const first = p.ranks[0].run(tokens, scores);
            if (!p.done) p.swap();
            try first;
            try t.expect(p.done);
            try p.other;
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(scores), std.mem.sliceAsBytes(p.other_logits));
            try t.expectEqual(p.sumCalls() + p.index_gathers + @as(usize, @intFromBool(scores.len > 0)), p.calls);
        }

        fn trimmed(p: *Self) bool {
            return Rank == Metal and p.ranks[0].dsa_layer == 2 and p.options.last_rows and
                p.options.pipelined(p.tokens.len) and !p.ranks[0].want_hidden and p.other_logits.len < p.tokens.len;
        }

        fn sumCalls(p: *Self) usize {
            const spans: usize = if (p.options.split(@intCast(p.tokens.len)) > 0) 2 else 1;
            if (p.trimmed()) return 6 * spans + 2 * p.other_logits.len;
            return 8 * spans * (if (p.options.profile and p.tokens.len > 1) @as(usize, 2) else 1);
        }

        fn sum(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
            return call(ctx, x, out, false);
        }

        fn gather(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
            return call(ctx, x, out, true);
        }

        fn call(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array, concat: bool) abi.Verdict {
            const p: *Self = @ptrCast(@alignCast(ctx.?));
            p.arrive(x, out, concat) catch |err| return .named(.failed, @errorName(err));
            return .ok;
        }

        fn arrive(p: *Self, x: abi.Array, out: *abi.Array, concat: bool) !void {
            const ids = Rank == Metal and concat and p.options.index_split and mlx.mlx_array_dtype(.{ .ctx = x.ctx }) == .uint16;
            const i = p.calls - p.index_gathers;
            const sums = p.sumCalls();
            if (p.fail_at == p.calls) return error.PlantedCollective;
            if (p.done or i > sums or concat != (ids or i == sums)) return error.BadOrder;
            const split = p.options.split(@intCast(p.tokens.len));
            const profiled = p.options.profile and p.tokens.len > 1;
            const barrier = profiled and !concat and i % 2 == 0;
            const index = if (profiled) i / 2 else i;
            const rows = if (p.trimmed() and index >= 12) 17 else if (split == 0) p.tokens.len else if (index % 2 == 0) split else p.tokens.len - split;
            const len = if (barrier) 1 else D * (if (concat) p.other_logits.len else if (p.tokens.len == 1 and i == 7) 3 else rows);
            const narrow = !barrier and !concat and p.options.narrow(@intCast(p.tokens.len));
            if (p.rank == 0) {
                p.pending_out = out;
                p.pending = x;
                p.pending_gather = concat;
                p.swap();
                if (p.done or p.pending != null) return error.BadOrder;
                if (p.device != null) return;
            } else {
                if (p.pending_gather != concat) return error.BadOrder;
                // Wide prompts keep both ranks lazy. A host read of every sum would fence the checkpoints.
                if (p.device != null) {
                    const a: mlx.mlx_array = .{ .ctx = (p.pending orelse return error.BadOrder).ctx };
                    const b: mlx.mlx_array = .{ .ctx = x.ctx };
                    if (ids) {
                        try t.expect(i == 12 or i == 13);
                        const sh = mlx.getShape(a);
                        try t.expectEqualSlices(c_int, sh, mlx.getShape(b));
                        try t.expectEqual(mlx.mlx_dtype.uint16, mlx.mlx_array_dtype(a));
                        try t.expect(sh.len == 2 and sh[1] == 512 and p.index_gathers < p.index_halves.len);
                        p.index_halves[p.index_gathers] = sh[0];
                        p.index_gathers += 1;
                    } else for ([_]mlx.mlx_array{ a, b }) |v| {
                        try t.expectEqual(len, mlx.mlx_array_size(v));
                        try t.expectEqual(if (concat or narrow) mlx.mlx_dtype.bfloat16 else mlx.mlx_dtype.float32, mlx.mlx_array_dtype(v));
                    }
                    const cpu = mlx.mlx_default_cpu_stream_new();
                    defer _ = mlx.mlx_stream_free(cpu);
                    var g = @import("../../mlx/ops.zig").Graph.init(t.allocator, cpu);
                    defer g.deinit();
                    const y = if (concat) try g.concat(&.{ a, b }, 0) else try g.add(a, b);
                    p.pending_out.* = .{ .ctx = g.escape(y).ctx };
                    out.* = .{ .ctx = g.escape(y).ctx };
                    p.calls += 1;
                    p.pending = null;
                    p.swap();
                    return;
                }
                var left: [max_rows * D]f32 = undefined;
                var right: [max_rows * D]f32 = undefined;
                try read(p.pending orelse return error.BadOrder, concat, narrow, left[0..len]);
                try read(x, concat, narrow, right[0..len]);
                if (concat) {
                    const reverse = p.fault == .swapped;
                    @memcpy(p.result[0..len], if (reverse) right[0..len] else left[0..len]);
                    @memcpy(p.result[len .. 2 * len], if (reverse) left[0..len] else right[0..len]);
                } else for (0..len) |j| {
                    const row = if (i == 0 and p.reverse_rows) p.tokens.len - 1 - j / D else j / D;
                    p.result[j] = left[j] + right[row * D + j % D];
                    if (i == 0 and p.fault == .missing) p.result[j] = left[j];
                    if (i < 6 and i % 2 == 0 and p.fault == .late) {
                        p.delayed[j] = right[j];
                        p.result[j] = left[j];
                    }
                    if (i < 6 and i % 2 == 1 and p.fault == .late) p.result[j] += p.delayed[j];
                }
                p.calls += 1;
                p.pending = null;
                p.swap();
            }
            if (Rank == Scalar(f32)) {
                out.* = .{ .ctx = &p.result };
            } else out.* = Rank.output(x, concat, &p.result);
        }

        fn read(x: abi.Array, concat: bool, narrow: bool, dest: []f32) !void {
            if (Rank == Scalar(f32)) {
                const values: *[]f32 = @ptrCast(@alignCast(x.ctx.?));
                if (values.len != dest.len * (if (concat) @as(usize, 2) else 1)) return error.BadPayload;
                @memcpy(dest, values.*[0..dest.len]);
                if (narrow) for (dest) |*v| {
                    v.* = bf.bf16ToF32(bf.f32ToBf16(v.*));
                };
            } else try Rank.read(x, concat or narrow, dest);
        }
    };
}

fn greedy(logits: Scores) !u32 {
    var best: u32 = 0;
    for (logits, 0..) |v, i| {
        if (!std.math.isFinite(v)) return error.NonFiniteLogit;
        if (v > logits[best]) best = @intCast(i);
    }
    return best;
}

fn diff(a: Scores, b: Scores) f32 {
    var max: f32 = 0;
    for (a, b) |x, y| {
        if (!std.math.isFinite(x) or !std.math.isFinite(y)) return std.math.inf(f32);
        max = @max(max, @abs(x - y));
    }
    return max;
}

fn newState(a: std.mem.Allocator) !*State {
    const s = try a.create(State);
    @memset(std.mem.asBytes(s), 0);
    return s;
}

const bound: f32 = 1.0 / 16.0;

test "glm5_next pair: host sums and gather match uncut logits, F64 and greedy over recurrent steps" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var whole: Pack = undefined;
    var parts: [2]Pack = undefined;
    for (&parts, 0..) |*part, r| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const pins = try fixture.numeric(tmp.dir);
        if (r == 0) whole = try Pack.read(a, tmp.dir);
        try fixture.split(tmp.dir, .{ .rank = @intCast(r), .size = 2 }, &pins);
        part.* = try Pack.read(a, tmp.dir);
    }
    var oracle: Scalar(f64) = .{ .pack = whole, .state = try newState(a) };
    var uncut: Scalar(f32) = .{ .pack = whole, .state = try newState(a) };
    var expected: [steps]Scores = undefined;
    var tokens: [steps + 1]u32 = undefined;
    tokens[0] = 17;
    var logits: [steps]Scores = undefined;
    for (0..steps) |i| {
        expected[i] = try oracle.step(tokens[i]);
        logits[i] = try uncut.step(tokens[i]);
        tokens[i + 1] = try greedy(expected[i]);
        var runner_up = -std.math.inf(f32);
        for (expected[i], 0..) |v, j| if (j != tokens[i + 1]) {
            runner_up = @max(runner_up, v);
        };
        std.debug.print("step {d} margin={d:.6}\n", .{ i, expected[i][tokens[i + 1]] - runner_up });
        try t.expectEqual(tokens[i + 1], try greedy(logits[i]));
    }
    const stack = try a.alignedAlloc(u8, .@"16", 2 << 20);
    for ([_]Fault{ .none, .missing, .late, .swapped }) |fault| {
        var pair: Pair(Scalar(f32)) = .{ .ranks = undefined, .stack = stack, .fault = fault };
        for (&pair.ranks, parts, 0..) |*m, pack, r| {
            m.* = .{ .pack = pack, .state = try newState(a), .dist = pair.ops(@intCast(r)) };
        }
        var max64: f32 = 0;
        var max32: f32 = 0;
        var matched: usize = 0;
        for (0..steps) |i| {
            const got = try pair.step(tokens[i]);
            max64 = @max(max64, diff(got, expected[i]));
            max32 = @max(max32, diff(got, logits[i]));
            matched += @intFromBool(try greedy(got) == tokens[i + 1]);
        }
        std.debug.print("pair {s} max64={d:.6} max32={d:.6} greedy={d}/{d} ids={any}\n", .{ @tagName(fault), max64, max32, matched, steps, tokens[1..] });
        if (fault == .none) {
            try t.expect(max64 <= bound and max32 <= bound and matched == steps);
            for (&pair.ranks) |*m| {
                m.state = try newState(a);
                m.pos = 0;
            }
            const last = try pair.last(tokens[0..3]);
            try t.expectEqual(9, pair.calls);
            try t.expect(diff(last, expected[2]) <= bound);
            try t.expectEqual(tokens[4], try greedy(try pair.step(tokens[3])));
            try checkChunks(&pair);
            pair.options.bf16 = true;
            try checkChunks(&pair);
        } else try t.expect(max64 > bound and max32 > bound);
    }
}

fn resetKda(rank: anytype) void {
    if (@TypeOf(rank.*) == Scalar(f32)) {
        @memset(std.mem.asBytes(&rank.state.window), 0);
        @memset(std.mem.asBytes(&rank.state.matrix), 0);
    } else for (rank.slot.ssm[0..3]) |*e| {
        _ = mlx.mlx_array_free(e.ssm_state);
        _ = mlx.mlx_array_free(e.conv_state);
        e.* = .{ .conv_state = .{}, .ssm_state = .{}, .initialized = false };
    }
}

fn resetPair(pair: anytype) !void {
    for (&pair.ranks) |*m| {
        if (@TypeOf(m.*) == Scalar(f32)) {
            @memset(std.mem.asBytes(m.state), 0);
            m.pos = 0;
        } else {
            m.slot.deinit();
            try m.slot.init(4);
        }
    }
}

fn checkChunks(pair: anytype) !void {
    std.debug.print("chunk bf16={}\n", .{pair.options.bf16});
    const tokens = [_]u32{ 17, 139, 236, 227, 56, 71 };
    var serial: [tokens.len + 3]Scores = undefined;
    try resetPair(pair);
    for (tokens, 0..) |token, i| serial[i] = try pair.step(token);
    for (tokens.len..serial.len) |i| serial[i] = try pair.step(try greedy(serial[i - 1]));
    for ([_]usize{ 2, 3, 6 }) |width| {
        try resetPair(pair);
        var all: [tokens.len]Scores = undefined;
        var pos: usize = 0;
        while (pos < tokens.len) : (pos += width) try pair.run(tokens[pos..][0..width], all[pos..][0..width]);
        var delta: f32 = 0;
        for (all, 0..) |got, i| delta = @max(delta, diff(got, serial[i]));
        var got = all[tokens.len - 1];
        for (tokens.len - 1..serial.len) |i| {
            if (i >= tokens.len) got = try pair.step(try greedy(got));
            delta = @max(delta, diff(got, serial[i]));
            try t.expectEqual(try greedy(serial[i]), try greedy(got));
        }
        std.debug.print("chunk width={d} max={d:.6} greedy=4/4\n", .{ width, delta });
        try t.expect(delta <= bound);
    }
    const Control = enum { none, missing, order, state };
    for (std.enums.values(Control)) |fault| {
        try resetPair(pair);
        try pair.run(tokens[0..3], &.{});
        if (fault == .state) for (&pair.ranks) |*m| resetKda(m);
        pair.fault = if (fault == .missing) .missing else .none;
        pair.reverse_rows = fault == .order;
        const got = try pair.last(tokens[3..]);
        pair.reverse_rows = false;
        pair.fault = .none;
        const delta = diff(got, serial[tokens.len - 1]);
        std.debug.print("chunk {s} last={d:.6}\n", .{ @tagName(fault), delta });
        try t.expect(std.math.isFinite(delta));
        if (fault == .none) {
            try t.expect(delta <= bound);
            try t.expectEqual(try greedy(serial[tokens.len - 1]), try greedy(got));
        } else try t.expect(delta > bound);
    }
}

const mlx = @import("../../mlx/ffi.zig");
const glm = @import("plugin.zig");
const Metal = struct {
    parsed: abi.Parsed = .{},
    model: *anyopaque = undefined,
    slot: @import("proof_test.zig").Slot = undefined,
    cadence: u32 = 2,
    dsa_layer: usize = 3,
    want_hidden: bool = false,
    hidden: mlx.mlx_array = .{},

    fn open(m: *Metal, dir: std.Io.Dir, pins: []const @import("rank_pack.zig").Pin, d: abi.DistOps, s: mlx.mlx_stream) !void {
        const model = @import("../../sdk/config/model.zig");
        const Resident = @import("../../sdk/weights/resident.zig").Resident;
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = buf[0..try dir.realPath(t.io, &buf)];
        var cfg = try model.parseConfigLegacy(t.io, t.allocator, path);
        defer cfg.deinit(t.allocator);
        cfg.dist_shard = .{ .rank = d.rank, .size = 2 };
        cfg.mtp_override = false;
        var res = Resident.adopt(try model.loadGlmRank(t.io, t.allocator, path, &cfg, false, pins));
        defer res.deinit();
        const src = res.source();
        const mem: @import("../../sdk/root.zig").fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = fixture.json }} };
        const pd = mem.packDir();
        try t.expect(glm.config.parseJson(fixture.json, true, &m.parsed).isOk());
        errdefer glm.table.free_parsed(&m.parsed);
        try m.slot.init(4);
        errdefer m.slot.deinit();
        var v: abi.Verdict = .{};
        var ctx: abi.LoadCtx = .{ .model_dir = .of(path), .dir = &pd, .parsed = &m.parsed, .stream = .{ .ctx = s.ctx }, .weights = &src, .tp_size = 2, .tp_rank = d.rank, .dist = &d };
        m.model = glm.table.load(&ctx, &v) orelse return error.GlmPairLoad;
        const env = @import("../../env.zig");
        const loaded: *const @import("../../sdk/bases/kda_hybrid/trunk.zig").Model = @ptrCast(@alignCast(m.model));
        if (loaded.pair_options.tiled) {
            const wrong = env.override(.GLM5_TP_TILED, "0");
            defer wrong.restore();
            try t.expect(glm.table.load(&ctx, &v) == null);
            try t.expectEqualStrings("InvalidFp8Layout", v.why.slice());
        }
        ctx.tp_rank ^= 1;
        try t.expect(glm.table.load(&ctx, &v) == null);
        try t.expectEqualStrings("DistTensorPartMismatch", v.why.slice());
    }

    fn close(m: *Metal) void {
        if (m.hidden.ctx != null) _ = mlx.mlx_array_free(m.hidden);
        m.slot.deinit();
        glm.table.unload(m.model);
        glm.table.free_parsed(&m.parsed);
    }

    // Copy before decode appends to the same KV buffers. The value rows include unfinished pool gates.
    const fields = [_][]const u8{ "conv0", "ssm0", "conv1", "ssm1", "conv2", "ssm2", "latent", "indexer" };
    const Cache = [fields.len][]const f32;
    fn stateArrays(m: *Metal) [fields.len]mlx.mlx_array {
        const kv = &m.slot.kv.entries[m.dsa_layer];
        var arrays: [fields.len]mlx.mlx_array = undefined;
        for (0..3) |i| {
            const e = m.slot.ssm[if (i == m.dsa_layer) 3 else i];
            arrays[2 * i] = e.conv_state;
            arrays[2 * i + 1] = e.ssm_state;
        }
        arrays[6] = kv.key_view;
        arrays[7] = kv.value_view;
        return arrays;
    }

    fn cache(m: *Metal, a: std.mem.Allocator, s: mlx.mlx_stream) !Cache {
        const arrays = m.stateArrays();
        var values: Cache = undefined;
        for (&values, arrays) |*v, x| v.* = try @import("../../sdk/testing/parity.zig").evalToF32(a, x, mlx.mlx_array_size(x), s);
        return values;
    }

    fn read(x: abi.Array, bf16_input: bool, dest: []f32) !void {
        const a: mlx.mlx_array = .{ .ctx = x.ctx };
        try t.expectEqual(dest.len, mlx.mlx_array_size(a));
        try t.expectEqual(if (bf16_input) mlx.mlx_dtype.bfloat16 else mlx.mlx_dtype.float32, mlx.mlx_array_dtype(a));
        try mlx.check(mlx.mlx_array_eval(a));
        if (bf16_input) {
            const data = mlx.mlx_array_data_bfloat16(a) orelse return error.NoData;
            for (dest, data[0..dest.len]) |*v, b| v.* = bf.bf16ToF32(b);
        } else @memcpy(dest, (mlx.mlx_array_data_float32(a) orelse return error.NoData)[0..dest.len]);
    }

    fn output(x: abi.Array, concat: bool, data: []const f32) abi.Array {
        const sh = mlx.getShape(.{ .ctx = x.ctx });
        if (concat or mlx.mlx_array_dtype(.{ .ctx = x.ctx }) == .bfloat16) {
            var codes: [max_rows * 256]u16 = undefined;
            const n = mlx.mlx_array_size(.{ .ctx = x.ctx });
            const len = if (concat) n * 2 else n;
            for (codes[0..len], data[0..len]) |*b, v| b.* = bf.f32ToBf16(v);
            if (!concat) return .{ .ctx = mlx.mlx_array_new_data(&codes, sh.ptr, @intCast(sh.len), .bfloat16).ctx };
            return .{ .ctx = mlx.mlx_array_new_data(&codes, &.{ 2, @intCast(n / D), D }, 3, .bfloat16).ctx };
        }
        return .{ .ctx = mlx.mlx_array_new_data(data.ptr, sh.ptr, @intCast(sh.len), .float32).ctx };
    }

    fn run(m: *Metal, tokens: []const u32, scores: []Scores) !void {
        if (m.hidden.ctx != null) _ = mlx.mlx_array_free(m.hidden);
        m.hidden = .{};
        const h = [_]abi.Handle{m.slot.adapter.handle()};
        const pos = [_]u32{@intCast(m.slot.off)};
        var out: abi.ForwardOut = .{};
        const v = glm.table.forward(m.model, &.{
            .mode = if (tokens.len == 1) .decode else .prefill,
            .rows = @intCast(tokens.len),
            .tokens = .of(tokens),
            .logits = if (scores.len == 0) .none else if (scores.len == tokens.len) .all_rows else .last_row,
            .want_hidden = m.want_hidden,
            .eval_every = if (tokens.len > 16) m.cadence else 0,
            .positions = .of(&pos),
            .caches = .of(&h),
            .cache_ops = &@import("../../engines/mlx/kv/cache_ops.zig").ops,
        }, &out);
        if (!v.isOk()) {
            if (std.mem.eql(u8, v.why.slice(), "GlmCollectiveFailed")) return error.GlmCollectiveFailed;
            std.debug.print("rank failed: {s}\n", .{v.why.slice()});
            return error.GlmPairForward;
        }
        m.hidden = .{ .ctx = out.hidden.ctx };
        try t.expectEqual(m.want_hidden, m.hidden.ctx != null);
        if (scores.len > 0) {
            defer _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
            try read(out.logits, true, std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(scores)));
        } else try t.expect(out.logits.ctx == null);
        m.slot.off += tokens.len;
    }
};

test "glm5_next pair: both Metal table forwards against the whole F64 model" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    // The F32, half and staged kernels share an untiled bank.
    const tile = @import("../../env.zig").override(.GLM5_TP_TILED, "0");
    defer tile.restore();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var pair: Pair(Metal) = .{ .ranks = .{ .{}, .{} }, .stack = try a.alignedAlloc(u8, .@"16", 4 << 20), .fault = .none };
    var whole: Pack = undefined;
    var loaded: usize = 0;
    defer for (pair.ranks[0..loaded]) |*m| m.close();
    for (&pair.ranks, 0..) |*m, r| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const pins = try fixture.numeric(tmp.dir);
        if (r == 0) whole = try Pack.read(a, tmp.dir);
        try fixture.split(tmp.dir, .{ .rank = @intCast(r), .size = 2 }, &pins);
        try m.open(tmp.dir, &pins, pair.ops(@intCast(r)), s);
        loaded += 1;
    }
    var oracle: Scalar(f64) = .{ .pack = whole, .state = try newState(a) };
    var uncut: Scalar(f32) = .{ .pack = whole, .state = try newState(a) };
    var tokens: [steps + 1]u32 = undefined;
    tokens[0] = 17;
    var decode: [steps]Scores = undefined;
    for (0..steps) |i| {
        const token = tokens[i];
        const want = try oracle.step(token);
        const serial = try uncut.step(token);
        const got = try pair.step(token);
        decode[i] = got;
        tokens[i + 1] = try greedy(got);
        std.debug.print("Metal pair step {d} token {d} max64={d:.6} max32={d:.6}\n", .{ i, tokens[i + 1], diff(want, got), diff(serial, got) });
        try t.expectEqual(try greedy(want), tokens[i + 1]);
        try t.expectEqual(try greedy(serial), tokens[i + 1]);
        try t.expect(diff(want, got) <= bound and diff(serial, got) <= bound);
    }
    try resetPair(&pair);
    try t.expect(diff(decode[2], try pair.last(tokens[0..3])) <= bound);
    try t.expect(diff(decode[3], try pair.step(tokens[3])) <= bound);
    try checkChunks(&pair);

    // Cross the fixture's pool budget, a full GEMM tile, and a chunk boundary.
    var prompt: [35]u32 = undefined;
    for (&prompt, 0..) |*token, i| token.* = ([_]u32{ 17, 139, 236, 227, 56 })[i % 5];
    var serial: [prompt.len]Scores = undefined;
    try resetPair(&pair);
    for (prompt, 0..) |token, i| serial[i] = try pair.step(token);
    const next = try pair.step(17);
    const Case = struct { name: []const u8, opts: @TypeOf(pair.options) };
    var prompt_set: @TypeOf(pair.options) = .{ .set = true, .keep_pool = true, .last_rows = true };
    prompt_set.includeSet(true);
    const cases = [_]Case{
        .{ .name = "f32", .opts = .{} },
        .{ .name = "f32+set", .opts = prompt_set },
        .{ .name = "bf16", .opts = .{ .bf16 = true } },
        .{ .name = "overlap", .opts = .{ .overlap = true } },
        .{ .name = "bf16+overlap", .opts = .{ .bf16 = true, .overlap = true } },
        .{ .name = "profile", .opts = .{ .profile = true } },
        .{ .name = "half", .opts = .{ .bf16 = true, .overlap = true, .half = true } },
        .{ .name = "reuse", .opts = .{ .bf16 = true, .overlap = true, .half = true, .reuse = true } },
        .{ .name = "combine", .opts = .{ .overlap = true, .fuse_combine = true } },
        .{ .name = "bf16+combine", .opts = .{ .bf16 = true, .overlap = true, .half = true, .reuse = true, .fuse_combine = true } },
        .{ .name = "fp8direct", .opts = .{ .bf16 = true, .overlap = true, .direct = true, .fuse_combine = true } },
        .{ .name = "split", .opts = .{ .bf16 = true, .overlap = true, .direct = true, .split_banks = true, .fuse_combine = true } },
    };
    var off: [prompt.len]Scores = undefined;
    var single: [2][2]Metal.Cache = undefined;
    var continuation: [2]Scores = undefined;
    var ok = true;
    for (cases) |case| {
        if (case.opts.direct and !@import("../../sdk/quant/fp8_dynamic.zig").directAvailable()) continue;
        pair.options = case.opts;
        try resetPair(&pair);
        var rows: [prompt.len]Scores = undefined;
        try pair.run(&prompt, &rows);
        var max: f32 = 0;
        var worst: usize = 0;
        for (rows, serial, 0..) |got, want, i| {
            const delta = diff(got, want);
            if (delta > max) {
                max = delta;
                worst = i;
            }
        }
        const precision = @intFromBool(case.opts.bf16);
        const baseline = !case.opts.overlap and !case.opts.profile and !case.opts.set;
        if (baseline and !case.opts.bf16) off = rows;
        if (case.opts.set) try t.expectEqualSlices(u8, std.mem.asBytes(&off), std.mem.asBytes(&rows));
        var same = true;
        for (&pair.ranks, &single[precision], 0..) |*rank, *ref, r| {
            const offset = rank.slot.kv.entries[3].offset;
            if (rank.slot.off != prompt.len or offset != prompt.len) {
                std.debug.print("Metal pair {s} rank={d} pos={d} kv={d}\n", .{ case.name, r, rank.slot.off, offset });
                same = false;
            }
            const cache = try rank.cache(a, s);
            if (baseline) {
                ref.* = cache;
                continue;
            }
            for (cache, ref.*, Metal.fields) |got, want, field| {
                if (!std.mem.eql(f32, got, want)) {
                    std.debug.print("Metal pair {s} rank={d} cache={s} differs\n", .{ case.name, r, field });
                    same = false;
                }
            }
        }
        const got = try pair.step(17);
        if (baseline) continuation[precision] = got;
        const delta = diff(got, next);
        const span_delta = diff(got, continuation[precision]);
        std.debug.print("Metal pair {s} row={d} max={d:.6} next={d:.6} single_next={d:.6} same_cache={}\n", .{ case.name, worst, max, delta, span_delta, same });
        ok = ok and max <= bound and delta <= bound and same and span_delta == 0;
    }
    try t.expect(ok);
    pair.options = .{};
    for (2..19) |n| {
        try resetPair(&pair);
        var rows: [prompt.len]Scores = undefined;
        try pair.run(prompt[0..n], rows[0..n]);
        try pair.run(prompt[n..], rows[n..]);
        for (rows, serial) |got, want| {
            _ = try greedy(got);
            try t.expect(diff(got, want) <= bound);
        }
    }
}

test "glm5_next pair: both ranks warm the selected prompt variants at load and pool reuse preserves every logit" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !@import("../../sdk/quant/fp8_dynamic.zig").directAvailable()) return error.SkipZigTest;
    const env = @import("../../env.zig");
    const set = env.override(.GLM5_TP_SET, "0");
    defer set.restore();
    const weights = @import("rank_weights.zig");
    const trunk = @import("../../sdk/bases/kda_hybrid/trunk.zig");
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const stack = try t.allocator.alignedAlloc(u8, .@"16", 4 << 20);
    defer t.allocator.free(stack);
    const direct = env.override(.GLM5_TP_FP8_DIRECT, "1");
    defer direct.restore();
    const split = env.override(.GLM5_TP_SPLIT_BANKS, "1");
    defer split.restore();
    const combine = env.override(.GLM5_TP_COMBINE, "1");
    defer combine.restore();
    const fuse = env.override(.GLM5_TP_MHC_FUSE, "1");
    defer fuse.restore();
    const overlap = env.override(.GLM5_TP_OVERLAP, "1");
    defer overlap.restore();
    const bf16 = env.override(.GLM5_TP_BF16, "1");
    defer bf16.restore();
    var prompt: [35]u32 = undefined;
    for (&prompt, 0..) |*token, i| token.* = ([_]u32{ 17, 139, 236, 227, 56 })[i % 5];
    var reference: [prompt.len + 1]Scores = undefined;
    // The tiny router is below the release geometry and adds no launches.
    const Variant = struct { tiled: bool = true, paired: bool = false, route: bool = false, window_one: bool = false, warm: usize };
    for ([_]Variant{
        .{ .tiled = false, .warm = 16 },
        .{ .warm = 13 },
        .{ .paired = true, .warm = 14 },
        .{ .window_one = true, .warm = 14 },
        .{ .paired = true, .route = true, .warm = 14 },
        .{ .paired = true, .route = true, .window_one = true, .warm = 15 },
    }) |v| {
        const window = env.override(.GLM5_TP_KDA_WINDOW, if (v.window_one) "1" else "0");
        defer window.restore();
        const one = env.override(.GLM5_TP_MHC_ONE, if (v.window_one) "1" else "0");
        defer one.restore();
        const route = env.override(.GLM5_TP_ROUTE_FUSE, if (v.route) "1" else "0");
        defer route.restore();
        const down = env.override(.GLM5_TP_DOWN_2X2, if (v.paired) "1" else "0");
        defer down.restore();
        const tile = env.override(.GLM5_TP_TILED, if (v.tiled) "1" else "0");
        defer tile.restore();
        var pair: Pair(Metal) = .{ .ranks = .{ .{}, .{} }, .stack = stack, .fault = .none, .options = .read() };
        var loaded: usize = 0;
        defer for (pair.ranks[0..loaded]) |*m| m.close();
        for (&pair.ranks, 0..) |*m, r| {
            var tmp = t.tmpDir(.{});
            defer tmp.cleanup();
            const pins = try fixture.numeric(tmp.dir);
            const rank: u32 = @intCast(r);
            try fixture.split(tmp.dir, .{ .rank = rank, .size = 2 }, &pins);
            weights.test_warmed = 0;
            try m.open(tmp.dir, &pins, pair.ops(rank), s);
            loaded += 1;
            const model: *trunk.Model = @ptrCast(@alignCast(m.model));
            try t.expectEqual(v.route, model.layers[3].pair_router != null);
            for (model.layers) |layer| {
                for ([_]trunk.Mhc{ layer.attn_hc.?, layer.ffn_hc.? }) |hc| {
                    try t.expectEqual(.float32, mlx.mlx_array_dtype(hc.fn_rows));
                    try t.expectEqual(v.window_one, hc.pair_fn != null);
                    if (hc.pair_fn) |raw| try t.expectEqual(.bfloat16, mlx.mlx_array_dtype(raw));
                }
            }
            try t.expectEqual(v.warm, weights.test_warmed);
        }
        var rows: [prompt.len + 1]Scores = undefined;
        try pair.run(&prompt, rows[0..prompt.len]);
        rows[prompt.len] = try pair.step(17);
        if (v.tiled) try t.expectEqualSlices(u8, std.mem.asBytes(&reference), std.mem.asBytes(&rows)) else reference = rows;
        if (v.route) try expectPoolParity(&pair, &prompt);
    }
}

fn expectPoolParity(pair: *Pair(Metal), tokens: []const u32) !void {
    const pool = @import("../../engines/mlx/cluster/glm_pool.zig");
    const system = @import("../../sdk/util/system.zig");
    var state: pool.State = .{};
    var reference: [66]Scores = undefined;
    for (0..3) |arm| {
        const keep = @import("../../env.zig").override(.GLM5_TP_KEEP_POOL, if (arm == 0) "0" else "1");
        defer keep.restore();
        try resetPair(pair);
        pool.boundary(&state, .cleanup, tokens.len);
        if (arm == 0) try t.expectEqual(0, system.memoryNow().pool);
        var rows: [66]Scores = undefined;
        rows[0] = try pair.last(tokens);
        pool.boundary(&state, .chunk, tokens.len);
        if (arm != 0) try t.expect(system.memoryNow().pool > 0);
        // Reverse the two vocabulary halves on the second chunk.
        pair.fault = if (arm == 2) .swapped else .none;
        rows[1] = try pair.last(tokens);
        if (arm == 2) {
            try t.expect(!std.mem.eql(u8, std.mem.asBytes(&rows[1]), std.mem.asBytes(&reference[1])));
            break;
        }
        for (2..rows.len) |i| rows[i] = try pair.step(try greedy(rows[i - 1]));
        pool.boundary(&state, .finish, tokens.len * 2);
        try t.expectEqual(arm != 0, system.memoryNow().pool > 0);
        if (arm == 0) reference = rows else {
            for (rows, reference) |got, want| {
                try t.expectEqual(try greedy(want), try greedy(got));
                try t.expectEqualSlices(u8, std.mem.asBytes(&want), std.mem.asBytes(&got));
            }
        }
    }
}

fn expectPromptChunk(pairs: *[2]Pair(Metal), tokens: []const u32, count: usize) !void {
    const reference = try t.allocator.alloc(Scores, count);
    defer t.allocator.free(reference);
    const actual = try t.allocator.alloc(Scores, count);
    defer t.allocator.free(actual);
    try pairs[0].run(tokens, reference);
    try pairs[1].run(tokens, actual);
    for (reference, actual) |*want, *got| {
        try t.expectEqual(try greedy(want.*), try greedy(got.*));
        try t.expectEqualSlices(u8, std.mem.asBytes(want), std.mem.asBytes(got));
    }
    try expectCaches(pairs, tokens.len, count);
}

fn expectCaches(pairs: *[2]Pair(Metal), n: usize, count: usize) !void {
    const ops = @import("../../mlx/ops.zig");
    for (&pairs[0].ranks, &pairs[1].ranks) |*base, *candidate| {
        try t.expectEqual(base.slot.off, candidate.slot.off);
        try t.expectEqual(candidate.slot.off, candidate.slot.kv.entries[candidate.dsa_layer].offset);
        if (candidate.want_hidden) {
            try t.expectEqualSlices(c_int, &.{ 1, @intCast(n), D }, mlx.getShape(candidate.hidden));
            try ops.expectBitEqual(candidate.hidden, base.hidden);
        }
        for (base.stateArrays(), candidate.stateArrays()) |want, got| {
            if (count == 0) try t.expect(mlx.arrayIsAvailable(got));
            try ops.expectBitEqual(got, want);
        }
    }
}

test "glm5_next pair: no drain keeps every prompt, state and continuation byte across two chunks" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    try expectPromptParity(.pipeline);
}

test "glm5_next pair: no drain checkpoint order matches immediate submission across two chunks" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    try expectPromptParity(.order);
}

test "glm5_next pair: KDA window and one-launch mHC keep both chunks and greedy continuation exact" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    try expectPromptParity(.kernels);
}

test "glm5_next pair: wide groups and DSA lift reuse preserve logits, greedy IDs and state" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !@import("../../sdk/quant/fp8_dynamic.zig").directAvailable()) return error.SkipZigTest;
    const pending = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(pending);
    try expectPromptParity(.reuse);
}

test "glm5_next pair: rotation preserves every logit and catches swapped expert tiles" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !@import("../../sdk/quant/fp8_dynamic.zig").directAvailable()) return error.SkipZigTest;
    const pending = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(pending);
    try expectPromptParity(.rotate);
}

test "glm5_next pair: both ranks bind the defaults without BF16 mHC and restore the pool on unload" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !@import("../../sdk/quant/fp8_dynamic.zig").directAvailable()) return error.SkipZigTest;
    const env = @import("../../env.zig");
    const Cap = @import("../../mlx/pool.zig").Cap;
    const limit = env.override(.MLX_SERVE_CACHE_LIMIT, null);
    defer limit.restore();
    const initial = Cap.lower(0);
    defer initial.restore();
    const base = Cap.raise(8 << 30);
    defer base.restore();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var pair = Pair(Metal){ .ranks = .{ .{}, .{} }, .stack = &.{}, .fault = .none };
    for (&pair.ranks, 0..) |*rank, i| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const pins = try fixture.numeric(tmp.dir);
        try fixture.split(tmp.dir, .{ .rank = @intCast(i), .size = 2 }, &pins);
        {
            try rank.open(tmp.dir, &pins, pair.ops(@intCast(i)), s);
            defer rank.close();
            const m: *const @import("../../sdk/bases/kda_hybrid/trunk.zig").Model = @ptrCast(@alignCast(rank.model));
            try t.expect(m.layers[3].pair_router != null);
            for (m.layers) |layer| try t.expect(layer.attn_hc.?.pair_fn == null and layer.ffn_hc.?.pair_fn == null);
            const held = Cap.lower(0);
            held.restore();
            try t.expectEqual(11 << 30, held.prev);
        }
        const after = Cap.lower(0);
        after.restore();
        try t.expectEqual(8 << 30, after.prev);
    }
}

test "glm5_next pair: gated prompts and four rotating DSA chunks keep logits, KV, KDA and greedy IDs exact" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !@import("../../sdk/quant/fp8_dynamic.zig").directAvailable()) return error.SkipZigTest;
    const pending = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(pending);
    try expectPromptParity(.gates);
}

fn expectRotation(pair: *Pair(Metal), tokens: []const u32) !void {
    const Model = @import("../../sdk/bases/kda_hybrid/trunk.zig").Model;
    const Arm = @import("../../sdk/bases/kda_hybrid/pair_rotation.zig").Arm;
    const reference = try t.allocator.alloc(Scores, tokens.len);
    defer t.allocator.free(reference);
    const actual = try t.allocator.alloc(Scores, tokens.len);
    defer t.allocator.free(actual);
    for (&pair.ranks) |*rank| {
        const m: *Model = @ptrCast(@alignCast(rank.model));
        try t.expect(m.layers[3].pair_router != null and m.layers[3].ffn_hc.?.pair_fn != null);
        @constCast(m.c).dsa_index_topk = 2048;
    }
    for ([_]Arm{ .off, .route, .mhc, .groups, .single, .window, .down, .lift, .all, .off2, .set }, 0..) |arm, i| {
        try resetPair(pair);
        try pair.run(tokens, if (i == 0) reference else actual);
        if (i != 0) try t.expectEqualSlices(u8, std.mem.sliceAsBytes(reference), std.mem.sliceAsBytes(actual));
        for (&pair.ranks) |*rank| {
            const m: *const Model = @ptrCast(@alignCast(rank.model));
            const calls = m.pair_calls;
            try t.expectEqual(i + 1, m.pair_rotation.n);
            // The fixture's three-expert router falls back even with the BF16 table.
            try t.expectEqual(arm == .route or arm == .all or arm == .set, m.pair_options.route_fuse);
            try t.expectEqual(0, m.pair_fused_routes);
            try t.expectEqual(@as(u32, @intFromBool(arm == .set)), calls.dsa_select);
            try t.expectEqual(@as(u32, if (arm == .mhc or arm == .all) 14 else 0), calls.mhc_one);
            try t.expectEqual(@as(u32, if (arm == .window or arm == .all) 6 else 0), calls.kda_window);
            try t.expectEqual(@as(u32, if (arm == .groups or arm == .all or arm == .set) 6 else 0), calls.wide_norm);
            try t.expectEqual(@as(u32, if (arm == .groups or arm == .all or arm == .set) 26 else 0), calls.wide_quant);
            try t.expectEqual(@as(u32, @intFromBool(arm == .lift or arm == .all or arm == .set)), calls.kept_lifts);
        }
    }
    const model: *Model = @ptrCast(@alignCast(pair.ranks[0].model));
    const bank = &model.layers[3].mlp.moe.down.w;
    const saved = bank.*;
    try t.expectEqual(5, mlx.getShape(saved).len);
    var g = @import("../../mlx/ops.zig").Graph.init(t.allocator, model.s);
    defer g.deinit();
    bank.* = try g.concat(&.{ try g.sliceAxis(saved, 0, 1, 2), try g.sliceAxis(saved, 0, 0, 1), try g.sliceAxis(saved, 0, 2, 3) }, 0);
    defer bank.* = saved;
    try resetPair(pair);
    try pair.run(tokens, actual);
    try t.expect(model.pair_options.down_2x2);
    try t.expect(!std.mem.eql(u8, std.mem.sliceAsBytes(reference), std.mem.sliceAsBytes(actual)));
}

test "glm5_next pair: last rows preserve logits, caches, offsets and 32 greedy tokens" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    try expectPromptParity(.last);
}

fn endInKda(pairs: *[2]Pair(Metal)) void {
    const Model = @import("../../sdk/bases/kda_hybrid/trunk.zig").Model;
    for (pairs) |*p| for (&p.ranks) |*rank| {
        const m: *Model = @ptrCast(@alignCast(rank.model));
        std.mem.swap(@TypeOf(m.layers[2].mixer), &m.layers[2].mixer, &m.layers[3].mixer);
        rank.dsa_layer = 2;
    };
}

fn expectGreedyContinuation(pairs: *[2]Pair(Metal), tokens: []const u32, first: usize) !void {
    for (pairs) |*p| try resetPair(p);
    if (first != 0) try expectPromptChunk(pairs, tokens[0..first], 0);
    var input = tokens[first..];
    var next: [1]u32 = undefined;
    for (0..32) |_| {
        const a = try pairs[0].last(input);
        const b = try pairs[1].last(input);
        try t.expectEqualSlices(u8, std.mem.asBytes(&a), std.mem.asBytes(&b));
        next[0] = try greedy(a);
        try t.expectEqual(next[0], try greedy(b));
        input = &next;
        try expectCaches(pairs, 1, 1);
    }
}

fn expectLastRows(pairs: *[2]Pair(Metal), tokens: []const u32) !void {
    const fwd = @import("table_forward.zig");
    pairs[1].options.last_rows = true;
    try expectPromptChunk(pairs, tokens[0..35], 1);
    endInKda(pairs);
    for ([_]usize{ 35, 2049, 4096, 8192 }) |n| try expectGreedyContinuation(pairs, tokens[0..n], 0);
    try expectGreedyContinuation(pairs, tokens[0..4141], 2049);
    for (pairs) |*p| try resetPair(p);
    try expectPromptChunk(pairs, tokens[0..35], 35);
    for (pairs) |*p| for (&p.ranks) |*rank| {
        rank.want_hidden = true;
    };
    try expectPromptChunk(pairs, tokens[35..70], 1);
    for (pairs) |*p| for (&p.ranks) |*rank| {
        rank.want_hidden = false;
    };

    for (pairs) |*p| try resetPair(p);
    const reference = try pairs[0].last(tokens[0..35]);
    defer fwd.last_fault = .none;
    fwd.last_fault = .previous;
    const wrong = try pairs[1].last(tokens[0..35]);
    try t.expect(!std.mem.eql(u8, std.mem.asBytes(&reference), std.mem.asBytes(&wrong)));
    try resetPair(&pairs[1]);
    fwd.last_fault = .omit_state;
    try pairs[1].run(tokens[0..35], &.{});
    for (&pairs[1].ranks) |*rank| try t.expect(!mlx.arrayIsAvailable(rank.slot.ssm[3].ssm_state));
}

test "glm5_next pair: defaults and each prompt override match the measured control" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    try expectPromptParity(.defaults);
}

const pipeline_cases = .{
    .{ .GLM5_TP_BF16, "bf16", 1 },
    .{ .GLM5_TP_OVERLAP, "overlap", 2 },
    .{ .GLM5_TP_COMBINE, "fuse_combine", 0 },
    .{ .GLM5_TP_FP8_DIRECT, "direct", 8 | 16 },
    .{ .GLM5_TP_SPLIT_BANKS, "split_banks", 16 },
    .{ .GLM5_TP_MHC_FUSE, "mhc_fuse", 0 },
    .{ .GLM5_TP_TILED, "tiled", 16 },
    .{ .GLM5_TP_NO_DRAIN, "no_drain", 32 },
    .{ .GLM5_TP_CKPT_ORDER, "checkpoint_order", 64 },
    .{ .GLM5_TP_INDEX_SPLIT, "index_split", 1 << 17 },
};

test "glm5_next pair: pipeline zeroes preserve the hello layout and dependent defaults" {
    const env = @import("../../env.zig");
    const device = @import("../../mlx/device.zig");
    const saved = device.device_override;
    defer device.device_override = saved;
    device.device_override = .{ .nax = true, .os = .{ 27, 0 } };
    const base = Options.read();
    inline for (pipeline_cases) |case| {
        const flag, const field, const bits = case;
        const zero = env.override(flag, "0");
        defer zero.restore();
        var want = base;
        @field(want, field) = false;
        if (!want.direct or !want.split_banks) want.tiled = false;
        const got = Options.read();
        try got.validate();
        try t.expectEqualDeep(want, got);
        try t.expectEqual(bits, base.wire() ^ got.wire());
        try t.expectEqual(got.pipelined(35), Options.schedule().pipelined(35));
        if (!want.direct or !want.split_banks) {
            const forced = env.override(.GLM5_TP_TILED, "1");
            defer forced.restore();
            try t.expectError(error.GlmTiledNeedsDirectSplit, Options.read().validate());
        }
    }
    device.device_override = .{ .nax = true, .os = .{ 26, 6 } };
    const fallback = Options.read();
    try fallback.validate();
    try t.expect(!fallback.direct and !fallback.tiled);
    try t.expectEqual(.baseline, fallback.gemm(2048, true));
    device.device_override = .{ .os = .{ 27, 0 } };
    try t.expectEqualDeep(fallback, Options.read());
}

test "glm5_next pair: each pipeline zero preserves logits and state against its matching control" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    inline for (pipeline_cases) |case| {
        const flag, const field, _ = case;
        var control = measuredSet();
        control.index_split = true;
        @field(control, field) = false;
        if (!control.direct or !control.split_banks) control.tiled = false;
        // Reload both ranks because the override can change the bank layout.
        const zero = @import("../../env.zig").override(flag, "0");
        defer zero.restore();
        try expectPromptParity(.{ .disabled = control });
    }
}

fn expectDefaults(pairs: *[2]Pair(Metal), tokens: []const u32) !void {
    const Model = @import("../../sdk/bases/kda_hybrid/trunk.zig").Model;
    for (pairs, 0..) |*p, arm| for (&p.ranks) |*rank| {
        const m: *Model = @ptrCast(@alignCast(rank.model));
        try t.expectEqual(arm == 1, m.layers[3].pair_router != null);
        @constCast(m.c).dsa_index_topk = 2048;
    };
    try expectPromptChunk(pairs, tokens[0..4096], 4096);
    endInKda(pairs);
    try expectGreedyContinuation(pairs, tokens[0..8193], 4096);
    inline for (.{
        .GLM5_TP_SET,        .GLM5_TP_DSA_SELECT, .GLM5_TP_LAST_ROWS,  .GLM5_TP_KEEP_POOL,
        .GLM5_TP_KDA_SINGLE, .GLM5_TP_DOWN_2X2,   .GLM5_TP_ROUTE_FUSE, .GLM5_TP_WIDE_GROUPS,
        .GLM5_TP_KEEP_LIFT,
    }) |flag| {
        const off = @import("../../env.zig").override(flag, "0");
        defer off.restore();
        pairs[1].options = .read();
        for (pairs) |*p| try resetPair(p);
        try expectPromptChunk(pairs, tokens[0..2080], 1);
        for (&pairs[1].ranks) |*rank| {
            const m: *const Model = @ptrCast(@alignCast(rank.model));
            try t.expectEqual(@as(u32, @intFromBool(pairs[1].options.dsa_select)), m.pair_calls.dsa_select);
        }
        try expectPromptChunk(pairs, &.{17}, 1);
    }
}

fn measuredPipeline() Options {
    const direct = @import("../../sdk/quant/fp8_dynamic.zig").directAvailable();
    return .{
        .bf16 = true,
        .overlap = true,
        .no_drain = true,
        .checkpoint_order = true,
        .direct = direct,
        .tiled = direct,
        .split_banks = true,
        .fuse_combine = true,
        .mhc_fuse = true,
    };
}

fn measuredSet() Options {
    var opts = measuredPipeline();
    opts.set = true;
    opts.keep_pool = true;
    opts.last_rows = true;
    opts.includeSet(true);
    return opts;
}

test "glm5_next pair: default index split starts at 65536 on both ranks" {
    const Rotation = @import("../../sdk/bases/kda_hybrid/pair_rotation.zig");
    const Slice = @import("index_split.zig").Slice;
    const cfg = glm.config.Config{ .glm_fp8 = true, .num_hidden_layers = 45, .full_attention_interval = 4, .dsa_index_kpool = 4 };
    const chunk = 16384;
    for ([_]u32{ 0, 1 }) |rank| {
        const fixed = Options.read();
        var rotation = try Rotation.read();
        for (0..16) |i| {
            const pos: u32 = @intCast(i * chunk);
            var opts = fixed;
            try t.expect(rotation.start(pos, chunk, &opts) == null);
            const span = opts.split(chunk);
            var calls: u32 = 0;
            for ([_]u32{ pos, pos + span }) |offset| {
                if (opts.index_split and Slice.index(@intCast(span), @intCast(offset / cfg.dsa_index_kpool), rank) != null)
                    calls += cfg.attnLayerCount();
            }
            try t.expectEqual(@as(u32, if (pos < 65536) 0 else 22), calls);
        }
    }
}

test "glm5_next pair: index split preserves logits, KV and greedy tokens across a chunk border" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    try expectPromptParity(.index);
}

fn expectIndexSplit(pairs: *[2]Pair(Metal), tokens: []const u32) !void {
    const Model = @import("../../sdk/bases/kda_hybrid/trunk.zig").Model;
    for (pairs) |*p| for (&p.ranks) |*rank| {
        const m: *Model = @ptrCast(@alignCast(rank.model));
        @constCast(m.c).dsa_index_topk = 2048;
    };
    const split = @import("index_split.zig");
    split.test_min_pools = 1024;
    defer split.test_min_pools = null;
    const candidate = &pairs[1];
    try t.expect(!pairs[0].options.index_split and candidate.options.index_split);
    for ([_]bool{ false, true }) |radix| {
        for (pairs) |*p| {
            try resetPair(p);
            p.options.dsa_select = radix;
        }
        try expectPromptChunk(pairs, tokens[0..8193], 8193);
        try t.expectEqualSlices(c_int, &.{2112}, candidate.index_halves[0..candidate.index_gathers]);
        try expectPromptChunk(pairs, tokens[8193..10242], 2049);
        try t.expectEqualSlices(c_int, &.{ 512, 576 }, candidate.index_halves[0..candidate.index_gathers]);
        try t.expectEqual(0, pairs[0].index_gathers);
        for (&candidate.ranks) |*rank| {
            const m: *Model = @ptrCast(@alignCast(rank.model));
            try t.expectEqual(2, m.pair_calls.index_split);
            try t.expectEqual(radix, m.pair_calls.dsa_select != 0);
        }
    }
    try expectGreedyContinuation(pairs, tokens[0..10242], 8193);
    try t.expectEqual(0, candidate.index_gathers);
    for (pairs) |*p| try resetPair(p);
    split.test_min_pools = 0;
    // The first span has 2051 dense rows and 6141 sparse rows.
    try expectPromptChunk(pairs, tokens[0..16384], 1);
    try t.expectEqualSlices(c_int, &.{ 3072, 4096 }, candidate.index_halves[0..candidate.index_gathers]);
    split.test_min_pools = 1024;
    try resetPair(candidate);
    candidate.fail_at = 13;
    try t.expectError(error.GlmCollectiveFailed, candidate.last(tokens[0..8193]));
    try t.expectError(error.GlmCollectiveFailed, candidate.other);
}

const Comparison = union(enum) { pipeline, order, kernels, reuse, rotate, gates, last, index, defaults, disabled: Options };

fn expectPromptParity(comparison: Comparison) !void {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const stack = try t.allocator.alignedAlloc(u8, .@"16", 4 << 20);
    defer t.allocator.free(stack);
    const env = @import("../../env.zig");
    var pairs: [2]Pair(Metal) = undefined;
    var loaded: usize = 0;
    defer for (0..loaded) |i| pairs[i / 2].ranks[i % 2].close();
    for (&pairs, 0..) |*p, arm| {
        if (comparison == .rotate and arm == 1) break;
        const set = env.override(.GLM5_TP_SET, if (comparison == .disabled or comparison == .index or (comparison == .defaults and arm == 1)) null else "0");
        defer set.restore();
        const rotation = env.override(.GLM5_TP_ROTATE, switch (comparison) {
            .rotate => "off,route,mhc,groups,single,window,down,lift,all,off2,set+select,set+select",
            .gates => if (arm == 1) "set+select,set+select,set+select,set+select,set+select,off+select,route+select,mhc+select,groups+select,last+select,last+select,set+select+last+index" else "",
            else => null,
        });
        defer rotation.restore();
        const one = env.override(.GLM5_TP_MHC_ONE, if (comparison == .kernels and arm == 1) "1" else null);
        defer one.restore();
        p.* = .{
            .ranks = .{ .{}, .{} },
            .stack = stack,
            .fault = .none,
            .device = s,
            .options = measuredPipeline(),
        };
        switch (comparison) {
            .pipeline => {
                p.options.no_drain = arm == 1;
                p.options.checkpoint_order = false;
            },
            .order => p.options.checkpoint_order = arm == 1,
            .index => p.options = if (arm == 0) measuredSet() else .read(),
            .defaults => if (arm == 1) {
                p.options = .read();
            },
            .disabled => |control| p.options = if (arm == 0) control else .read(),
            else => {},
        }
        // Load the reference with explicit settings, leaving the candidate's defaults unset.
        const check_load = comparison == .defaults or comparison == .disabled or comparison == .index;
        var added: [pipeline_cases.len]bool = @splat(false);
        if (check_load and arm == 0) {
            inline for (pipeline_cases, 0..) |case, i| {
                added[i] = !env.present(case[0]);
                if (added[i]) env.set(case[0], if (@field(p.options, case[1])) "1" else "0");
            }
        }
        defer inline for (pipeline_cases, 0..) |case, i| {
            if (added[i]) env.unset(case[0]);
        };
        for (&p.ranks, 0..) |*m, r| {
            var tmp = t.tmpDir(.{});
            defer tmp.cleanup();
            const pins = try fixture.numeric(tmp.dir);
            const rank: u32 = @intCast(r);
            try fixture.split(tmp.dir, .{ .rank = rank, .size = 2 }, &pins);
            try m.open(tmp.dir, &pins, p.ops(rank), s);
            loaded += 1;
            if (check_load) {
                const model: *const @import("../../sdk/bases/kda_hybrid/trunk.zig").Model = @ptrCast(@alignCast(m.model));
                try t.expectEqualDeep(p.options, model.pair_options);
            }
        }
    }
    var tokens: [16384]u32 = undefined;
    var prng = std.Random.DefaultPrng.init(594);
    for (&tokens) |*id| id.* = prng.random().int(u8);
    if (comparison == .disabled) {
        try t.expectEqualDeep(pairs[0].options, pairs[1].options);
        endInKda(&pairs);
        try expectPromptChunk(&pairs, tokens[0..8192], 1);
        return expectPromptChunk(&pairs, &.{17}, 1);
    }
    if (comparison == .defaults) return expectDefaults(&pairs, &tokens);
    if (comparison == .index) return expectIndexSplit(&pairs, &tokens);
    if (comparison == .last) return expectLastRows(&pairs, &tokens);
    if (comparison == .rotate) return expectRotation(&pairs[0], tokens[0..3000]);
    if (comparison == .gates) {
        const Model = @import("../../sdk/bases/kda_hybrid/trunk.zig").Model;
        for (&pairs) |*p| for (&p.ranks) |*rank| {
            const m: *Model = @ptrCast(@alignCast(rank.model));
            @constCast(m.c).dsa_index_topk = 2048;
        };
        for ([_]usize{ 35, 4096, 8192, 16384, 16384 }, [_]u32{ 0, 1, 2, 2, 2 }, 0..) |n, calls, i| {
            if (i != 4) {
                for (&pairs) |*p| try resetPair(p);
            } else {
                for (&tokens) |*id| id.* = prng.random().int(u8);
            }
            try expectPromptChunk(&pairs, tokens[0..n], n);
            for (&pairs[1].ranks) |*rank| {
                const m: *const Model = @ptrCast(@alignCast(rank.model));
                try t.expect(m.pair_options.route_fuse and m.pair_options.wide_groups);
                try t.expectEqual(6, m.pair_calls.wide_norm);
                try t.expectEqual(26, m.pair_calls.wide_quant);
                try t.expectEqual(0, m.pair_calls.mhc_one);
                try t.expectEqual(0, m.pair_calls.kda_window);
                try t.expectEqual(calls, m.pair_calls.dsa_select);
            }
        }
        for (&pairs) |*p| try resetPair(p);
        for (0..4) |i| {
            try expectPromptChunk(&pairs, tokens[0..2080], 2080);
            for (&pairs[1].ranks) |*rank| {
                const m: *const Model = @ptrCast(@alignCast(rank.model));
                try t.expectEqual(6 + i, m.pair_rotation.n);
                try t.expectEqual(@as(u32, if (i == 0) 1 else 2), m.pair_calls.dsa_select);
            }
        }
        try expectPromptChunk(&pairs, &.{17}, 1);
        for (&pairs[1].ranks) |*rank| {
            const m: *const Model = @ptrCast(@alignCast(rank.model));
            try t.expectEqual(9, m.pair_rotation.n);
            try t.expectEqual(0, m.pair_calls.dsa_select);
        }
        endInKda(&pairs);
        for (&pairs) |*p| try resetPair(p);
        pairs[1].options.last_rows = true;
        for (0..2) |i| {
            try expectPromptChunk(&pairs, tokens[i * 4096 ..][0..4096], i);
            for (&pairs[1].ranks) |*rank| {
                const m: *const Model = @ptrCast(@alignCast(rank.model));
                try t.expectEqual(10 + i, m.pair_rotation.n);
                try t.expectEqual(1 + i, m.pair_calls.dsa_select);
            }
        }
        for (&pairs) |*p| try resetPair(p);
        try expectPromptChunk(&pairs, tokens[0..4096], 1);
        for (&pairs[1].ranks) |*rank| {
            const m: *const Model = @ptrCast(@alignCast(rank.model));
            try t.expect(m.pair_options.last_rows and m.pair_options.wide_groups and m.pair_options.index_split);
            try t.expectEqual(1, m.pair_calls.dsa_select);
            try t.expectEqual(5, m.pair_calls.wide_norm);
        }
        return;
    }
    if (comparison == .reuse) {
        const Model = @import("../../sdk/bases/kda_hybrid/trunk.zig").Model;
        for (&pairs) |*p| for (&p.ranks) |*rank| {
            const m: *Model = @ptrCast(@alignCast(rank.model));
            // Move the fixture's dense limit to 35, leaving three dense queries in span B.
            @constCast(m.c).dsa_index_topk = 32;
        };
        for ([_]bool{ true, false, true }, [_]bool{ false, true, true }) |wide, lift| {
            pairs[1].options.wide_groups = wide;
            pairs[1].options.keep_lift = lift;
            for (&pairs) |*p| try resetPair(p);
            for ([_]usize{ 64, 64, 1 }, 0..) |n, i| {
                try expectPromptChunk(&pairs, tokens[i * 64 ..][0..n], n);
                for (&pairs[1].ranks) |*rank| {
                    const m: *const Model = @ptrCast(@alignCast(rank.model));
                    try t.expectEqual(@as(u32, if (wide and n > 1) 26 else 0), m.pair_calls.wide_quant);
                    try t.expectEqual(@as(u32, if (wide and n > 1) 6 else 0), m.pair_calls.wide_norm);
                    try t.expectEqual(@as(u32, @intFromBool(lift and i == 0)), m.pair_calls.kept_lifts);
                }
            }
        }
        pairs[1].options.wide_groups = false;
        pairs[1].options.keep_lift = true;
        for (&pairs) |*p| for (&p.ranks) |*rank| {
            const m: *Model = @ptrCast(@alignCast(rank.model));
            @constCast(m.c).dsa_index_topk = 2048;
        };
        for ([_]usize{ 3000, 4102 }) |n| {
            for (&pairs) |*p| try resetPair(p);
            try expectPromptChunk(&pairs, tokens[0..n], n);
            for (&pairs[1].ranks) |*rank| {
                const m: *const Model = @ptrCast(@alignCast(rank.model));
                try t.expectEqual(@as(u32, @intFromBool(n == 3000)), m.pair_calls.kept_lifts);
            }
        }
        return;
    }
    if (comparison == .kernels) {
        for ([_]bool{ true, false, true }, [_]bool{ false, true, true }) |window, one| {
            const arms = env.override(.GLM5_TP_ROTATE, if (one and window) "all" else if (one) "mhc" else "window");
            defer arms.restore();
            for (&pairs[1].ranks) |*rank| {
                const m: *@import("../../sdk/bases/kda_hybrid/trunk.zig").Model = @ptrCast(@alignCast(rank.model));
                m.pair_rotation = try @import("../../sdk/bases/kda_hybrid/pair_rotation.zig").read();
            }
            for (&pairs) |*p| try resetPair(p);
            var offset: usize = 0;
            for ([_]usize{ 2050, 4097, 1 }) |n| {
                try expectPromptChunk(&pairs, tokens[offset..][0..n], if (n == 2050) n else 1);
                offset += n;
                for (&pairs[1].ranks) |*rank| {
                    const model: *const @import("../../sdk/bases/kda_hybrid/trunk.zig").Model = @ptrCast(@alignCast(rank.model));
                    try t.expectEqual(@as(u32, if (window and n > 1) 6 else 0), model.pair_calls.kda_window);
                    const calls: u32 = if (!one or n == 1) 0 else 14;
                    try t.expectEqual(calls, model.pair_calls.mhc_one);
                }
            }
        }
        return;
    }
    for ([_]usize{ 17, 35, 2048, 2049, 4096, 8192 }) |n| {
        for ([_]usize{ n, 1, 0 }) |count| {
            for (&pairs) |*p| {
                try resetPair(p);
                for (&p.ranks) |*m| m.cadence = if (n == 17) 0 else if (n == 2048) 4 else 1;
            }
            try expectPromptChunk(&pairs, tokens[0..n], count);
            try expectPromptChunk(&pairs, tokens[n..][0..35], 1);
            try expectPromptChunk(&pairs, &.{17}, 1);
        }
    }
    for (&pairs) |*p| {
        try resetPair(p);
        for (&p.ranks) |*m| m.want_hidden = true;
    }
    try expectPromptChunk(&pairs, tokens[0..35], 1);
    try expectPromptChunk(&pairs, tokens[35..70], 0);
    for (&pairs[1].ranks) |*m| m.want_hidden = false;
    // Fail a sum after a checkpoint and the final gather, both inside this step.
    for ([_]usize{ 6, 16 }) |i| {
        const p = &pairs[1];
        try resetPair(p);
        p.fail_at = i;
        try t.expectError(error.GlmCollectiveFailed, p.last(tokens[0..35]));
        try t.expectError(error.GlmCollectiveFailed, p.other);
        try t.expectEqual(i, p.calls);
    }
}
