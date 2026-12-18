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
            const width: usize = (if (m.layer >= 3) @as(usize, 512) else 256) / (if (m.dist == null) @as(usize, 1) else 2);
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
            const routed = m.layer >= 3 and !attn;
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

        fn draft(m: *Self, token: u32) !Row {
            m.layer = 45;
            const emb = std.mem.bytesAsSlice(u16, m.pack.data.get("model.language_model.embed_tokens.weight").?);
            var cat: [2 * D]f32 = undefined;
            for ([_]u32{ token, 17 }, 0..) |id, i| {
                var x: Row = undefined;
                for (&x, emb[id * D ..][0..D]) |*v, b| v.* = bf.bf16ToF32(b);
                cat[i * D ..][0..D].* = norm(x, m.raw(if (i == 0) "enorm.weight" else "hnorm.weight"));
            }
            var x: Row = undefined;
            dense(&cat, m.raw("eh_proj.weight"), &x);
            inline for (.{ true, false }) |attn| {
                const input = norm(x, m.raw(if (attn) "input_layernorm.weight" else "post_attention_layernorm.weight"));
                const delta = try m.branch(input, attn, false);
                for (&x, delta) |*v, d| v.* = round(v.* + d);
            }
            return norm(x, m.raw("shared_head.norm.weight"));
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

const Fault = enum { none, missing, late, swapped, narrow_dsa };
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
        live: ?Live = null,
        head_only: bool = false,
        reverse_rows: bool = false,
        expert_sum: usize = 7,
        contexts: [2]fiber.Context = undefined,
        pending: ?abi.Array = null,
        pending_gather: bool = false,
        index_gathers: usize = 0,
        index_halves: [2]c_int = @splat(0),
        token_sum: mlx.mlx_array = .{},
        token_done: bool = false,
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

        fn runRank(p: *Self, rank: usize, scores: []Scores) !void {
            if (Rank == Metal) if (p.live) |*l| {
                if (l.mode != .plain) return l.forward(&p.ranks[rank], rank, p.tokens, scores);
            };
            if (!p.head_only) return p.ranks[rank].run(p.tokens, scores);
            scores[0] = @splat(0);
            scores[0][0..D].* = try p.ranks[rank].draft(p.tokens[0]);
        }

        fn worker() callconv(.c) noreturn {
            const p = current;
            p.other = p.runRank(1, p.other_logits);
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
            const reused = if (Rank == Metal and p.live != null and p.live.?.mode == .round and p.options.draft_ahead) blk: {
                const state = &live_host.of(p.ranks[0].model).pair_state;
                const pos = p.ranks[0].slot.off;
                break :blk state.ahead.ctx != null and pos <= state.ahead_through and state.picks[pos - state.base - 1] == tokens[0];
            } else false;
            p.tokens = tokens;
            p.done = false;
            p.token_done = false;
            p.calls = 0;
            p.index_gathers = 0;
            const end = @intFromPtr(p.stack.ptr) + p.stack.len;
            p.contexts[1] = switch (@import("builtin").cpu.arch) {
                .aarch64 => .{ .sp = end, .fp = 0, .pc = @intFromPtr(&worker) },
                .x86_64 => .{ .rsp = end - 8, .rbp = 0, .rip = @intFromPtr(&worker) },
                else => return error.SkipZigTest,
            };
            const first = p.runRank(0, scores);
            if (!p.done) p.swap();
            try first;
            try t.expect(p.done);
            try p.other;
            if (p.live) |l| {
                var expected: usize = switch (l.mode) {
                    .plain => p.sumCalls() + p.index_gathers + @as(usize, @intFromBool(scores.len > 0)),
                    .verify => 9,
                    .round => if (l.copy.len > 0) 10 else 10 + 3 * @as(usize, l.result[0].rows - 1),
                };
                const split = !p.options.expert_rows and p.options.overlap and (if (l.mode == .verify) tokens.len >= 8 else l.copy.len >= 7);
                if (l.mode == .round and p.options.draft_ahead and l.result[0].rows > 1) {
                    if (!reused or l.copy.len > 0) expected += 3;
                    if (split) expected += 1;
                }
                try t.expectEqual(expected + @as(usize, @intFromBool(split)), p.calls);
                if (l.mode == .round) try t.expectEqualDeep(l.result[0], l.result[1]);
                for (scores, 0..) |*row, i| try expectWords(row, &p.other_logits[i]);
                return;
            }
            if (Rank == Metal) try t.expectEqual(p.ranks[0].ids.ctx != null, p.token_done);
            for (scores, 0..) |*row, i| try t.expectEqualSlices(f32, row, &p.other_logits[i]);
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(scores), std.mem.sliceAsBytes(p.other_logits));
            const extra: usize = if (p.options.mtp_probe and tokens.len > 1) 10 else 0;
            try t.expectEqual(p.sumCalls() + p.index_gathers + extra + @intFromBool(!p.head_only and scores.len > 0), p.calls);
        }

        fn trimmed(p: *Self) bool {
            return Rank == Metal and p.ranks[0].dsa_layer == 2 and p.options.last_rows and p.options.mtp_depth == 0 and !p.options.mtp_probe and
                p.options.pipelined(p.tokens.len) and !p.ranks[0].want_hidden and p.other_logits.len < p.tokens.len;
        }

        fn sumCalls(p: *Self) usize {
            if (p.head_only) return 2;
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
            if (Rank == Metal and p.ranks[0].ids.ctx != null and !p.token_done) {
                const id: mlx.mlx_array = .{ .ctx = x.ctx };
                if (concat or p.calls != 0 or mlx.mlx_array_dtype(id) != .int32 or
                    !std.mem.eql(c_int, mlx.getShape(id), &.{ 1, 1 })) return error.BadOrder;
                if (p.rank == 0) {
                    if (mlx.arrayIsAvailable(id)) return error.EarlyReadback;
                    p.pending = x;
                    p.swap();
                    if (!p.token_done) return error.BadOrder;
                    out.* = .{ .ctx = p.token_sum.ctx };
                    p.token_sum = .{};
                } else {
                    const cs = mlx.mlx_default_cpu_stream_new();
                    defer _ = mlx.mlx_stream_free(cs);
                    var sum_id = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_add(&sum_id, .{ .ctx = p.pending.?.ctx }, id, cs));
                    try mlx.check(mlx.mlx_array_set(&p.token_sum, sum_id));
                    out.* = .{ .ctx = sum_id.ctx };
                    p.pending = null;
                    p.token_done = true;
                    p.swap();
                }
                return;
            }
            if (Rank == Metal) if (p.live) |*l| {
                if (p.rank == 0) {
                    p.pending = x;
                    p.pending_gather = concat;
                    p.swap();
                    if (p.done or p.pending != null) return error.BadOrder;
                    out.ctx = l.joined.ctx;
                } else {
                    if (p.pending_gather != concat) return error.BadOrder;
                    const left: mlx.mlx_array = .{ .ctx = (p.pending orelse return error.BadOrder).ctx };
                    const right: mlx.mlx_array = .{ .ctx = x.ctx };
                    try t.expectEqualSlices(c_int, mlx.getShape(left), mlx.getShape(right));
                    try t.expectEqual(mlx.mlx_array_dtype(left), mlx.mlx_array_dtype(right));
                    const stream = mlx.mlx_default_cpu_stream_new();
                    defer _ = mlx.mlx_stream_free(stream);
                    var g = @import("../../mlx/ops.zig").Graph.init(t.allocator, stream);
                    defer g.deinit();
                    const expert = !concat and l.mode == .verify and p.calls >= 7;
                    if (expert) {
                        const split_at = if (!p.options.expert_rows and p.options.overlap and p.tokens.len >= 8) p.tokens.len / 2 else p.tokens.len;
                        const rows = if (p.calls == 7) split_at else p.tokens.len - split_at;
                        try t.expectEqual(rows * 3 * D, mlx.mlx_array_size(left));
                        try t.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(left));
                    }
                    const y = if (concat) try g.concat(&.{ left, right }, 0) else if (expert and l.narrow)
                        try g.astype(try g.add(try g.astype(left, .bfloat16), try g.astype(right, .bfloat16)), .float32)
                    else
                        try g.add(left, right);
                    l.joined = g.escape(y);
                    out.ctx = g.escape(y).ctx;
                    p.pending = null;
                    p.calls += 1;
                    p.swap();
                }
                return;
            };
            const ids = Rank == Metal and concat and p.options.index_split and mlx.mlx_array_dtype(.{ .ctx = x.ctx }) == .uint16;
            const i = p.calls - p.index_gathers;
            const sums = p.sumCalls();
            if (p.fail_at == p.calls) return error.PlantedCollective;
            // Four vocabulary gathers interleaved with two sums per depth, then the ordinary output.
            const probing = p.options.mtp_probe and p.tokens.len > 1;
            const final_call = sums + @as(usize, if (probing) 10 else 0);
            const probe = i >= sums and i < final_call;
            if (i > final_call or concat != (ids or i == final_call or (probe and (i - sums) % 3 == 0)) or p.done) return error.BadOrder;
            const split = p.options.split(@intCast(p.tokens.len));
            const profiled = p.options.profile and p.tokens.len > 1;
            const barrier = profiled and !concat and i % 2 == 0;
            const index = if (profiled) i / 2 else i;
            const rows = if (probe) p.tokens.len - (i - sums + 2) / 3 else if (p.trimmed() and index >= 12) 17 else if (split == 0) p.tokens.len else if (index % 2 == 0) split else p.tokens.len - split;
            const len = if (barrier) 1 else D * (if (concat and !probe) p.other_logits.len else if (p.tokens.len == 1 and i == p.expert_sum) 3 else rows);
            const narrow = !barrier and !concat and (p.options.narrow(@intCast(p.tokens.len)) or
                (p.tokens.len == 1 and p.options.kda_sum16 and i % 2 == 0 and i / 2 != (if (Rank == Metal) p.ranks[0].dsa_layer else 3)));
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
                    if (i == 6 and p.fault == .narrow_dsa) p.result[j] = fp.bf(left[j]) + fp.bf(right[j]);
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
    var baseline: [steps]Scores = undefined;
    const stack = try a.alignedAlloc(u8, .@"16", 2 << 20);
    for ([_]Fault{ .none, .missing, .late, .swapped }) |fault| {
        var pair: Pair(Scalar(f32)) = .{ .ranks = undefined, .stack = stack, .fault = fault };
        for (&pair.ranks, parts, 0..) |*m, pack, r| {
            m.* = .{ .pack = pack, .state = try newState(a), .dist = pair.ops(@intCast(r)) };
        }
        var max64: f32 = 0;
        var max32: f32 = 0;
        var changed = false;
        var matched: usize = 0;
        for (0..steps) |i| {
            const got = try pair.step(tokens[i]);
            if (fault == .none) baseline[i] = got else if (fault == .narrow_dsa) {
                changed = changed or diff(got, baseline[i]) > 0;
            }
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
        } else if (fault == .narrow_dsa) {
            try t.expect(changed);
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
            glm.table.release_slot.?(m.model, 0);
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
    ids: mlx.mlx_array = .{},
    prompt_tail: bool = false,

    fn open(m: *Metal, dir: std.Io.Dir, pins: []const @import("rank_pack.zig").Pin, d: abi.DistOps, s: mlx.mlx_stream, probe: bool) !void {
        const model = @import("../../sdk/config/model.zig");
        const Resident = @import("../../sdk/weights/resident.zig").Resident;
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = buf[0..try dir.realPath(t.io, &buf)];
        var cfg = try model.parseConfigLegacy(t.io, t.allocator, path);
        defer cfg.deinit(t.allocator);
        cfg.dist_shard = .{ .rank = d.rank, .size = 2 };
        cfg.mtp_override = probe;
        cfg.glm_submit = DecodeOptions.submitInterval();
        cfg.glm_sum16 = DecodeOptions.read().kda_sum16;
        cfg.glm_mtp_depth = if (probe and @import("../../sdk/bases/kda_hybrid/pair_prefill.zig").Options.probePath() == null)
            @import("../../sdk/bases/kda_hybrid/pair_prefill.zig").Options.liveDepth(true)
        else
            0;
        var res = Resident.adopt(try model.loadGlmRank(t.io, t.allocator, path, &cfg, false, pins));
        defer res.deinit();
        const src = res.source();
        const json = try dir.readFileAlloc(t.io, "config.json", t.allocator, .limited(4096));
        defer t.allocator.free(json);
        const mem: @import("../../sdk/root.zig").fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = json }} };
        const pd = mem.packDir();
        try t.expect(glm.config.parseJson(json, true, &m.parsed).isOk());
        errdefer glm.table.free_parsed(&m.parsed);
        try m.slot.init(4);
        errdefer m.slot.deinit();
        var v: abi.Verdict = .{};
        var settings: [256]u8 = undefined;
        var ctx: abi.LoadCtx = .{ .settings_json = .of(@import("../../engines/mlx/plugin/driver.zig").loadSettings(&settings, &cfg)), .model_dir = .of(path), .dir = &pd, .parsed = &m.parsed, .stream = .{ .ctx = s.ctx }, .weights = &src, .tp_size = 2, .tp_rank = d.rank, .dist = &d };
        m.model = glm.table.load(&ctx, &v) orelse return error.GlmPairLoad;
        const env = @import("../../env.zig");
        const loaded: *const @import("../../sdk/bases/kda_hybrid/trunk.zig").Model = @ptrCast(@alignCast(m.model));
        if (loaded.pair_options.tiled) {
            const wrong = env.override(.GLM5_TP_TILED, "0");
            defer wrong.restore();
            try t.expect(glm.table.load(&ctx, &v) == null);
            try t.expectEqualStrings("InvalidFp8Layout", v.why.slice());
        }
        const bound_model = @import("../../sdk/bases/kda_hybrid/host.zig").of(m.model);
        try t.expectEqual(probe, bound_model.mtp_ready);
        try t.expectEqual(probe, bound_model.mtp != null);
        try t.expectEqual(probe and cfg.glm_mtp_depth == 0, bound_model.pair_options.mtp_probe);
        try t.expectEqual(cfg.glm_mtp_depth, bound_model.pair_options.mtp_depth);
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

    fn draft(m: *Metal, token: u32) !Row {
        const host = @import("../../sdk/bases/kda_hybrid/host.zig");
        const model = host.of(m.model);
        var g = @import("../../mlx/ops.zig").Graph.init(t.allocator, model.s);
        defer g.deinit();
        const hidden = try g.adopt(try model.embedding(try g.adopt(try host.hostIds(&.{17}))));
        const ids = try g.adopt(try host.hostIds(&.{token}));
        const y = try g.adopt(try @import("head.zig").block(model, &model.mtp.?, null, ids, hidden));
        var row: Row = undefined;
        try read(.{ .ctx = y.ctx }, true, &row);
        return row;
    }

    fn run(m: *Metal, tokens: []const u32, scores: []Scores) !void {
        if (m.hidden.ctx != null) _ = mlx.mlx_array_free(m.hidden);
        m.hidden = .{};
        const h = [_]abi.Handle{m.slot.adapter.handle()};
        const pos = [_]u32{@intCast(m.slot.off)};
        var out: abi.ForwardOut = .{};
        const v = glm.table.forward(m.model, &.{
            .mode = if (tokens.len == 1 and !m.prompt_tail) .decode else .prefill,
            .rows = @intCast(tokens.len),
            .tokens = if (m.ids.ctx == null) .of(tokens) else .{},
            .ids = .{ .ctx = m.ids.ctx },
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
        try m.open(tmp.dir, &pins, pair.ops(@intCast(r)), s, false);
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

    try checkDecode(&pair, a, s);
    try resetPair(&pair);
    pair.fault = .narrow_dsa;
    var changed = false;
    for (decode, tokens[0..steps]) |ref, token| {
        const got = try pair.step(token);
        changed = changed or diff(ref, got) > 0;
    }
    try t.expect(changed);
    pair.fault = .none;
    try checkQueue(&pair, a, s);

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
    if (@import("../../mlx/device.zig").naxAvailable()) {
        for (&pair.ranks) |*rank| {
            const m: *@import("../../sdk/bases/kda_hybrid/trunk.zig").Model = @ptrCast(@alignCast(rank.model));
            for (m.layers) |*layer| if (layer.mixer == .kda) {
                try t.expect(layer.mixer.kda.prompt == null);
                try @import("kda_int8.zig").bind(m, &layer.mixer.kda);
            };
        }
        // The extra copy leaves short prompts and decode byte-identical.
        for ([_]usize{ 1, 16, 35 }) |n| {
            pair.options = .{ .overlap = true };
            try resetPair(&pair);
            const ref = try pair.last(prompt[0..n]);
            const ref_next = try pair.step(17);
            pair.options.lossy = .{ .int8 = true, .one_p = true };
            try resetPair(&pair);
            const got = try pair.last(prompt[0..n]);
            const after = try pair.step(17);
            if (n <= 16) {
                try t.expectEqualSlices(u8, std.mem.asBytes(&ref), std.mem.asBytes(&got));
                try t.expectEqualSlices(u8, std.mem.asBytes(&ref_next), std.mem.asBytes(&after));
            } else {
                _ = try greedy(got);
                _ = try greedy(after);
                try t.expect(diff(ref, got) > 0 and diff(ref, got) <= 0.125 and diff(ref_next, after) <= 0.125);
            }
        }
    }
}

const Trace = @import("pair.zig").Trace;

test "glm5_next pair: reject a displaced submit and swapped same-size sums" {
    var a: Trace = .{};
    var b: Trace = .{};
    for (0..4) |li| {
        for ([_]*Trace{ &a, &b }) |trace| {
            trace.add(li, .attention);
            trace.add(li, .ffn);
        }
        if (li % 2 == 0) a.add(li, .submit);
        if (li % 2 == 1) b.add(li, .submit);
    }
    try t.expect(!a.eql(&b));
    std.mem.swap(Trace.Event, &b.events[0], &b.events[1]);
    try t.expect(!a.eql(&b));
    b = a;
    std.mem.swap(Trace.Event, &b.events[0], &b.events[1]);
    try t.expect(!a.eql(&b));
}

fn swapExperts(pair: *Pair(Metal)) void {
    for (&pair.ranks) |*rank| {
        const m: *@import("../../sdk/bases/kda_hybrid/trunk.zig").Model = @ptrCast(@alignCast(rank.model));
        std.mem.swap(@TypeOf(m.layers[1].mlp), &m.layers[1].mlp, &m.layers[3].mlp);
    }
}

fn checkDecode(pair: *Pair(Metal), a: std.mem.Allocator, s: mlx.mlx_stream) !void {
    // Put the fixture's expert before a KDA layer on both ranks.
    pair.expert_sum = 3;
    defer pair.expert_sum = 7;
    swapExperts(pair);
    defer swapExperts(pair);
    var logits: [20]Scores = undefined;
    var caches: [17][2]Metal.Cache = undefined;
    var traces: [2]Trace = undefined;
    Trace.record = &traces;
    defer Trace.record = null;
    defer pair.options = .{};
    const Opts = @TypeOf(pair.options);
    const submits = [_]u8{ 0, 1, 4 };
    const combinations = 8 * submits.len;
    const extra = [_]Opts{
        .{ .kda_tail = true },
        .{ .kda_tail = true, .kda_sum16 = true, .submit = 1, .prefetch_mb = 24, .decode = .{ .router1 = true, .route1 = true, .combine1 = true } },
        .{ .kda_sum16 = true },
        .{ .kda_sum16 = true, .submit = 1, .prefetch_mb = 24, .decode = .{ .router1 = true, .route1 = true, .combine1 = true } },
        .{ .submit = 1 },
        .{ .submit = 2 },
        .{ .submit = 4 },
        .{ .submit = 8 },
        .{ .prefetch_mb = 24 },
    };
    for (0..combinations + extra.len) |run| {
        const opts: Opts = if (run >= combinations) extra[run - combinations] else .{
            .submit = submits[run / 8],
            .prefetch_mb = if (run >= 8) 24 else 0,
            .decode = .{ .router1 = run & 1 != 0, .route1 = run & 2 != 0, .combine1 = run & 4 != 0 },
        };
        pair.options = opts;
        const n = opts.submit;
        try resetPair(pair);
        var got: [20]Scores = undefined;
        for (0..17) |i| {
            traces = @splat(.{});
            if (i == 0) {
                try pair.run(&.{ 17, 139, 236, 227 }, got[0..4]);
            } else got[i + 3] = try pair.step(try greedy(got[i + 2]));
            var expected: Trace = .{};
            for (0..4) |li| {
                if (opts.kda_tail and i > 0 and li < 3) expected.add(li, .kda_tail);
                expected.add(li, .attention);
                const expert = i > 0 and li == 1;
                if (expert and opts.decode.router1) expected.add(li, .router1);
                if (expert and opts.decode.route1) expected.add(li, .route1);
                expected.add(li, .ffn);
                if (expert and opts.prefetch_mb != 0) expected.add(li, .prefetch);
                if (expert and opts.decode.combine1) expected.add(li, .combine1);
                if (n != 0 and li % n == 0) expected.add(li, .submit);
            }
            for (&traces) |*trace| try t.expect(expected.eql(trace));
            for (&pair.ranks, &caches[i]) |*rank, *ref| {
                const state = try rank.cache(a, s);
                if (run == 0) ref.* = state else for (state, ref.*) |x, y| {
                    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(y), std.mem.sliceAsBytes(x));
                }
            }
        }
        if (run == 0) logits = got else try t.expectEqualSlices(u8, std.mem.asBytes(&logits), std.mem.asBytes(&got));
    }
}

fn queuedStep(pair: *Pair(Metal), token: mlx.mlx_array, worker: u32) !Scores {
    var traces: [2]Trace = @splat(.{});
    Trace.record = &traces;
    defer Trace.record = null;
    pair.ranks[0].ids = token;
    pair.ranks[1].ids = try @import("../../sdk/bases/kda_hybrid/host.zig").hostIds(&.{worker});
    defer {
        _ = mlx.mlx_array_free(pair.ranks[1].ids);
        for (&pair.ranks) |*r| r.ids = .{};
    }
    const scores = try pair.step(0);
    try t.expect(traces[0].len != 0 and traces[0].eql(&traces[1]));
    if (pair.options.kda_tail) {
        var tails: usize = 0;
        var reads: usize = 0;
        for (traces[0].events[0..traces[0].len]) |event| switch (event.kind) {
            .kda_tail => tails += 1,
            .prefetch => reads += 1,
            else => {},
        };
        try t.expectEqual(3, tails);
        try t.expectEqual(1, reads);
    }
    return scores;
}

fn checkQueue(pair: *Pair(Metal), a: std.mem.Allocator, s: mlx.mlx_stream) !void {
    const Graph = @import("../../mlx/ops.zig").Graph;
    const prompt = [_]u32{ 17, 139, 236, 227 };
    defer pair.options = .{};
    const Opts = @TypeOf(pair.options);
    const Arm = enum { sync, queue, tail };
    for ([_]Opts{
        .{ .submit = 1 },
        .{ .submit = 4 },
        .{ .submit = 1, .prefetch_mb = 24, .decode = .{ .router1 = true, .route1 = true, .combine1 = true } },
    }) |opts| {
        pair.options = opts;
        const stacked = opts.prefetch_mb != 0;
        if (stacked) {
            swapExperts(pair);
            pair.expert_sum = 3;
        }
        defer if (stacked) {
            swapExperts(pair);
            pair.expert_sum = 7;
        };
        for ([_]f32{ 0, 0.8 }) |temp| {
            // Prompt, synchronous first token, then 32 lazy samples.
            var logits: [34]Scores = undefined;
            var ids: [33]i32 = undefined;
            var caches: [34][2]Metal.Cache = undefined;
            for ([_]Arm{ .sync, .queue, .tail }) |arm| {
                if (arm == .tail and !stacked) break;
                const queued = arm != .sync;
                pair.options.kda_tail = arm == .tail;
                try resetPair(pair);
                var got = try pair.last(&prompt);
                for (0..logits.len) |i| {
                    if (i > 0) {
                        var g = Graph.init(t.allocator, s);
                        defer g.deinit();
                        const input = try g.astype(try g.fromSlice(f32, &got, &.{ 1, 1, got.len }), .bfloat16);
                        const draw = try g.adopt(@import("../../engines/mlx/sampling/lazy.zig").sampleTokenLazy(input, .{
                            .seed = 523,
                            .draw = i - 1,
                            .temperature = temp,
                        }, s));
                        const id = try g.astype(try g.reshape(draw, &.{ 1, 1 }), .int32);
                        if (queued and i > 1) got = try queuedStep(pair, id, 0);
                        var token: i32 = undefined;
                        try mlx.check(mlx.mlx_array_eval(id));
                        try mlx.check(mlx.mlx_array_item_int32(&token, id));
                        if (!queued or i == 1) got = try pair.step(@intCast(token));
                        if (!queued) ids[i - 1] = token else try t.expectEqual(ids[i - 1], token);
                    }
                    if (!queued) logits[i] = got else try t.expectEqualSlices(u8, std.mem.asBytes(&logits[i]), std.mem.asBytes(&got));
                    for (&pair.ranks, &caches[i]) |*rank, *ref| {
                        const state = try rank.cache(a, s);
                        if (!queued) ref.* = state else for (state, ref.*) |x, y| {
                            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(y), std.mem.sliceAsBytes(x));
                        }
                    }
                }
            }
            // Stop after each short prefix plus one lookahead, then replay on fresh cache slots.
            for (0..6) |stop| {
                try resetPair(pair);
                _ = try pair.last(&prompt);
                for (ids[0 .. stop + 2], 0..) |token, i| {
                    var g = Graph.init(t.allocator, s);
                    defer g.deinit();
                    const id = try g.astype(try g.fromSlice(u32, &.{@intCast(token)}, &.{ 1, 1 }), .int32);
                    const got = if (i == 0) try pair.step(@intCast(token)) else try queuedStep(pair, id, 0);
                    try t.expectEqualSlices(u8, std.mem.asBytes(&logits[i + 1]), std.mem.asBytes(&got));
                }
            }
            try resetPair(pair);
            _ = try pair.last(&prompt);
            const first = try pair.step(@intCast(ids[0]));
            try t.expectEqualSlices(u8, std.mem.asBytes(&logits[1]), std.mem.asBytes(&first));
            var g = Graph.init(t.allocator, s);
            defer g.deinit();
            const id = try g.astype(try g.fromSlice(u32, &.{17}, &.{ 1, 1 }), .int32);
            const corrupt = try queuedStep(pair, id, 1);
            try resetPair(pair);
            _ = try pair.last(&prompt);
            _ = try pair.step(@intCast(ids[0]));
            const clean = try pair.step(17);
            try t.expect(diff(clean, corrupt) > 0);
        }
    }
}

fn checkDraft(pair: anytype, whole: Pack, a: std.mem.Allocator) !void {
    var oracle: Scalar(f64) = .{ .pack = whole, .state = try newState(a) };
    const want = try oracle.draft(139);
    pair.head_only = true;
    defer pair.head_only = false;
    pair.expert_sum = 1;
    defer pair.expert_sum = 7;
    const got = try pair.step(139);
    var worst: f32 = 0;
    for (want, got[0..D]) |v, w| worst = @max(worst, @abs(v - w));
    std.debug.print("pair head max64={d:.6}\n", .{worst});
    try t.expect(worst <= bound);
}

test "glm5_next pair: both halves of layer 45 against the uncut F64 head" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var whole: Pack = undefined;
    var pair: Pair(Scalar(f32)) = .{ .ranks = undefined, .stack = try a.alignedAlloc(u8, .@"16", 2 << 20), .fault = .none };
    for (&pair.ranks, 0..) |*m, r| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const pins = try fixture.numericHead(tmp.dir);
        if (r == 0) whole = try Pack.read(a, tmp.dir);
        try fixture.split(tmp.dir, .{ .rank = @intCast(r), .size = 2 }, &pins);
        m.* = .{ .pack = try Pack.read(a, tmp.dir), .state = try newState(a), .dist = pair.ops(@intCast(r)) };
    }
    try checkDraft(&pair, whole, a);
}

test "glm5_next pair: Metal probe leaves trunk logits and both caches intact and writes one frame" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const tile = @import("../../env.zig").override(.GLM5_TP_TILED, "0");
    defer tile.restore();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var path: [std.fs.max_path_bytes]u8 = undefined;
    const diag = try std.fmt.allocPrintSentinel(a, "glm5-mtp-probe={s}/ids.bin", .{path[0..try tmp.dir.realPath(t.io, &path)]}, 0);
    var tokens: [35]u32 = undefined;
    for (&tokens, 0..) |*v, i| v.* = @intCast(i + 1);
    var baseline: [tokens.len]Scores = undefined;
    var caches: [2]Metal.Cache = undefined;
    for ([_]bool{ false, true }) |probe| {
        const mark = @import("../../env.zig").override(.MLX_SERVE_DIAG, if (probe) diag else null);
        defer mark.restore();
        var pair: Pair(Metal) = .{ .ranks = .{ .{}, .{} }, .stack = try a.alignedAlloc(u8, .@"16", 4 << 20), .fault = .none };
        var whole: Pack = undefined;
        var loaded: usize = 0;
        defer for (pair.ranks[0..loaded]) |*m| m.close();
        for (&pair.ranks, 0..) |*m, r| {
            var dir = t.tmpDir(.{});
            defer dir.cleanup();
            const pins = try fixture.numericHead(dir.dir);
            if (r == 0) whole = try Pack.read(a, dir.dir);
            try fixture.split(dir.dir, .{ .rank = @intCast(r), .size = 2 }, &pins);
            try m.open(dir.dir, &pins, pair.ops(@intCast(r)), s, probe);
            loaded += 1;
        }
        if (probe) try checkDraft(&pair, whole, a);
        pair.options = .{ .bf16 = true, .overlap = true, .mtp_probe = probe };
        var scores: [tokens.len]Scores = undefined;
        try pair.run(&tokens, &scores);
        for (&pair.ranks, &caches) |*m, *ref| {
            const state = try m.cache(a, s);
            if (!probe) ref.* = state else for (state, ref.*) |x, y| try t.expectEqualSlices(u8, std.mem.sliceAsBytes(y), std.mem.sliceAsBytes(x));
        }
        if (!probe) {
            baseline = scores;
            try t.expectError(error.FileNotFound, tmp.dir.access(t.io, "ids.bin", .{}));
            continue;
        }
        try t.expectEqualSlices(u8, std.mem.asBytes(&baseline), std.mem.asBytes(&scores));
        const raw = try tmp.dir.readFileAlloc(t.io, "ids.bin", a, .limited(4096));
        const words = std.mem.bytesAsSlice(u32, raw);
        try t.expectEqual(4 + tokens.len * 6, words.len);
        try t.expectEqual([_]u32{ tokens.len, 0, 1, 2 }, words[0..4].*);
        for (scores, 0..) |row, i| {
            try t.expectEqual(try greedy(row), words[4 + i * 4]);
            for (1..4) |d| {
                const id = words[4 + i * 4 + d];
                try t.expect(if (i + d < tokens.len) id < 256 else id == std.math.maxInt(u32));
            }
            const picks = words[4 + tokens.len * 4 + i * 2 ..][0..2];
            try t.expect(picks[0] < 3 and picks[1] < 3 and picks[0] != picks[1]);
        }
    }
}

const live_host = @import("../../sdk/bases/kda_hybrid/host.zig");
const live_ops = @import("../../engines/mlx/kv/cache_ops.zig");
const Live = struct {
    mode: enum { plain, verify, round } = .plain,
    depth: u32 = 0,
    copy: []const u32 = &.{},
    wrong_id: bool = false,
    narrow: bool = false,
    result: [2]abi.Round = @splat(.{}),
    joined: mlx.mlx_array = .{},

    fn forward(l: *Live, rank: *Metal, index: usize, tokens: []const u32, scores: []Scores) !void {
        const model = live_host.of(rank.model);
        const h = [_]abi.Handle{rank.slot.adapter.handle()};
        const pos = [_]u32{@intCast(rank.slot.off)};
        if (l.mode == .round) {
            var out: abi.ForwardOut = .{};
            const nd = glm.table.spec.?.native_drafter.?;
            try t.expect(nd.active.?(rank.model));
            var changed: [15]u32 = undefined;
            const copy = if (index == 1 and l.wrong_id) blk: {
                @memcpy(changed[0..l.copy.len], l.copy);
                changed[l.copy.len - 1] ^= 1;
                break :blk changed[0..l.copy.len];
            } else l.copy;
            const depth: u32 = if (copy.len != 0) @intCast(copy.len) else l.depth;
            const v = nd.step(rank.model, &.{
                .mode = .verify,
                .tokens = .of(tokens),
                .draft_ids = .of(copy),
                .rows = depth + 1,
                .accept_cap = depth,
                .positions = .of(&pos),
                .caches = .of(&h),
                .cache_ops = &live_ops.ops,
            }, &out);
            if (!v.isOk()) {
                if (std.mem.eql(u8, v.why.slice(), "GlmPairIdMismatch")) return error.GlmPairIdMismatch;
                if (std.mem.eql(u8, v.why.slice(), "GlmPairHistory")) return error.GlmPairHistory;
                std.debug.print("live round failed: {s}\n", .{v.why.slice()});
                return error.GlmPairRound;
            }
            l.result[index] = out.round;
            return;
        }
        var g = @import("../../mlx/ops.zig").Graph.init(t.allocator, model.s);
        defer g.deinit();
        const sl = @import("../../sdk/bases/kda_hybrid/slots.zig").Slots{ .ops = &live_ops.ops, .caches = &h, .positions = &pos };
        try model.pair_state.settle(sl);
        _, const logits = try @import("mtp_live.zig").verify(&g, model, sl, try g.adopt(try live_host.hostIds(tokens)));
        try Metal.read(.{ .ctx = logits.ctx }, true, std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(scores)));
    }
};

fn expectWords(expected: []const f32, actual: []const f32) !void {
    if (!std.mem.eql(u8, std.mem.sliceAsBytes(expected), std.mem.sliceAsBytes(actual))) return error.GlmVerifyMismatch;
}

fn keepRows(p: *Pair(Metal), n: usize, stream: mlx.mlx_stream) !void {
    for (&p.ranks) |*rank| {
        rank.slot.off += n;
        try rank.slot.kv.truncate(rank.slot.off, stream);
    }
}

fn expectSaved(p: *Pair(Metal), ref: []const [2]Metal.Cache, stream: mlx.mlx_stream) !void {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (&p.ranks, 0..) |*rank, r| {
        const state = &live_host.of(rank.model).pair_state;
        for (ref, 0..) |caches, i| {
            for (state.saved[0..3], 0..) |layer, li| {
                for ([_]mlx.mlx_array{ layer[i].conv_state, layer[i].ssm_state }, 0..) |x, field| {
                    const values = try @import("../../sdk/testing/parity.zig").evalToF32(a, x, mlx.mlx_array_size(x), stream);
                    try expectWords(caches[r][li * 2 + field], values);
                }
            }
        }
        const cache = try rank.cache(a, stream);
        for (cache, ref[ref.len - 1][r]) |got, want| try expectWords(want, got);
    }
}

test "glm5_next pair: live MTP Metal verify rows, rollback, controls and restart" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const tile = @import("../../env.zig").override(.GLM5_TP_TILED, "0");
    defer tile.restore();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var p: Pair(Metal) = .{ .ranks = .{ .{}, .{} }, .stack = try a.alignedAlloc(u8, .@"16", 4 << 20), .fault = .none, .live = .{} };
    const mark = @import("../../env.zig").override(.GLM5_TP_MTP, "2");
    defer mark.restore();
    const q4 = @import("../../env.zig").override(.GLM5_TP_DRAFT4, "1");
    defer q4.restore();
    var loaded: usize = 0;
    defer for (p.ranks[0..loaded]) |*m| m.close();
    for (&p.ranks, 0..) |*m, r| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const pins = try fixture.numericHead(tmp.dir);
        try fixture.split(tmp.dir, .{ .rank = @intCast(r), .size = 2 }, &pins);
        try m.open(tmp.dir, &pins, p.ops(@intCast(r)), s, true);
        loaded += 1;
        const model = live_host.of(m.model);
        try t.expectEqual(4, model.draft_head.bits);
        try t.expectEqual(mlx.mlx_dtype.uint32, mlx.mlx_array_dtype(model.draft_head.w));
        try t.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(model.head.w));
        @constCast(model.c).dsa_index_topk = 2048;
    }
    var prompt: [2040]u32 = undefined;
    for (&prompt, 0..) |*id, i| id.* = @intCast((17 + 53 * i) % 256);
    var ids: [36]u32 = undefined;
    var serial: [ids.len]Scores = undefined;
    var caches: [ids.len][2]Metal.Cache = undefined;
    try serialReference(&p, &prompt, &ids, &serial, &caches, a, s);
    p.options.draft4 = true;
    p.options.draft_ahead = true;
    // A second sweep on fresh state must request only Metal specializations exercised at load.
    const fp8 = @import("../../sdk/quant/fp8_dynamic.zig");
    var variants = fp8.TestVariants.init(t.allocator);
    defer variants.deinit();
    fp8.test_variants = &variants;
    defer fp8.test_variants = null;
    var warmed: usize = 0;
    for (0..2) |pass| {
        try resetPair(&p);
        p.live = .{};
        _ = try p.last(&prompt);
        p.options.overlap = true;
        const dummy: [16]u32 = @splat(0);
        for (@import("../../sdk/bases/kda_hybrid/pair_prefill.zig").Options.warm_rows) |width| {
            p.live = .{ .mode = .round, .depth = width - 1, .copy = if (width > 2) dummy[1..width] else &.{} };
            try p.run(dummy[0..1], &.{});
            const round = p.live.?.result[0];
            try t.expectEqual(width, round.rows);
            try keepRows(&p, round.n, s);
        }
        p.options.overlap = false;
        try t.expect(variants.count() > 0);
        if (pass == 0) warmed = variants.count() else try t.expectEqual(warmed, variants.count());
    }

    var got: [16]Scores = undefined;
    try verifyWindows(&p, &prompt, &ids, &serial, &caches, s);
    try t.expectEqual(warmed, variants.count());
    // The untiled chain must give the same words and request a new specialization.
    try resetPair(&p);
    p.live = .{};
    _ = try p.last(&prompt);
    p.options.fp8_tiles = false;
    p.options.dsa_rows = false;
    p.live.?.mode = .verify;
    try p.run(ids[0..3], got[0..3]);
    for (got[0..3], serial[0..3]) |*x, *y| try expectWords(y, x);
    try expectSaved(&p, caches[0..3], s);
    try t.expect(variants.count() > warmed);
    p.options.fp8_tiles = true;
    p.options.dsa_rows = true;
    fp8.test_variants = null;

    // At eight rows the old split costs one extra collective, with the same logits.
    for ([_]bool{ false, true }) |single| {
        try resetPair(&p);
        p.live = .{};
        _ = try p.last(&prompt);
        p.options.overlap = true;
        p.options.expert_rows = single;
        p.live.?.mode = .verify;
        try p.run(ids[0..8], got[0..8]);
        try t.expectEqual(@as(usize, if (single) 9 else 10), p.calls);
        for (got[0..8], serial[0..8]) |*x, *y| try expectWords(y, x);
        p.options.overlap = false;
    }

    for (1..4) |d| for (0..d + 1) |accepted| {
        try resetPair(&p);
        p.live = .{};
        _ = try p.last(&prompt);
        p.live.?.mode = .verify;
        try p.run(ids[0 .. d + 1], got[0 .. d + 1]);
        try keepRows(&p, 1 + accepted, s);
        p.live.?.mode = .plain;
        for (1 + accepted..17 + accepted) |i| try expectWords(&serial[i], &try p.step(ids[i]));
    };

    // Narrowing the expert sum, keeping a later state and exposing future keys must each break parity.
    for (0..3) |fault| {
        try resetPair(&p);
        p.live = .{};
        _ = try p.last(&prompt);
        // At 2049 tokens, two extra keys make the first query enter sparse selection early.
        const first: usize = if (fault == 2) 9 else 0;
        if (fault == 2) {
            for (ids[0..first]) |id| _ = try p.step(id);
            for (&p.ranks) |*rank| {
                const kv = &rank.slot.kv;
                const e = &kv.entries[3];
                var g = @import("../../mlx/ops.zig").Graph.init(t.allocator, s);
                defer g.deinit();
                _ = try kv.update(3, try g.sliceAxis(e.key_view, 2, 0, 2), try g.sliceAxis(e.value_view, 2, 0, 2), s, 0);
                rank.slot.off += 2;
            }
        }
        p.live = .{ .mode = .verify, .narrow = fault == 0 };
        try p.run(ids[first..][0..3], got[0..3]);
        if (fault == 1) {
            for (&p.ranks) |*rank| for (live_host.of(rank.model).pair_state.saved) |*layer| {
                std.mem.swap(@TypeOf(layer[0]), &layer[0], &layer[2]);
            };
            try keepRows(&p, 1, s);
            p.live = .{};
            try t.expectError(error.GlmVerifyMismatch, expectWords(&serial[1], &try p.step(ids[1])));
        } else if (fault == 2) {
            try t.expectError(error.GlmVerifyMismatch, expectWords(&serial[first], &got[0]));
        } else {
            const expected = std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(serial[0..3]));
            const narrowed = std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(got[0..3]));
            try t.expectError(error.GlmVerifyMismatch, expectWords(expected, narrowed));
        }
    }

    p.options.draft_ahead = false;
    // Force every retained prefix, including draft IDs a random fixture would reject.
    for (1..4) |keep| {
        try resetPair(&p);
        p.live = .{};
        _ = try p.last(&prompt);
        p.live = .{ .mode = .round, .depth = 2 };
        try p.run(&.{ids[0]}, &.{});
        try keepRows(&p, keep, s);
        try p.run(&.{ids[keep]}, &.{});
        try t.expectEqual(3, p.live.?.result[0].rows);
        for (&p.ranks) |*rank|
            try t.expectEqual(prompt.len + keep + 1, live_host.of(rank.model).pair_state.history.?.seqLen(0));
    }

    // Every possible next header selects the same layer-45 IDs as a fresh draft after rollback.
    var caught_shift = false;
    for ([_]bool{ false, true }) |quant| for (1..4) |keep| {
        var want: [3]i32 = undefined;
        for ([_]bool{ false, true }) |ahead| {
            try resetPair(&p);
            p.live = .{};
            p.options.draft4 = quant;
            p.options.draft_ahead = ahead;
            _ = try p.last(&prompt);
            var proposed = ids[1..3].*;
            if (keep < 3) proposed[keep - 1] ^= 1;
            p.live = .{ .mode = .round, .copy = &proposed };
            try p.run(ids[0..1], &.{});
            try t.expectEqual(keep, p.live.?.result[0].n);
            const state = &live_host.of(p.ranks[0].model).pair_state;
            if (ahead) {
                const worker = live_host.of(p.ranks[1].model).pair_state.ahead;
                try @import("../../mlx/ops.zig").evalMany(&.{ state.ahead, worker });
                const predicted = mlx.mlx_array_data_int32(state.ahead) orelse return error.NoData;
                const other = mlx.mlx_array_data_int32(worker) orelse return error.NoData;
                try t.expectEqualSlices(i32, predicted[0..3], other[0..3]);
                try t.expectEqual(want[1], predicted[keep - 1]);
                if (keep > 1 and want[1] != predicted[keep - 2]) caught_shift = true;
            }
            try keepRows(&p, keep, s);
            p.live = .{ .mode = .round, .depth = 2 };
            try p.run(ids[keep..][0..1], &.{});
            const round = p.live.?.result[0];
            try t.expectEqualSlices(u32, ids[keep..][0..round.n], round.tokens[0..round.n]);
            try t.expectEqual(ids[keep + round.n], round.next_token);
            const actual = mlx.mlx_array_data_int32(state.ids) orelse return error.NoData;
            if (ahead) try t.expectEqualSlices(i32, &want, actual[0..3]) else want = actual[0..3].*;
        }
    };
    try t.expect(caught_shift);

    // A reused first draft must seed the same second and third drafts on consecutive rounds.
    p.options.mtp_depth = 3;
    for ([_]bool{ false, true }) |quant| {
        var want: [8][4]i32 = undefined;
        for ([_]bool{ false, true }) |ahead| {
            try resetPair(&p);
            p.options.draft4 = quant;
            p.options.draft_ahead = ahead;
            p.live = .{};
            _ = try p.last(&prompt);
            p.live = .{ .mode = .round, .depth = 3 };
            var at: usize = 0;
            for (&want) |*ref| {
                try p.run(ids[at..][0..1], &.{});
                const round = p.live.?.result[0];
                try t.expectEqual(4, round.rows);
                try t.expectEqualSlices(u32, ids[at..][0..round.n], round.tokens[0..round.n]);
                const state = &live_host.of(p.ranks[0].model).pair_state;
                const actual = mlx.mlx_array_data_int32(state.ids) orelse return error.NoData;
                if (ahead) try t.expectEqualSlices(i32, ref, actual[0..4]) else ref.* = actual[0..4].*;
                at += round.n;
                try t.expectEqual(ids[at], round.next_token);
                try keepRows(&p, round.n, s);
            }
        }
    }
    p.options.mtp_depth = 2;
    // A changed continuation forces each rollback. The next layer-45 round and sixteen steps must stay greedy.
    for ([_]usize{ 8, 16 }) |width| for (1..width + 1) |keep| {
        try resetPair(&p);
        p.live = .{};
        _ = try p.last(&prompt);
        p.options.overlap = keep % 2 == 0;
        var draft = ids[1..16].*;
        if (keep < width) draft[keep - 1] ^= 1;
        p.live = .{ .mode = .round, .copy = draft[0 .. width - 1] };
        try p.run(&.{ids[0]}, &.{});
        p.options.overlap = false;
        const copy = p.live.?.result[0];
        try t.expectEqual(width, copy.rows);
        try t.expectEqual(keep, copy.n);
        try t.expectEqualSlices(u32, ids[0..keep], copy.tokens[0..copy.n]);
        try t.expectEqual(ids[keep], copy.next_token);
        try keepRows(&p, keep, s);
        p.live = .{ .mode = .round, .depth = 2 };
        try p.run(&.{copy.next_token}, &.{});
        const next = p.live.?.result[0];
        const end = keep + next.n;
        try t.expectEqual(3, next.rows);
        try t.expectEqualSlices(u32, ids[keep..end], next.tokens[0..next.n]);
        try t.expectEqual(ids[end], next.next_token);
        for (&p.ranks) |*rank|
            try t.expectEqual(prompt.len + keep + 3, live_host.of(rank.model).pair_state.history.?.seqLen(0));
        try keepRows(&p, next.n, s);
        p.live = .{};
        for (end..end + 16) |i| try expectWords(&serial[i], &try p.step(ids[i]));
    };

    // The last draft is a learned replacement. Only the worker gets the planted wrong ID.
    var old: u32 = 0;
    while (std.mem.indexOfScalar(u32, ids[1..16], old) != null) old += 1;
    var src = [_]u32{ old, 1, 2 } ++ ids[1..16].*;
    src[src.len - 1] = old;
    const map = @import("../../env.zig").override(.GLM5_TP_COPY_MAP, "1");
    defer map.restore();
    var replacements = @import("../../engines/mlx/spec/dspark.zig").glmCopyMap().?;
    defer replacements.map.deinit(t.allocator);
    replacements.at = 0;
    replacements.afterCopy(&src, 0, ids[15]);
    _ = try replacements.afterDraft(t.allocator, &src, &.{1}, 2);
    var buf: [15]u32 = undefined;
    const mapped = replacements.rewrite(3, src[3..], &buf);
    try t.expectEqualSlices(u32, ids[1..16], mapped);
    for ([_]bool{ true, false }) |bad_id| {
        try resetPair(&p);
        p.live = .{};
        _ = try p.last(&prompt);
        p.live = .{ .mode = .round, .copy = mapped, .wrong_id = bad_id };
        if (bad_id) {
            try t.expectError(error.GlmPairIdMismatch, p.run(&.{ids[0]}, &.{}));
            try t.expectError(error.GlmPairIdMismatch, p.other);
            continue;
        }
        try p.run(&.{ids[0]}, &.{});
        try t.expectEqual(16, p.live.?.result[0].n);
        try t.expectEqualSlices(u32, ids[0..16], p.live.?.result[0].tokens[0..16]);
        try t.expectEqual(ids[16], p.live.?.result[0].next_token);
        try keepRows(&p, 16, s);
        p.live = .{ .mode = .round, .copy = ids[17..32] };
        try p.run(&.{ids[16]}, &.{});
        try t.expectEqual(16, p.live.?.result[0].n);
        try t.expectEqual(ids[32], p.live.?.result[0].next_token);
        try keepRows(&p, 16, s);
        for (&p.ranks) |*rank| {
            const history = &live_host.of(rank.model).pair_state.history.?;
            try t.expectEqual(prompt.len + 32, history.seqLen(0));
            try history.truncate(prompt.len + 14, s);
        }
        p.live = .{ .mode = .round, .depth = 1 };
        try t.expectError(error.GlmPairHistory, p.run(&.{ids[32]}, &.{}));
        try t.expectError(error.GlmPairHistory, p.other);
    }
    p.options.copy_enabled = false;
    p.options.draft_ahead = false;
    p.options.draft4 = false;
    p.options.kda_rows = false;

    // The rank's prompt tail is one row. Cancel with an open verify, restart, and interpose a queued plain step.
    var expected: [12]u32 = undefined;
    p.options.kda_tail = false;
    p.options.mtp_depth = 3;
    for ([_]u32{ 0, 1, 2, 3 }) |depth| {
        try resetPair(&p);
        p.live = .{};
        _ = try p.last(prompt[0..2039]);
        for (&p.ranks) |*rank| rank.prompt_tail = true;
        const start = try greedy(try p.step(prompt[2039]));
        for (&p.ranks) |*rank| {
            rank.prompt_tail = false;
            try t.expectEqual(2039, live_host.of(rank.model).pair_state.history.?.seqLen(0));
        }
        if (depth == 0) {
            expected[0] = start;
            for (1..expected.len) |i| expected[i] = try greedy(try p.step(expected[i - 1]));
            continue;
        }
        try t.expectEqual(expected[0], start);
        p.live = .{ .mode = .round, .depth = depth };
        try p.run(&.{start}, &.{});
        const r = p.live.?.result[0];
        try t.expectEqual(depth + 1, r.rows);
        try t.expectEqualSlices(u32, expected[0..r.n], r.tokens[0..r.n]);
        try t.expectEqual(expected[r.n], r.next_token);
        try keepRows(&p, r.n, s);
        if (depth == 1) continue;
        try p.run(&.{r.next_token}, &.{});
        const second = p.live.?.result[0];
        const end = r.n + second.n;
        try t.expectEqualSlices(u32, expected[r.n..end], second.tokens[0..second.n]);
        try t.expectEqual(expected[end], second.next_token);
        try keepRows(&p, second.n, s);
        p.live = .{};
        const next = try greedy(try p.step(second.next_token));
        var g = @import("../../mlx/ops.zig").Graph.init(t.allocator, s);
        defer g.deinit();
        const lazy = try g.add(try g.adopt(try live_host.hostIds(&.{next})), try g.adopt(try live_host.hostIds(&.{0})));
        try t.expectEqual(expected[end + 1], next);
        const pending = try greedy(try queuedStep(&p, lazy, 0));
        try t.expectEqual(expected[end + 2], pending);
        p.live = .{ .mode = .round, .depth = 2 };
        try p.run(&.{pending}, &.{});
        try t.expectEqual(1, p.live.?.result[0].rows);
        try t.expectEqual(expected[end + 3], p.live.?.result[0].next_token);
    }
}

fn serialReference(p: *Pair(Metal), prompt: []const u32, ids: []u32, serial: []Scores, caches: [][2]Metal.Cache, a: std.mem.Allocator, s: mlx.mlx_stream) !void {
    p.options = .{ .mtp_depth = 2, .bf16 = true, .submit = 1, .kda_tail = true, .kda_sum16 = true, .decode = .{ .router1 = true, .route1 = true, .combine1 = true } };
    ids[0] = try greedy(try p.last(prompt));
    for (0..ids.len) |i| {
        if (i > 0) ids[i] = try greedy(serial[i - 1]);
        serial[i] = try p.step(ids[i]);
        for (&p.ranks, &caches[i]) |*rank, *cache| cache.* = try rank.cache(a, s);
    }

    p.options.fp8_tiles = true;
    p.options.dsa_rows = true;
    p.options.dsa_tail = true;
    p.options.exact_rows = true;
    p.options.copy_enabled = true;
    p.options.kda_rows = true;
    p.options.expert_rows = true;
    p.options.router_rows = true;
}

fn verifyWindows(p: *Pair(Metal), prompt: []const u32, ids: []const u32, serial: []const Scores, caches: []const [2]Metal.Cache, s: mlx.mlx_stream) !void {
    var got: [16]Scores = undefined;
    for (2..17) |width| {
        try resetPair(p);
        p.live = .{};
        _ = try p.last(prompt);
        p.options.overlap = true;
        p.live.?.mode = .verify;
        for (0..21) |i| {
            const forward = @import("table_forward.zig");
            const before = forward.test_window_appends;
            const tails = @import("kda_tail.zig").test_windows;
            const routers = @import("decode_moe.zig").test_windows;
            const joined = @import("joined_rows.zig");
            const attention = joined.test_attention;
            const heads = joined.test_heads;
            const gates = joined.test_narrow;
            try p.run(ids[i..][0..width], got[0..width]);
            const pos = prompt.len + i;
            const dense = pos + width <= 1024 or (pos >= 1024 and pos + width <= 2048);
            try t.expectEqual(@as(usize, if (p.options.join_attn and dense and width <= 15) 2 else 0), joined.test_attention - attention);
            try t.expectEqual(@as(usize, if (p.options.join_proj) 4 else 0), joined.test_heads - heads);
            try t.expectEqual(@as(usize, if (!p.options.join_proj) 0 else if (width <= 8) 6 else 12), joined.test_narrow - gates);
            try t.expectEqual(2, forward.test_window_appends - before);
            try t.expectEqual(6, @import("kda_tail.zig").test_windows - tails);
            try t.expectEqual(2, @import("decode_moe.zig").test_windows - routers);
            for (got[0..width], serial[i..][0..width]) |*x, *y| try expectWords(y, x);
            try expectSaved(p, caches[i..][0..width], s);
            try keepRows(p, 1, s);
        }
        p.options.overlap = false;
    }
}

fn openJoined(p: *Pair(Metal), s: mlx.mlx_stream) !void {
    var loaded: usize = 0;
    errdefer for (p.ranks[0..loaded]) |*m| m.close();
    for (&p.ranks, 0..) |*m, r| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const pins = try fixture.joinedHead(tmp.dir);
        try fixture.split(tmp.dir, .{ .rank = @intCast(r), .size = 2 }, &pins);
        try m.open(tmp.dir, &pins, p.ops(@intCast(r)), s, true);
        loaded += 1;
        @constCast(live_host.of(m.model).c).dsa_index_topk = 2048;
    }
}

test "glm5_next pair: joined live MTP Metal windows at both matmul boundaries" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !@import("../../mlx/device.zig").naxAvailable()) return error.SkipZigTest;
    const tile = @import("../../env.zig").override(.GLM5_TP_TILED, "0");
    defer tile.restore();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const stack = try t.allocator.alignedAlloc(u8, .@"16", 4 << 20);
    defer t.allocator.free(stack);
    var p: Pair(Metal) = .{ .ranks = .{ .{}, .{} }, .stack = stack, .fault = .none, .live = .{} };
    const mark = @import("../../env.zig").override(.GLM5_TP_MTP, "2");
    defer mark.restore();
    try openJoined(&p, s);
    defer for (&p.ranks) |*m| m.close();
    var prompt: [2035]u32 = undefined;
    for (&prompt, 0..) |*id, i| id.* = @intCast((17 + 53 * i) % 256);
    for ([_]usize{ 1010, 2035 }) |start| {
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        try resetPair(&p);
        p.live = .{};
        var ids: [36]u32 = undefined;
        var serial: [ids.len]Scores = undefined;
        var caches: [ids.len][2]Metal.Cache = undefined;
        try serialReference(&p, prompt[0..start], &ids, &serial, &caches, arena.allocator(), s);
        p.options.join_attn = true;
        p.options.join_proj = true;
        try verifyWindows(&p, prompt[0..start], &ids, &serial, &caches, s);
        p.options.dsa_rows = false;
        for ([_]bool{ false, true }) |attn| {
            p.options.join_attn = attn;
            p.options.join_proj = !attn;
            try resetPair(&p);
            p.live = .{};
            _ = try p.last(prompt[0..start]);
            p.live.?.mode = .verify;
            var got: [7]Scores = undefined;
            try p.run(ids[0..got.len], &got);
            for (&got, serial[0..got.len]) |*x, *y| try expectWords(y, x);
            try expectSaved(&p, caches[0..got.len], s);
        }
    }
}

test "glm5_next pair: sparse rows live MTP Metal windows match per-row verification" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !@import("../../mlx/device.zig").naxAvailable()) return error.SkipZigTest;
    const sparse = @import("sparse_rows.zig");
    const flag = @import("../../env.zig").override(.GLM5_TP_SPARSE_ROWS, "1");
    defer flag.restore();
    const tile = @import("../../env.zig").override(.GLM5_TP_TILED, "0");
    defer tile.restore();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const stack = try t.allocator.alignedAlloc(u8, .@"16", 4 << 20);
    defer t.allocator.free(stack);
    var p: Pair(Metal) = .{ .ranks = .{ .{}, .{} }, .stack = stack, .fault = .none, .live = .{} };
    const mark = @import("../../env.zig").override(.GLM5_TP_MTP, "2");
    defer mark.restore();
    try openJoined(&p, s);
    defer for (&p.ranks) |*m| m.close();

    var tokens: [4100 + 16]u32 = undefined;
    for (&tokens, 0..) |*id, i| id.* = @intCast((17 + 53 * i) % 256);
    var expected: [12][16]Scores = undefined;
    var got: [16]Scores = undefined;
    const Window = struct { start: usize, positions: usize = 1, joined: bool = true };
    for ([_]Window{ .{ .start = 2049, .positions = 12 }, .{ .start = 4100 }, .{ .start = 2050, .joined = false } }) |w| {
        for (2..17) |width| {
            for ([_]bool{ false, true }) |on| {
                try resetPair(&p);
                p.options = .{
                    .mtp_depth = 2,
                    .bf16 = true,
                    .dsa_tail = true,
                    .dsa_rows = w.joined,
                    .dsa_top2 = w.joined,
                    .join_attn = w.joined,
                    .join_proj = w.joined,
                    .exact_rows = true,
                    .kda_rows = true,
                    .expert_rows = true,
                    .router_rows = true,
                    .fp8_tiles = true,
                    .sparse_rows = on,
                };
                p.live = .{};
                const before = sparse.test_rows;
                _ = try p.last(tokens[0..w.start]);
                try t.expectEqual(before, sparse.test_rows);
                p.live.?.mode = .verify;
                for (0..w.positions) |i| {
                    const pos = w.start + i;
                    const count = sparse.test_rows;
                    const scores = if (on) got[0..width] else expected[i][0..width];
                    try p.run(tokens[pos..][0..width], scores);
                    const n = (pos + width) -| @max(pos, 2051);
                    try t.expectEqual(if (on) 2 * n else 0, sparse.test_rows - count);
                    if (on) for (expected[i][0..width], scores) |*want, *actual| try expectWords(want, actual);
                    try keepRows(&p, 1, s);
                }
            }
        }
    }

    // Warm without either joined switch or TOP2. The queued head also verifies the whole window.
    var rounds: [16]abi.Round = undefined;
    for ([_]bool{ false, true }) |on| {
        try resetPair(&p);
        p.options = .{ .mtp_depth = 2, .copy_enabled = true, .draft_ahead = true, .sparse_rows = on };
        p.live = .{};
        _ = try p.last(tokens[0..Options.sparse_start]);
        for (Options.warm_rows) |width| {
            const count = sparse.test_rows;
            p.live = .{ .mode = .round, .depth = width - 1, .copy = if (width > 2) tokens[1..width] else &.{} };
            try p.run(tokens[0..1], &.{});
            const round = p.live.?.result[0];
            try t.expectEqual(width, round.rows);
            try t.expectEqual(if (on and width > 1) 4 * width else 0, sparse.test_rows - count);
            if (on) try t.expectEqualDeep(rounds[width - 1], round) else rounds[width - 1] = round;
            try keepRows(&p, round.n, s);
        }
    }
}

const DecodeOptions = @import("../../sdk/bases/kda_hybrid/pair_prefill.zig").Options;
const phase_b = .{
    .{ .GLM5_TP_SUBMIT, "submit", 1 },
    .{ .GLM5_TP_PREFETCH_MB, "prefetch_mb", 24 },
    .{ .GLM5_TP_MTP, "mtp_depth", 3 },
    .{ .GLM5_TP_BF16, "bf16", true },
    .{ .GLM5_TP_OVERLAP, "overlap", true },
    .{ .GLM5_TP_COMBINE, "fuse_combine", true },
    .{ .GLM5_TP_FP8_DIRECT, "direct", true },
    .{ .GLM5_TP_ROUTER1, "router1", true },
    .{ .GLM5_TP_ROUTE1, "route1", true },
    .{ .GLM5_TP_COMBINE1, "combine1", true },
    .{ .GLM5_TP_KDA_SUM16, "kda_sum16", true },
    .{ .GLM5_TP_KDA_TAIL, "kda_tail", true },
    .{ .GLM5_TP_JOIN_ATTN, "join_attn", true },
    .{ .GLM5_TP_JOIN_PROJ, "join_proj", true },
    .{ .GLM5_TP_KDA_ROWS, "kda_rows", true },
    .{ .GLM5_TP_EXPERT_ROWS, "expert_rows", true },
    .{ .GLM5_TP_ROUTER_ROWS, "router_rows", true },
    .{ .GLM5_TP_EXACT_ROWS, "exact_rows", true },
    .{ .GLM5_TP_FP8_TILES, "fp8_tiles", true },
    .{ .GLM5_TP_DSA_ROWS, "dsa_rows", true },
    .{ .GLM5_TP_DSA_TAIL, "dsa_tail", true },
    .{ .GLM5_TP_DSA_TOP2, "dsa_top2", true },
    .{ .GLM5_TP_SPARSE_ROWS, "sparse_rows", true },
    .{ .GLM5_TP_COPY, "copy_enabled", true },
    .{ .GLM5_TP_DRAFT_AHEAD, "draft_ahead", true },
    .{ .GLM5_TP_DRAFT4, "draft4", true },
};

const DecodeCase = struct { control: DecodeOptions, actual: DecodeOptions };

fn decodeCases() [phase_b.len + 1]DecodeCase {
    const env = @import("../../env.zig");
    var cases: [phase_b.len + 1]DecodeCase = undefined;
    var control = measuredSet();
    control.index_split = true;
    control.mtp_depth = 3;
    cases[0] = .{ .control = control, .actual = .read() };
    inline for (phase_b, 1..) |arm, i| {
        const off = env.override(arm[0], "0");
        defer off.restore();
        var expected = control;
        if (@hasField(DecodeOptions.Decode, arm[1])) {
            @field(expected.decode, arm[1]) = false;
        } else @field(expected, arm[1]) = @field(DecodeOptions{}, arm[1]);
        if (!expected.direct) expected.tiled = false;
        cases[i] = .{ .control = expected, .actual = .read() };
    }
    return cases;
}

test "glm5_next pair: decode defaults match phase B and each zero selects the original path" {
    const device = @import("../../mlx/device.zig");
    const saved = device.device_override;
    defer device.device_override = saved;
    for ([_]bool{ true, false }) |nax| {
        device.device_override = .{ .nax = nax, .os = .{ 27, 0 } };
        for (decodeCases()) |case| try t.expectEqualDeep(case.control, case.actual);
    }
}

test "glm5_next pair: decode defaults and each zero match explicit serial Metal logits and greedy tokens" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const stack = try t.allocator.alignedAlloc(u8, .@"16", 4 << 20);
    defer t.allocator.free(stack);
    const cases = decodeCases();
    try checkDecodeCases(stack, s, &cases, cases[0].control.tiled);
    if (cases[0].control.tiled) {
        const direct = @import("../../env.zig").override(.GLM5_TP_FP8_DIRECT, "0");
        defer direct.restore();
        try checkDecodeCases(stack, s, &cases, false);
    }
}

fn checkDecodeCases(stack: []align(16) u8, s: mlx.mlx_stream, cases: []const DecodeCase, tiled: bool) !void {
    var p: Pair(Metal) = .{ .ranks = .{ .{}, .{} }, .stack = stack, .fault = .none };
    try openJoined(&p, s);
    defer for (&p.ranks) |*m| m.close();
    for (p.ranks) |m| {
        const model = live_host.of(m.model);
        try t.expectEqualDeep(Options.read(), model.pair_options);
        try t.expectEqual(4, model.draft_head.bits);
        try t.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(model.head.w));
        @import("rank_weights.zig").report(model, model.dist.?.rank);
    }

    var prompt: [2051]u32 = undefined;
    for (&prompt, 0..) |*id, i| id.* = @intCast((17 + 53 * i) % 256);
    for (cases) |case| {
        if (case.control.tiled != tiled) continue;
        try resetPair(&p);
        p.options = case.control;
        p.live = .{};
        const last = try p.last(&prompt);
        var ids: [9]u32 = undefined;
        var serial: [8]Scores = undefined;
        ids[0] = try greedy(last);
        for (&serial, 0..) |*row, i| {
            row.* = try p.step(ids[i]);
            ids[i + 1] = try greedy(row.*);
        }

        try resetPair(&p);
        p.options = case.actual;
        try expectWords(&last, &try p.last(&prompt));
        if (p.options.mtp_depth == 0) {
            for (&serial, 0..) |*row, i| try expectWords(row, &try p.step(ids[i]));
            continue;
        }
        p.live = .{ .mode = .round, .depth = p.options.mtp_depth };
        try p.run(ids[0..1], &.{});
        const round = p.live.?.result[0];
        try t.expectEqualSlices(u32, ids[0..round.n], round.tokens[0..round.n]);
        try t.expectEqual(ids[round.n], round.next_token);
        try keepRows(&p, round.n, s);
        p.live = .{ .mode = .verify };
        var verified: [8]Scores = undefined;
        try p.run(ids[round.n..8], verified[round.n..]);
        for (serial[round.n..], verified[round.n..]) |*want, *got| try expectWords(want, got);
    }
}

test "glm5_next pair: both ranks warm the selected prompt variants at load and pool reuse preserves every logit" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !@import("../../sdk/quant/fp8_dynamic.zig").directAvailable()) return error.SkipZigTest;
    const env = @import("../../env.zig");
    const no_mtp = env.override(.GLM5_TP_MTP, "0");
    defer no_mtp.restore();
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
            try m.open(tmp.dir, &pins, pair.ops(rank), s, false);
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
            try rank.open(tmp.dir, &pins, pair.ops(@intCast(i)), s, false);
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
    .{ .GLM5_TP_FP8_DIRECT, "direct", 8 | (1 << 16) },
    .{ .GLM5_TP_SPLIT_BANKS, "split_banks", 1 << 16 },
    .{ .GLM5_TP_MHC_FUSE, "mhc_fuse", 0 },
    .{ .GLM5_TP_TILED, "tiled", 1 << 16 },
    .{ .GLM5_TP_NO_DRAIN, "no_drain", 1 << 17 },
    .{ .GLM5_TP_CKPT_ORDER, "checkpoint_order", 1 << 18 },
    .{ .GLM5_TP_INDEX_SPLIT, "index_split", 1 << 30 },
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
        try t.expectEqual(bits, (base.wire() ^ got.wire()) | (base.promptWire() ^ got.promptWire()));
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
    var opts = Options{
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
    inline for (phase_b) |arm| {
        if (@hasField(Options.Decode, arm[1])) {
            @field(opts.decode, arm[1]) = arm[2];
        } else @field(opts, arm[1]) = arm[2];
    }
    opts.direct = direct;
    opts.mtp_depth = 0;
    return opts;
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
    const no_mtp = @import("../../env.zig").override(.GLM5_TP_MTP, "0");
    defer no_mtp.restore();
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
            try m.open(tmp.dir, &pins, p.ops(rank), s, false);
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
