//! Teacher-forced DeepSeek-V4.1 tensor verifies in pico-dgx-ds4's DSKL0001 format.
const std = @import("std");

const vocab = 129280;
const positions = 64;
const sessions = 32;
const Writer = std.Io.Writer;

fn header(w: *Writer, n: u32, width: u32) !void {
    try w.writeAll("DSKL0001");
    for ([_]u32{ vocab, n, width, @divExact(positions, width) }) |v| try w.writeInt(u32, v, .little);
}

fn sequence(w: *Writer, ctx: usize, tokens: []const u32) !void {
    var hash: u64 = 14695981039346656037;
    for (tokens) |id| hash = (hash ^ id) *% 1099511628211;
    try w.writeInt(u32, @intCast(ctx), .little);
    try w.writeInt(u32, 0, .little); // Prompt ran with .last, no encoder-only prefix.
    try w.writeInt(u64, hash, .little);
}

fn top(x: []const f32) !usize {
    var best: usize = 0;
    for (x, 0..) |v, i| {
        if (!std.math.isFinite(v)) return error.NonFiniteKl;
        if (v > x[best]) best = i;
    }
    return best;
}

fn row(w: *Writer, x: []const f32, lp: []f16) !void {
    const id = try top(x);
    var sum: f64 = 0;
    for (x) |v| sum += @exp(@as(f64, v) - x[id]);
    const log_z = @log(sum);
    for (x, lp) |v, *p| {
        p.* = @floatCast((@as(f64, v) - x[id]) - log_z);
        if (!std.math.isFinite(p.*)) return error.NonFiniteKl;
    }
    try w.writeInt(u32, @intCast(id), .little);
    try w.writeAll(std.mem.sliceAsBytes(lp));
}

const v41 = @import("deepseek_v41.zig");
const mlx = @import("../../mlx/ffi.zig");
const log = @import("../../sdk/util/log.zig");
const Model = v41.Dsv41Model;
const A = mlx.mlx_array;
const Corpus = [sessions][]u32;
const private: std.Io.Dir.CreateFileOptions = if (@import("builtin").os.tag == .windows)
    .{ .exclusive = true }
else
    .{ .exclusive = true, .permissions = .fromMode(0o600) };

fn context(ids: []const u32) !usize {
    if (ids.len <= positions or ids.len > 2048 + positions) return error.InvalidKlSequence;
    for (ids) |id| if (id >= vocab) return error.InvalidKlSequence;
    return ids.len - positions;
}

fn values(logits: A, rows: usize) ![]const f32 {
    if (mlx.mlx_array_dtype(logits) != .float32 or mlx.mlx_array_size(logits) != rows * vocab) return error.InvalidKlLogits;
    try mlx.check(mlx.mlx_array_eval(logits));
    const n = mlx.mlx_array_ndim(logits);
    const strides = mlx.mlx_array_strides(logits);
    if (n == 0 or strides[n - 1] != 1 or (rows > 1 and (n != 2 or strides[0] != vocab))) return error.InvalidKlLogits;
    return (mlx.mlx_array_data_float32(logits) orelse return error.NoData)[0 .. rows * vocab];
}

/// Exact model only. Freeze the prompt and all 64 inputs once, before running any verify.
fn greedy(m: *Model, io: std.Io, dir: std.Io.Dir, model_dir: []const u8, arena: std.mem.Allocator) !Corpus {
    const prompts = try std.json.parseFromSliceLeaky([sessions][]const u8, arena, try dir.readFileAlloc(io, "prompts.json", arena, .limited(1024 * 1024)), .{});
    var tok = try @import("../../sdk/tokenizer/load.zig").loadTokenizer(io, m.gpa, model_dir);
    defer tok.deinit();
    var corpus: Corpus = undefined;
    for (prompts, &corpus) |text, *ids| {
        const prompt = try tok.encode(arena, text);
        if (prompt.len == 0 or prompt.len > 2048) return error.InvalidKlSequence;
        ids.* = try arena.alloc(u32, prompt.len + positions);
        @memcpy(ids.*[0..prompt.len], prompt);
        try v41.reset(m, m.gpa);
        defer drop(m);
        var input: []const u32 = prompt;
        for (ids.*[prompt.len..]) |*id| {
            const logits = try v41.extend(m, m.gpa, &m.dec_state.?, input, .last);
            defer _ = mlx.mlx_array_free(logits);
            id.* = @intCast(try top(try values(logits, 1)));
            input = id[0..1];
        }
    }
    try dir.writeFile(io, .{ .sub_path = "tokens.json", .data = try std.json.Stringify.valueAlloc(arena, corpus, .{}), .flags = private });
    return corpus;
}

fn drop(m: *Model) void {
    m.dec_state.?.deinit();
    m.dec_state = null;
    v41.tpFree(m, m.state_gen);
}

/// Keep both 16-slot groups in step, so the file is always step, sequence, position.
fn dump(m: *Model, io: std.Io, dir: std.Io.Dir, corpus: *const Corpus, slots: usize, arm: []const u8, sorted: bool) !void {
    const width = @divExact(64, slots);
    var name_buf: [64]u8 = undefined;
    const name = try std.fmt.bufPrint(&name_buf, "{s}-{d}.kl", .{ arm, slots });
    const file = try dir.createFile(io, name, private);
    defer file.close(io);
    errdefer dir.deleteFile(io, name) catch {};
    var buf: [8192]u8 = undefined;
    var writer = file.writer(io, &buf);
    const w = &writer.interface;
    try header(w, sessions, @intCast(width));

    const a = m.gpa;
    const lp = try a.alloc(f16, vocab);
    defer a.free(lp);
    var states: [sessions]v41.State = undefined;
    var ptrs: [sessions]*v41.State = undefined;
    var gens: [sessions]u64 = undefined;
    var made: usize = 0;
    defer for (states[0..made], gens[0..made]) |*st, gen| {
        st.deinit();
        v41.tpFree(m, gen);
    };
    for (corpus, &states, &ptrs, &gens) |ids, *st, *ptr, *gen| {
        const ctx = try context(ids);
        try sequence(w, ctx, ids);
        try v41.reset(m, a);
        errdefer drop(m);
        const logits = try v41.extend(m, a, &m.dec_state.?, ids[0..ctx], .last);
        defer _ = mlx.mlx_array_free(logits);
        _ = try values(logits, 1);
        gen.* = m.state_gen;
        st.* = m.dec_state.?;
        m.dec_state = null;
        ptr.* = st;
        made += 1;
    }

    m.kl_sorted = sorted;
    defer m.kl_sorted = false;
    var chunks: [sessions][]const u32 = undefined;
    const keeps: [sessions]usize = @splat(width);
    for (0..@divExact(positions, width)) |step| {
        for (corpus, &chunks) |ids, *ch| ch.* = ids[ids.len - positions + step * width ..][0..width];
        for (0..@divExact(sessions, slots)) |group| {
            const lo = group * slots;
            const hi = lo + slots;
            const logits = try v41.extendBatchedOutput(m, a, ptrs[lo..hi], gens[lo..hi], chunks[lo..hi], true, null);
            defer _ = mlx.mlx_array_free(logits);
            const x = try values(logits, width * slots);
            try v41.finishVerifyGroup(m, a, ptrs[lo..hi], gens[lo..hi], keeps[lo..hi]);
            for (0..width * slots) |i| try row(w, x[i * vocab ..][0..vocab], lp);
        }
    }
    try w.flush();
    log.info("[dsv41-kl] wrote {s} slots={d} width={d} rows={d}\n", .{ name, slots, width, sessions * positions });
}

pub fn run(m: *Model, io: std.Io, path: []const u8, model_dir: []const u8) !void {
    if (m.tp == null or m.tp.?.rank != 0 or m.dec_state != null or m.vocab != vocab) return error.Dsv41KlUnsupported;
    var dir = try std.Io.Dir.cwd().openDir(io, path, .{});
    defer dir.close(io);
    var arena = std.heap.ArenaAllocator.init(m.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const u = m.lossy_hotset;
    const corpus = if (u == 0) try greedy(m, io, dir, model_dir, a) else try std.json.parseFromSliceLeaky(Corpus, a, try dir.readFileAlloc(io, "tokens.json", a, .limited(1024 * 1024)), .{});
    const limit = if (@hasField(Model, "group_limit")) m.group_limit else v41.region_rows;
    for ([_]usize{ 16, 32 }) |slots| {
        if (slots > limit) continue;
        if (u == 0) {
            try dump(m, io, dir, &corpus, slots, "exact", false);
            try dump(m, io, dir, &corpus, slots, "repeat", false);
            try dump(m, io, dir, &corpus, slots, "sorted", true);
        } else {
            var buf: [16]u8 = undefined;
            try dump(m, io, dir, &corpus, slots, try std.fmt.bufPrint(&buf, "u{d}", .{u}), false);
        }
    }
}

test "dsv41 lossy hotset DSKL0001 encodes ordered tokens, unrounded top ID and finite fp16 log probabilities" {
    const t = std.testing;
    var bytes: [128]u8 align(4) = undefined;
    var w = std.Io.Writer.fixed(&bytes);
    try header(&w, 1, 4);
    try sequence(&w, 1, &.{ 17, 3, 7 });
    var lp: [3]f16 = undefined;
    try row(&w, &.{ 9999, 10000, 10000 }, &lp);
    try t.expectEqualStrings("DSKL0001", bytes[0..8]);
    try t.expectEqualSlices(u32, &.{ 129280, 1, 4, 16, 1, 0 }, @ptrCast(@alignCast(bytes[8..32])));
    try t.expectEqual(@as(u64, 0x5b457618b5afc01e), std.mem.readInt(u64, bytes[32..40], .little));
    try t.expectEqual(@as(u32, 1), std.mem.readInt(u32, bytes[40..44], .little));
    try t.expectEqual(@as(usize, 50), w.buffered().len);
    try t.expectApproxEqAbs(@as(f32, 1), @exp(@as(f32, lp[0])) + 2 * @exp(@as(f32, lp[1])), 0.001);
    try t.expectError(error.NonFiniteKl, row(&w, &.{ 0, std.math.nan(f32), 1 }, &lp));
}
