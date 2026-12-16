//! A load's projection joins free their sources at the join (`sdk/blocks/linear/fused_rows.zig`): a model keeps one copy
//! of its joined rows. Metal: the filter `load join` runs under the GPU lock.

const std = @import("std");
const testing = std.testing;
const mlx = @import("../../mlx/ffi.zig");
const abi = @import("../../abi/plugin.zig");
const model_cfg = @import("../../sdk/config/model.zig");
const sdk = @import("../../sdk/root.zig");
const resident = @import("../../sdk/weights/resident.zig");
const kda_fixture = @import("../../sdk/bases/kda_hybrid/fixture.zig");

/// The buffer behind `x`, evaluated first (a row view evaluates onto its join's buffer, allocating nothing).
fn dataOf(x: mlx.mlx_array) ![*]const u8 {
    try mlx.check(mlx.mlx_array_eval(x));
    return mlx.mlx_array_data_uint8(x) orelse error.NoData;
}

test "load join: a glm5_next load holds one copy of each KDA layer's q|k|v, the rows of its 4-way join" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const glm = @import("plugin.zig");
    const kda_trunk = @import("../../sdk/bases/kda_hybrid/trunk.zig");
    const a = testing.allocator;
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const files = try kda_fixture.glmFiles(arena.allocator(), 7);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    for (files) |f| try tmp.dir.writeFile(io, .{ .sub_path = f.name, .data = f.bytes });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    var cfg = try model_cfg.parseConfigLegacy(io, a, dir);
    defer cfg.deinit(a);
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var res = resident.Resident.adopt(try model_cfg.loadModelWeights(io, a, dir, &cfg, false));
    var res_live = true;
    defer if (res_live) res.deinit();
    const mem: sdk.fixture.MemDir = .{ .files = files };
    const pd = mem.packDir();
    var parsed: abi.Parsed = .{};
    try testing.expect(glm.table.parse(&pd, .of(files[0].bytes), .{}, null, false, &parsed).isOk());
    defer glm.table.free_parsed(&parsed);
    const src = res.source();
    var why: abi.Verdict = .{};
    const m = glm.table.load(&.{ .model_dir = .of(dir), .dir = &pd, .parsed = &parsed, .stream = .{ .ctx = s.ctx }, .weights = &src }, &why) orelse return error.PluginLoad;
    defer glm.table.unload(m);
    res.deinit();
    res_live = false;
    // A KDA layer's q|k|v rows: 3 x (2 heads x 128) over a 256 hidden, packed 8 a word.
    const C = 3 * kda_fixture.glm.HV * kda_fixture.glm.DK;
    const cols = kda_fixture.glm.H / 8;
    const tm: *kda_trunk.Model = @ptrCast(@alignCast(m));
    var copies: usize = 0;
    for (tm.owned.items) |x| {
        if (mlx.mlx_array_dtype(x) != .uint32 or !std.mem.eql(c_int, mlx.getShape(x), &.{ C, cols })) continue;
        const p = try dataOf(x);
        // A view of a join: a wider array of the model's own starts at the same address.
        const viewed = for (tm.owned.items) |y| {
            const sh = mlx.getShape(y);
            if (sh.len == 2 and sh[0] > C and sh[1] == cols and mlx.mlx_array_dtype(y) == .uint32 and try dataOf(y) == p) break true;
        } else false;
        if (!viewed) copies += 1;
    }
    try testing.expectEqual(@as(usize, 0), copies);
}

const rank_fixture = @import("rank_fixture.zig");
const rank_pack = @import("rank_pack.zig");
const rank_weights = @import("rank_weights.zig");
const glm_plugin = @import("plugin.zig");
const trunk = @import("../../sdk/bases/kda_hybrid/trunk.zig");

fn loadRank(path: []const u8, rank: u32, pins: ?[]const rank_pack.Pin, mtp: bool) !void {
    const io = testing.io;
    const a = testing.allocator;
    var cfg = try model_cfg.parseConfigLegacy(io, a, path);
    defer cfg.deinit(a);
    try testing.expect(cfg.glm_fp8);
    if (pins != null) try testing.expectError(error.DistTensorPartMismatch, model_cfg.loadModelWeights(io, a, path, &cfg, true));
    cfg.dist_shard = .{ .rank = rank, .size = 2 };
    cfg.mtp_override = mtp;
    const cfg_path = try std.fs.path.join(a, &.{ path, "config.json" });
    defer a.free(cfg_path);
    const json = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(16 << 20));
    defer a.free(json);
    var p: abi.Parsed = .{};
    try testing.expect(glm_plugin.config.parseJson(json, true, &p).isOk());
    defer glm_plugin.table.free_parsed(&p);
    const mem: sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = json }} };
    const pd = mem.packDir();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    try mlx.check(mlx.mlx_reset_peak_memory());
    const weights = if (pins) |tiny| try model_cfg.loadGlmRank(io, a, path, &cfg, true, tiny) else try model_cfg.loadModelWeights(io, a, path, &cfg, true);
    var res = resident.Resident.adopt(weights);
    var live = true;
    defer if (live) res.deinit();
    try testing.expectEqual(rank == 0, res.weights.get("model.visual.post_layernorm.weight") != null);
    // The engine transfers the tower out of the source map before the trunk binds.
    const tower = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(tower);
    var it = res.weights.map.iterator();
    while (it.next()) |entry| if (std.mem.startsWith(u8, entry.key_ptr.*, "model.visual.")) {
        try mlx.check(mlx.mlx_vector_array_append_value(tower, entry.value_ptr.*));
    };
    const src = res.source();
    var why: abi.Verdict = .{};
    const ctx: abi.LoadCtx = .{ .model_dir = .of(path), .dir = &pd, .parsed = &p, .stream = .{ .ctx = s.ctx }, .weights = &src, .tp_size = 2, .tp_rank = rank };
    const mp = glm_plugin.table.load(&ctx, &why) orelse {
        std.debug.print("rank load failed {s}\n", .{why.why.slice()});
        return error.PluginLoad;
    };
    defer glm_plugin.table.unload(mp);
    res.deinit();
    live = false;
    const m: *trunk.Model = @ptrCast(@alignCast(mp));
    const h: i32 = @intCast(cfg.hidden_size);
    const e: i32 = @intCast(cfg.num_experts);
    const w: i32 = @intCast(cfg.moe_intermediate_size / 2);
    const heads: i32 = @intCast(cfg.num_attention_heads / 2);
    const channels: i32 = heads * 128;
    const kda = m.layers[0].mixer.kda;
    try testing.expectEqualSlices(i32, &.{ h, 3 * channels }, mlx.getShape(kda.qkv.w));
    try testing.expectEqualSlices(i32, &.{ 3 * channels, 4, 1 }, mlx.getShape(kda.conv_w));
    try testing.expectEqualSlices(i32, &.{ @intCast(cfg.vocab_size), h }, mlx.getShape(m.embed.w));
    const dsa = m.layers[3].mixer.dsa;
    try testing.expectEqualSlices(i32, &.{ heads, @intCast(cfg.dsa_kv_lora_rank), @intCast(cfg.dsa_head_dim) }, mlx.getShape(dsa.embed_q.w));
    const moe = m.layers[3].mlp.moe;
    for ([_]mlx.mlx_array{ kda.a_log_h, kda.dt_bias, m.layers[0].attn_hc.?.base, m.layers[0].ffn_hc.?.scale, moe.route.sigmoid_bias.expert_bias }) |f|
        try testing.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(f));
    for ([_]@TypeOf(moe.gate){ moe.gate, moe.up, moe.down }, 0..) |bank, i| {
        const fp = try rank_weights.Fp8.of(bank);
        try testing.expectEqualSlices(i32, if (i == 2) &.{ e, h, w } else &.{ e, w, h }, fp.shape);
    }
    if (pins != null) {
        const bank = try rank_weights.Fp8.of(moe.down);
        const codes = mlx.mlx_array_data_uint8(bank.codes) orelse return error.NoData;
        const grid: [*]const u8 = @ptrCast(mlx.mlx_array_data_float32(bank.grid) orelse return error.NoData);
        for (0..3) |id| {
            var buf: [128]u8 = undefined;
            const key = "model.language_model.layers.3.mlp.experts.{d}.down_proj.weight";
            const size = @as(usize, rank) * 256;
            const tag = std.hash.Wyhash.hash(7, try std.fmt.bufPrint(&buf, key, .{id}));
            try testing.expectEqual(@as(u8, @truncate(tag +% size +% (size / 127))), codes[id * 128 * 256]);
            const scale = std.hash.Wyhash.hash(7, try std.fmt.bufPrint(&buf, key ++ "_scale_inv", .{id}));
            try testing.expectEqual(@as(u8, @truncate(scale +% (rank * 8))), grid[id * 8]);
        }
    }
    _ = try rank_weights.Fp8.of(moe.shared.?.gate);
    _ = try rank_weights.Fp8.of(m.layers[0].mlp.dense.up);
    _ = try rank_weights.Fp8.of(dsa.q_b);
    try testing.expectEqual(mtp, m.mtp != null);
    if (m.mtp) |head| _ = try rank_weights.Fp8.of(head.moe.down);
    try testing.expectEqual(cfg.vocab_size, m.c.vocab_size);
    try testing.expectEqual(@as(i32, @intCast(cfg.vocab_size / 2)), mlx.getShape(m.head.w)[0]);
    try testing.expectEqual(cfg.num_attention_heads, p.shell.num_attention_heads);
    try testing.expectEqual(cfg.num_attention_heads / 2, m.c.num_attention_heads);
    try testing.expectEqual(cfg.dsa_index_heads, m.c.dsa_index_heads);
    rank_weights.report(m, rank);
}

test "glm5_next rank fixture load: both ranks bind the cut banks with and without layer 45" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    for ([_]bool{ true, false }) |mtp| for (0..2) |r| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const pins = try rank_fixture.write(tmp.dir, mtp);
        try rank_fixture.split(tmp.dir, .{ .rank = @intCast(r), .size = 2 }, &pins);
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = buf[0..try tmp.dir.realPath(testing.io, &buf)];
        try loadRank(path, @intCast(r), &pins, mtp);
    };
}

test "glm5_next rank release load only" {
    const spec = @import("../../env.zig").span(.GLM5_RANK_PACK) orelse return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    if (spec.len < 4 or spec[0] < '0' or spec[0] > '1' or spec[1] != ':' or spec[2] != '/') return error.ExpectedRankAndAbsolutePath;
    try loadRank(spec[2..], spec[0] - '0', null, true);
}
