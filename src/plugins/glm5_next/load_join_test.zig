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

const RankSpec = struct {
    path: []const u8,
    rank: u32,
    vision: bool = true,
    mtp: bool = true,

    fn parse(raw: []const u8) !RankSpec {
        if (raw.len < 4 or (raw[0] != '0' and raw[0] != '1') or raw[1] != ':' or raw[2] != '/') return error.ExpectedRankAndAbsolutePath;
        var spec = RankSpec{ .path = raw[2..], .rank = raw[0] - '0' };
        if (std.mem.indexOfScalar(u8, spec.path, ':')) |at| {
            var flags = std.mem.splitScalar(u8, spec.path[at + 1 ..], ',');
            spec.path = spec.path[0..at];
            while (flags.next()) |flag| {
                if (std.mem.eql(u8, flag, "nomtp")) spec.mtp = false else if (std.mem.eql(u8, flag, "novision")) spec.vision = false else return error.ExpectedRankAndAbsolutePath;
            }
        }
        return spec;
    }
};

fn loadRank(spec: RankSpec, pins: ?[]const rank_pack.Pin) !void {
    const path = spec.path;
    const rank = spec.rank;
    const io = testing.io;
    const a = testing.allocator;
    var cfg = try model_cfg.parseConfigLegacy(io, a, path);
    defer cfg.deinit(a);
    try testing.expect(cfg.glm_fp8);
    if (pins != null) try testing.expectError(error.DistTensorPartMismatch, model_cfg.loadModelWeights(io, a, path, &cfg, true));
    cfg.dist_shard = .{ .rank = rank, .size = 2 };
    cfg.mtp_override = spec.mtp;
    const vision = spec.vision and rank == 0;
    const prompt = @import("../../sdk/bases/kda_hybrid/pair_prefill.zig").Options.read();
    const opts: rank_pack.Options = .{ .sh = cfg.dist_shard, .experts = cfg.num_experts, .vision = vision, .mtp = spec.mtp, .route_fuse = prompt.route_fuse, .mhc_one = prompt.mhc_one };
    const dir = try std.Io.Dir.cwd().openDir(io, path, .{});
    defer dir.close(io);
    const cap = @import("../../mlx/pool.zig").Cap.lower(0);
    defer cap.restore();
    try mlx.check(mlx.mlx_clear_cache());
    try mlx.check(mlx.mlx_reset_peak_memory());
    const baseline = try rank_weights.measure(rank, "start", 0);
    const guard = try rank_weights.Guard.init();
    if (pins == null) try guard.require(baseline.available, 0);
    const bill = try rank_pack.read(a, io, dir, opts, pins, null);
    std.debug.print("[glm5-rank] rank={d} vision={} mtp={} resident={d} load_budget={d} bytes\n", .{ rank, vision, spec.mtp, bill.resident(), bill.peak() });
    const json = try dir.readFileAlloc(io, "config.json", a, .limited(16 << 20));
    defer a.free(json);
    var p: abi.Parsed = .{};
    try testing.expect(glm_plugin.config.parseJson(json, true, &p).isOk());
    defer glm_plugin.table.free_parsed(&p);
    const mem: sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = json }} };
    const pd = mem.packDir();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const weights = if (pins) |tiny| try model_cfg.loadGlmRank(io, a, path, &cfg, vision, tiny) else try model_cfg.loadModelWeights(io, a, path, &cfg, vision);
    var res = resident.Resident.adopt(weights);
    var live = true;
    defer if (live) res.deinit();
    try testing.expectEqual(vision, res.weights.get("model.visual.post_layernorm.weight") != null);
    // The engine transfers the tower out of the source map before the trunk binds.
    const tower = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(tower);
    var it = res.weights.map.iterator();
    while (it.next()) |entry| if (std.mem.startsWith(u8, entry.key_ptr.*, "model.visual.")) {
        try mlx.check(mlx.mlx_vector_array_append_value(tower, entry.value_ptr.*));
    };
    res.weights.dropPrefix("model.visual.");
    const src = res.source();
    var why: abi.Verdict = .{};
    const ctx: abi.LoadCtx = .{ .model_dir = .of(path), .dir = &pd, .parsed = &p, .stream = .{ .ctx = s.ctx }, .weights = &src, .tp_size = 2, .tp_rank = rank };
    const mp = glm_plugin.table.load(&ctx, &why) orelse {
        std.debug.print("rank load failed {s}\n", .{why.why.slice()});
        if (std.mem.eql(u8, why.why.slice(), "GlmRankMemoryGuard")) return error.GlmRankMemoryGuard;
        return error.PluginLoad;
    };
    defer glm_plugin.table.unload(mp);
    const m: *trunk.Model = @ptrCast(@alignCast(mp));
    if (pins != null) {
        const k = m.layers[0].mixer.kda;
        const moe_layer = m.layers[3].mlp.moe;
        const layer = "model.language_model.layers.";
        inline for (.{
            .{ "0.self_attn.qkv_proj.weight", k.qkv.w },
            .{ "0.self_attn.conv1d.weight", k.conv_w },
            .{ "0.attn_hc.fn", m.layers[0].attn_hc.?.fn_rows },
            .{ "3.self_attn.indexer.index_kpool_compress_gate", m.layers[3].mixer.dsa.idx_gate_t },
            .{ "3.mlp.gate.weight", m.layers[3].pair_router orelse moe_layer.router.w },
            .{ "3.mlp.experts.down_proj.weight", moe_layer.down.w },
        }) |pair| {
            const original = res.weights.get(layer ++ pair[0]) orelse return error.MissingWeight;
            try testing.expect(try dataOf(original) == try dataOf(pair[1]));
        }
    }
    res.deinit();
    live = false;
    const final = try rank_weights.released(rank);
    const resident_bytes = bill.resident();
    if (final.footprint > resident_bytes + resident_bytes / 100 or final.footprint < resident_bytes - resident_bytes / 100)
        std.debug.print("[glm5-rank] footprint differs by over 1%: footprint={d} resident={d} baseline={d} active_delta={d} bytes\n", .{ final.footprint, resident_bytes, baseline.footprint, final.active -| baseline.active });
    try guard.require(final.available, 0);
    try testing.expect(final.footprint > 0 and final.active > baseline.active and final.peak >= final.active);
    try testing.expectEqual(0, final.cache);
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
        const n = if (i == 2) h else w;
        const k = if (i == 2) w else h;
        const tiled = try @import("../../sdk/quant/fp8_block128_gemv.zig").ExpertTiles.shape(e, n, k);
        try testing.expectEqualSlices(i32, if (prompt.tiled) &tiled else &.{ e, n, k }, fp.shape);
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
    try testing.expectEqual(spec.mtp, m.mtp != null);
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
        try loadRank(.{ .path = path, .rank = @intCast(r), .mtp = mtp }, &pins);
        if (r == 0 and mtp) try loadRank(.{ .path = path, .rank = 0, .vision = false, .mtp = false }, &pins);
    };
}

test "glm5_next rank release load only" {
    const spec = @import("../../env.zig").span(.GLM5_RANK_PACK) orelse return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    try loadRank(try RankSpec.parse(spec), null);
}

test "glm5_next rank load spec: select either omission or both and reject unknown options" {
    const full = try RankSpec.parse("1:/pack");
    try testing.expect(full.mtp and full.vision and full.rank == 1);
    try testing.expect(!(try RankSpec.parse("0:/pack:novision")).vision);
    try testing.expect(!(try RankSpec.parse("0:/pack:nomtp")).mtp);
    const lean = try RankSpec.parse("0:/pack:novision,nomtp");
    try testing.expectEqualStrings("/pack", lean.path);
    try testing.expect(!lean.vision and !lean.mtp);
    for ([_][]const u8{ "2:/pack", "0:pack", "1:/pack:", "1:/pack:mtp", "0:/pack:nope,novision" }) |bad|
        try testing.expectError(error.ExpectedRankAndAbsolutePath, RankSpec.parse(bad));
}

test "glm5_next rank fixture load: refuse a guard above host memory" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const guard = @import("../../env.zig").override(.GLM5_RANK_GUARD_GIB, "4294967295");
    defer guard.restore();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const pins = try rank_fixture.write(tmp.dir, true);
    try rank_fixture.split(tmp.dir, .{ .rank = 0, .size = 2 }, &pins);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    try testing.expectError(error.GlmRankMemoryGuard, loadRank(.{ .path = path, .rank = 0 }, &pins));
}

test {
    _ = @import("pair_test.zig");
    _ = @import("decode_contract.zig");
    _ = @import("kda_tail_contract.zig");
    _ = @import("bf16_rows_contract.zig");
    _ = @import("joined_contract.zig");
    _ = @import("topk_contract.zig");
    _ = @import("lossy_contract.zig");
    _ = @import("index_split.zig");
    _ = @import("table_forward.zig");
}

test "glm5_next rank pack: SET needs only the router BF16 copy unless rotation includes mHC" {
    const env = @import("../../env.zig");
    var cfg = @import("../../engines/mlx/admission/bills_test.zig").glm5TestConfig();
    cfg.glm_fp8 = true;
    cfg.first_k_dense_replace = 3;
    cfg.dsa_q_lora_rank = 1536;
    const Case = struct { set: ?[*:0]const u8 = "1", route: ?[*:0]const u8 = null, arms: [*:0]const u8 = "", router: bool = true, mhc: bool = false };
    for ([_]Case{
        .{ .set = null },
        .{ .set = null, .route = "0", .router = false },
        .{ .set = "0", .router = false },
        .{ .route = "0", .router = false },
        .{},
        .{ .arms = "off,set+select" },
        .{ .arms = "set,mhc", .mhc = true },
        .{ .arms = "all", .mhc = true },
    }) |case| {
        const set = env.override(.GLM5_TP_SET, case.set);
        defer set.restore();
        const route = env.override(.GLM5_TP_ROUTE_FUSE, case.route);
        defer route.restore();
        const rotate = env.override(.GLM5_TP_ROTATE, case.arms);
        defer rotate.restore();
        const opts = @import("../../sdk/bases/kda_hybrid/pair_prefill.zig").Options.read();
        for (0..2) |r| {
            const w = try rank_pack.Widths.init(&cfg, .{ .rank = @intCast(r), .size = 2 });
            const layout = try rank_pack.release(&cfg, w, false);
            try testing.expectEqual(case.router, layout.route_fuse);
            try testing.expectEqual(opts.route_fuse, layout.route_fuse);
            try testing.expectEqual(case.mhc, layout.mhc_one);
            try testing.expectEqual(opts.mhc_one, layout.mhc_one);
        }
    }
}

test "glm5_next pair: SET and KEEP_POOL hold 11 GiB through cleanup and respect explicit limits" {
    const env = @import("../../env.zig");
    const Cap = @import("../../mlx/pool.zig").Cap;
    const system = @import("../../sdk/util/system.zig");
    const initial = Cap.lower(0);
    defer initial.restore();
    const saved = system.memoryOverrides().mlx;
    defer system.memoryOverrides().mlx = saved;
    system.memoryOverrides().mlx = .{ .active = 0, .pool = 2 << 30 };
    const pool = @import("../../engines/mlx/cluster/glm_pool.zig");
    for ([_]?[*:0]const u8{ null, "4294967296", "17179869184", "0" }, [_]usize{ 8, 4, 16, 8 }) |raw, gib| {
        const limit = env.override(.MLX_SERVE_CACHE_LIMIT, raw);
        defer limit.restore();
        const original = Cap.raise(gib << 30);
        defer original.restore();
        const Case = struct { set: ?[*:0]const u8, keep: ?[*:0]const u8, enabled: bool };
        for ([_]Case{
            .{ .set = null, .keep = null, .enabled = true },
            .{ .set = "0", .keep = null, .enabled = false },
            .{ .set = "0", .keep = "1", .enabled = true },
            .{ .set = "1", .keep = "0", .enabled = false },
        }) |case| {
            const set = env.override(.GLM5_TP_SET, case.set);
            defer set.restore();
            const keep = env.override(.GLM5_TP_KEEP_POOL, case.keep);
            defer keep.restore();
            const expected = if (case.enabled and raw == null) 11 else gib;
            {
                const held = rank_weights.pairPoolCap(.read());
                defer held.restore();
                const cleanup = pool.cleanupCap(&.{ .deadline = 1 });
                cleanup.restore();
                try testing.expectEqual(case.enabled, cleanup.moved);
                if (case.enabled) try testing.expectEqual(expected << 30, cleanup.prev);
                const after = Cap.lower(0);
                after.restore();
                try testing.expectEqual(expected << 30, after.prev);
            }
            const restored = Cap.lower(0);
            restored.restore();
            try testing.expectEqual(gib << 30, restored.prev);
        }
    }
}
