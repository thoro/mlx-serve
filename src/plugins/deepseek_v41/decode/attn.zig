//! k5 `attn` (`~/plans/dsv41-decode-kernels-spec.md`): a decode step's sparse attention over the window and the picked
//! compressed rows, as the split kernel's partials (`dec_attn.metal`, on the tensor units). Whoever merges them is the
//! consumer (`attn_merge`'s math).

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const device = @import("../../../mlx/device.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const kc = @import("../../../sdk/testing/kernel_contract/root.zig");
const kit = @import("../../deepseek_v4/contract_kit.zig");
const contract = @import("../contract.zig");
const dsv41 = @import("../deepseek_v41.zig");
const decode = @import("decode.zig");

const A = mlx.mlx_array;
const Scope = dsv41.Scope;
const none: A = .{ .ctx = null };

pub const SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_attn.metal");
pub const HEADER = kernelSource("kernels/common/mpp_tensor_ops.metal");
pub const INS = [_][*:0]const u8{ "q", "ring", "comp", "topk", "meta", "scal" };
pub const OUTS = [_][*:0]const u8{ "pacc", "pm", "pl" };

const HD = 512;
/// The most keys a split holds, the most splits a (row, head group) has, a threadgroup's threads and its bytes.
const BK = 128;
const MAX_SPLITS = 8;
const TG = 128;
/// Simdgroups a threadgroup: four score the keys; the P V dims are dealt over all of them (4, 8 or 16: 128, 64 or 32
/// dims each). A free axis: a dim's sum over the key blocks does not change.
pub const default_psg = 4;
/// A meter's cut (`dsv41 solo cut ubench`), never served: the launch returns at its start (1), after Q K (2), after
/// the softmax (3) or after P V (4), its outputs unwritten.
pub var meter_cut: c_int = 0;
pub fn psgOk(psg: usize) bool {
    return psg == 4 or psg == 8 or psg == 16;
}
const TG_BYTES = 4 * (BK + 2 * 4 * 16) + 2 * 2 * (BK / 16) * 32 * 8;

pub fn build() !mlx.mlx_fast_metal_kernel {
    return dsv41.buildKernel("dsv41_dec_attn", &INS, &OUTS, SOURCE, HEADER);
}

/// The P V step's eight matrix ops (two a destination) as `SOURCE` writes them.
const pv_ops =
    \\    if (np == 0) {
    \\      pv_op.run(pa, pb, o0);
    \\      pv_op.run(pm_, pb, o0);
    \\    } else if (np == 1) {
    \\      pv_op.run(pa, pb, o1);
    \\      pv_op.run(pm_, pb, o1);
    \\    } else if (np == 2) {
    \\      pv_op.run(pa, pb, o2);
    \\      pv_op.run(pm_, pb, o2);
    \\    } else {
    \\      pv_op.run(pa, pb, o3);
    \\      pv_op.run(pm_, pb, o3);
    \\    }
    \\
;

/// The Q K step's operand fill and the P V step's, one bf16 a load, as `SOURCE` writes them.
const qk_fill =
    \\    for (short j = 0; j < 4; ++j) {
    \\      qa[j] = qr0[kk + j];
    \\      qa[4 + j] = qr1[kk + j];
    \\    }
    \\    for (short tn = 0; tn < 2; ++tn)
    \\      for (short i = 0; i < 2; ++i)
    \\        for (short j = 0; j < 4; ++j) kb[tn * 8 + i * 4 + j] = kr[tn][i][kk + j];
    \\
;
const pv_fill =
    \\      for (short j = 0; j < 4; ++j) {
    \\        pb[tn * 8 + j] = v0[np * 32 + tn * 16 + j];
    \\        pb[tn * 8 + 4 + j] = v1[np * 32 + tn * 16 + j];
    \\      }
    \\
;
/// The same elements into the same slots from four-wide loads (every run starts on a multiple of four elements).
const qk_fill4 =
    \\    {
    \\      const metal::vec<T, 4> q0v = *(const device metal::vec<T, 4>*)(qr0 + kk);
    \\      const metal::vec<T, 4> q1v = *(const device metal::vec<T, 4>*)(qr1 + kk);
    \\      for (short j = 0; j < 4; ++j) {
    \\        qa[j] = q0v[j];
    \\        qa[4 + j] = q1v[j];
    \\      }
    \\    }
    \\    for (short tn = 0; tn < 2; ++tn)
    \\      for (short i = 0; i < 2; ++i) {
    \\        const metal::vec<T, 4> kv = *(const device metal::vec<T, 4>*)(kr[tn][i] + kk);
    \\        for (short j = 0; j < 4; ++j) kb[tn * 8 + i * 4 + j] = kv[j];
    \\      }
    \\
;
const pv_fill4 =
    \\      {
    \\        const metal::vec<T, 4> x0 = *(const device metal::vec<T, 4>*)(v0 + np * 32 + tn * 16);
    \\        const metal::vec<T, 4> x1 = *(const device metal::vec<T, 4>*)(v1 + np * 32 + tn * 16);
    \\        for (short j = 0; j < 4; ++j) {
    \\          pb[tn * 8 + j] = x0[j];
    \\          pb[tn * 8 + 4 + j] = x1[j];
    \\        }
    \\      }
    \\
;

/// A variant text of the kernel, the same statements a word: the P V ops inside a condition that always holds
/// (`live`; a destination's two ops together, or each op alone), the operands filled from four-wide loads (`vec`), or
/// (the bit test's control) the two ops of a destination in the other order.
pub const Guard = struct { name: [:0]const u8, live: ?[]const u8 = null, per_op: bool = false, vec: bool = false, plant: bool = false };
pub const guards = [_]Guard{
    .{ .name = "dsv41_dec_attn_gk", .live = "ks * 16 < tile_keys" },
    .{ .name = "dsv41_dec_attn_gn", .live = "nc >= 0" },
    .{ .name = "dsv41_dec_attn_gno", .live = "nc >= 0", .per_op = true },
    .{ .name = "dsv41_dec_attn_v", .vec = true },
    .{ .name = "dsv41_dec_attn_vgn", .live = "nc >= 0", .vec = true },
    .{ .name = "dsv41_dec_attn_vgno", .live = "nc >= 0", .per_op = true, .vec = true },
    .{ .name = "dsv41_dec_attn_plant", .live = "nc >= 0", .plant = true },
};

/// `SOURCE` with the P V ops inside `g`'s guard: the same statements a destination, in the same order.
pub fn guardedSource(comptime g: Guard) [:0]const u8 {
    comptime {
        var text: []const u8 = "";
        for (0..4) |np| {
            const d = std.fmt.comptimePrint("o{d}", .{np});
            const first = if (g.plant) "pm_" else "pa";
            const second = if (g.plant) "pa" else "pm_";
            text = text ++ (if (np == 0) "    if" else " else if") ++ std.fmt.comptimePrint(" (np == {d}) {{\n", .{np});
            const live = if (g.live) |l| "if (" ++ l ++ ") " else "";
            if (g.per_op) {
                text = text ++ "      " ++ live ++ "pv_op.run(" ++ first ++ ", pb, " ++ d ++ ");\n      " ++ live ++ "pv_op.run(" ++ second ++ ", pb, " ++ d ++ ");\n";
            } else {
                text = text ++ "      " ++ live ++ "{\n        pv_op.run(" ++ first ++ ", pb, " ++ d ++ ");\n        pv_op.run(" ++ second ++ ", pb, " ++ d ++ ");\n      }\n";
            }
            text = text ++ "    }";
        }
        const ops = dsv41.patched(SOURCE, pv_ops, text ++ "\n");
        return if (g.vec) dsv41.patched(dsv41.patched(ops, qk_fill, qk_fill4), pv_fill, pv_fill4) else ops;
    }
}

pub fn buildGuarded(comptime g: Guard) !mlx.mlx_fast_metal_kernel {
    return dsv41.buildKernel(g.name, &INS, &OUTS, comptime guardedSource(g), HEADER);
}

/// The states one `usersPartials` launch holds. Its inputs are the rows, a ring, a compressed table and a pick table
/// a state, `meta` and `scal`: with the three outputs that is 30 of the 31 buffers a Metal function binds.
pub const USERS = 8;

/// `SOURCE` for a batch of states (`Dsv41Model.dec_batch`): `dec_attn_users.metal` in place of its first line gives
/// each query row its own position and its state's ring, compressed rows and picks. The rest is `SOURCE`'s text, so
/// a row's threadgroups run the launch its state would have run alone.
pub const USERS_SOURCE = dsv41.patched(
    dsv41.patched(SOURCE, "const int p0 = meta[0], nc = meta[1], window = meta[2], cap = meta[3];\n", kernelSource("plugins/deepseek_v41/kernels/dec_attn_users.metal")),
    "topk[qi * K + t - nw]",
    "topk[urow_ * K + t - nw]",
);
pub const USERS_INS = [_][*:0]const u8{ "q" } ++ perUser("ring") ++ perUser("comp") ++ perUser("topk") ++ [_][*:0]const u8{ "meta", "scal" };

/// `name0` .. `name7`: one input a state.
fn perUser(comptime name: []const u8) [USERS][*:0]const u8 {
    var out: [USERS][*:0]const u8 = undefined;
    for (&out, 0..) |*o, u| o.* = std.fmt.comptimePrint("{s}{d}", .{ name, u });
    return out;
}

/// `SOURCE` reading a call's own window rows from `kvnew` (wq_b's `kv_row`, `[R, 512]`, the rows the ring write puts
/// at positions p0 ..) and every older key from the ring as it was before that write: the same key words, without
/// waiting for the write.
pub const FRESH_SOURCE = dsv41.patched(
    dsv41.patched(
        dsv41.patched(SOURCE, "constexpr int RING = 1 << 24;\n", "constexpr int RING = 1 << 24;\nconstexpr int FRESH = 1 << 25;\n"),
        "    if (t < nw) s = RING | ((lo + t) % cap);",
        "    if (t < nw) s = lo + t >= p0 ? (FRESH | (lo + t - p0)) : (RING | ((lo + t) % cap));",
    ),
    "  return s >= RING ? ring + size_t(s - RING) * D : comp + size_t(metal::max(s, 0)) * D;",
    "  return s >= FRESH ? kvnew + size_t(s - FRESH) * D : s >= RING ? ring + size_t(s - RING) * D : comp + size_t(metal::max(s, 0)) * D;",
);
pub const FRESH_INS = INS ++ [_][*:0]const u8{"kvnew"};

pub fn buildFresh() !mlx.mlx_fast_metal_kernel {
    return dsv41.buildKernel("dsv41_dec_attn_fresh", &FRESH_INS, &OUTS, FRESH_SOURCE, HEADER);
}

/// A call's window before its rows were written, and those rows (`partialsFresh`).
pub const Fresh = struct { ring: dsv41.Ring, kv: A };

/// `partials` on `FRESH_SOURCE`: `f.ring` is the window before this call's rows were written, `f.kv` those rows
/// `[R, 512]` bf16. Null where `partials` would be, or the rows are not that.
pub fn partialsFresh(sc: *Scope, kern: mlx.mlx_fast_metal_kernel, m: *const dsv41.Dsv41Model, q: A, f: Fresh, comp_rows: A, topk: A, p0: usize, scale: f32) !?Partials {
    const ks = mlx.getShape(f.kv);
    if (ks.len != 2 or ks[0] != mlx.getShape(q)[0] or ks[1] != HD or mlx.mlx_array_dtype(f.kv) != .bfloat16) return null;
    const scal = try sc.keep(mlx.mlx_array_new_data(&[_]f32{scale}, &[_]c_int{1}, 1, .float32));
    return runFresh(sc, kern, m, q, f.ring, comp_rows, topk, p0, scal, f.kv);
}

/// `run` for `FRESH_SOURCE`: the same checks and launch with the call's rows as one more input.
fn runFresh(sc: *Scope, kern: mlx.mlx_fast_metal_kernel, m: *const dsv41.Dsv41Model, q: A, win: dsv41.Ring, comp_rows: A, topk: A, p0: usize, scal: A, kvnew: A) !?Partials {
    if (!mlx.streamIsGpu(sc.s) or !device.naxAvailable()) return null;
    const qs = mlx.getShape(q);
    if (qs.len != 3 or qs[2] != HD or @mod(qs[1], 16) != 0 or qs[0] < 1 or qs[0] > decode.max_rows) return null;
    if (mlx.mlx_array_dtype(q) != .bfloat16 or mlx.mlx_array_dtype(win.buf) != .bfloat16 or win.width != HD) return null;
    const K: c_int = if (comp_rows.ctx != null) dimOf(topk, 1) else 0;
    const nc: c_int = if (K > 0) dimOf(comp_rows, 0) else 0;
    if (K > 0 and nc == 0) return null;
    const S = splitsFor(m.cfg.sliding_window + @as(usize, @intCast(K))) orelse return null;
    const meta_v = [_]i32{ @intCast(p0), nc, @intCast(m.cfg.sliding_window), @intCast(win.cap) };
    const meta = try sc.ints(&meta_v, &.{meta_v.len});
    const comp = if (K > 0) try sc.astype(comp_rows, .bfloat16) else win.buf;
    const ids = if (K > 0) try sc.astype(topk, .int32) else meta;
    return try launch(sc, kern, &.{ q, win.buf, comp, ids, meta, scal, kvnew }, qs[0], qs[1], S, K, m.attn_psg);
}

pub fn buildUsers() !mlx.mlx_fast_metal_kernel {
    return dsv41.buildKernel("dsv41_dec_attn_users", &USERS_INS, &OUTS, USERS_SOURCE, HEADER);
}

/// What `attn_split_epilogue.metal` writes: each split's unnormalised weighted keys `acc` [R, H, splits, 512], its max
/// score `m` and weight sum `l` [R, H, splits], all f32. `m` is -inf and `l` 0 where no key counted.
pub const Partials = struct { acc: A, m: A, l: A, splits: c_int };

fn dimOf(x: A, axis: usize) c_int {
    return mlx.getShape(x)[axis];
}

/// The splits for a list of `keys`: at most BK keys each, and for a short list about 32, which is all the parallelism
/// a row's 16-head groups get. Null: the list needs more than MAX_SPLITS.
fn splitsFor(keys: usize) ?c_int {
    const least = (keys + BK - 1) / BK;
    if (least > MAX_SPLITS) return null;
    const s: c_int = @intCast(@max(least, @min(MAX_SPLITS, (keys + 31) / 32)));
    return s;
}

/// Rows q [R, H, 512] bf16 (roped, 1..`decode.max_rows` of them, H a multiple of 16) at positions p0.., the window
/// ring already holding their keys, the latest KV source's compressed rows and the rows' picks `topk` [R, K] (-1 =
/// none; absent at ratio 0). Null: the shape, dtype or stream is not one it serves (the caller keeps today's path).
pub fn partials(sc: *Scope, kern: mlx.mlx_fast_metal_kernel, m: *const dsv41.Dsv41Model, q: A, win: dsv41.Ring, comp_rows: A, topk: A, p0: usize, scale: f32) !?Partials {
    const scal = try sc.keep(mlx.mlx_array_new_data(&[_]f32{scale}, &[_]c_int{1}, 1, .float32));
    return run(sc, kern, m, q, win, comp_rows, topk, p0, scal);
}

fn run(sc: *Scope, kern: mlx.mlx_fast_metal_kernel, m: *const dsv41.Dsv41Model, q: A, win: dsv41.Ring, comp_rows: A, topk: A, p0: usize, scal: A) !?Partials {
    const qs = mlx.getShape(q);
    if (qs.len != 3 or qs[0] > decode.max_rows) return null;
    return runRows(sc, kern, m, q, win, comp_rows, topk, p0, scal);
}

/// `run` at any row count (the kernel has no cap of its own; a state's launch stays under `decode.max_rows`).
fn runRows(sc: *Scope, kern: mlx.mlx_fast_metal_kernel, m: *const dsv41.Dsv41Model, q: A, win: dsv41.Ring, comp_rows: A, topk: A, p0: usize, scal: A) !?Partials {
    if (!mlx.streamIsGpu(sc.s) or !device.naxAvailable()) return null;
    const qs = mlx.getShape(q);
    if (qs.len != 3 or qs[2] != HD or @mod(qs[1], 16) != 0 or qs[0] < 1) return null;
    if (mlx.mlx_array_dtype(q) != .bfloat16 or mlx.mlx_array_dtype(win.buf) != .bfloat16 or win.width != HD) return null;
    const R = qs[0];
    const H = qs[1];
    const K: c_int = if (comp_rows.ctx != null) dimOf(topk, 1) else 0;
    const nc: c_int = if (K > 0) dimOf(comp_rows, 0) else 0;
    if (K > 0 and nc == 0) return null;
    const S = splitsFor(m.cfg.sliding_window + @as(usize, @intCast(K))) orelse return null;
    const meta_v = [_]i32{ @intCast(p0), nc, @intCast(m.cfg.sliding_window), @intCast(win.cap) };
    const meta = try sc.ints(&meta_v, &.{meta_v.len});
    const comp = if (K > 0) try sc.astype(comp_rows, .bfloat16) else win.buf;
    const ids = if (K > 0) try sc.astype(topk, .int32) else meta;
    return try launch(sc, kern, &.{ q, win.buf, comp, ids, meta, scal }, R, H, S, K, m.attn_psg);
}

/// One launch of the split kernel, or of the batch of states' (`USERS_SOURCE`), on `inputs`: `R` rows of `H` heads,
/// each in `S` splits, with `K` picks a row.
fn launch(sc: *Scope, kern: mlx.mlx_fast_metal_kernel, inputs: []const A, R: c_int, H: c_int, S: c_int, K: c_int, psg: c_int) !Partials {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ R, H, S, HD }, 4, .float32));
    for (0..2) |_| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ R, H, S }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @divExact(H, 16) * 32 * psg, R, S));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32 * psg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "PSG", psg));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "CUT", meter_cut));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "S", S));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", K));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", H));
    const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
    var parts: [3]A = undefined;
    for (&parts, 0..) |*x, k| {
        x.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(x, ov, k));
        _ = try sc.keep(x.*);
    }
    return .{ .acc = parts[0], .m = parts[1], .l = parts[2], .splits = S };
}

/// One state of a batch (`usersPartials`): its window ring, already holding its rows' keys, its latest KV source's
/// compressed rows and its rows' picks `[rows, K]` (both none at ratio 0 or before a compressed row), its first row's
/// position and its rows.
pub const User = struct {
    win: dsv41.Ring,
    comp: A = none,
    topk: A = none,
    p0: usize,
    rows: usize,

    /// The picks a row carries into the attention: 0 without compressed rows.
    pub fn picks(u: User) usize {
        return if (u.comp.ctx != null) @intCast(dimOf(u.topk, 1)) else 0;
    }
};

/// `partials` and the launch's `meta` (`dsv41.dec_batch_meta` ints a row, which the merge reads its positions from).
pub const UsersPartials = struct { p: Partials, meta: A };

/// `partials` of up to `USERS` states at once: rows `q` `[R, H, 512]` bf16, the states' rows in order (roped), each
/// state's rows at its own positions against its own ring, compressed rows and picks. Every state must carry the same
/// number of picks: it is the kernel's `K`, and with it the splits. A row's threadgroups read what they read in the
/// state's own launch, so its partials are the same words. Null where the state's own launch would not serve either,
/// and for 1 to 7 picks: MLX hands a table under 8 elements over as a constant pointer, which the kernel's choice
/// among the states' tables cannot hold.
pub fn usersPartials(sc: *Scope, kern: mlx.mlx_fast_metal_kernel, m: *const dsv41.Dsv41Model, q: A, users: []const User, scale: f32) !?UsersPartials {
    if (!mlx.streamIsGpu(sc.s) or !device.naxAvailable() or users.len == 0 or users.len > USERS) return null;
    const qs = mlx.getShape(q);
    if (qs.len != 3 or qs[2] != HD or @mod(qs[1], 16) != 0 or mlx.mlx_array_dtype(q) != .bfloat16) return null;
    const K: c_int = @intCast(users[0].picks());
    if (K > 0 and K < 8) return null;
    const S = splitsFor(m.cfg.sliding_window + @as(usize, @intCast(K))) orelse return null;
    var rows: usize = 0;
    for (users) |u| {
        if (u.rows < 1 or u.rows > decode.max_rows or u.picks() != K) return null;
        if (mlx.mlx_array_dtype(u.win.buf) != .bfloat16 or u.win.width != HD) return null;
        if (K > 0 and (dimOf(u.comp, 0) == 0 or dimOf(u.topk, 0) != u.rows)) return null;
        rows += u.rows;
    }
    if (rows != qs[0]) return null;
    const w = dsv41.dec_batch_meta;
    const meta_v = try sc.a.alloc(i32, rows * w);
    defer sc.a.free(meta_v);
    @memset(meta_v, 0);
    var at: usize = 0;
    for (users, 0..) |u, ui| for (0..u.rows) |r| {
        const nc: i32 = if (K > 0) dimOf(u.comp, 0) else 0;
        @memcpy(meta_v[at * w ..][0..6], &[_]i32{ @intCast(u.p0 + r), nc, @intCast(m.cfg.sliding_window), @intCast(u.win.cap), @intCast(ui), @intCast(r) });
        at += 1;
    };
    const meta = try sc.ints(meta_v, &.{ @intCast(rows), w });
    const scal = try sc.keep(mlx.mlx_array_new_data(&[_]f32{scale}, &[_]c_int{1}, 1, .float32));
    // A slot past the last state repeats the first: no row names it.
    var inputs: [3 * USERS + 3]A = undefined;
    inputs[0] = q;
    for (0..USERS) |slot| {
        const u = users[if (slot < users.len) slot else 0];
        inputs[1 + slot] = u.win.buf;
        inputs[1 + USERS + slot] = if (K > 0) try sc.astype(u.comp, .bfloat16) else u.win.buf;
        inputs[1 + 2 * USERS + slot] = if (K > 0) try sc.astype(u.topk, .int32) else meta;
    }
    inputs[3 * USERS + 1] = meta;
    inputs[3 * USERS + 2] = scal;
    return .{ .p = try launch(sc, kern, &inputs, qs[0], qs[1], S, K, default_psg), .meta = meta };
}

// ── the kernel contract: the split kernel's reference and rule, on this kernel's launch ──

const WINDOW = 128;
const act: mlx.mlx_dtype = .bfloat16;

fn ci(v: usize) c_int {
    return @intCast(v);
}

const launch_decl = kit.metal.Launch{
    .name = "dsv41_dec_attn",
    .inputs = &INS,
    .outputs = &OUTS,
    .source = SOURCE,
    .header = HEADER,
    .tg_bytes = TG_BYTES,
    .offline = false,
    .min_gen = 17,
};

/// The partials of `s` splits of rows of `n` heads with `k` picks: `contract.AttnSplit`'s values, split bounds and
/// rule, over this kernel's inputs (q, ring, comp, picks, meta, scale).
const DecAttn = struct {
    pub const Params = contract.AttnSplit.Params;

    pub fn geometry(p: Params, s: kit.Shape) ?kit.metal.Geometry {
        if (s.rows == 0 or s.n == 0 or s.n % 16 != 0 or p.s == 0 or (WINDOW + s.k + p.s - 1) / p.s > BK) return null;
        var g = kit.metal.Geometry{ .grid = .{ ci(s.n / 16 * TG), ci(s.rows), ci(p.s) }, .tg = .{ TG, 1, 1 } };
        g.out(&.{ ci(s.rows), ci(s.n), ci(p.s), HD }, .float32);
        g.out(&.{ ci(s.rows), ci(s.n), ci(p.s) }, .float32);
        g.out(&.{ ci(s.rows), ci(s.n), ci(p.s) }, .float32);
        g.dtype("T", act);
        g.int("S", p.s);
        g.int("K", s.k);
        g.int("H", s.n);
        g.int("PSG", default_psg);
        g.int("CUT", 0);
        return g;
    }

    /// q [L, H, HD], the ring [cap, HD], the compressed rows [nc, HD], picks [L, K] (some unset, some past the cache),
    /// meta, the scale.
    pub fn fill(k: anytype, f: kit.Fill, rng: std.Random) !void {
        const g = k.p.g;
        const L = k.shape.rows;
        const H = k.shape.n;
        const K = k.shape.k;
        const q = try k.add(act, &.{ L, H, HD });
        const ring = try k.add(act, &.{ g.cap, HD });
        const comp = try k.add(act, if (K > 0) &.{ g.nc, HD } else &.{ g.cap, HD });
        const topk = try k.add(.int32, if (K > 0) &.{ L, K } else &.{4});
        const meta = try k.add(.int32, &.{4});
        const scal = try k.add(.float32, &.{1});
        kit.uniform(rng, q, -2, 2);
        kit.uniform(rng, ring, -2, 2);
        kit.uniform(rng, comp, -2, 2);
        @memcpy(meta, &[_]f64{ @floatFromInt(g.p0), if (K > 0) @floatFromInt(g.nc) else 0, WINDOW, @floatFromInt(g.cap) });
        if (K > 0) {
            for (topk, 0..) |*v, i| v.* = if (i % 37 == 5) -1 else if (i % 41 == 7) @floatFromInt(g.nc + 200) else @floatFromInt((i * 13) % g.nc);
        }
        scal[0] = g.scale;
        if (f == .nonfinite) kit.plantRows(q, L * H, HD);
    }

    pub const count = contract.AttnSplit.count;
    pub const compute = contract.AttnSplit.compute;
    pub const check = contract.AttnSplit.check;
};

const users_decl = kit.metal.Launch{
    .name = "dsv41_dec_attn_users",
    .inputs = &USERS_INS,
    .outputs = &OUTS,
    .source = USERS_SOURCE,
    .header = HEADER,
    .tg_bytes = TG_BYTES,
    .offline = false,
    .min_gen = 17,
};

/// The batch of states' launch: every query row's partials are `DecAttn`'s on its own state. A case of L rows holds
/// (L + 1) / 2 states (at most `USERS`), each at its own position with its own ring, compressed rows and picks.
const DecAttnUsers = struct {
    pub const Params = contract.AttnSplit.Params;

    /// One state of a case: its first query row, its rows, its first row's position and its compressed rows.
    const State = struct { first: usize, rows: usize, p0: usize, nc: usize };

    fn states(L: usize) usize {
        return @min(USERS, (L + 1) / 2);
    }

    fn state(p: Params, L: usize, u: usize) State {
        const n = states(L);
        return .{ .first = u * (L / n) + @min(u, L % n), .rows = L / n + @intFromBool(u < L % n), .p0 = p.g.p0 + 517 * u, .nc = p.g.nc - 17 * u };
    }

    /// The state query row `r` belongs to.
    fn stateOf(p: Params, L: usize, r: usize) usize {
        var u: usize = 0;
        while (r >= state(p, L, u).first + state(p, L, u).rows) u += 1;
        return u;
    }

    pub fn geometry(p: Params, s: kit.Shape) ?kit.metal.Geometry {
        // 1 to 7 picks would bind a state's pick table as a constant pointer (`usersPartials`).
        if (s.rows > USERS * decode.max_rows or (s.k > 0 and s.k < 8)) return null;
        return DecAttn.geometry(p, s);
    }

    /// q [L, H, HD]; a ring [cap, HD], compressed rows [nc, HD] and picks [rows, K] a state (a slot past the last
    /// state and, without picks, the last two a slot hold what no row reads); meta, 8 ints a row; the scale.
    pub fn fill(k: anytype, f: kit.Fill, rng: std.Random) !void {
        const g = k.p.g;
        const L = k.shape.rows;
        const H = k.shape.n;
        const K = k.shape.k;
        const n = states(L);
        const q = try k.add(act, &.{ L, H, HD });
        kit.uniform(rng, q, -2, 2);
        for (0..USERS) |u| kit.uniform(rng, try k.add(act, if (u < n) &.{ g.cap, HD } else &.{ 1, HD }), -2, 2);
        for (0..USERS) |u| kit.uniform(rng, try k.add(act, if (u < n and K > 0) &.{ state(k.p, L, u).nc, HD } else &.{ 1, HD }), -2, 2);
        for (0..USERS) |u| {
            if (u >= n or K == 0) {
                _ = try k.add(.int32, &.{8});
                continue;
            }
            const st = state(k.p, L, u);
            const topk = try k.add(.int32, &.{ st.rows, K });
            for (topk, 0..) |*v, i| v.* = if (i % 37 == 5) -1 else if (i % 41 == 7) @floatFromInt(st.nc + 200) else @floatFromInt((i * 13 + u) % st.nc);
        }
        const meta = try k.add(.int32, &.{ L, dsv41.dec_batch_meta });
        for (0..n) |u| {
            const st = state(k.p, L, u);
            for (0..st.rows) |r| @memcpy(meta[(st.first + r) * dsv41.dec_batch_meta ..][0..6], &[_]f64{ @floatFromInt(st.p0 + r), if (K > 0) @floatFromInt(st.nc) else 0, WINDOW, @floatFromInt(g.cap), @floatFromInt(u), @floatFromInt(r) });
        }
        (try k.add(.float32, &.{1}))[0] = g.scale;
        if (f == .nonfinite) kit.plantRows(q, L * H, HD);
    }

    pub const count = contract.AttnSplit.count;

    /// What `contract.AttnSplit` reads of a case, for one query row: the row, its state's tables, the row's partials.
    const Row = struct {
        shape: kit.Shape,
        p: Params,
        v: [4][]const f64,
        a: std.mem.Allocator,
        rig: struct {
            b: []const u8 = &.{},

            pub fn outputBytes(r: *const @This()) []const u8 {
                return r.b;
            }
        } = .{},
        msg: [256]u8 = undefined,

        pub fn in(c: *const Row, i: usize) []const f64 {
            return c.v[i];
        }

        pub fn scratch(c: *const Row) std.mem.Allocator {
            return c.a;
        }
    };

    fn rowOf(k: anytype, r: usize) Row {
        const L = k.shape.rows;
        const H = k.shape.n;
        const K = k.shape.k;
        const u = stateOf(k.p, L, r);
        const st = state(k.p, L, u);
        var p = k.p;
        p.g.p0 = st.p0 + (r - st.first);
        p.g.nc = st.nc;
        return .{
            .shape = .{ .rows = 1, .n = H, .k = K },
            .p = p,
            .v = .{ k.in(0)[r * H * HD ..][0 .. H * HD], k.in(1 + u), k.in(1 + USERS + u), if (K > 0) k.in(1 + 2 * USERS + u)[(r - st.first) * K ..][0..K] else &.{} },
            .a = k.scratch(),
        };
    }

    pub fn compute(k: anytype, out: []f64, mag: []f64, sum: kit.Sum) !void {
        const L = k.shape.rows;
        const hs = k.shape.n * k.p.s;
        const one = try k.scratch().alloc(f64, 2 * hs * (HD + 2));
        defer k.scratch().free(one);
        const got = one[0 .. hs * (HD + 2)];
        for (0..L) |r| {
            const row = rowOf(k, r);
            try contract.AttnSplit.compute(&row, got, one[hs * (HD + 2) ..], sum);
            @memcpy(out[r * hs * HD ..][0 .. hs * HD], got[0 .. hs * HD]);
            @memcpy(out[L * hs * HD + r * hs ..][0..hs], got[hs * HD ..][0..hs]);
            @memcpy(out[L * hs * (HD + 1) + r * hs ..][0..hs], got[hs * (HD + 1) ..][0..hs]);
        }
        @memset(mag, 0);
    }

    /// `contract.AttnSplit`'s rule on each query row's partials.
    pub fn check(k: anytype, at: kit.spec.Gate) !?[]const u8 {
        const L = k.shape.rows;
        const hs = k.shape.n * k.p.s;
        const all = k.rig.outputBytes();
        const one = try k.scratch().alloc(u8, 4 * hs * (HD + 2));
        defer k.scratch().free(one);
        for (0..L) |r| {
            @memcpy(one[0 .. 4 * hs * HD], all[4 * r * hs * HD ..][0 .. 4 * hs * HD]);
            @memcpy(one[4 * hs * HD ..][0 .. 4 * hs], all[4 * (L * hs * HD + r * hs) ..][0 .. 4 * hs]);
            @memcpy(one[4 * hs * (HD + 1) ..][0 .. 4 * hs], all[4 * (L * hs * (HD + 1) + r * hs) ..][0 .. 4 * hs]);
            var row = rowOf(k, r);
            row.rig.b = one;
            if (try contract.AttnSplit.check(&row, at)) |why| return std.fmt.bufPrint(&k.msg, "query {d}: {s}", .{ r, why }) catch "a query row";
        }
        return null;
    }

    /// `dec_attn` on each state's rows alone, the states stacked.
    pub fn replaced(k: anytype) ![]const u8 {
        var sc = Scope.init(k.rig.a, k.rig.stream());
        defer sc.deinit();
        const kern = try build();
        defer _ = mlx.mlx_fast_metal_kernel_free(kern);
        var m: dsv41.Dsv41Model = undefined;
        m.cfg = .{};
        m.cfg.sliding_window = WINDOW;
        m.attn_psg = default_psg;
        const L = k.shape.rows;
        const K = k.shape.k;
        const n = states(L);
        var parts: [3][USERS]A = undefined;
        for (0..n) |u| {
            const st = state(k.p, L, u);
            const win: dsv41.Ring = .{ .buf = k.args[1 + u], .cap = k.p.g.cap, .width = HD };
            const q = try sc.slice(k.args[0], 0, st.first, st.first + st.rows);
            const p = (try partials(&sc, kern, &m, q, win, if (K > 0) k.args[1 + USERS + u] else none, k.args[1 + 2 * USERS + u], st.p0, @floatCast(k.p.g.scale))) orelse return error.NaxOnly;
            parts[0][u] = p.acc;
            parts[1][u] = p.m;
            parts[2][u] = p.l;
        }
        return k.rig.bytesOf(&.{ try sc.concat(parts[0][0..n], 0), try sc.concat(parts[1][0..n], 0), try sc.concat(parts[2][0..n], 0) });
    }
};

pub fn register(set: *kc.Set) !void {
    const nan: kit.spec.Nan = .{ .stated = "a split whose weights go NaN reports max -inf and a NaN partial output and sum, which the merge propagates; else classes as float64 gives them" };
    try kit.add(set, DecAttn, &launch_decl, .{ .s = 8 }, .{
        .name = "dsv41 dec attn S=8",
        .accum = .none,
        .depth = contract.depthAttn,
        .out = .f32,
        .nan = nan,
        .nax = true,
        .served = &.{ .{ .rows = 1, .n = 16, .k = 512 }, .{ .rows = 6, .n = 32, .k = 512 }, .{ .rows = 2, .n = 16, .k = 100 } },
    });
    try kit.add(set, DecAttn, &launch_decl, .{ .s = 4 }, .{
        .name = "dsv41 dec attn S=4, window only",
        .accum = .none,
        .depth = contract.depthAttn,
        .out = .f32,
        .nan = nan,
        .nax = true,
        .served = &.{ .{ .rows = 1, .n = 16, .k = 0 }, .{ .rows = 6, .n = 16, .k = 0 } },
    });
    const each = "dec_attn on each state's rows alone";
    try kit.add(set, DecAttnUsers, &users_decl, .{ .s = 8 }, .{
        .name = "dsv41 dec attn users S=8 (a batch of states)",
        .accum = .none,
        .depth = contract.depthAttn,
        .out = .f32,
        .replaces = each,
        .nan = nan,
        .nax = true,
        .served = &.{ .{ .rows = 2, .n = 16, .k = 512 }, .{ .rows = 16, .n = 32, .k = 512 }, .{ .rows = 32, .n = 32, .k = 512 }, .{ .rows = 5, .n = 16, .k = 100 } },
    });
    try kit.add(set, DecAttnUsers, &users_decl, .{ .s = 4 }, .{
        .name = "dsv41 dec attn users S=4, window only (a batch of states)",
        .accum = .none,
        .depth = contract.depthAttn,
        .out = .f32,
        .replaces = each,
        .nan = nan,
        .nax = true,
        .served = &.{ .{ .rows = 2, .n = 16, .k = 0 }, .{ .rows = 16, .n = 16, .k = 0 }, .{ .rows = 32, .n = 16, .k = 0 } },
    });
}

// ── tests ─────────────────────────────────────────────────────────────────

const testing = std.testing;
const fixture = @import("fixture.zig");

const HEADS = 64;
const SCALE: f32 = 1.0 / @sqrt(@as(f32, HD));

/// The attention inputs of a decode step at the release's shapes: `copies` distinct compressed-row buffers and `steps`
/// pick sets, so a ubench's picked rows come cold from memory; the ring and q are the previous kernels' output, warm.
const Rig = struct {
    rows: usize,
    k: usize,
    copies: usize,
    steps: usize,
    p0: usize,
    q: A,
    sink: A,
    ring: A,
    comps: []A,
    picks: []A,

    fn randn(sc: *Scope, shape: []const c_int, seed: u64) !A {
        var key = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(key);
        try mlx.check(mlx.mlx_random_key(&key, seed));
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_random_normal(&o, shape.ptr, shape.len, .bfloat16, 0, 1, key, sc.s), &o);
    }

    fn init(sc: *Scope, rows: usize, n_comp: usize, k: usize, copies: usize, steps: usize, p0: usize, seed: u64) !*Rig {
        const gpa = testing.allocator;
        const rig = try gpa.create(Rig);
        errdefer gpa.destroy(rig);
        rig.* = .{ .rows = rows, .k = k, .copies = copies, .steps = steps, .p0 = p0, .q = undefined, .sink = undefined, .ring = undefined, .comps = try gpa.alloc(A, copies), .picks = try gpa.alloc(A, steps) };
        rig.q = try randn(sc, &.{ @intCast(rows), HEADS, HD }, seed);
        rig.ring = try randn(sc, &.{ 144, HD }, seed + 1);
        var key = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(key);
        try mlx.check(mlx.mlx_random_key(&key, seed + 2));
        var sk = mlx.mlx_array_new();
        rig.sink = try sc.res(mlx.mlx_random_normal(&sk, &[_]c_int{ 1, HEADS, 1 }, 3, .float32, 0, 1, key, sc.s), &sk);
        const comp_all = if (k > 0) try randn(sc, &.{ @intCast(copies * n_comp), HD }, seed + 3) else none;
        try mlx.check(mlx.mlx_array_eval(rig.q));
        try mlx.check(mlx.mlx_array_eval(rig.ring));
        try mlx.check(mlx.mlx_array_eval(rig.sink));
        if (k > 0) try mlx.check(mlx.mlx_array_eval(comp_all));
        for (rig.comps, 0..) |*c, i| c.* = if (k > 0) try sliceRows(sc, comp_all, i * n_comp, (i + 1) * n_comp) else none;
        // Each step's rows pick k distinct compressed rows, the tail unset where the cache has fewer.
        const idx = try gpa.alloc(i32, rows * k);
        defer gpa.free(idx);
        const perm = try gpa.alloc(i32, n_comp);
        defer gpa.free(perm);
        for (perm, 0..) |*v, i| v.* = @intCast(i);
        var prng = std.Random.DefaultPrng.init(seed + 4);
        const rnd = prng.random();
        for (rig.picks) |*pk| {
            for (0..rows) |r| {
                for (0..@min(k, n_comp)) |i| std.mem.swap(i32, &perm[i], &perm[i + rnd.uintLessThan(usize, n_comp - i)]);
                for (0..k) |i| idx[r * k + i] = if (i < n_comp) perm[i] else -1;
            }
            pk.* = if (k > 0) try sc.keep(mlx.mlx_array_new_data(idx.ptr, &[_]c_int{ @intCast(rows), @intCast(k) }, 2, .int32)) else none;
        }
        return rig;
    }

    fn deinit(rig: *Rig) void {
        const gpa = testing.allocator;
        gpa.free(rig.comps);
        gpa.free(rig.picks);
        gpa.destroy(rig);
    }

    fn win(rig: *const Rig) dsv41.Ring {
        return .{ .buf = rig.ring, .cap = 144, .width = HD };
    }
};

fn sliceRows(sc: *Scope, x: A, lo: usize, hi: usize) !A {
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_slice(&o, x, &[_]c_int{ @intCast(lo), 0 }, 2, &[_]c_int{ @intCast(hi), HD }, 2, &[_]c_int{ 1, 1 }, 2, sc.s), &o);
}

/// Today's kernels and the model fields `attnDecodeSplit` reads.
fn todayModel() !dsv41.Dsv41Model {
    var m: dsv41.Dsv41Model = undefined;
    m.cfg = .{};
    m.cfg.sliding_window = WINDOW;
    m.act = .bfloat16;
    m.attn_psg = default_psg;
    m.attn_dec_kernel = try dsv41.buildKernel("dsv41_attn_decode", &dsv41.ATTN_DEC_INS, &.{"out"}, dsv41.ATTN_DEC_SOURCE, dsv41.UNROPE_HEADER);
    m.attn_split_kernel = try dsv41.buildKernel("dsv41_attn_split", &dsv41.ATTN_INS, &.{ "pacc", "pm", "pl" }, dsv41.ATTN_SPLIT_SOURCE, "");
    m.attn_merge_kernel = try dsv41.buildKernel("dsv41_attn_merge", &dsv41.ATTN_MERGE_INS, &.{"out"}, dsv41.ATTN_MERGE_SOURCE, dsv41.UNROPE_HEADER);
    return m;
}

fn freeTodayModel(m: *dsv41.Dsv41Model) void {
    _ = mlx.mlx_fast_metal_kernel_free(m.attn_dec_kernel);
    _ = mlx.mlx_fast_metal_kernel_free(m.attn_split_kernel);
    _ = mlx.mlx_fast_metal_kernel_free(m.attn_merge_kernel);
}

/// Today's merge of `p` with the sink: the heads [R, H, 512] bf16, no inverse rope.
fn mergeToday(sc: *Scope, m: *const dsv41.Dsv41Model, p: Partials, sink: A, p0: usize) !A {
    const R = dimOf(p.acc, 0);
    const H = dimOf(p.acc, 1);
    const mc = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(mc);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(mc, &[_]c_int{ R, H, HD }, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(mc, HD, H, R));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(mc, HD, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(mc, "D", HD));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(mc, "S", p.splits));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(mc, "OT", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(mc, "RD", 0));
    const meta = try sc.ints(&[_]i32{ @intCast(p0), 0, 0, 0, 0, 0 }, &.{6});
    const periods = try sc.zeros(&.{1}, .float32);
    const mv = mlx.mlx_vector_array_new_data(&[_]A{ p.acc, p.m, p.l, sink, meta, periods }, 6);
    defer _ = mlx.mlx_vector_array_free(mv);
    var mo = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(mo);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&mo, m.attn_merge_kernel, mv, mc, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, mo, 0), &o);
}

test "dsv41 dec attn: matches today's split and merge" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or !device.naxAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    var sc = Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    var m = try todayModel();
    defer freeTodayModel(&m);
    var ly: dsv41.Layer = undefined;
    const kern = try build();
    defer _ = mlx.mlx_fast_metal_kernel_free(kern);
    for ([_]usize{ 512, 100, 0 }) |k| for ([_]usize{ 1, 2, 4, 6 }) |R| for ([_]usize{ 300, 5000 }) |ctx| {
        const rig = try Rig.init(&sc, R, ctx, k, 1, 1, ctx, 9);
        defer rig.deinit();
        ly.sink = rig.sink;
        const want = try dsv41.hostF32(try dsv41.attnDecodeSplit(&sc, &m, &ly, rig.q, rig.win(), rig.comps[0], rig.picks[0], rig.p0, SCALE, dsv41.attnSplits(WINDOW + k), null));
        defer gpa.free(want);
        const p = (try partials(&sc, kern, &m, rig.q, rig.win(), rig.comps[0], rig.picks[0], rig.p0, SCALE)) orelse return error.Declined;
        const got = try dsv41.hostF32(try mergeToday(&sc, &m, p, rig.sink, rig.p0));
        defer gpa.free(got);
        const e = decode.relRms(got, want);
        if (e >= 1e-3) {
            std.debug.print("[dec] attn K={d} R={d} ctx={d}: rel rms vs today {e:.2}\n", .{ k, R, ctx, e });
            return error.TestUnexpectedResult;
        }
    };
}

test "dsv41 attn psg: P V dealt over 8 and 16 simdgroups gives the 4-simdgroup partials bit for bit at 1 to 6 rows, and the low piece added first does not" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or !device.naxAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    var sc = Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    var m = try todayModel();
    defer freeTodayModel(&m);
    const kern = try build();
    defer _ = mlx.mlx_fast_metal_kernel_free(kern);
    // The control: a key block's low piece accumulated before its high piece in the first 32 dims of every simdgroup.
    const planted = try dsv41.buildKernel("dsv41_dec_attn_planted", &INS, &OUTS, comptime dsv41.patched(SOURCE, "      pv_op.run(pa, pb, o0);\n      pv_op.run(pm_, pb, o0);", "      pv_op.run(pm_, pb, o0);\n      pv_op.run(pa, pb, o0);"), HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(planted);
    var cases: usize = 0;
    for ([_]usize{ 512, 100, 0 }) |k| for (1..decode.max_rows + 1) |R| for ([_]usize{ 300, 5000 }) |ctx| {
        const rig = try Rig.init(&sc, R, ctx, k, 1, 1, ctx, 9 + R);
        defer rig.deinit();
        m.attn_psg = default_psg;
        const want = (try partials(&sc, kern, &m, rig.q, rig.win(), rig.comps[0], rig.picks[0], rig.p0, SCALE)) orelse return error.Declined;
        const off = (try partials(&sc, planted, &m, rig.q, rig.win(), rig.comps[0], rig.picks[0], rig.p0, SCALE)) orelse return error.Declined;
        try testing.expect(!try fixture.sameWords(want.acc, off.acc));
        for ([_]c_int{ 8, 16 }) |psg| {
            m.attn_psg = psg;
            const got = (try partials(&sc, kern, &m, rig.q, rig.win(), rig.comps[0], rig.picks[0], rig.p0, SCALE)) orelse return error.Declined;
            if (!try fixture.sameWords(want.acc, got.acc) or !try fixture.sameWords(want.m, got.m) or !try fixture.sameWords(want.l, got.l)) {
                std.debug.print("\n[attn-psg] K={d} R={d} ctx={d} psg={d}: DIFFERS from 4 simdgroups\n", .{ k, R, ctx, psg });
                return error.TestUnexpectedResult;
            }
            const off2 = (try partials(&sc, planted, &m, rig.q, rig.win(), rig.comps[0], rig.picks[0], rig.p0, SCALE)) orelse return error.Declined;
            try testing.expect(!try fixture.sameWords(want.acc, off2.acc));
        }
        cases += 1;
    };
    std.debug.print("\n[attn-psg] {d} cases (picks 512 / 100 / 0, rows 1 to 6, two contexts): 8 and 16 simdgroups give the 4-simdgroup words; the planted order differs\n", .{cases});
}

/// f64 attention of each (row, head) over its window rows and picked rows, the sink in the denominator only: heads
/// [R, H, 512].
fn truthHeads(gpa: std.mem.Allocator, q: []const f32, ring: []const f32, comp: []const f32, picks: []const i32, sink: []const f32, rows: usize, k: usize, nc: usize, p0: usize) ![]f32 {
    const out = try gpa.alloc(f32, rows * HEADS * HD);
    const s = try gpa.alloc(f64, WINDOW + k);
    defer gpa.free(s);
    const keys = try gpa.alloc(?[]const f32, WINDOW + k);
    defer gpa.free(keys);
    const acc = try gpa.alloc(f64, HD);
    defer gpa.free(acc);
    for (0..rows) |i| {
        const pos = p0 + i;
        var n: usize = 0;
        for ((pos + 1) -| WINDOW..pos + 1) |p| {
            keys[n] = ring[(p % 144) * HD ..][0..HD];
            n += 1;
        }
        for (0..k) |j| {
            const c = picks[i * k + j];
            keys[n] = if (c >= 0 and @as(usize, @intCast(c)) < nc) comp[@as(usize, @intCast(c)) * HD ..][0..HD] else null;
            n += 1;
        }
        for (0..HEADS) |h| {
            const qh = q[(i * HEADS + h) * HD ..][0..HD];
            var top: f64 = sink[h];
            for (keys[0..n], s[0..n]) |key, *sv| {
                if (key) |kr| {
                    var d: f64 = 0;
                    for (qh, kr) |a, b| d += @as(f64, a) * @as(f64, b);
                    sv.* = d * SCALE;
                    top = @max(top, sv.*);
                } else sv.* = -std.math.inf(f64);
            }
            var denom = @exp(@as(f64, sink[h]) - top);
            @memset(acc, 0);
            for (keys[0..n], s[0..n]) |key, sv| {
                if (key) |kr| {
                    const w = @exp(sv - top);
                    denom += w;
                    for (acc, kr) |*a, b| a.* += w * @as(f64, b);
                }
            }
            for (acc, 0..) |a, d| out[(i * HEADS + h) * HD + d] = @floatCast(a / denom);
        }
    }
    return out;
}

/// `buf` [144, 512] with the rows of positions p0.. written at their slots.
fn ringWith(sc: *Scope, buf: A, new_rows: A, p0: usize) !A {
    var cur = buf;
    for (0..@intCast(dimOf(new_rows, 0))) |r| {
        const slot: c_int = @intCast((p0 + r) % 144);
        var row = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(row);
        try mlx.check(mlx.mlx_slice(&row, new_rows, &[_]c_int{ @intCast(r), 0 }, 2, &[_]c_int{ @intCast(r + 1), HD }, 2, &[_]c_int{ 1, 1 }, 2, sc.s));
        var up = mlx.mlx_array_new();
        cur = try sc.res(mlx.mlx_slice_update(&up, cur, row, &[_]c_int{ slot, 0 }, 2, &[_]c_int{ slot + 1, HD }, 2, &[_]c_int{ 1, 1 }, 2, sc.s), &up);
    }
    return cur;
}

test "dsv41 attn fresh: the call's window rows read from the projection give the partials of the written ring bit for bit at 1 to 6 rows, and other rows do not" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or !device.naxAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    var sc = Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    var m = try todayModel();
    defer freeTodayModel(&m);
    const kern = try build();
    defer _ = mlx.mlx_fast_metal_kernel_free(kern);
    const fresh = try buildFresh();
    defer _ = mlx.mlx_fast_metal_kernel_free(fresh);
    var cases: usize = 0;
    // Positions before a full window, at one, and where the ring wraps under the call's rows (p0 near a multiple of 144).
    for ([_]usize{ 512, 100, 0 }) |k| for (1..decode.max_rows + 1) |R| for ([_]usize{ 60, 300, 5000, 144 * 40 - 3 }) |ctx| {
        const rig = try Rig.init(&sc, R, @max(ctx, 300), k, 1, 1, ctx, 20 + R);
        defer rig.deinit();
        const kv = try Rig.randn(&sc, &.{ @intCast(R), HD }, 900 + R);
        const other = try Rig.randn(&sc, &.{ @intCast(R), HD }, 950 + R);
        const before = rig.win();
        const after: dsv41.Ring = .{ .buf = try ringWith(&sc, before.buf, kv, rig.p0), .cap = before.cap, .width = before.width };
        for ([_]c_int{ default_psg, 16 }) |psg| {
            m.attn_psg = psg;
            const want = (try partials(&sc, kern, &m, rig.q, after, rig.comps[0], rig.picks[0], rig.p0, SCALE)) orelse return error.Declined;
            const got = (try partialsFresh(&sc, fresh, &m, rig.q, .{ .ring = before, .kv = kv }, rig.comps[0], rig.picks[0], rig.p0, SCALE)) orelse return error.Declined;
            if (!try fixture.sameWords(want.acc, got.acc) or !try fixture.sameWords(want.m, got.m) or !try fixture.sameWords(want.l, got.l)) {
                std.debug.print("\n[attn-fresh] K={d} R={d} p0={d} psg={d}: DIFFERS from the written ring\n", .{ k, R, ctx, psg });
                return error.TestUnexpectedResult;
            }
            const off = (try partialsFresh(&sc, fresh, &m, rig.q, .{ .ring = before, .kv = other }, rig.comps[0], rig.picks[0], rig.p0, SCALE)) orelse return error.Declined;
            try testing.expect(!try fixture.sameWords(want.acc, off.acc));
        }
        cases += 1;
    };
    std.debug.print("\n[attn-fresh] {d} cases (picks 512 / 100 / 0, rows 1 to 6, four positions, 4 and 16 simdgroups): the written ring's words; other rows differ\n", .{cases});
}

test "dsv41 dec attn: rows 1, 2, 4, 6 on the fixture equal today's split and merge, no further from truth" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or !device.naxAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const Case = struct { lo: usize, hi: usize, ctx: usize };
    for ([_]Case{ .{ .lo = 20, .hi = 25, .ctx = 300 }, .{ .lo = 20, .hi = 25, .ctx = 4200 }, .{ .lo = 0, .hi = 1, .ctx = 300 }, .{ .lo = 0, .hi = 1, .ctx = 4200 } }) |c| {
        const fx = try fixture.Fixture.init(gpa, .{ .lo = c.lo, .hi = c.hi, .experts = 16, .ctx = c.ctx });
        defer fx.deinit();
        const m = fx.m;
        const kern = try build();
        defer _ = mlx.mlx_fast_metal_kernel_free(kern);
        var sc = Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const st = fx.state();
        const p0 = st.n;
        for (c.lo..c.hi) |li| {
            const ly = &m.layers[li];
            // The compressed rows of the nearest layer at or before this one that holds them.
            var src: ?usize = null;
            if (ly.ratio > 0) for (c.lo..li + 1) |l| {
                if (st.layers[l].comp != null) src = l;
            };
            const comp_rows = if (src) |l| try sliceRows(&sc, st.layers[l].comp.?.buf, 0, st.layers[l].comp.?.used) else none;
            const nc: usize = if (src) |l| st.layers[l].comp.?.used else 0;
            const k: usize = if (src != null) 512 else 0;
            for ([_]usize{ 1, 2, 4, 6 }) |R| {
                const q = try Rig.randn(&sc, &.{ @intCast(R), HEADS, HD }, 100 + R);
                const kv = try Rig.randn(&sc, &.{ @intCast(R), HD }, 200 + R);
                const ring: dsv41.Ring = .{ .buf = try ringWith(&sc, st.layers[li].win.buf, kv, p0), .cap = 144, .width = HD };
                const picks = try gpa.alloc(i32, R * k);
                defer gpa.free(picks);
                // Distinct picks, the rest unset: a row's tail, and on odd rows holes between picks too.
                for (0..R) |r| for (0..k) |j| {
                    picks[r * k + j] = if (j < nc and !(r % 2 == 1 and j % 7 == 3)) @intCast((j * 7919 + r * 131) % nc) else -1;
                };
                const topk = if (k > 0) try sc.ints(picks, &.{ @intCast(R), @intCast(k) }) else none;
                const want = try dsv41.hostF32(try dsv41.attnDecodeSplit(&sc, m, ly, q, ring, comp_rows, topk, p0, SCALE, dsv41.attnSplits(WINDOW + k), null));
                defer gpa.free(want);
                const p = (try partials(&sc, kern, m, q, ring, comp_rows, topk, p0, SCALE)) orelse return error.Declined;
                const got = try dsv41.hostF32(try mergeToday(&sc, m, p, ly.sink, p0));
                defer gpa.free(got);
                const hq = try dsv41.hostF32(q);
                defer gpa.free(hq);
                const hr = try dsv41.hostF32(ring.buf);
                defer gpa.free(hr);
                const hc = if (k > 0) try dsv41.hostF32(comp_rows) else try gpa.alloc(f32, 0);
                defer gpa.free(hc);
                const hs = try dsv41.hostF32(ly.sink);
                defer gpa.free(hs);
                const truth = try truthHeads(gpa, hq, hr, hc, picks, hs, R, k, nc, p0);
                defer gpa.free(truth);
                var label: [96]u8 = undefined;
                try decode.expectNoWorse(try std.fmt.bufPrint(&label, "attn layer {d} ctx {d} R={d}", .{ li, c.ctx, R }), got, want, truth);
            }
        }
    }
}

test "dsv41 dec attn: 1, 2, 5 and 16 states, and 16 verify states of 2 to 4 rows, in launches of states get the heads of a launch a state, bit for bit" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or !device.naxAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    var sc = Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    var m = try todayModel();
    defer freeTodayModel(&m);
    m.cfg.dsv4_rope_head_dim = 64;
    const kern = try build();
    defer _ = mlx.mlx_fast_metal_kernel_free(kern);
    m.dec = .{ .attn = kern };
    var batch = try dsv41.DecBatch.build();
    defer batch.deinit();
    // A state's first position, its rows, its compressed rows and its picks. The first two have no compressed rows,
    // one inside the window and one past it. Then full picks, fewer picks than a full set, nine states with full
    // picks in a row (a launch holds eight), and a verify block of three rows.
    const Shape = struct { p0: usize, rows: usize = 1, nc: usize = 0, k: usize = 0 };
    const shapes = [16]Shape{
        .{ .p0 = 40 },                             .{ .p0 = 300 },
        .{ .p0 = 5000, .nc = 2500, .k = 512 },     .{ .p0 = 90001, .nc = 45000, .k = 512 },
        .{ .p0 = 700, .nc = 350, .k = 100 },       .{ .p0 = 2000, .nc = 1000, .k = 512 },
        .{ .p0 = 2001, .nc = 1000, .k = 512 },     .{ .p0 = 3000, .nc = 600, .k = 512 },
        .{ .p0 = 130, .nc = 520, .k = 512 },       .{ .p0 = 4097, .nc = 2048, .k = 512 },
        .{ .p0 = 8191, .nc = 4095, .k = 512 },     .{ .p0 = 1234, .nc = 617, .k = 512 },
        .{ .p0 = 20000, .nc = 10000, .k = 512 },   .{ .p0 = 20001, .nc = 10000, .k = 512 },
        .{ .p0 = 127 },                            .{ .p0 = 6000, .rows = 3, .nc = 3000, .k = 512 },
    };
    var rigs: [16]*Rig = undefined;
    var made: usize = 0;
    defer for (rigs[0..made]) |r| r.deinit();
    for (shapes, 0..) |s, i| {
        rigs[i] = try Rig.init(&sc, s.rows, s.nc, s.k, 1, 1, s.p0, 40 + 10 * i);
        made += 1;
    }
    var ly: dsv41.Layer = undefined;
    ly.sink = rigs[0].sink;
    // Rope periods like the model's: every row is inverse-roped at its own position.
    var periods_v: [32]f32 = undefined;
    for (&periods_v, 0..) |*p, i| p.* = std.math.pow(f32, 10000.0, @as(f32, @floatFromInt(i)) / 32.0);
    const periods = try sc.keep(mlx.mlx_array_new_data(&periods_v, &[_]c_int{32}, 1, .float32));
    const Check = struct {
        fn usersOwn(c: *Scope, md: *const dsv41.Dsv41Model, b: *const dsv41.DecBatch, l: *const dsv41.Layer, rs: []const *Rig, per: A) !void {
            var users: [16]User = undefined;
            var qs: [16]A = undefined;
            for (rs, users[0..rs.len], qs[0..rs.len]) |r, *u, *q| {
                u.* = .{ .win = r.win(), .comp = r.comps[0], .topk = r.picks[0], .p0 = r.p0, .rows = r.rows };
                q.* = r.q;
            }
            const all = if (rs.len == 1) qs[0] else try c.concat(qs[0..rs.len], 0);
            const got = try dsv41.hostF32((try dsv41.attnUsers(c, md, b, l, all, users[0..rs.len], SCALE, per)) orelse return error.Declined);
            defer testing.allocator.free(got);
            var at: usize = 0;
            for (rs, 0..) |r, i| {
                const want = try dsv41.hostF32(try dsv41.attnDecode(c, md, l, r.q, r.win(), r.comps[0], r.picks[0], r.p0, SCALE, per));
                defer testing.allocator.free(want);
                testing.expectEqualSlices(f32, want, got[at..][0..want.len]) catch |e| {
                    std.debug.print("[dec] attn users: state {d} of {d} ({d} rows) differs from its own launch\n", .{ i, rs.len, r.rows });
                    return e;
                };
                at += want.len;
            }
            try testing.expectEqual(got.len, at);
        }
    };
    for ([_]usize{ 1, 2, 5, 16 }) |n| try Check.usersOwn(&sc, &m, &batch, &ly, rigs[0..n], periods);
    // A wide verify: every state 2, 3 or 4 rows (32, 48, 64 in all), then 1 to 4 rows a state.
    for ([_]usize{ 2, 3, 4, 0 }) |rows| {
        var verify: [16]*Rig = undefined;
        var vmade: usize = 0;
        defer for (verify[0..vmade]) |r| r.deinit();
        for (shapes, 0..) |sh, i| {
            verify[i] = try Rig.init(&sc, if (rows > 0) rows else 1 + i % 4, sh.nc, sh.k, 1, 1, sh.p0, 400 + 10 * i + rows);
            vmade += 1;
        }
        try Check.usersOwn(&sc, &m, &batch, &ly, &verify, periods);
    }
}

test "dsv41 dec attn: the declared launch is the wrapper's, byte for byte" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or !device.naxAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    var m = try todayModel();
    defer freeTodayModel(&m);
    var sc = Scope.init(a, mlx.gpuStream());
    defer sc.deinit();
    const kern = try build();
    defer _ = mlx.mlx_fast_metal_kernel_free(kern);
    inline for (.{ .{ 8, 6, 64, 512 }, .{ 8, 1, 16, 100 }, .{ 4, 3, 32, 0 } }) |c| {
        const cs = try a.create(kit.Case(DecAttn));
        defer {
            cs.deinit();
            a.destroy(cs);
        }
        cs.* = .init(a, &launch_decl, .{ .s = c[0] });
        try testing.expect(try cs.prepare(.{ .rows = c[1], .n = c[2], .k = c[3] }, .random, 7));
        try cs.run();
        const g = cs.p.g;
        const win: dsv41.Ring = .{ .buf = cs.args[1], .cap = g.cap, .width = HD };
        const p = (try run(&sc, kern, &m, cs.args[0], win, if (c[3] > 0) cs.args[2] else none, cs.args[3], g.p0, cs.args[5])) orelse return error.Declined;
        try testing.expectEqual(@as(c_int, c[0]), p.splits);
        var got: std.ArrayList(u8) = .empty;
        defer got.deinit(a);
        for ([_]A{ p.acc, p.m, p.l }) |x| {
            const h = try dsv41.hostF32(x);
            defer a.free(h);
            try got.appendSlice(a, std.mem.sliceAsBytes(h));
        }
        try testing.expectEqualSlices(u8, cs.rig.outputBytes(), got.items);
    }
    // The batch of states' launch through `usersPartials`.
    const users_kern = try buildUsers();
    defer _ = mlx.mlx_fast_metal_kernel_free(users_kern);
    inline for (.{ .{ 8, 5, 16, 512 }, .{ 4, 16, 16, 0 }, .{ 8, 32, 16, 512 } }) |c| {
        const cs = try a.create(kit.Case(DecAttnUsers));
        defer {
            cs.deinit();
            a.destroy(cs);
        }
        cs.* = .init(a, &users_decl, .{ .s = c[0] });
        try testing.expect(try cs.prepare(.{ .rows = c[1], .n = c[2], .k = c[3] }, .random, 7));
        try cs.run();
        var users: [USERS]User = undefined;
        const n = DecAttnUsers.states(c[1]);
        for (users[0..n], 0..) |*u, i| {
            const st = DecAttnUsers.state(cs.p, c[1], i);
            u.* = .{ .win = .{ .buf = cs.args[1 + i], .cap = cs.p.g.cap, .width = HD }, .p0 = st.p0, .rows = st.rows };
            if (c[3] > 0) {
                u.comp = cs.args[1 + USERS + i];
                u.topk = cs.args[1 + 2 * USERS + i];
            }
        }
        const up = (try usersPartials(&sc, users_kern, &m, cs.args[0], users[0..n], @floatCast(cs.p.g.scale))) orelse return error.Declined;
        try testing.expectEqual(@as(c_int, c[0]), up.p.splits);
        var got: std.ArrayList(u8) = .empty;
        defer got.deinit(a);
        for ([_]A{ up.p.acc, up.p.m, up.p.l }) |x| {
            const h = try dsv41.hostF32(x);
            defer a.free(h);
            try got.appendSlice(a, std.mem.sliceAsBytes(h));
        }
        try testing.expectEqualSlices(u8, cs.rig.outputBytes(), got.items);
    }
}

/// A dependent chain of decode steps for `decode.chainUs`: step i is fed by step i - 1, and a chain's arrays are freed
/// when the next one starts, so a long chain does not pin the allocator's buffers.
const TodayChain = struct {
    gpa: std.mem.Allocator,
    sc: Scope,
    m: *const dsv41.Dsv41Model,
    ly: *const dsv41.Layer,
    rig: *const Rig,
    q: A,

    pub fn step(self: *TodayChain, i: usize) !A {
        if (i == 0) {
            self.sc.deinit();
            self.sc = Scope.init(self.gpa, mlx.gpuStream());
            self.q = self.rig.q;
        }
        self.q = try dsv41.attnDecodeSplit(&self.sc, self.m, self.ly, self.q, self.rig.win(), self.rig.comps[i % self.rig.copies], self.rig.picks[i % self.rig.steps], self.rig.p0, SCALE, dsv41.attnSplits(WINDOW + self.rig.k), null);
        return self.q;
    }
};

/// This kernel's chain: the next step's scale input is the last step's weight sums, so each launch waits for the one
/// before it (the kernel reads only element 0 of it; the values are not meaningful).
const NewChain = struct {
    gpa: std.mem.Allocator,
    sc: Scope,
    kern: mlx.mlx_fast_metal_kernel,
    m: *const dsv41.Dsv41Model,
    rig: *const Rig,
    scal0: A,
    scal: A,

    pub fn step(self: *NewChain, i: usize) !A {
        if (i == 0) {
            self.sc.deinit();
            self.sc = Scope.init(self.gpa, mlx.gpuStream());
            self.scal = self.scal0;
        }
        const p = (try runRows(&self.sc, self.kern, self.m, self.rig.q, self.rig.win(), self.rig.comps[i % self.rig.copies], self.rig.picks[i % self.rig.steps], self.rig.p0, self.scal)) orelse return error.Declined;
        self.scal = p.l;
        return p.acc;
    }
};

/// The launch floor: a one-thread kernel in a dependent chain.
const NoopChain = struct {
    gpa: std.mem.Allocator,
    sc: Scope,
    kern: mlx.mlx_fast_metal_kernel,
    x0: A,
    x: A,

    pub fn step(self: *NoopChain, i: usize) !A {
        if (i == 0) {
            self.sc.deinit();
            self.sc = Scope.init(self.gpa, mlx.gpuStream());
            self.x = self.x0;
        }
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{1}, 1, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
        const iv = mlx.mlx_vector_array_new_data(&[_]A{self.x}, 1);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, self.kern, iv, cfg, self.sc.s));
        var o = mlx.mlx_array_new();
        self.x = try self.sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
        return self.x;
    }
};

test "dsv41 dec attn: ubench" {
    if (!decode.ubenchOn()) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or !device.naxAvailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    var m = try todayModel();
    defer freeTodayModel(&m);
    var ly: dsv41.Layer = undefined;
    const kern = try build();
    defer _ = mlx.mlx_fast_metal_kernel_free(kern);
    const noop = try dsv41.buildKernel("dsv41_dec_noop", &.{"x"}, &.{"out"}, "if (thread_position_in_grid.x == 0) out[0] = x[0] + 1.0f;", "");
    defer _ = mlx.mlx_fast_metal_kernel_free(noop);
    {
        var keep = Scope.init(gpa, mlx.gpuStream());
        defer keep.deinit();
        const x0 = try keep.keep(mlx.mlx_array_new_data(&[_]f32{1}, &[_]c_int{1}, 1, .float32));
        var chain: NoopChain = .{ .gpa = gpa, .sc = Scope.init(gpa, mlx.gpuStream()), .kern = noop, .x0 = x0, .x = x0 };
        defer chain.sc.deinit();
        std.debug.print("[dec-ubench] attn: a dependent one-thread launch is {d:.1} us a step\n", .{try decode.chainUs(&chain, 400)});
    }
    // Picks over a compressed-row buffer of 1k, 32k and 128k rows (copies of it cycle over 2 GB), then window only.
    for ([_]usize{ 512, 0 }) |k| for ([_]usize{ 1, 6 }) |R| for ([_]usize{ 1024, 32768, 131072 }) |ctx| {
        if (k == 0 and ctx != 1024) continue;
        var keep = Scope.init(gpa, mlx.gpuStream());
        defer keep.deinit();
        const copies = @max(2, @min(2000, (2 << 30) / (ctx * HD * 2)));
        const rig = try Rig.init(&keep, R, ctx, k, copies, 400, ctx, 5);
        defer rig.deinit();
        ly.sink = rig.sink;
        var today: TodayChain = .{ .gpa = gpa, .sc = Scope.init(gpa, mlx.gpuStream()), .m = &m, .ly = &ly, .rig = rig, .q = rig.q };
        defer today.sc.deinit();
        const scal0 = try keep.keep(mlx.mlx_array_new_data(&[_]f32{SCALE}, &[_]c_int{1}, 1, .float32));
        var new: NewChain = .{ .gpa = gpa, .sc = Scope.init(gpa, mlx.gpuStream()), .kern = kern, .m = &m, .rig = rig, .scal0 = scal0, .scal = scal0 };
        defer new.sc.deinit();
        const chain_us = try decode.chainUs(&today, 400);
        const us = try decode.chainUs(&new, 400);
        var name: [48]u8 = undefined;
        decode.report(try std.fmt.bufPrint(&name, "attn K={d} ctx={d}", .{ k, ctx }), R, us, @floatFromInt(R * k * HD * 2 + WINDOW * HD * 2 + R * HEADS * HD * 2), chain_us);
    };
}

/// The three partials of one launch as bytes, caller frees.
fn partialBytes(gpa: std.mem.Allocator, p: Partials) ![]u8 {
    var got: std.ArrayList(u8) = .empty;
    errdefer got.deinit(gpa);
    for ([_]A{ p.acc, p.m, p.l }) |x| {
        const h = try dsv41.hostF32(x);
        defer gpa.free(h);
        try got.appendSlice(gpa, std.mem.sliceAsBytes(h));
    }
    return got.toOwnedSlice(gpa);
}

test "dsv41 dec attn guard: each guarded text gives the kernel's partials byte for byte at 1 to 29 rows, the other op order does not (control); meter (DSV41_DEC_UBENCH)" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or !device.naxAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    var m = try todayModel();
    defer freeTodayModel(&m);
    const base = try build();
    defer _ = mlx.mlx_fast_metal_kernel_free(base);
    var kerns: [guards.len]mlx.mlx_fast_metal_kernel = undefined;
    var made: usize = 0;
    defer for (kerns[0..made]) |k| {
        _ = mlx.mlx_fast_metal_kernel_free(k);
    };
    inline for (guards) |g| {
        kerns[made] = try buildGuarded(g);
        made += 1;
    }
    // Full picks, few picks, the window alone.
    for ([_][3]usize{ .{ 512, 4096, 9000 }, .{ 100, 350, 700 }, .{ 0, 0, 300 } }) |c| for ([_]usize{ 1, 6, 15, 29 }) |R| {
        var sc = Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const rig = try Rig.init(&sc, R, c[1], c[0], 1, 1, c[2], 900 + R);
        defer rig.deinit();
        const scal = try sc.keep(mlx.mlx_array_new_data(&[_]f32{SCALE}, &[_]c_int{1}, 1, .float32));
        const want = try partialBytes(gpa, (try runRows(&sc, base, &m, rig.q, rig.win(), rig.comps[0], rig.picks[0], rig.p0, scal)) orelse return error.Declined);
        defer gpa.free(want);
        for (guards, kerns) |g, k| {
            const got = try partialBytes(gpa, (try runRows(&sc, k, &m, rig.q, rig.win(), rig.comps[0], rig.picks[0], rig.p0, scal)) orelse return error.Declined);
            defer gpa.free(got);
            const same = std.mem.eql(u8, want, got);
            if (same == g.plant) std.debug.print("[attn-guard] {s} K={d} R={d}: {s}\n", .{ g.name, c[0], R, if (same) "the other op order gave the same bytes" else "bytes differ" });
            try testing.expect(same != g.plant);
        }
    };
    std.debug.print("[attn-guard] {d} guarded texts equal the kernel's partials at 12 shapes; the control differs at each\n", .{guards.len - 1});
    if (!decode.ubenchOn()) return;
    for ([_]usize{ 512, 0 }) |k| for ([_]usize{ 1, 6, 15, 29 }) |R| {
        var keep = Scope.init(gpa, mlx.gpuStream());
        defer keep.deinit();
        const ctx: usize = 32768;
        const copies = @max(2, @min(2000, (2 << 30) / (ctx * HD * 2)));
        const rig = try Rig.init(&keep, R, ctx, k, if (k > 0) copies else 1, 400, ctx, 5);
        defer rig.deinit();
        const scal0 = try keep.keep(mlx.mlx_array_new_data(&[_]f32{SCALE}, &[_]c_int{1}, 1, .float32));
        var us: [guards.len]f64 = @splat(std.math.inf(f64));
        var base_us: f64 = std.math.inf(f64);
        // Arms in turn, twice: the least of each.
        for (0..2) |_| {
            var bc: NewChain = .{ .gpa = gpa, .sc = Scope.init(gpa, mlx.gpuStream()), .kern = base, .m = &m, .rig = rig, .scal0 = scal0, .scal = scal0 };
            defer bc.sc.deinit();
            base_us = @min(base_us, try decode.chainUs(&bc, 400));
            for (kerns[0 .. guards.len - 1], us[0 .. guards.len - 1]) |kk, *u| {
                var gc: NewChain = .{ .gpa = gpa, .sc = Scope.init(gpa, mlx.gpuStream()), .kern = kk, .m = &m, .rig = rig, .scal0 = scal0, .scal = scal0 };
                defer gc.sc.deinit();
                u.* = @min(u.*, try decode.chainUs(&gc, 400));
            }
        }
        std.debug.print("[attn-guard-meter] K={d} R={d} (64 heads): kernel {d:.1} us a step; gk {d:.1}, gn {d:.1}, gno {d:.1}, v {d:.1}, vgn {d:.1}, vgno {d:.1}\n", .{ k, R, base_us, us[0], us[1], us[2], us[3], us[4], us[5] });
    };
}
