//! The DSpark draft's Markov chain in B + 1 launches (the plan is MLX-free in markov_plan.zig). The model's
//! draftRows hands `chain` the head's logits;
//! without it every draft position is five dependent op groups (a take, a [1, rank] x [rank, vocab] matmul in the
//! activation dtype, its cast, the add to the logits row, an argmax and its cast) and the confidence head's dot.
//!
//! The kernels (kernels/markov_*.metal): position k is one launch (`markov_step`). Each of its threadgroups first
//! reduces the previous position's threadgroup bests to that position's token (MLX's argmax order: NaN first, then the
//! larger value, then the lower index, a strict total order, so any reduction tree agrees), reads that token's
//! markov_embed row, and sums its rows of the bias as MLX's gemv sums them (lane, element order, the shuffle-down tree,
//! the round to the activation dtype), adds the logits row in f32 and keeps its best (value, index) pair. One more launch
//! (`markov_final`) reduces each position's pairs to its token and gives the confidence logit as MLX's dot_product does
//! (where every product of its dot is exact: `plan.confFused`). No host sync in between; the draft's one eval reads them.
//!
//! The bytes are the op chain's: the same products (exact: two 8- or 11-bit significands), sums in the same order, the
//! same roundings.
//!
//! An odd position reads the rows from the far end (zig-zag): the rows the position before read last are the ones the
//! system cache may still hold. Which rows a threadgroup sums does not change a row's bytes.

const std = @import("std");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../../sdk/util/log.zig");
const plan = @import("markov_plan.zig");

const A = mlx.mlx_array;

pub const header = kernelSource("plugins/deepseek_v41/kernels/markov_header.metal");
pub const step_source = kernelSource("plugins/deepseek_v41/kernels/markov_step.metal");
pub const final_source = kernelSource("plugins/deepseek_v41/kernels/markov_final.metal");
pub const shard_step_source = kernelSource("plugins/deepseek_v41/kernels/markov_shard_step.metal");
pub const shard_best_source = kernelSource("plugins/deepseek_v41/kernels/markov_shard_best.metal");
pub const shard_final_source = kernelSource("plugins/deepseek_v41/kernels/markov_shard_final.metal");

var step_kernel: ?mlx.mlx_fast_metal_kernel = null;
var final_kernel: ?mlx.mlx_fast_metal_kernel = null;
var shard_kernels: ?[3]mlx.mlx_fast_metal_kernel = null;
/// The confidence head whose weights were checked (`plan.exact16`) and the answer.
var conf_seen: ?*anyopaque = null;
var conf_exact: bool = false;
var refusal_said: bool = false;

/// A draft's inputs, the model's arrays.
pub const In = struct {
    /// f32 [B, vocab]: the head's logits
    logits: A,
    /// [B, dim]: the last stage's collapse
    hout: A,
    /// int32 [1]: the token before position 0
    t1: A,
    /// markov_embed [vocab, rank] and markov_head [vocab, rank] (the activation dtype)
    emb: A,
    mh: A,
    /// f32 [1, dim + rank]: the confidence head
    cw: A,
    want_conf: bool,
    /// the biased rows too (the sampled path's)
    keep: bool,
};

/// New arrays, the caller's to free: the tokens (int32 [B]), the confidence logits (f32 [B], `want_conf` and
/// `plan.confFused`), the biased rows (f32 [B, vocab], `keep`).
pub const Out = struct {
    toks: A,
    conf: ?A = null,
    rows: ?A = null,
};

fn dt(x: A) plan.Dt {
    return switch (mlx.mlx_array_dtype(x)) {
        .bfloat16 => .bf16,
        .float16 => .f16,
        .float32 => .f32,
        else => .other,
    };
}

fn dimOf(x: A, axis: usize) usize {
    const sh = mlx.getShape(x);
    return if (axis < sh.len) @intCast(sh[axis]) else 0;
}

fn buildKernel(name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, src: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new(name, iv, ov, src, header, true, false);
    if (k.ctx == null) return error.MarkovKernel;
    return k;
}

fn kernels() !struct { step: mlx.mlx_fast_metal_kernel, final: mlx.mlx_fast_metal_kernel } {
    if (step_kernel == null) step_kernel = try buildKernel("dsv41_markov_step", &.{ "lg", "emb", "mh", "t1", "pin" }, &.{ "pout", "row" }, step_source);
    if (final_kernel == null) final_kernel = try buildKernel("dsv41_markov_final", &.{ "parts", "t1", "hout", "emb", "cw" }, &.{ "toks", "conf" }, final_source);
    return .{ .step = step_kernel.?, .final = final_kernel.? };
}

fn shardKernels() ![3]mlx.mlx_fast_metal_kernel {
    if (shard_kernels == null) shard_kernels = .{
        try buildKernel("dsv41_markov_shard_step", &.{ "lg", "emb", "mh", "t1", "gin", "tin" }, &.{ "pout", "tout" }, shard_step_source),
        try buildKernel("dsv41_markov_shard_best", &.{"pin"}, &.{"best"}, shard_best_source),
        try buildKernel("dsv41_markov_shard_final", &.{ "gin", "tin", "t1", "hout", "emb", "cw" }, &.{ "toks", "conf" }, shard_final_source),
    };
    return shard_kernels.?;
}

/// Whether the confidence head's weights are all 16-bit floats' values, checked once per head.
fn confExact(cw: A) !bool {
    if (conf_seen == cw.ctx) return conf_exact;
    try mlx.check(mlx.mlx_array_eval(cw));
    const n = mlx.mlx_array_size(cw);
    const data = mlx.mlx_array_data_float32(cw) orelse return error.NoData;
    conf_exact = plan.exact16(data[0..n]);
    conf_seen = cw.ctx;
    log.info("deepseek_v41: Markov chain: the confidence head's {d} weights are {s}\n", .{ n, if (conf_exact) "16-bit floats' values: its logit is the last kernel's" else "not all 16-bit floats' values: its logit stays on MLX's ops" });
    return conf_exact;
}

fn apply(kern: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config, ins: []const A, s: mlx.mlx_stream, out: []A) !void {
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    for (out, 0..) |*o, i| {
        o.* = mlx.mlx_array_new();
        mlx.check(mlx.mlx_vector_array_get(o, ov, i)) catch |e| {
            for (out[0 .. i + 1]) |x| _ = mlx.mlx_array_free(x);
            return e;
        };
    }
}

fn ci(v: usize) c_int {
    return @intCast(v);
}

/// The fused chain's arrays for one draft (lazy), or null where `plan.refusal` keeps the op chain.
pub fn chain(s: mlx.mlx_stream, in: In) !?Out {
    const sh: plan.Shape = .{
        .act = dt(in.mh),
        .embed = dt(in.emb),
        .hout = dt(in.hout),
        .vocab = dimOf(in.mh, 0),
        .rank = dimOf(in.mh, 1),
        .dim = dimOf(in.hout, 1),
        .block = dimOf(in.logits, 0),
    };
    if (plan.refusal(sh)) |r| {
        if (!refusal_said) log.info("deepseek_v41: Markov chain: the draft keeps the op chain ({s})\n", .{@tagName(r)});
        refusal_said = true;
        return null;
    }
    if (dimOf(in.emb, 0) != sh.vocab or dimOf(in.emb, 1) != sh.rank or dimOf(in.logits, 1) != sh.vocab or dimOf(in.hout, 0) != sh.block) return error.MarkovShape;
    const k = try kernels();
    const conf = in.want_conf and plan.confFused(sh, try confExact(in.cw));
    const B = sh.block;
    const V = sh.vocab;
    const nt = plan.step_groups;
    const act = mlx.mlx_array_dtype(in.mh);
    const edt = mlx.mlx_array_dtype(in.emb);
    // position 0's pin, never read: 8 elements, so MLX binds it in the device address space as every later pin
    const zero8: [8]u32 = @splat(0);
    var pin = mlx.mlx_array_new_data(&zero8, &[_]c_int{8}, 1, .uint32);
    defer _ = mlx.mlx_array_free(pin);
    var rows: [plan.max_block]A = undefined;
    var n_rows: usize = 0;
    defer for (rows[0..n_rows]) |r| {
        _ = mlx.mlx_array_free(r);
    };
    for (0..B) |p| {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ci((p + 1) * nt * 2)}, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ci(if (in.keep) V else 1)}, 1, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(nt * plan.step_threads), 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(plan.step_threads), 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", act));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "E", edt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "R", ci(sh.rank)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "V", ci(V)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", ci(p)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NT", ci(nt)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "KEEP", if (in.keep) 1 else 0));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ZZ", 1));
        var o: [2]A = undefined;
        try apply(k.step, cfg, &.{ in.logits, in.emb, in.mh, in.t1, pin }, s, &o);
        _ = mlx.mlx_array_free(pin);
        pin = o[0];
        if (in.keep) {
            rows[n_rows] = o[1];
            n_rows += 1;
        } else _ = mlx.mlx_array_free(o[1]);
    }
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ci(B)}, 1, .int32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ci(if (conf) B else 1)}, 1, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(plan.final_threads), ci(B), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(plan.final_threads), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "B", ci(B)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NT", ci(nt)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", ci(sh.dim)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "R", ci(sh.rank)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "H", mlx.mlx_array_dtype(in.hout)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "E", edt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "CONF", if (conf) 1 else 0));
    var f: [2]A = undefined;
    try apply(k.final, cfg, &.{ pin, in.t1, in.hout, in.emb, in.cw }, s, &f);
    var out: Out = .{ .toks = f[0] };
    errdefer {
        _ = mlx.mlx_array_free(out.toks);
        if (out.conf) |x| _ = mlx.mlx_array_free(x);
    }
    if (conf) out.conf = f[1] else _ = mlx.mlx_array_free(f[1]);
    if (in.keep) {
        const vec = mlx.mlx_vector_array_new_data(&rows, n_rows);
        defer _ = mlx.mlx_vector_array_free(vec);
        var r = mlx.mlx_array_new();
        mlx.check(mlx.mlx_stack_axis(&r, vec, 0, s)) catch |e| {
            _ = mlx.mlx_array_free(r);
            return e;
        };
        out.rows = r;
    }
    return out;
}

/// A tensor rank's draft inputs: this rank's head logits and markov_head rows, the rest as `In` (no biased rows: a
/// sharded draft has no whole row to keep).
pub const ShardIn = struct {
    /// f32 [B, rows]: this rank's head logits
    logits: A,
    hout: A,
    t1: A,
    /// markov_embed [vocab, rank], every rank's whole
    emb: A,
    /// markov_head's rows [lo, lo + rows) [rows, rank]
    mh: A,
    cw: A,
    want_conf: bool,
    lo: usize,
    /// the ranks, and the gather of each rank's [1, 2] (value, id) best in rank order, `[size, 2]`
    size: usize,
    gather: *const fn (A) anyerror!A,
};

var shard_refusal_said: bool = false;

/// A one-state draft's chain on a tensor rank in 2 B + 1 launches and the op chain's B gathers (the same shapes, so a
/// rank on the op chain pairs with it): position k's step kernel reads the ranks' bests of position k - 1 and gives its
/// threadgroups' pairs over this rank's rows, the next kernel this rank's best as the op chain's `[max, argmax + lo]`,
/// the gather every rank's. Null where the op chain keeps the draft (`plan.refusal`, or a confidence logit the last
/// kernel cannot give).
pub fn chainShard(s: mlx.mlx_stream, in: ShardIn) !?Out {
    const sh: plan.Shape = .{
        .act = dt(in.mh),
        .embed = dt(in.emb),
        .hout = dt(in.hout),
        .vocab = dimOf(in.mh, 0),
        .rank = dimOf(in.mh, 1),
        .dim = dimOf(in.hout, 1),
        .block = dimOf(in.logits, 0),
    };
    const why: ?[]const u8 = if (plan.refusal(sh)) |r| @tagName(r) else if (in.want_conf and !plan.confFused(sh, try confExact(in.cw))) "confidence" else if (in.size == 0) "ranks" else null;
    if (why) |w| {
        if (!shard_refusal_said) log.info("deepseek_v41: Markov chain: a tensor rank's draft keeps the op chain ({s})\n", .{w});
        shard_refusal_said = true;
        return null;
    }
    if (dimOf(in.emb, 0) < in.lo + sh.vocab or dimOf(in.emb, 1) != sh.rank or dimOf(in.logits, 1) != sh.vocab or dimOf(in.hout, 0) != sh.block) return error.MarkovShape;
    const k = try shardKernels();
    const B = sh.block;
    const nt = plan.step_groups;
    const act = mlx.mlx_array_dtype(in.mh);
    const edt = mlx.mlx_array_dtype(in.emb);
    // Position 0's gathered pairs and the tokens before position 1, never read.
    var gin = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gin);
    try mlx.check(mlx.mlx_zeros(&gin, &[_]c_int{ ci(in.size), 2 }, 2, .float32, s));
    var tin = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tin);
    try mlx.check(mlx.mlx_zeros(&tin, &[_]c_int{1}, 1, .int32, s));
    for (0..B) |p| {
        var o: [2]A = undefined;
        {
            const cfg = mlx.mlx_fast_metal_kernel_config_new();
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ci(nt * 2)}, 1, .uint32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ci(@max(p, 1))}, 1, .int32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(nt * plan.step_threads), 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(plan.step_threads), 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", act));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "E", edt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "R", ci(sh.rank)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "V", ci(sh.vocab)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", ci(p)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NT", ci(nt)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "S", ci(in.size)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ZZ", 1));
            try apply(k[0], cfg, &.{ in.logits, in.emb, in.mh, in.t1, gin, tin }, s, &o);
        }
        _ = mlx.mlx_array_free(tin);
        tin = o[1];
        defer _ = mlx.mlx_array_free(o[0]);
        var best: [1]A = undefined;
        {
            const cfg = mlx.mlx_fast_metal_kernel_config_new();
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, 2 }, 2, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(plan.step_threads), 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(plan.step_threads), 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NT", ci(nt)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "LO", ci(in.lo)));
            try apply(k[1], cfg, &.{o[0]}, s, &best);
        }
        defer _ = mlx.mlx_array_free(best[0]);
        const g = try in.gather(best[0]);
        _ = mlx.mlx_array_free(gin);
        gin = g;
    }
    const conf = in.want_conf;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ci(B)}, 1, .int32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ci(if (conf) B else 1)}, 1, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(plan.final_threads), ci(B), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(plan.final_threads), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "B", ci(B)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "S", ci(in.size)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", ci(sh.dim)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "R", ci(sh.rank)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "H", mlx.mlx_array_dtype(in.hout)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "E", edt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "CONF", if (conf) 1 else 0));
    var f: [2]A = undefined;
    try apply(k[2], cfg, &.{ gin, tin, in.t1, in.hout, in.emb, in.cw }, s, &f);
    if (conf) return .{ .toks = f[0], .conf = f[1] };
    _ = mlx.mlx_array_free(f[1]);
    return .{ .toks = f[0] };
}

/// `warmShard`'s stand-in for the gathers: this rank's pair `warm_ranks` times, the gather's shape and dtype.
var warm_ranks: usize = 0;
var warm_stream: ?mlx.mlx_stream = null;
fn warmGather(x: A) anyerror!A {
    var o = mlx.mlx_array_new();
    mlx.check(mlx.mlx_tile(&o, x, &[_]c_int{ ci(warm_ranks), 1 }, 2, warm_stream.?)) catch |e| {
        _ = mlx.mlx_array_free(o);
        return e;
    };
    return o;
}

/// `chainShard`'s kernels compiled at load (a 16-user warm-up never drafts alone): one chain over zero logits with and
/// without the confidence logits, its gathers stood in by this rank's own pair, so every launch is a served one's.
pub fn warmShard(s: mlx.mlx_stream, emb: A, mh: A, cw: A, hout_dtype: mlx.mlx_dtype, block: usize, dim: usize, lo: usize, size: usize) !void {
    if (block == 0) return;
    var lg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lg);
    try mlx.check(mlx.mlx_zeros(&lg, &[_]c_int{ ci(block), ci(dimOf(mh, 0)) }, 2, .float32, s));
    var hout = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(hout);
    try mlx.check(mlx.mlx_zeros(&hout, &[_]c_int{ ci(block), ci(dim) }, 2, hout_dtype, s));
    const zero: i32 = 0;
    const t1 = mlx.mlx_array_new_data(&zero, &[_]c_int{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(t1);
    warm_ranks = size;
    warm_stream = s;
    for ([_]bool{ true, false }) |conf| {
        const o = (try chainShard(s, .{ .logits = lg, .hout = hout, .t1 = t1, .emb = emb, .mh = mh, .cw = cw, .want_conf = conf, .lo = lo, .size = size, .gather = &warmGather })) orelse continue;
        defer {
            _ = mlx.mlx_array_free(o.toks);
            if (o.conf) |x| _ = mlx.mlx_array_free(x);
        }
        var ev: [2]A = .{ o.toks, o.conf orelse o.toks };
        const vec = mlx.mlx_vector_array_new_data(&ev, ev.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_eval(vec));
    }
}

/// MLX builds a custom kernel's library at its first launch, one per template instance (B step kernels and the last
/// one: a few tens of ms each). At load, one chain over zero logits builds the ones `m`'s drafts run, so the first draft
/// runs at speed.
pub fn warm(s: mlx.mlx_stream, emb: A, mh: A, cw: A, hout_dtype: mlx.mlx_dtype, block: usize, dim: usize, want_conf: bool) !void {
    if (block == 0) return;
    var lg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lg);
    try mlx.check(mlx.mlx_zeros(&lg, &[_]c_int{ ci(block), ci(dimOf(mh, 0)) }, 2, .float32, s));
    var hout = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(hout);
    try mlx.check(mlx.mlx_zeros(&hout, &[_]c_int{ ci(block), ci(dim) }, 2, hout_dtype, s));
    const zero: i32 = 0;
    const t1 = mlx.mlx_array_new_data(&zero, &[_]c_int{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(t1);
    const o = (try chain(s, .{ .logits = lg, .hout = hout, .t1 = t1, .emb = emb, .mh = mh, .cw = cw, .want_conf = want_conf, .keep = false })) orelse return;
    defer {
        _ = mlx.mlx_array_free(o.toks);
        if (o.conf) |x| _ = mlx.mlx_array_free(x);
        if (o.rows) |x| _ = mlx.mlx_array_free(x);
    }
    var ev: [3]A = .{ o.toks, o.conf orelse o.toks, o.rows orelse o.toks };
    const vec = mlx.mlx_vector_array_new_data(&ev, ev.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_eval(vec));
}
