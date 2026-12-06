//! The pipelined batched decode tick. Tick t+1 is built from tick t's sampled tokens while they are still on the GPU,
//! and tick t's tokens are read and published while t+1 runs. So the GPU never waits for the host to read tokens, check
//! stops or build the next graph. A row whose tick-t token stops it was forwarded once more by t+1. Its cache then gives
//! that row back, and the in-flight result is dropped.
//!
//! Each model's pipe (`Transformer.batch_pipe`) holds the in-flight tick's rows across scheduler passes. It reads a
//! row's slot only while that slot is in the current pass (`beforeTick`), because a finished slot can be freed between
//! passes and its address reused.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const env = @import("../../../env.zig");
const log = @import("../../../sdk/util/log.zig");
const generate_mod = @import("../generate.zig");
const Transformer = @import("../transformer.zig").Transformer;
const ForwardCtx = @import("../transformer.zig").ForwardCtx;
const Scheduler = @import("../scheduler.zig").Scheduler;
const Slot = @import("../slot.zig").Slot;
const tick = @import("tick.zig");
const verdict = @import("verdict.zig");
const finishSlot = @import("../finish.zig").finishSlot;
const batchedTickAction = @import("../spec/mtp_groups.zig").batchedTickAction;
const MAX_BATCH_GROUP = verdict.MAX_BATCH_GROUP;

var pipe_logged: bool = false; // one-shot log guard

pub const Pipe = struct {
    slots: []*Slot,
    /// Each row's `request_id` at launch. A freed slot's address can come back as another request.
    ids: []u64,
    /// Rows nobody reads again, because the slot left the pass or finished while this tick was in flight.
    dead: []bool,
    /// `[rows]` sampled tokens, dispatched and possibly still running.
    sampled: mlx.mlx_array,

    pub fn deinit(self: *Pipe, a: std.mem.Allocator) void {
        _ = mlx.mlx_array_free(self.sampled);
        a.free(self.slots);
        a.free(self.ids);
        a.free(self.dead);
    }

    fn rowOf(self: *const Pipe, slot: *const Slot) ?usize {
        for (self.slots, self.ids, self.dead, 0..) |s, id, d, i| {
            if (!d and s == slot and id == slot.request_id) return i;
        }
        return null;
    }
};

/// A pooled model's batch may run pipelined, when `MLX_SERVE_BATCH_PIPELINE` is on and the pool serves its rows.
fn modelPipelines(slot: *const Slot) bool {
    return env.notOff(.MLX_SERVE_BATCH_PIPELINE) and verdict.groupPools(slot);
}

/// A row the pipelined tick serves. It must be a plain row that needs nothing from the host between ticks. Grammar, a
/// forced reasoning or tool boundary, and MTP or planner state all do.
fn rowPipelines(slot: *const Slot) bool {
    const gen = if (slot.legacy_gen) |*g| g else return false;
    return gen.sampling.constraint == null and gen.sampling.think_bound == null and gen.sampling.tool_force == null and
        !slot.mtp_plain_tick and !gen.mtp_planner_owned;
}

/// At a decode tick's start, rows whose slot left the pass are marked dead. The pipe is flushed, its tokens read and
/// published now, unless every live row goes on in this tick's batched group.
pub fn beforeTick(sch: *Scheduler, active: []const *Slot) !void {
    var seen: [8]*Transformer = undefined;
    var ns: usize = 0;
    var live: std.AutoHashMapUnmanaged(*const Slot, u64) = .empty;
    defer live.deinit(sch.allocator);
    for (active) |slot| {
        const xfm = slot.model.transformer orelse continue;
        if (xfm.batch_pipe == null) continue;
        if (std.mem.indexOfScalar(*Transformer, seen[0..ns], xfm) != null) continue;
        if (live.count() == 0) for (active) |a| try live.put(sch.allocator, a, a.request_id);
        try beforeTickOf(sch, xfm, active.len, &live);
        if (ns < seen.len) {
            seen[ns] = xfm;
            ns += 1;
        }
    }
}

fn beforeTickOf(sch: *Scheduler, xfm: *Transformer, n_active: usize, live: *const std.AutoHashMapUnmanaged(*const Slot, u64)) !void {
    const p = if (xfm.batch_pipe) |*pp| pp else return;
    for (p.slots, p.ids, p.dead) |s, id, *d| {
        if (d.*) continue;
        d.* = if (live.get(s)) |rid| rid != id else true;
    }
    const active_len = n_active;
    const batched = active_len >= 2 or sch.force_batched;
    var keeps = batched and active_len <= MAX_BATCH_GROUP;
    var checked_model = false;
    if (keeps) for (p.slots, p.dead) |s, d| {
        if (d) continue;
        if (!checked_model) {
            checked_model = true;
            if (!modelPipelines(s)) {
                keeps = false;
                break;
            }
        }
        if (d) continue;
        if (@import("../scheduler.zig").batchVerdict(sch, s) != .ok or !rowPipelines(s)) {
            keeps = false;
            break;
        }
    };
    if (!keeps) try flush(sch, xfm);
}

/// Reads and publishes the pipe's tokens with no tick in flight behind it.
pub fn flush(sch: *Scheduler, xfm: *Transformer) !void {
    var p = xfm.batch_pipe orelse return;
    xfm.batch_pipe = null;
    defer p.deinit(xfm.allocator);
    try publishRows(sch, &p, null);
}

/// Flushes a pipe before a tick that is not pipelined touches any of its rows.
pub fn flushIfTouches(sch: *Scheduler, group: []const *Slot) !void {
    for (group) |s| {
        const xfm = s.model.transformer orelse continue;
        const p = if (xfm.batch_pipe) |*pp| pp else continue;
        if (p.rowOf(s) != null) try flush(sch, xfm);
    }
}

/// Whether `group` runs pipelined. It needs a pooled model and every row served (`rowPipelines`).
pub fn groupPipelines(group: []const *Slot) bool {
    if (group.len == 0 or !modelPipelines(group[0])) return false;
    for (group) |s| {
        if (!rowPipelines(s) or s.model != group[0].model) return false;
    }
    return true;
}

/// One pipelined tick over `group`. The rows the pipe carries forward their in-flight tokens, the others their host
/// tokens. The new tick's samples are dispatched, then the previous tick's are read and published.
pub fn runPipelinedTick(sch: *Scheduler, group: []*Slot) !void {
    var inner_err: ?anyerror = null;
    runInner(sch, group) catch |e| {
        inner_err = e;
    };
    mlx.checkErrorDecode() catch |mlx_err| {
        log.err("[scheduler] pipelined batched decode aborted: MLX failure ({s}) — failing all {d} slots in the group\n", .{ @errorName(mlx_err), group.len });
        for (group) |s| s.markError(@errorName(mlx_err));
        const xfm = group[0].model.transformer.?;
        if (xfm.batch_pipe) |*p| {
            p.deinit(xfm.allocator);
            xfm.batch_pipe = null;
        }
        return;
    };
    if (inner_err) |e| return e;
}

fn runInner(sch: *Scheduler, group: []*Slot) !void {
    const xfm: *Transformer = group[0].model.transformer.?;
    const a = xfm.allocator;
    const prev: ?*Pipe = if (xfm.batch_pipe) |*p| p else null;

    // Rows are the pipe's live rows in its order, then the newcomers.
    const rows = try a.alloc(*Slot, group.len);
    defer a.free(rows);
    var n: usize = 0;
    const from = try a.alloc(i32, group.len);
    defer a.free(from);
    var carried: usize = 0;
    const in_pipe = try a.alloc(bool, group.len);
    defer a.free(in_pipe);
    @memset(in_pipe, false);
    if (prev) |p| {
        var at: std.AutoHashMapUnmanaged(*const Slot, usize) = .empty;
        defer at.deinit(a);
        for (group, 0..) |g, i| try at.put(a, g, i);
        for (p.slots, p.ids, p.dead, 0..) |s, id, d, i| {
            if (d) continue;
            const gi = at.get(s) orelse continue;
            if (group[gi].request_id != id or s.state != .decoding) continue;
            in_pipe[gi] = true;
            rows[n] = s;
            from[n] = @intCast(i);
            n += 1;
            carried += 1;
        }
    }
    const host = try a.alloc(u32, group.len);
    defer a.free(host);
    var fresh: usize = 0;
    for (group, in_pipe) |s, carried_row| {
        if (carried_row) continue;
        if (!tick.joinRow(sch, s)) continue;
        rows[n] = s;
        host[fresh] = s.legacy_gen.?.next_token_id;
        fresh += 1;
        n += 1;
    }
    if (n == 0) {
        if (prev != null) try flush(sch, xfm);
        return;
    }

    // Tokens are the in-flight samples of the carried rows, still lazy, then the newcomers' host tokens.
    var ids = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids);
    {
        var parts: [2]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
        defer for (&parts) |*x| {
            _ = mlx.mlx_array_free(x.*);
        };
        var np: usize = 0;
        if (carried > 0) {
            const p = prev.?;
            const whole = carried == p.slots.len and for (from[0..carried], 0..) |f, i| {
                if (f != i) break false;
            } else true;
            if (whole) {
                try mlx.check(mlx.mlx_array_set(&parts[np], p.sampled));
            } else {
                const idx = mlx.mlx_array_new_data(from.ptr, &[_]c_int{@intCast(carried)}, 1, .int32);
                defer _ = mlx.mlx_array_free(idx);
                try mlx.check(mlx.mlx_take_axis(&parts[np], p.sampled, idx, 0, xfm.s));
            }
            np += 1;
        }
        if (fresh > 0) {
            parts[np] = mlx.mlx_array_new_data(host.ptr, &[_]c_int{@intCast(fresh)}, 1, .uint32);
            if (carried > 0) {
                var cast = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_astype(&cast, parts[np], mlx.mlx_array_dtype(parts[0]), xfm.s));
                _ = mlx.mlx_array_free(parts[np]);
                parts[np] = cast;
            }
            np += 1;
        }
        if (np == 1) {
            try mlx.check(mlx.mlx_array_set(&ids, parts[0]));
        } else {
            const vec = mlx.mlx_vector_array_new_data(&parts, 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            try mlx.check(mlx.mlx_concatenate_axis(&ids, vec, 0, xfm.s));
        }
    }

    const ctxs = try a.alloc(*ForwardCtx, n);
    defer a.free(ctxs);
    const offsets = try a.alloc(u32, n);
    defer a.free(offsets);
    for (rows[0..n], 0..) |s, i| {
        ctxs[i] = &s.legacy_gen.?.ctx;
        offsets[i] = @intCast(s.cache.step);
    }
    const logits = try xfm.forwardBatchedDecodeIds(ids, ctxs, offsets);
    defer _ = mlx.mlx_array_free(logits);
    for (rows[0..n]) |s| s.moe_seq_offset += 1;

    var params: [MAX_BATCH_GROUP]generate_mod.SamplingParams = undefined;
    for (rows[0..n], 0..) |s, i| params[i] = s.legacy_gen.?.sampling;
    const sampled = try generate_mod.sampleStackedLazy(logits, params[0..n], xfm.s);
    errdefer _ = mlx.mlx_array_free(sampled);
    for (rows[0..n], 0..) |s, i| s.legacy_gen.?.sampling.draw = params[i].draw;
    {
        const vec = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{sampled}, 1);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_async_eval(vec));
    }
    if (!pipe_logged) {
        pipe_logged = true;
        log.info("[batched] pipelined tick engaged (slots={d})\n", .{n});
    }

    var next: Pipe = .{
        .slots = try a.dupe(*Slot, rows[0..n]),
        .ids = try a.alloc(u64, n),
        .dead = try a.alloc(bool, n),
        .sampled = sampled,
    };
    for (rows[0..n], next.ids) |s, *id| id.* = s.request_id;
    @memset(next.dead, false);

    if (prev) |p| {
        var old = p.*;
        xfm.batch_pipe = null;
        defer old.deinit(a);
        publishRows(sch, &old, &next) catch |e| {
            next.deinit(a);
            return e;
        };
    }
    xfm.batch_pipe = next;
}

/// Reads `p`'s tokens and commits every live row. A row that stops while `inflight` forwarded it again gives that row
/// back, cache and position, and its in-flight result is dropped.
fn publishRows(sch: *Scheduler, p: *Pipe, inflight: ?*Pipe) !void {
    try mlx.check(mlx.mlx_array_eval(p.sampled));
    const data = mlx.mlx_array_data_uint32(p.sampled) orelse return error.MlxError;
    for (p.slots, p.dead, 0..) |s, d, i| {
        if (d or s.state != .decoding) continue;
        const act = batchedTickAction(s.cancelled.load(.acquire));
        const sampled: ?i32 = if (act.publish) @intCast(data[i]) else null;
        const reason = tick.commitPlainRow(s, sampled) orelse continue;
        if (inflight) |q| if (q.rowOf(s)) |j| {
            q.dead[j] = true;
            s.moe_seq_offset -= 1;
            s.cache.truncate(s.cache.step - 1, s.model.transformer.?.s) catch |e| {
                s.markError(@errorName(e));
                continue;
            };
        };
        finishSlot(sch, s, reason);
    }
}
