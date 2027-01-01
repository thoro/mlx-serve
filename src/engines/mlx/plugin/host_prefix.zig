//! Prompt states of a model whose KV and recurrent layers the host keeps, behind the `AuxHooks` a module plugin
//! supplies itself. A tensor group's ranks each hold their own part, so the prefix cache mirrors both the same way.
const std = @import("std");
const abi = @import("../../../abi/plugin.zig");
const mlx = @import("../../../mlx/ffi.zig");
const cache_ops = @import("../kv/cache_ops.zig");
const KVCache = @import("../kv/cache.zig").KVCache;
const KVCacheSnapshot = @import("../kv/cache.zig").KVCacheSnapshot;
const ssm = @import("../ssm/entry.zig");
const checkpoint = @import("../ssm/checkpoint.zig");
const log = @import("../../../sdk/util/log.zig");
const ssmSnapshotBackoff = @import("../generate/prefill_chunk.zig").ssmSnapshotBackoff;

const HostPrefix = @This();

allocator: std.mem.Allocator,
s: mlx.mlx_stream,
live: std.AutoHashMapUnmanaged(u32, Live) = .empty,
/// Every state handed out and not yet freed.
kept: std.ArrayList(*Snapshot) = .empty,
/// Names the buffers that states which came back from one slot share.
shares: u64 = 0,
/// Every rank's model reads a prompt's end in one step and files the state it passes on the way (`Caps.folds_prompt_tail`).
folds: bool = false,

const Live = struct {
    at: cache_ops.Slot,
    /// The prompt whose state is wanted; empty once it is handed over, or for none.
    prompt: []u32 = &.{},
    /// Where that state stands, 0 before a step reached it. The KV rows up to here stay in the live cache, so only what
    /// the next step replaces is held: the recurrent states, and the whole cache where a ring may drop rows.
    n: usize = 0,
    states: []ssm.SSMCacheEntrySnapshot = &.{},
    rings: ?KVCacheSnapshot = null,
};

const Snapshot = struct {
    allocator: std.mem.Allocator,
    ids: []u32,
    kv: KVCacheSnapshot,
    ssm: []ssm.SSMCacheEntrySnapshot,
    /// What it was billed when it was taken.
    size: u64 = 0,
    /// The slot that goes on in its KV rows (`KVCacheSnapshot.lend`). They come back when that slot ends or starts over, or
    /// when another one asks for them.
    lent: ?u32 = null,
    share: u64 = 0,
    /// `mlx.errorCount` when the rows were lent: after one more nothing says what they hold.
    errors: u64 = 0,
    /// Its rows did not come back whole.
    lost: bool = false,
    /// Its rows came back as a copy of its own, which no other state shares.
    apart: bool = false,

    fn from(h: abi.Handle) *Snapshot {
        return @ptrCast(@alignCast(h.?));
    }

    fn destroy(snap: *Snapshot) void {
        const a = snap.allocator;
        snap.kv.deinit();
        for (snap.ssm) |*e| ssm.ssmSnapshotDeinit(e);
        a.free(snap.ssm);
        a.free(snap.ids);
        a.destroy(snap);
    }

    /// KV rows can be dropped off the end; `truncate` refuses a ring whose window is gone there. A recurrent state
    /// stands only where it was taken.
    fn holds(snap: *const Snapshot, pos: u64) bool {
        if (snap.lost) return false;
        if (pos == snap.ids.len) return true;
        return pos > 0 and pos < snap.ids.len and snap.ssm.len == 0;
    }

    fn bytes(snap: *const Snapshot) u64 {
        var total = snap.kv.bytes();
        for (snap.ssm) |e| for ([_]mlx.mlx_array{ e.conv_state, e.ssm_state, e.aux_state, e.qsa_pooled }) |a| {
            total += ssm.arrayBytes(a);
        };
        return total;
    }
};

pub fn deinit(h: *HostPrefix) void {
    var it = h.live.valueIterator();
    while (it.next()) |l| h.disarm(l);
    h.live.deinit(h.allocator);
    h.kept.deinit(h.allocator);
}

fn disarm(h: *HostPrefix, l: *Live) void {
    h.allocator.free(l.prompt);
    for (l.states) |*e| ssm.ssmSnapshotDeinit(e);
    h.allocator.free(l.states);
    if (l.rings) |*kv| kv.deinit();
    l.* = .{ .at = l.at };
}

/// Names the caches `slot` runs in, before its prompt is restored or begun.
pub fn bind(h: *HostPrefix, slot: u32, at: cache_ops.Slot) !void {
    const e = try h.live.getOrPut(h.allocator, slot);
    if (e.found_existing) e.value_ptr.at = at else e.value_ptr.* = .{ .at = at };
}

pub fn release(h: *HostPrefix, slot: u32) void {
    h.giveBack(slot);
    var e = h.live.fetchRemove(slot) orelse return;
    h.disarm(&e.value);
}

/// The caches of `slot` moved.
pub fn rebind(h: *HostPrefix, slot: u32, at: cache_ops.Slot) void {
    if (h.live.getPtr(slot)) |l| l.at = at;
}

/// Every state whose rows `slot` runs in shares them again, before its caches are emptied, freed or shared.
pub fn giveBack(h: *HostPrefix, slot: u32) void {
    const l = h.live.getPtr(slot) orelse return;
    // Older turns have rings of their own but borrowed the same full rows. Don't copy those rows out
    // for each turn just before the next request borrows them all again.
    var longest: usize = 0;
    if (hasRing(&l.at)) for (h.kept.items) |snap| {
        if (snap.lent == slot and !snap.lost and snap.errors == mlx.errorCount()) longest = @max(longest, snap.ids.len);
    };
    h.shares += 1;
    for (h.kept.items) |snap| {
        if (snap.lent != slot) continue;
        snap.lent = null;
        snap.share = h.shares;
        snap.apart = snap.kv.reclaimShared(l.at.kv, snap.ids.len, longest, h.s) catch lost: {
            snap.lost = true;
            break :lost true;
        };
        if (snap.errors != mlx.errorCount()) snap.lost = true;
    }
}

/// `slot` stands at `pos` in the rows of `snap` and only appends: it and the states in the same buffers that end no
/// later leave them to the slot. One that ends later keeps its hold, and the slot's first append copies.
fn lend(h: *HostPrefix, slot: u32, snap: *const Snapshot, pos: usize) void {
    const l = h.live.getPtr(slot) orelse return;
    for (h.kept.items) |k| {
        if (k != snap and (snap.share == 0 or k.share != snap.share)) continue;
        if (k.lent != null or k.lost or k.ids.len > pos) continue;
        k.kv.lend(l.at.kv);
        k.lent = slot;
        k.errors = mlx.errorCount();
    }
    // No owner is left to copy for, or MLX sees that one is.
    if (snap.lent == slot) for (l.at.kv.entries) |*e| if (e.window == 0 and e.prefix_len == 0) {
        e.shared_view = false;
        e.shared_rows = 0;
    };
}

/// Where a prompt's state is wanted: as far before its end as the generator holds a recurrent model's checkpoint, since
/// the next turn often leaves the prompt within its last tokens.
pub fn target(prompt_len: usize) usize {
    return prompt_len - 1 - ssmSnapshotBackoff(true, prompt_len - 1, false);
}

/// Called before every step of `slot`, which starts at `pos`. The first one at or past the target fixes the state: a KV
/// cache can be cut back to it, a recurrent layer or a ring stands where it is.
pub fn reach(h: *HostPrefix, slot: u32, at: *const cache_ops.Slot, pos: usize) void {
    const l = h.live.getPtr(slot) orelse return;
    if (l.prompt.len == 0 or l.n != 0) return;
    const want = target(l.prompt.len);
    if (pos < want) return;
    if (pos >= l.prompt.len) return h.disarm(l);
    h.fix(l, at, want, pos) catch h.disarm(l);
}

/// One step of a model that `folds` past its prompt's target, and the state taken there: a recurrent model files it, KV
/// rows are cut back to it.
pub const Fold = struct {
    l: *Live,
    spans: [2]u64,
    at: cache_ops.Slot,
    handles: [1]abi.Handle = undefined,
    filed: std.ArrayList(checkpoint.SSMCheckpoint) = .empty,
    files: checkpoint.PromptCheckpoints = undefined,
    sink: cache_ops.CheckpointSink = undefined,
};

/// Where the step `f` runs past its prompt's target and to the prompt's end, asks the model for the state at the target;
/// `keep` takes it after the step. Each rank holds the prompt and sees the same steps, so all of them ask for the same
/// place, and none does when rank zero reads the last token alone.
pub fn fold(h: *HostPrefix, f: *abi.Forward, into: *Fold) bool {
    f.prompt_spans = .{};
    f.ssm_checkpoints = .{};
    const l = h.live.getPtr(f.slots.slice()[0]) orelse return false;
    const pos: usize = f.positions.slice()[0];
    if (l.prompt.len <= pos + 1 or l.n != 0) return false;
    // The end of the generator's chunk loop, which reads a restored rest within the backoff as one span.
    const rest = l.prompt.len - 1 - pos;
    const at: *const cache_ops.Slot = @ptrCast(@alignCast(f.caches.slice()[0].?));
    // Without recurrent layers that loop holds nothing back, and a ring stands where `fix` leaves it.
    const want = pos + rest - if (at.ssm.len == 0 and hasRing(at)) 0 else ssmSnapshotBackoff(true, rest, pos != 0);
    const end = pos + f.rows;
    if (want == pos or want >= end or end != l.prompt.len) return false;
    into.* = .{ .l = l, .spans = .{ want, end }, .at = at.* };
    f.prompt_spans = .of(&into.spans);
    // KV rows alone are cut back to the target.
    if (at.ssm.len == 0) return true;
    into.files = .{ .allocator = h.allocator, .list = &into.filed, .positions = into.spans[0..1], .layers = at.ssm.len, .s = h.s };
    into.sink = into.files.sink();
    into.at.checkpoints = &into.sink;
    into.handles = .{into.at.handle()};
    f.caches = .of(&into.handles);
    f.ssm_checkpoints = .of(into.spans[0..1]);
    return true;
}

/// Ends a `fold`'s step. A prompt whose state the model did not file is not kept, nor one whose step failed.
pub fn keep(h: *HostPrefix, from: *Fold, ok: bool) void {
    defer {
        for (from.filed.items) |*cp| cp.deinit(h.allocator);
        from.filed.deinit(h.allocator);
    }
    if (!ok) return h.disarm(from.l);
    if (from.at.ssm.len != 0) {
        const cp = from.filed.pop() orelse {
            log.warn("[prefill] no state was filed at {d}: the prompt is not saved\n", .{from.spans[0]});
            return h.disarm(from.l);
        };
        from.l.states = cp.layers;
    } else if (hasRing(&from.at)) {
        // The next append may drop a ring's rows, so its state is held from here on. It has rows past the target, which a
        // restore cuts off while the window behind the cut is there.
        var kv = ringsOf(from.at.kv) catch return h.disarm(from.l);
        if (kv.ringFloor() > from.spans[0]) {
            kv.deinit();
            return h.disarm(from.l);
        }
        from.l.rings = kv;
    }
    from.l.n = @intCast(from.spans[0]);
}

/// Whether `slot`'s state can be taken where it stands, without a step: KV rows alone, and a ring that fixes the place.
pub fn standsStill(h: *const HostPrefix, slot: u32) bool {
    const l = h.live.getPtr(slot) orelse return false;
    return l.at.ssm.len == 0 and hasRing(&l.at);
}

fn hasRing(at: *const cache_ops.Slot) bool {
    return for (at.kv.entries) |e| {
        if (e.window != 0) break true;
    } else false;
}

fn fix(h: *HostPrefix, l: *Live, at: *const cache_ops.Slot, want: usize, pos: usize) !void {
    const ringed = hasRing(at);
    if (ringed) l.rings = try ringsOf(at.kv);
    l.states = try h.allocator.alloc(ssm.SSMCacheEntrySnapshot, at.ssm.len);
    for (l.states, at.ssm) |*d, *e| d.* = ssm.ssmSnapshot(e);
    l.n = if (ringed or at.ssm.len != 0) pos else want;
}

/// `kv` as it stands, the layers that keep every row left to it.
fn ringsOf(kv: *const KVCache) !KVCacheSnapshot {
    var out = try kv.snapshot();
    out.lend(kv);
    return out;
}

/// The state of `l`'s prompt, which it gives up. Its slot goes on in the KV rows and gives them back (`giveBack`).
fn take(h: *HostPrefix, slot: u32, l: *Live) !*Snapshot {
    const a = h.allocator;
    const snap = try a.create(Snapshot);
    errdefer a.destroy(snap);
    const ids = try a.dupe(u32, l.prompt[0..l.n]);
    errdefer a.free(ids);
    try h.kept.ensureUnusedCapacity(a, 1);
    if (l.rings == null) l.rings = try ringsOf(l.at.kv);
    try l.rings.?.tightenRings(l.n, h.s);
    snap.* = .{ .allocator = a, .ids = ids, .kv = l.rings.?, .ssm = l.states };
    l.rings = null;
    l.states = &.{};
    h.kept.appendAssumeCapacity(snap);
    // Billed with the rows it gets back.
    snap.size = snap.bytes() + snap.kv.lentBytes(l.at.kv);
    snap.lent = slot;
    snap.errors = mlx.errorCount();
    return snap;
}

fn install(h: *HostPrefix, slot: u32, snap: *Snapshot, pos: usize) !void {
    h.giveBack(slot);
    if (snap.lent) |other| h.giveBack(other);
    if (snap.lost) return error.RowsGone;
    const at = h.live.getPtr(slot).?.at;
    if (at.kv.entries.len != snap.kv.entries.len or at.ssm.len != snap.ssm.len) return error.CacheShapeMismatch;
    try at.kv.restore(&snap.kv);
    try at.kv.truncate(pos, h.s);
    for (at.ssm, snap.ssm) |*e, *from| {
        ssm.ssmFreeSpecCapture(e);
        try ssm.ssmRestore(e, from);
    }
    h.lend(slot, snap, pos);
}

fn clear(at: cache_ops.Slot) !void {
    try at.kv.reinit(@intCast(at.kv.entries.len), at.kv.config);
    const empty: ssm.SSMCacheEntrySnapshot = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false };
    for (at.ssm) |*e| {
        ssm.ssmFreeSpecCapture(e);
        try ssm.ssmRestore(e, &empty);
    }
}

fn keyOf(ids: []const u32) u64 {
    return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(ids));
}

const Hooks = struct {
    const Verdict = abi.Verdict;

    fn host(m: *anyopaque) *HostPrefix {
        return @ptrCast(@alignCast(m));
    }

    fn unsupported() Verdict {
        return .refuse(.unsupported, "the host's prompt states stay in memory");
    }

    fn reserve(_: *anyopaque, _: u32, _: u64) callconv(.c) Verdict {
        return .ok;
    }

    fn commit(_: *anyopaque, _: u32, _: u64) callconv(.c) Verdict {
        return .ok;
    }

    fn snapshot(m: *anyopaque, slot: u32, out: *abi.Handle) callconv(.c) Verdict {
        out.* = null;
        const h = host(m);
        const l = h.live.getPtr(slot) orelse return .ok;
        if (l.n == 0) return .ok;
        defer h.disarm(l);
        out.* = h.take(slot, l) catch return .refuse(.failed, "no memory for the prompt state");
        return .ok;
    }

    fn restoreAt(m: *anyopaque, slot: u32, snap: abi.Handle, pos: u64) callconv(.c) Verdict {
        const h = host(m);
        const from = Snapshot.from(snap);
        if (!h.live.contains(slot)) return .refuse(.unsupported, "no caches are named for this slot");
        if (!from.holds(pos)) return .refuse(.unsupported, "a prompt state is restored where it was taken");
        h.install(slot, from, pos) catch return .refuse(.unsupported, "the caches did not take the prompt state");
        return .ok;
    }

    fn slice(_: *anyopaque, _: abi.Handle, _: u64, out: *abi.Handle) callconv(.c) Verdict {
        out.* = null;
        return unsupported();
    }

    fn handoff(_: *anyopaque, _: u32, _: u32) callconv(.c) Verdict {
        return unsupported();
    }

    fn free(m: *anyopaque, snap: abi.Handle) callconv(.c) void {
        const h = host(m);
        const gone = Snapshot.from(snap);
        if (std.mem.findScalar(*Snapshot, h.kept.items, gone)) |i| _ = h.kept.swapRemove(i);
        gone.destroy();
    }

    fn bytes(_: *anyopaque, snap: abi.Handle) callconv(.c) u64 {
        return Snapshot.from(snap).size;
    }

    /// Rows lent to a slot are billed to that slot, and rows that states share after one slot to the longest of them. A
    /// state always answers for its rings, its recurrent parts, its tokens and a copy of its own.
    fn heldBytes(m: *anyopaque, handle: abi.Handle) callconv(.c) u64 {
        const snap = Snapshot.from(handle);
        const own = snap.bytes() + snap.ids.len * @sizeOf(u32);
        if (snap.lent != null or snap.lost or snap.apart or snap.share == 0) return own;
        for (host(m).kept.items) |k| {
            if (k == snap or k.share != snap.share or k.lent != null or k.lost or k.apart) continue;
            if (k.ids.len > snap.ids.len or (k.ids.len == snap.ids.len and @intFromPtr(k) < @intFromPtr(snap))) return own -| snap.kv.rowBytes();
        }
        return own;
    }

    fn enabled(_: *anyopaque) callconv(.c) bool {
        return true;
    }

    fn describe(_: *anyopaque, snap: abi.Handle, out: *abi.AuxSnapshotInfo) callconv(.c) Verdict {
        const ids = Snapshot.from(snap).ids;
        out.* = .{ .n = ids.len, .ids = .of(ids), .prefix_key = keyOf(ids) };
        return .ok;
    }

    /// Of the tokens alone: the cache compares the pictures itself, by place and pixels (`Entry.media`).
    fn prefixKey(_: *anyopaque, ids: abi.Span(u32), _: abi.Array, out: *u64) callconv(.c) Verdict {
        out.* = keyOf(ids.slice());
        return .ok;
    }

    fn beginPrompt(m: *anyopaque, slot: u32, prompt: abi.Span(u32), _: abi.Array, restored_at: u64, capture: bool) callconv(.c) Verdict {
        const h = host(m);
        const l = h.live.getPtr(slot) orelse return .refuse(.unsupported, "no caches are named for this slot");
        h.disarm(l);
        if (restored_at == 0) {
            h.giveBack(slot);
            clear(l.at) catch return .refuse(.unsupported, "the caches were not reset");
        } else if (l.at.kv.step != restored_at) return .refuse(.unsupported, "the caches do not stand where the prompt resumes");
        // Without a copy of the prompt its state is not taken; it is read all the same.
        if (capture and prompt.len > 1) l.prompt = h.allocator.dupe(u32, prompt.slice()) catch &.{};
        // At an answer's end the slot already stands at the target, and no step follows that could fix the state.
        if (restored_at != 0 and h.standsStill(slot)) h.reach(slot, &l.at, restored_at);
        return .ok;
    }

    fn importPlan(_: *anyopaque, _: abi.Str, _: *u64) callconv(.c) Verdict {
        return unsupported();
    }

    fn exportArrays(_: *anyopaque, _: abi.Handle, _: *abi.AuxExport) callconv(.c) Verdict {
        return unsupported();
    }

    fn importArrays(_: *anyopaque, _: abi.Span(u32), _: abi.Str, _: abi.Span(abi.AuxTensor), out: *abi.Handle) callconv(.c) Verdict {
        out.* = null;
        return unsupported();
    }
};

pub const hooks: abi.AuxHooks = .{
    .reserve = &Hooks.reserve,
    .commit = &Hooks.commit,
    .snapshot = &Hooks.snapshot,
    .restore_at = &Hooks.restoreAt,
    .slice = &Hooks.slice,
    .handoff = &Hooks.handoff,
    .free = &Hooks.free,
    .bytes = &Hooks.bytes,
    .enabled = &Hooks.enabled,
    .describe = &Hooks.describe,
    .prefix_key = &Hooks.prefixKey,
    .begin_prompt = &Hooks.beginPrompt,
    .import_plan = &Hooks.importPlan,
    .export_arrays = &Hooks.exportArrays,
    .import_arrays = &Hooks.importArrays,
    .held_bytes = &Hooks.heldBytes,
};

// ── Tests ──

const testing = std.testing;

/// Two slots over one `HostPrefix`: a full layer, and a ring that drops rows.
const Rig = struct {
    const ring = 16;
    h: HostPrefix,
    kv: [3]KVCache,
    /// The other arm: every loan ends as soon as it is made, so each append behind it copies.
    copies: bool,

    fn init(copies: bool) !Rig {
        var r: Rig = .{ .h = .{ .allocator = testing.allocator, .s = mlx.gpuStream() }, .kv = undefined, .copies = copies };
        for (&r.kv) |*kv| kv.* = try KVCache.init(testing.allocator, 2);
        return r;
    }
    fn deinit(r: *Rig) void {
        r.h.deinit();
        for (&r.kv) |*kv| kv.deinit();
    }
    fn settle(r: *Rig, slot: u32) void {
        if (r.copies) r.h.giveBack(slot);
    }
    /// The prompt `ids`, from `snap` where there is one.
    fn open(r: *Rig, slot: u32, ids: []const u32, snap: abi.Handle) !void {
        try r.h.bind(slot, .{ .kv = &r.kv[slot - 1] });
        const n = if (snap) |_| Snapshot.from(snap).ids.len else 0;
        if (n > 0) try testing.expect(Hooks.restoreAt(&r.h, slot, snap, n).isOk());
        try testing.expect(Hooks.beginPrompt(&r.h, slot, .of(ids), .{}, n, true).isOk());
        r.settle(slot);
    }
    fn append(r: *Rig, slot: u32, ids: []const u32) !void {
        const kv = &r.kv[slot - 1];
        const at: cache_ops.Slot = .{ .kv = kv };
        r.h.reach(slot, &at, kv.step);
        var rows: [1024]f32 = undefined;
        for (ids, rows[0..ids.len]) |id, *row| row.* = @floatFromInt(id);
        const k = mlx.mlx_array_new_data(&rows, &.{ 1, 1, @intCast(ids.len), 1 }, 4, .float32);
        defer _ = mlx.mlx_array_free(k);
        const s = r.h.s;
        if (kv.entries.len > 1) {
            var ringed = try kv.updateSliding(1, k, k, s, 0, 8, ring);
            ringed.deinit();
        }
        var full = try kv.update(0, k, k, s, 0);
        full.deinit();
        for (kv.entries) |e| for ([_]mlx.mlx_array{ e.keys, e.values }) |a| try mlx.check(mlx.mlx_array_eval(a));
    }
    fn take(r: *Rig, slot: u32) !abi.Handle {
        var snap: abi.Handle = null;
        try testing.expect(Hooks.snapshot(&r.h, slot, &snap).isOk());
        try testing.expect(snap != null);
        r.settle(slot);
        return snap;
    }
    /// The state where the slot stands, behind the answer that ends `ids`.
    fn end(r: *Rig, slot: u32, ids: []const u32) !abi.Handle {
        var held: [1024]u32 = @splat(0);
        @memcpy(held[0..ids.len], ids);
        try testing.expect(Hooks.beginPrompt(&r.h, slot, .of(held[0 .. ids.len + 1]), .{}, ids.len, true).isOk());
        return r.take(slot);
    }
    /// The whole prompt `ids` but for its last token, that token, and then its state.
    fn read(r: *Rig, slot: u32, ids: []const u32, snap: abi.Handle) !abi.Handle {
        try r.open(slot, ids, snap);
        try r.append(slot, ids[r.kv[slot - 1].step .. ids.len - 1]);
        try r.append(slot, ids[ids.len - 1 ..]);
        return r.take(slot);
    }
    fn buffer(r: *Rig, slot: u32) ?[*]const f32 {
        return mlx.mlx_array_data_float32(r.kv[slot - 1].entries[0].keys);
    }
    /// Every row the slot holds is that of `ids`.
    fn expectRows(r: *Rig, slot: u32, ids: []const u32) !void {
        const kv = &r.kv[slot - 1];
        try testing.expectEqual(ids.len, kv.step);
        for (kv.entries) |e| {
            try testing.expectEqual(ids.len, e.offset);
            for ([_]mlx.mlx_array{ e.keys, e.values }) |a| {
                try mlx.check(mlx.mlx_array_eval(a));
                const held = mlx.mlx_array_data_float32(a).?;
                for (ids[e.base..], held[0 .. ids.len - e.base]) |id, v| try testing.expectEqual(@as(f32, @floatFromInt(id)), v);
            }
        }
    }
};

fn testIds(comptime n: usize, seed: u32) [n]u32 {
    var out: [n]u32 = undefined;
    for (&out, 0..) |*id, i| id.* = seed + @as(u32, @intCast(i));
    return out;
}

// Bar: a chat that grows stays in one buffer, before and after its prompt is kept; with copies it does not. Same rows.
test "tensor prefix loan: a growing chat is appended to in place" {
    if (!mlx.noGpuBackend() and mlx.virtualGpu()) return error.SkipZigTest;
    const chat = testIds(150, 1000);
    for ([_]bool{ false, true }) |copies| {
        var r = try Rig.init(copies);
        defer r.deinit();
        const first = try r.read(1, chat[0..40], null);
        defer Hooks.free(&r.h, first);
        const before = r.buffer(1);
        try r.append(1, chat[40..45]);
        try testing.expectEqual(!copies, r.buffer(1) == before);
        try r.expectRows(1, chat[0..45]);
        r.h.release(1);
        const second = try r.read(1, chat[0..100], first);
        defer Hooks.free(&r.h, second);
        try testing.expectEqual(!copies, r.buffer(1) == before);
        try r.append(1, chat[100..101]);
        try testing.expectEqual(!copies, r.buffer(1) == before);
        r.h.release(1);
        // The older state ends earlier in the same rows, so it does not hold the next turn up.
        try r.open(1, chat[0..150], second);
        try r.append(1, chat[Snapshot.from(second).ids.len..]);
        try testing.expectEqual(!copies, r.buffer(1) == before);
        try r.expectRows(1, &chat);
        r.h.release(1);
    }
}

// Bar: the token after a pass that took the prompt's last one along is appended in place too, and the state is the prompt's
// but for that token.
test "tensor prefix loan: the token behind a folded pass copies nothing" {
    if (!mlx.noGpuBackend() and mlx.virtualGpu()) return error.SkipZigTest;
    const chat = testIds(90, 1000);
    for ([_]bool{ false, true }) |copies| {
        var r = try Rig.init(copies);
        defer r.deinit();
        var kept: abi.Handle = null;
        defer Hooks.free(&r.h, kept);
        for ([_]usize{ 40, 80 }) |len| {
            const from = kept;
            try r.open(1, chat[0..len], from);
            const pos = r.kv[0].step;
            var at: cache_ops.Slot = .{ .kv = &r.kv[0] };
            var step: abi.Forward = undefined;
            step.slots = .of(&.{1});
            step.positions = .of(&.{@as(u32, @intCast(pos))});
            step.caches = .of(&.{at.handle()});
            step.rows = @intCast(len - pos);
            var past: Fold = undefined;
            try testing.expect(r.h.fold(&step, &past));
            try r.append(1, chat[pos..len]);
            r.h.keep(&past, true);
            kept = try r.take(1);
            if (from != null) Hooks.free(&r.h, from);
            // Before its first append a cache does not know its rings: a cold prompt read in one pass is kept to the target.
            try testing.expectEqualSlices(u32, chat[0..if (from == null) target(len) else len - 1], Snapshot.from(kept).ids);
            const before = r.buffer(1);
            try r.append(1, chat[len..][0..1]);
            try testing.expectEqual(!copies, r.buffer(1) == before);
            try r.expectRows(1, chat[0 .. len + 1]);
            r.h.release(1);
        }
    }
}

// Bar: whoever else needs the kept rows finds them as they were: a second request while the first answers, another turn
// from an earlier point, the same request again after a cancel at any place.
test "tensor prefix loan: a second request, an earlier turn and a cancelled one find the kept rows" {
    if (!mlx.noGpuBackend() and mlx.virtualGpu()) return error.SkipZigTest;
    const chat = testIds(120, 1000);
    const other = testIds(60, 5000);
    for ([_]bool{ false, true }) |copies| {
        var r = try Rig.init(copies);
        defer r.deinit();
        const first = try r.read(1, chat[0..40], null);
        defer Hooks.free(&r.h, first);
        // A model with a ring keeps the prompt but for its last token.
        const n = 39;
        try testing.expectEqual(n, Snapshot.from(first).ids.len);
        const fork = chat[0..n].* ++ other;
        // The first request answers on; the second one parts from it, and both append.
        try r.append(1, chat[40..50]);
        try r.open(2, &fork, first);
        try r.append(1, chat[50..60]);
        try r.append(2, other[0..30]);
        try r.append(1, chat[60..61]);
        try r.append(2, other[30..]);
        try r.expectRows(1, chat[0..61]);
        try r.expectRows(2, &fork);
        const forked = try r.take(2);
        defer Hooks.free(&r.h, forked);
        r.h.release(1);
        r.h.release(2);
        // `forked` holds rows past `first`, which the next turn from `first` must not overwrite.
        for ([_]usize{ 0, 1, 50 }) |far| {
            try r.open(1, &chat, first);
            if (far > 0) try r.append(1, chat[n..][0..far]);
            r.h.release(1);
        }
        const again = fork ++ [_]u32{ 1, 2, 3 };
        try r.open(1, &again, forked);
        try r.append(1, again[Snapshot.from(forked).ids.len..]);
        try r.expectRows(1, &again);
        r.h.release(1);
    }
}

// Bar: an entry evicted while its rows are lent leaves the request alone, and one whose request met an MLX error, or
// whose slot lost its rows, is refused rather than served.
test "tensor prefix loan: eviction under a running request, and rows that nothing vouches for" {
    if (!mlx.noGpuBackend() and mlx.virtualGpu()) return error.SkipZigTest;
    const chat = testIds(80, 1000);
    var r = try Rig.init(false);
    defer r.deinit();
    const first = try r.read(1, chat[0..40], null);
    try testing.expect(Hooks.bytes(&r.h, first) >= 4 * 2 * 40);
    Hooks.free(&r.h, first);
    try r.append(1, chat[40..60]);
    try r.expectRows(1, chat[0..60]);
    r.h.release(1);
    try testing.expectEqual(0, r.h.kept.items.len);

    for ([_]bool{ true, false }) |failed| {
        const snap = try r.read(1, chat[0..40], null);
        defer Hooks.free(&r.h, snap);
        if (failed) Snapshot.from(snap).errors -%= 1 else try r.kv[0].truncate(0, r.h.s);
        r.h.release(1);
        try r.h.bind(1, .{ .kv = &r.kv[0] });
        try testing.expect(!Hooks.restoreAt(&r.h, 1, snap, Snapshot.from(snap).ids.len).isOk());
    }
}

// Bar: the state behind an answer is taken where the slot stands, also behind drafts that missed, and never elsewhere. The
// next turn goes on in its rows, a second chat too, one that parts inside the answer, and all of them once it is evicted.
test "tensor prefix loan: an answer's end is kept where the slot stands, and the next turn goes on in its rows" {
    if (!mlx.noGpuBackend() and mlx.virtualGpu()) return error.SkipZigTest;
    const chat = testIds(120, 1000);
    const fork = chat[0..45].* ++ testIds(20, 5000);
    const other = chat[0..50].* ++ testIds(20, 7000);
    for ([_]bool{ false, true }) |copies| {
        var r = try Rig.init(copies);
        defer r.deinit();
        const first = try r.read(1, chat[0..40], null);
        defer Hooks.free(&r.h, first);
        try r.append(1, chat[40..50]);
        // Two drafts missed: their rows lie in the buffer behind the kept ones.
        try r.append(1, &.{ 7, 8 });
        try r.kv[0].truncate(50, r.h.s);
        try testing.expect(!Hooks.beginPrompt(&r.h, 1, .of(chat[0..50]), .{}, 49, true).isOk());
        const tail = try r.end(1, chat[0..50]);
        try testing.expectEqualSlices(u32, chat[0..50], Snapshot.from(tail).ids);
        r.h.release(1);
        // The answer came back in other tokens: that turn parts inside it.
        try r.h.bind(3, .{ .kv = &r.kv[2] });
        try testing.expect(Hooks.restoreAt(&r.h, 3, tail, 45).isOk());
        try testing.expect(Hooks.beginPrompt(&r.h, 3, .of(&fork), .{}, 45, true).isOk());
        r.settle(3);
        try r.append(3, fork[45..64]);
        try r.append(3, fork[64..]);
        try r.expectRows(3, &fork);
        r.h.release(3);
        // The next turn, a second chat that starts at the same answer while it writes, and the state evicted under both.
        try r.open(1, chat[0..90], tail);
        try r.append(1, chat[50..60]);
        try r.open(2, &other, tail);
        try r.append(1, chat[60..89]);
        try r.append(2, other[50..69]);
        Hooks.free(&r.h, tail);
        try r.append(1, chat[89..90]);
        try r.append(2, other[69..]);
        try r.expectRows(1, chat[0..90]);
        try r.expectRows(2, &other);
        r.h.release(1);
        r.h.release(2);
        // The prompt's own state still holds its rows.
        try r.open(1, chat[0..60], first);
        try r.append(1, chat[39..59]);
        try r.append(1, chat[59..60]);
        try r.expectRows(1, chat[0..60]);
        r.h.release(1);
    }
}

// Bar: a prompt restored inside its last tokens is kept from where it begins, as its first step would keep it, and that
// step folds nothing.
test "tensor prefix loan: a prompt restored within its last tokens is kept from where it begins" {
    if (!mlx.noGpuBackend() and mlx.virtualGpu()) return error.SkipZigTest;
    const chat = testIds(60, 1000);
    var r = try Rig.init(false);
    defer r.deinit();
    const first = try r.read(1, chat[0..50], null);
    defer Hooks.free(&r.h, first);
    r.h.release(1);
    try r.open(1, chat[0..53], first);
    var at: cache_ops.Slot = .{ .kv = &r.kv[0] };
    var step: abi.Forward = undefined;
    step.slots = .of(&.{1});
    step.positions = .of(&.{49});
    step.caches = .of(&.{at.handle()});
    step.rows = 4;
    var past: Fold = undefined;
    try testing.expect(!r.h.fold(&step, &past));
    try r.append(1, chat[49..52]);
    try r.append(1, chat[52..53]);
    const second = try r.take(1);
    defer Hooks.free(&r.h, second);
    try testing.expectEqualSlices(u32, chat[0..49], Snapshot.from(second).ids);
    try r.expectRows(1, chat[0..53]);
    r.h.release(1);
}

// Bar: behind a pass far wider than the ring a state holds and bills the ring's own rows, whether the prompt or an answer
// ends there; it restores at its end and as far back as the ring promises, and refuses a cut behind that.
test "tensor prefix loan: a state's ring is as long as the ring, not as the pass that wrote it" {
    if (!mlx.noGpuBackend() and mlx.virtualGpu()) return error.SkipZigTest;
    const chat = testIds(1000, 1000);
    const other = testIds(40, 5000);
    var r = try Rig.init(false);
    defer r.deinit();
    for ([_]bool{ false, true }) |answered| {
        const first = try r.read(1, chat[0..900], null);
        defer Hooks.free(&r.h, first);
        if (answered) try r.append(1, chat[900..990]);
        const kept = if (answered) try r.end(1, chat[0..990]) else first;
        defer if (answered) Hooks.free(&r.h, kept);
        const n = Snapshot.from(kept).ids.len;
        const ring = Snapshot.from(kept).kv.entries[1];
        const most = Rig.ring + KVCache.ring_drop_align;
        try testing.expect(mlx.getShape(ring.keys)[2] < 2 * most);
        try testing.expect(n - ring.base >= Rig.ring);
        try testing.expect(Hooks.bytes(&r.h, kept) - Snapshot.from(kept).kv.lentBytes(&r.kv[0]) < 2 * 4 * 2 * most);
        r.h.release(1);
        for ([_]usize{ 0, Rig.ring - 8 }) |back| {
            const fork = chat[0..1000].*;
            var ids: [1000]u32 = fork;
            @memcpy(ids[n - back ..][0..10], other[0..10]);
            try r.h.bind(2, .{ .kv = &r.kv[1] });
            try testing.expect(Hooks.restoreAt(&r.h, 2, kept, n - back).isOk());
            try testing.expect(Hooks.beginPrompt(&r.h, 2, .of(ids[0 .. n - back + 10]), .{}, n - back, true).isOk());
            try r.append(2, ids[n - back ..][0..10]);
            try r.expectRows(2, ids[0 .. n - back + 10]);
            r.h.release(2);
        }
        try r.h.bind(2, .{ .kv = &r.kv[1] });
        try testing.expect(!Hooks.restoreAt(&r.h, 2, kept, n - 200).isOk());
        r.h.release(2);
    }
}

// Bar: rows are billed once. While a slot runs in them a state answers for its ring alone; back from the slot the longest
// state answers for the buffer they share, and one whose rows were copied out answers for its copy.
test "tensor prefix loan: rows a chat's states share are billed once, and a copy to the state that holds it" {
    if (!mlx.noGpuBackend() and mlx.virtualGpu()) return error.SkipZigTest;
    const chat = testIds(250, 1000);
    for ([_]bool{ false, true }) |far| {
        var r = try Rig.init(false);
        defer r.deinit();
        const first = try r.read(1, chat[0..40], null);
        defer Hooks.free(&r.h, first);
        const lent = Hooks.heldBytes(&r.h, first);
        try testing.expect(lent > 0 and lent < Hooks.bytes(&r.h, first));
        try r.append(1, chat[40..50]);
        // With `far` the buffer grows well past the first state, whose rows are then copied out for it.
        if (far) for (0..4) |_| try r.append(1, chat[50..250]);
        var long: [860]u32 = undefined;
        for (&long, 0..) |*id, i| id.* = if (i < 50) chat[i] else chat[50 + (i - 50) % 200];
        const n: usize = if (far) 850 else 50;
        try testing.expect(Hooks.beginPrompt(&r.h, 1, .of(long[0 .. n + 1]), .{}, n, true).isOk());
        const tail = try r.take(1);
        try testing.expectEqual(lent, Hooks.heldBytes(&r.h, first));
        r.h.release(1);
        const rows = Snapshot.from(tail).kv.rowBytes();
        try testing.expect(rows > 0);
        // The tail answers for the buffer; the first state for it only if it has a copy.
        try testing.expect(Hooks.heldBytes(&r.h, tail) > rows);
        try testing.expectEqual(far, Snapshot.from(first).apart);
        try testing.expectEqual(far, Hooks.heldBytes(&r.h, first) > lent);
        // The next turn runs in the tail's rows. The first state leaves its own to the slot too and gets them back from it.
        try r.open(1, long[0 .. n + 3], tail);
        try testing.expectEqual(lent, Hooks.heldBytes(&r.h, first));
        try r.append(1, long[n .. n + 2]);
        try r.append(1, long[n + 2 .. n + 3]);
        try r.expectRows(1, long[0 .. n + 3]);
        r.h.release(1);
        try testing.expectEqual(far, Snapshot.from(first).apart);
        Hooks.free(&r.h, tail);
        // Alone, the first state answers for whatever rows it holds, and they are its chat's.
        try testing.expect(Hooks.heldBytes(&r.h, first) > lent);
        try r.open(1, chat[0..60], first);
        try r.append(1, chat[39..59]);
        try r.append(1, chat[59..60]);
        try r.expectRows(1, chat[0..60]);
        r.h.release(1);
    }
}

// Bar: a later state already keeps the growing buffer. The earlier one keeps its own ring and no private full rows.
test "tensor prefix loan: an older ringed state shares a larger buffer through a fork and the last owner's eviction" {
    if (!mlx.noGpuBackend() and mlx.virtualGpu()) return error.SkipZigTest;
    var r = try Rig.init(false);
    defer r.deinit();
    const chat = testIds(1251, 1000);
    try r.open(1, chat[0..1], null);
    for (0..3) |i| try r.append(1, chat[i * 250 ..][0..250]);
    try testing.expect(Hooks.beginPrompt(&r.h, 1, .of(chat[0..751]), .{}, 750, true).isOk());
    const first = try r.take(1);
    defer Hooks.free(&r.h, first);
    const ring = Hooks.heldBytes(&r.h, first);
    try r.append(1, chat[750..1000]);
    try r.append(1, chat[1000..1250]);
    try testing.expect(Hooks.beginPrompt(&r.h, 1, .of(&chat), .{}, 1250, true).isOk());
    var last = try r.take(1);
    defer if (last != null) Hooks.free(&r.h, last);
    r.h.release(1);
    const rows = Snapshot.from(last).kv.rowBytes();
    try testing.expectEqual(ring, Hooks.heldBytes(&r.h, first));
    try testing.expectEqual(rows, Snapshot.from(first).kv.rowBytes());
    const shared = mlx.mlx_array_data_float32(Snapshot.from(last).kv.entries[0].keys).?;
    try testing.expectEqual(shared, mlx.mlx_array_data_float32(Snapshot.from(first).kv.entries[0].keys).?);

    // Both ring windows still work. A fork through the shorter state must not overwrite the longer answer.
    try r.open(2, &chat, last);
    try r.expectRows(2, chat[0..1250]);
    r.h.release(2);
    try testing.expectEqual(ring, Hooks.heldBytes(&r.h, first));
    try r.open(3, chat[0..752], first);
    try r.expectRows(3, chat[0..750]);
    try r.append(3, &.{ 99, 98 });
    try r.open(2, &chat, last);
    try r.expectRows(2, chat[0..1250]);
    r.h.release(2);
    Hooks.free(&r.h, last);
    last = null;
    r.h.release(3);
    try testing.expect(Hooks.heldBytes(&r.h, first) > ring);
    try r.open(1, chat[0..752], first);
    try r.expectRows(1, chat[0..750]);
    r.h.release(1);
}

// Bar: the bill moves when the longest state goes. Without a ring the old trim rule still applies.
test "tensor prefix loan: losing the longer state leaves one bill, and only ringed models defer the trim" {
    if (!mlx.noGpuBackend() and mlx.virtualGpu()) return error.SkipZigTest;
    const chat = testIds(1281, 2000);
    for ([_]bool{ false, true }) |ringed| {
        var r = try Rig.init(false);
        defer r.deinit();
        if (!ringed) try r.kv[0].reinit(1, r.kv[0].config);
        const at: cache_ops.Slot = .{ .kv = &r.kv[0] };
        try r.open(1, chat[0..781], null);
        for (0..3) |i| try r.append(1, chat[i * 250 ..][0..250]);
        r.h.reach(1, &at, 750);
        const first = try r.take(1);
        defer Hooks.free(&r.h, first);
        const own = Hooks.heldBytes(&r.h, first);
        try testing.expect(Hooks.beginPrompt(&r.h, 1, .of(&chat), .{}, 750, true).isOk());
        try r.append(1, chat[750..1000]);
        try r.append(1, chat[1000..1250]);
        r.h.reach(1, &at, 1250);
        {
            const last = try r.take(1);
            defer Hooks.free(&r.h, last);
            r.h.release(1);
            try testing.expectEqual(!ringed, Snapshot.from(first).apart);
            try testing.expectEqual(ringed, Hooks.heldBytes(&r.h, first) == own);
            try testing.expectEqual(if (ringed) Snapshot.from(last).kv.rowBytes() else 750 * 8, Snapshot.from(first).kv.rowBytes());
        }
        try testing.expectEqual(own + Snapshot.from(first).kv.rowBytes(), Hooks.heldBytes(&r.h, first));
        try r.open(1, chat[0..781], first);
        try r.expectRows(1, chat[0..750]);
        r.h.release(1);
    }
}
