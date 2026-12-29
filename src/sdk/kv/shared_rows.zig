//! Append-only rows on the GPU that the states of one chat hold together. Each holder reads its own first rows, and one of
//! them writes behind them all, in place. Rows are copied only for a second one that goes on from the middle, so a snapshot
//! costs none of them, and they go with their last holder. Inference thread only.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const arrayBytes = @import("cache.zig").arrayBytes;
const materializedOwnedCopy = @import("../../mlx/array.zig").materializedOwnedCopy;

const A = mlx.mlx_array;
const S = mlx.mlx_stream;
const gpa = std.heap.c_allocator;

/// One holder's rows: the first `used` of a buffer. The owner may lower `used` again to where it started or last saved.
pub const Rows = struct {
    at: ?*Holder = null,
    used: usize = 0,
    width: usize,
    dtype: mlx.mlx_dtype,

    /// A `live` holder goes on writing, a `kept` one only stands for a restore.
    pub const Use = enum { live, kept };

    /// A second holder of the rows in use.
    pub fn hold(self: *const Rows, use: Use) !Rows {
        var out = self.*;
        if (self.at) |h| out.at = try h.of.join(self.used, use);
        return out;
    }

    /// The same rows as if in a buffer of their own: MLX copies them whole at the next write of either.
    pub fn apart(self: *const Rows, use: Use) !Rows {
        var out = self.*;
        const h = self.at orelse return out;
        var buf = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(buf);
        try mlx.check(mlx.mlx_array_set(&buf, h.of.buf));
        out.at = try Buffer.first(buf, h.of.s, self.used, use);
        return out;
    }

    pub fn deinit(self: *Rows) void {
        if (self.at) |h| h.leave();
        self.at = null;
    }

    pub fn append(self: *Rows, x: A, s: S) !void {
        const n: usize = @intCast(mlx.getShape(x)[0]);
        if (n == 0) return;
        const end = try std.math.add(usize, self.used, n);
        const b = try self.room(end, s);
        var cast = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cast);
        try mlx.check(mlx.mlx_astype(&cast, x, self.dtype, s));
        try b.put(cast, self.used, s);
        self.used = end;
    }

    /// The buffer to write rows [used, end) in: the shared one behind all its holders, else one of its own.
    fn room(self: *Rows, end: usize, s: S) !*Buffer {
        const held = self.at;
        if (held) |h| if (h.lost) return error.RowsGone;
        if (held) |h| if (h.of.grants(h, self.used)) {
            const cap = h.of.capacity();
            if (end > cap) h.of.replace(try self.grown(@max(end, cap + cap / 4), s));
            return h.of;
        };
        const buf = try self.grown(@max(end, 64, self.used + self.used / 4), s);
        errdefer _ = mlx.mlx_array_free(buf);
        const own = try Buffer.first(buf, s, self.used, .live);
        _ = own.of.grants(own, self.used);
        self.at = own;
        if (held) |h| {
            h.of.copiedTo(own.of, self.used);
            h.leave();
        }
        return own.of;
    }

    /// The rows in use in a new buffer of `cap`.
    fn grown(self: *const Rows, cap: usize, s: S) !A {
        var zeros = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(zeros);
        try mlx.check(mlx.mlx_zeros(&zeros, &.{ @intCast(cap), @intCast(self.width) }, 2, self.dtype, s));
        if (self.used == 0) return zeros;
        const old = try self.view(self.used, s);
        defer _ = mlx.mlx_array_free(old);
        const out = try update(zeros, old, 0, s);
        _ = mlx.mlx_array_free(zeros);
        return out;
    }

    /// Rows [0, n) (caller frees).
    pub fn view(self: *const Rows, n: usize, s: S) !A {
        var o = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(o);
        try mlx.check(mlx.mlx_slice(&o, self.array(), &.{ 0, 0 }, 2, &.{ @intCast(n), @intCast(self.width) }, 2, &.{ 1, 1 }, 2, s));
        return o;
    }

    /// The whole buffer, borrowed until the next append of any holder; null before the first row.
    pub fn array(self: *const Rows) A {
        return if (self.at) |h| h.of.buf else .{ .ctx = null };
    }

    /// Where the buffer's array is held, for a caller that puts an equal one in its place; null before the first row.
    pub fn place(self: *const Rows) ?*A {
        return if (self.at) |h| &h.of.buf else null;
    }

    /// Bytes of the buffer, whoever else holds it.
    pub fn bytes(self: *const Rows) u64 {
        return arrayBytes(self.array());
    }

    /// `bytes` where this holder answers for the buffer, else 0: over all holders every buffer counts once. A live one
    /// does before any kept one, since giving up the kept ones frees nothing then.
    pub fn billed(self: *const Rows) u64 {
        const h = self.at orelse return 0;
        return if (h.of.payer() == h) self.bytes() else 0;
    }

    /// Whether the rows are still what they were when this holder came: false once MLX failed while another one wrote.
    pub fn whole(self: *const Rows) bool {
        const h = self.at orelse return true;
        return !h.lost and (h.of.writer == null or h.of.writer == h or h.errors == mlx.errorCount());
    }

    /// The work this holder began on the buffer failed: nobody who shares it can trust it.
    pub fn spoil(self: *const Rows) void {
        const h = self.at orelse return;
        if (h.of.writer == h) for (h.of.holders.items) |o| {
            o.lost = true;
        };
    }

    /// Whether these rows are a copy, made at row `n`, of others that somebody still holds.
    pub fn copiedAt(self: *const Rows) ?usize {
        const h = self.at orelse return null;
        return if (h.of.source != null) h.of.source.?.copied else null;
    }
};

const Holder = struct {
    of: *Buffer,
    /// Rows in use when it came; the writer's own move on.
    end: usize,
    use: Rows.Use,
    /// `mlx.errorCount` when it came or the writer began.
    errors: u64,
    lost: bool = false,

    fn leave(h: *Holder) void {
        const b = h.of;
        _ = b.holders.swapRemove(std.mem.indexOfScalar(*Holder, b.holders.items, h).?);
        if (b.writer == h) {
            b.writer = null;
            for (b.holders.items) |o| o.lost = o.lost or o.errors != mlx.errorCount();
        }
        gpa.destroy(h);
        b.settle();
    }
};

const Buffer = struct {
    buf: A,
    s: S,
    holders: std.ArrayList(*Holder) = .empty,
    /// The live holder that appends in place.
    writer: ?*Holder = null,
    /// The newest buffer that began as a copy of the first `copied` rows of this one, and that one's way back.
    copy: ?*Buffer = null,
    copied: usize = 0,
    source: ?*Buffer = null,

    /// A buffer that takes `buf`, and its first holder.
    fn first(buf: A, s: S, used: usize, use: Rows.Use) !*Holder {
        const b = try gpa.create(Buffer);
        errdefer gpa.destroy(b);
        b.* = .{ .buf = buf, .s = s };
        return b.join(used, use);
    }

    fn join(b: *Buffer, end: usize, use: Rows.Use) !*Holder {
        const h = try gpa.create(Holder);
        errdefer gpa.destroy(h);
        try b.holders.append(gpa, h);
        h.* = .{ .of = b, .end = end, .use = use, .errors = mlx.errorCount() };
        return h;
    }

    fn capacity(b: *const Buffer) usize {
        return @intCast(mlx.getShape(b.buf)[0]);
    }

    /// The most rows any holder but `except` reads.
    fn top(b: *const Buffer, except: ?*const Holder) usize {
        var n: usize = 0;
        for (b.holders.items) |h| if (h != except) {
            n = @max(n, h.end);
        };
        return n;
    }

    /// Whether `h` may write from row `at` on. It is the writer from then on.
    fn grants(b: *Buffer, h: *Holder, at: usize) bool {
        std.debug.assert(h.use == .live);
        if ((b.writer != null and b.writer != h) or b.top(h) > at) return false;
        if (b.writer == null) for (b.holders.items) |o| {
            o.errors = mlx.errorCount();
        };
        b.writer = h;
        return true;
    }

    fn put(b: *Buffer, x: A, at: usize, s: S) !void {
        b.replace(try update(b.buf, x, at, s));
    }

    fn replace(b: *Buffer, buf: A) void {
        _ = mlx.mlx_array_free(b.buf);
        b.buf = buf;
    }

    fn payer(b: *const Buffer) *const Holder {
        var best = b.holders.items[0];
        for (b.holders.items[1..]) |h| {
            if (best.use == .live) break;
            if (h.use == .live or h.end > best.end) best = h;
        }
        return best;
    }

    fn copiedTo(b: *Buffer, own: *Buffer, rows: usize) void {
        if (b.copy) |c| c.source = null;
        b.copy = own;
        b.copied = rows;
        own.source = b;
    }

    /// A holder left. Without a writer, those that stay move into the copy that holds their rows too, or out of a buffer
    /// that grew far past them.
    fn settle(b: *Buffer) void {
        if (b.holders.items.len == 0) return b.free();
        if (b.writer != null) return;
        const rows = b.top(null);
        if (b.copy) |c| if (rows <= b.copied) return b.moveTo(c);
        if (rows == 0 or @max(rows, 64) > b.capacity() / 2) return;
        b.shrink(rows) catch {};
    }

    fn moveTo(b: *Buffer, c: *Buffer) void {
        c.holders.ensureUnusedCapacity(gpa, b.holders.items.len) catch return;
        for (b.holders.items) |h| {
            h.of = c;
            h.errors = mlx.errorCount();
            c.holders.appendAssumeCapacity(h);
        }
        b.holders.clearRetainingCapacity();
        b.free();
    }

    fn shrink(b: *Buffer, rows: usize) !void {
        const width = mlx.getShape(b.buf)[1];
        var part = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(part);
        try mlx.check(mlx.mlx_slice(&part, b.buf, &.{ 0, 0 }, 2, &.{ @intCast(@max(rows, 64)), width }, 2, &.{ 1, 1 }, 2, b.s));
        const own = try materializedOwnedCopy(b.s, part);
        errdefer _ = mlx.mlx_array_free(own);
        const vec = mlx.mlx_vector_array_new_data(&.{own}, 1);
        defer _ = mlx.mlx_vector_array_free(vec);
        // Until it is made, it holds the long one.
        try mlx.check(mlx.mlx_async_eval(vec));
        b.replace(own);
    }

    fn free(b: *Buffer) void {
        if (b.copy) |c| c.source = null;
        if (b.source) |o| o.copy = null;
        _ = mlx.mlx_array_free(b.buf);
        b.holders.deinit(gpa);
        gpa.destroy(b);
    }
};

/// `buf` with `x` as its rows from `at` on. MLX writes in place where `buf` has no other owner.
fn update(buf: A, x: A, at: usize, s: S) !A {
    const n = mlx.getShape(x);
    const from: c_int = @intCast(at);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice_update(&out, buf, x, &.{ from, 0 }, 2, &.{ from + n[0], n[1] }, 2, &.{ 1, 1 }, 2, s));
    return out;
}

// ── tests

const testing = std.testing;

const Lab = struct {
    const width = 64;
    s: S,
    base: usize,
    cache: usize,

    /// MLX's cache off: a buffer from it can be a little larger than asked for.
    fn init() !Lab {
        var cache: usize = 0;
        try testing.expectEqual(0, mlx.mlx_set_cache_limit(&cache, 0));
        try testing.expectEqual(0, mlx.mlx_clear_cache());
        return .{ .s = mlx.mlx_default_cpu_stream_new(), .base = active(), .cache = cache };
    }

    fn deinit(l: *const Lab) void {
        var was: usize = 0;
        _ = mlx.mlx_set_cache_limit(&was, l.cache);
        _ = mlx.mlx_stream_free(l.s);
    }

    fn active() usize {
        var n: usize = 0;
        _ = mlx.mlx_get_active_memory(&n);
        return n;
    }

    /// What MLX holds beside what it held before. The stream's own thread lets a step's inputs go just behind the step.
    fn expectHeld(l: *const Lab, want: u64) !void {
        for (0..200) |_| {
            _ = mlx.mlx_synchronize(l.s);
            if (active() - l.base == want) return;
            @import("../util/crt.zig").sleepMs(1);
        }
        try testing.expectEqual(want, active() - l.base);
    }

    fn rows() Rows {
        return .{ .width = width, .dtype = .float32 };
    }

    /// Writes rows with `ids`, evaluated.
    fn write(l: *const Lab, r: *Rows, ids: []const f32) !void {
        const all = try testing.allocator.alloc([width]f32, ids.len);
        defer testing.allocator.free(all);
        for (all, ids) |*to, x| to.* = @splat(x);
        // A first write that fills the buffer becomes it.
        const own = mlx.mlx_array_new_data(all.ptr, &.{ @intCast(ids.len), width }, 2, .float32);
        defer _ = mlx.mlx_array_free(own);
        try r.append(own, l.s);
        try mlx.check(mlx.mlx_array_eval(r.array()));
    }

    fn fill(l: *const Lab, r: *Rows, from: usize, n: usize) !void {
        const ids = try testing.allocator.alloc(f32, n);
        defer testing.allocator.free(ids);
        for (ids, from..) |*x, i| x.* = @floatFromInt(i);
        try l.write(r, ids);
    }

    fn expect(l: *const Lab, r: *const Rows, ids: []const f32) !void {
        try testing.expectEqual(ids.len, r.used);
        if (ids.len == 0) return;
        const v = try r.view(r.used, l.s);
        defer _ = mlx.mlx_array_free(v);
        var c = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(c);
        try mlx.check(mlx.mlx_contiguous(&c, v, false, l.s));
        try mlx.check(mlx.mlx_array_eval(c));
        const got = mlx.mlx_array_data_float32(c).?[0 .. ids.len * width];
        for (ids, 0..) |x, i| for (got[i * width ..][0..width]) |y| try testing.expectEqual(x, y);
    }

    fn expectFrom(l: *const Lab, r: *const Rows, from: usize) !void {
        const ids = try testing.allocator.alloc(f32, r.used);
        defer testing.allocator.free(ids);
        for (ids, from..) |*x, i| x.* = @floatFromInt(i);
        try l.expect(r, ids);
    }
};

test "shared rows: MLX holds a chat's rows once for all its states, twice while a fork writes, and none after the last one" {
    const l = try Lab.init();
    defer l.deinit();
    const row = Lab.width * 4;
    var live = Lab.rows();
    try l.fill(&live, 0, 4000);
    var prompt = try live.hold(.kept);
    // The answer goes on behind the kept prompt, past the buffer's end too.
    for (0..30) |k| try l.fill(&live, 4000 + 50 * k, 50);
    var answer = try live.hold(.kept);
    try l.expectHeld(live.bytes());
    try testing.expect(live.bytes() <= 5500 * row * 5 / 4);
    try testing.expectEqual([3]u64{ live.bytes(), 0, 0 }, [_]u64{ live.billed(), prompt.billed(), answer.billed() });
    live.deinit();
    try testing.expectEqual(0, prompt.billed());
    try l.expectHeld(answer.billed());
    // The next turn goes on in place.
    var turn = try answer.hold(.live);
    try l.fill(&turn, 5500, 10);
    try l.expectHeld(answer.bytes());
    // A question beside the prompt needs its own.
    var aside = try prompt.hold(.live);
    try testing.expectEqual(null, aside.copiedAt());
    try l.fill(&aside, 90000, 200);
    try testing.expectEqual(4000, aside.copiedAt());
    try l.expectHeld(answer.bytes() + aside.bytes());
    try l.expectHeld(turn.billed() + aside.billed() + prompt.billed() + answer.billed());
    try l.expectFrom(&prompt, 0);
    try l.expectFrom(&answer, 0);
    try l.expectFrom(&turn, 0);
    aside.deinit();
    try l.expectHeld(answer.bytes());
    turn.deinit();
    prompt.deinit();
    try l.expectHeld(answer.billed());
    try l.expectFrom(&answer, 0);
    answer.deinit();
    try l.expectHeld(0);
}

test "shared rows: apart, each state's rows are copied at the next write" {
    const l = try Lab.init();
    defer l.deinit();
    var live = Lab.rows();
    defer live.deinit();
    try l.fill(&live, 0, 4000);
    var kept = try live.apart(.kept);
    defer kept.deinit();
    try l.fill(&live, 4000, 1);
    try l.expectHeld(live.billed() + kept.billed());
    try testing.expect(kept.billed() >= 4000 * Lab.width * 4 and live.billed() >= kept.billed());
    try l.expectFrom(&kept, 0);
}

test "shared rows: states left in a buffer move into the copy that holds their rows, and out of one far too long" {
    const l = try Lab.init();
    defer l.deinit();
    var old = Lab.rows();
    try l.fill(&old, 0, 3000);
    var prompt = try old.hold(.kept);
    defer prompt.deinit();
    try l.fill(&old, 3000, 500);
    // The next turn goes on from the prompt, its answer rendered otherwise.
    var turn = try prompt.hold(.live);
    try l.fill(&turn, 3000, 7000);
    try l.expectHeld(old.bytes() + turn.bytes());
    old.deinit();
    try l.expectHeld(turn.bytes());
    try testing.expectEqual(prompt.array().ctx, turn.array().ctx);
    turn.deinit();
    try testing.expectEqual(3000 * Lab.width * 4, prompt.billed());
    try l.expectHeld(prompt.billed());
    try l.expectFrom(&prompt, 0);
}

test "shared rows: what is kept beside a writer is lost with the writer's failed work, and no other" {
    const l = try Lab.init();
    defer l.deinit();
    var live = Lab.rows();
    try l.fill(&live, 0, 100);
    var before = try live.hold(.kept);
    defer before.deinit();
    live.deinit();
    mlx.latchErrorForTest("[metal::malloc] unable to allocate");
    defer mlx.dropLatchedErrorUnless(false);
    // Nobody wrote then.
    try testing.expect(before.whole());
    var next = try before.hold(.live);
    try l.fill(&next, 100, 10);
    try testing.expect(before.whole());
    mlx.latchErrorForTest("[metal::malloc] unable to allocate");
    try testing.expect(!before.whole() and next.whole());
    var after = try next.hold(.kept);
    defer after.deinit();
    next.deinit();
    try testing.expect(!before.whole() and after.whole());
    var third = try after.hold(.live);
    try l.fill(&third, 110, 10);
    // Restored while the failed work ran: it may not go on in those rows.
    var beside = try after.hold(.live);
    defer beside.deinit();
    third.spoil();
    third.deinit();
    try testing.expect(!after.whole());
    try testing.expectError(error.RowsGone, l.fill(&beside, 110, 1));
}

test "shared rows: any order of writes, rollbacks, forks and ends leaves every holder its own rows, each buffer billed once" {
    const l = try Lab.init();
    defer l.deinit();
    const One = struct { r: Rows, ids: std.ArrayList(f32) = .empty, floor: usize = 0, live: bool };
    var all: std.ArrayList(One) = .empty;
    defer all.deinit(testing.allocator);
    var prng: std.Random.DefaultPrng = .init(20261229);
    const rnd = prng.random();
    var next: f32 = 0;
    for (0..1500) |step| {
        const k = if (all.items.len == 0) 0 else rnd.uintLessThan(usize, all.items.len);
        const what = rnd.uintLessThan(u8, 10);
        if (all.items.len == 0 or (what == 0 and all.items.len < 12)) {
            try all.append(testing.allocator, .{ .r = Lab.rows(), .live = true });
        } else if (what <= 2 and all.items.len < 12) {
            const o = &all.items[k];
            const live = rnd.boolean();
            var ids = try o.ids.clone(testing.allocator);
            errdefer ids.deinit(testing.allocator);
            // Saved rows are not taken back.
            o.floor = o.ids.items.len;
            try all.append(testing.allocator, .{ .r = try o.r.hold(if (live) .live else .kept), .ids = ids, .floor = o.ids.items.len, .live = live });
        } else if (what == 3) {
            var o = all.swapRemove(k);
            o.r.deinit();
            o.ids.deinit(testing.allocator);
        } else if (all.items[k].live) {
            const o = &all.items[k];
            if (what == 4) {
                o.r.used = rnd.intRangeAtMost(usize, o.floor, o.r.used);
                o.ids.shrinkRetainingCapacity(o.r.used);
            }
            var new: [90]f32 = undefined;
            const n = 1 + rnd.uintLessThan(usize, if (what == 5) new.len else 3);
            for (new[0..n]) |*x| {
                x.* = next;
                next += 1;
            }
            try l.write(&o.r, new[0..n]);
            try o.ids.appendSlice(testing.allocator, new[0..n]);
        }
        var billed: u64 = 0;
        for (all.items) |*o| billed += o.r.billed();
        errdefer std.debug.print("shared rows: step {d}, {d} holders\n", .{ step, all.items.len });
        try l.expectHeld(billed);
        if (step % 25 == 0) for (all.items) |*o| try l.expect(&o.r, o.ids.items);
    }
    for (all.items) |*o| {
        try l.expect(&o.r, o.ids.items);
        o.r.deinit();
        o.ids.deinit(testing.allocator);
    }
    try l.expectHeld(0);
}
