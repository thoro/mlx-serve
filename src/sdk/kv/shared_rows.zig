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
        if (self.at) |h| {
            out.at = try h.of.join(self.used, use);
            out.at.?.lost = !h.of.sound(h);
        }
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
        if (held) |h| if (!h.of.sound(h)) return error.RowsGone;
        if (held) |h| if (h.of.grants(h, self.used)) {
            const cap = h.of.capacity();
            if (end > cap) {
                const long = try self.grown(@max(end, cap + cap / 4), s);
                const short = self.bytes();
                h.of.replace(long);
                h.of.young = Buffer.YOUNG;
                h.of.outlives(short);
            }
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

    /// Rows [0, n) (caller frees), refused once they are not `whole`.
    pub fn view(self: *const Rows, n: usize, s: S) !A {
        if (!self.whole()) return error.RowsGone;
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

    /// `bytes` where this holder answers for the buffer, else 0: over all holders every buffer counts once, with the one
    /// it was copied from while that is still read. A live one answers before any kept one, since giving up the kept ones
    /// frees nothing then.
    pub fn billed(self: *const Rows) u64 {
        const h = self.at orelse return 0;
        return if (h.of.payer() == h) self.bytes() + h.of.behind() else 0;
    }

    /// Whether the rows are still what they were when this holder came: false once MLX failed while another one wrote, or
    /// before the last one's work was done.
    pub fn whole(self: *const Rows) bool {
        const h = self.at orelse return true;
        return h.of.sound(h);
    }

    /// The work this holder began on the buffer failed: nobody who shares it can trust it.
    pub fn spoil(self: *const Rows) void {
        const h = self.at orelse return;
        if (h.of.writer == h) for (h.of.holders.items) |o| {
            o.lost = true;
        };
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
            for (b.holders.items) |o| o.lost = !b.sound(o);
            b.writer = null;
            b.open = true;
            b.look();
        }
        gpa.destroy(h);
        b.settle();
    }
};

const Buffer = struct {
    /// Its own write and two more: steps are built at most one ahead of the one that runs.
    const YOUNG = 3;

    buf: A,
    s: S,
    holders: std.ArrayList(*Holder) = .empty,
    /// The live holder that appends in place.
    writer: ?*Holder = null,
    /// The last writer left before its work was seen done.
    open: bool = false,
    /// Writes until the copy that made this buffer has surely run.
    young: u8 = YOUNG,
    /// Bytes that copy reads and nobody holds any more.
    old: u64 = 0,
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

    /// Looks, without a wait, whether all work on the buffer ran. A failure until then may be that work's.
    fn look(b: *Buffer) void {
        if (!mlx.arrayIsAvailable(b.buf)) return;
        b.old = 0;
        if (b.open and b.writer == null) {
            for (b.holders.items) |h| h.lost = h.lost or h.errors != mlx.errorCount();
            b.open = false;
        }
    }

    /// Whether nothing failed that `h`'s rows hang on.
    fn sound(b: *Buffer, h: *const Holder) bool {
        if (h.lost or b.writer == h) return !h.lost;
        if (h.errors != mlx.errorCount()) return b.writer == null and !b.open;
        if (b.open) b.look();
        return true;
    }

    /// Whether nothing failed that any of its rows hangs on, the copy that made it included. `sound` trusts a writer's own
    /// rows until its request is told.
    fn clean(b: *Buffer) bool {
        for (b.holders.items) |h| if (!b.sound(h) or (b.writer == h and h.errors != mlx.errorCount())) return false;
        return true;
    }

    /// `bytes` that the copy which made this buffer reads were given up.
    fn outlives(b: *Buffer, bytes: u64) void {
        if (b.young > 0 and !mlx.arrayIsAvailable(b.buf)) b.old += bytes;
    }

    fn behind(b: *Buffer) u64 {
        if (b.old > 0 or b.open) b.look();
        return b.old;
    }

    /// Whether `h` may write from row `at` on. It is the writer from then on.
    fn grants(b: *Buffer, h: *Holder, at: usize) bool {
        std.debug.assert(h.use == .live);
        if ((b.writer != null and b.writer != h) or b.top(h) > at) return false;
        if (b.writer == null) for (b.holders.items) |o| {
            o.lost = !b.sound(o);
            o.errors = mlx.errorCount();
        };
        b.writer = h;
        b.keeps(at);
        return true;
    }

    fn put(b: *Buffer, x: A, at: usize, s: S) !void {
        b.replace(try update(b.buf, x, at, s));
        b.young -|= 1;
        if (b.young == 0) b.old = 0;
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

    /// Rows from `n` on change or go: a buffer and its copy agree only on those before.
    fn keeps(b: *Buffer, n: usize) void {
        b.copied = @min(b.copied, n);
        if (b.source) |o| o.copied = @min(o.copied, n);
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
        // What a broken-off step wrote is not computed any more.
        for (b.holders.items) |h| if (!b.sound(h)) return;
        const rows = b.top(null);
        if (b.copy) |c| if (rows <= b.copied and c.clean()) return b.moveTo(c);
        if (rows == 0 or @max(rows, 64) > b.capacity() / 2) return;
        b.shrink(rows);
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

    /// Waits for the copy: whoever gave rows up to make room measures it next.
    fn shrink(b: *Buffer, rows: usize) void {
        // A failure of the work before it is that work's to report.
        _ = mlx.mlx_synchronize(b.s);
        const had = mlx.errorPending();
        b.replace(b.start(rows) catch return mlx.dropLatchedErrorUnless(had));
        b.keeps(b.capacity());
        b.look();
    }

    /// Its first `rows` in a buffer of their own, evaluated (caller frees).
    fn start(b: *const Buffer, rows: usize) !A {
        const width = mlx.getShape(b.buf)[1];
        var part = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(part);
        try mlx.check(mlx.mlx_slice(&part, b.buf, &.{ 0, 0 }, 2, &.{ @intCast(@max(rows, 64)), width }, 2, &.{ 1, 1 }, 2, b.s));
        const own = try materializedOwnedCopy(b.s, part);
        errdefer _ = mlx.mlx_array_free(own);
        try mlx.check(mlx.mlx_array_eval(own));
        // The long one goes with the last work that read it.
        try mlx.check(mlx.mlx_synchronize(b.s));
        return own;
    }

    fn free(b: *Buffer) void {
        if (b.copy) |c| {
            c.source = null;
            c.outlives(arrayBytes(b.buf));
        }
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

    /// What buffers of these sizes take from Metal: MLX rounds one over a page up to whole pages.
    fn paged(sizes: []const u64) u64 {
        const page = 16384;
        var n: u64 = 0;
        for (sizes) |x| n += if (x > page) std.mem.alignForward(u64, x, page) else x;
        return n;
    }

    /// Whether `held` is buffers of these sizes and nothing else, in whole pages or, off Metal, to the byte.
    fn fits(held: u64, sizes: []const u64) bool {
        var n: u64 = 0;
        for (sizes) |x| n += x;
        return held == paged(sizes) or held == n;
    }

    /// MLX holds these buffers beside what it held before. The stream's own thread lets a step's inputs go just behind the step.
    fn expectHeld(l: *const Lab, sizes: []const u64) !void {
        for (0..200) |_| {
            _ = mlx.mlx_synchronize(l.s);
            if (fits(active() - l.base, sizes)) return;
            @import("../util/crt.zig").sleepMs(1);
        }
        std.debug.print("buffers of {any} bytes, {d} in whole pages, and MLX holds {d}\n", .{ sizes, paged(sizes), active() - l.base });
        return error.TestUnexpectedMemory;
    }

    fn rows() Rows {
        return .{ .width = width, .dtype = .float32 };
    }

    /// Writes rows with `ids`, evaluated.
    fn write(l: *const Lab, r: *Rows, ids: []const f32) !void {
        try l.add(r, ids);
        try mlx.check(mlx.mlx_array_eval(r.array()));
    }

    fn add(l: *const Lab, r: *Rows, ids: []const f32) !void {
        const all = try testing.allocator.alloc(f32, ids.len * r.width);
        defer testing.allocator.free(all);
        for (ids, 0..) |x, i| @memset(all[i * r.width ..][0..r.width], x);
        // A first write that fills the buffer becomes it.
        const own = mlx.mlx_array_new_data(all.ptr, &.{ @intCast(ids.len), @intCast(r.width) }, 2, .float32);
        defer _ = mlx.mlx_array_free(own);
        try r.append(own, l.s);
    }

    /// What a failed step leaves in its buffer.
    fn junk(l: *const Lab, r: *Rows) !void {
        var zeros = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(zeros);
        try mlx.check(mlx.mlx_zeros(&zeros, &.{ @intCast(r.at.?.of.capacity()), @intCast(r.width) }, 2, .float32, l.s));
        try mlx.check(mlx.mlx_array_eval(zeros));
        r.at.?.of.replace(zeros);
    }

    /// Takes a kept state's last rows away. Nothing in the kit does so yet.
    fn cut(r: *Rows, n: usize) void {
        r.used = n;
        r.at.?.end = n;
        r.at.?.of.settle();
    }

    fn expectGone(l: *const Lab, r: *const Rows) !void {
        const v = r.view(r.used, l.s) catch |e| return testing.expectEqual(error.RowsGone, e);
        _ = mlx.mlx_array_free(v);
        return error.ReadsLostRows;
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
        const got = mlx.mlx_array_data_float32(c).?[0 .. ids.len * r.width];
        for (ids, 0..) |x, i| for (got[i * r.width ..][0..r.width]) |y| if (x != y) return testing.expectEqual(x, y);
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
    try l.expectHeld(&.{live.bytes()});
    try testing.expect(live.bytes() <= 5500 * row * 5 / 4);
    try testing.expectEqual([3]u64{ live.bytes(), 0, 0 }, [_]u64{ live.billed(), prompt.billed(), answer.billed() });
    live.deinit();
    try testing.expectEqual(0, prompt.billed());
    try l.expectHeld(&.{answer.billed()});
    // The next turn goes on in place.
    var turn = try answer.hold(.live);
    try l.fill(&turn, 5500, 10);
    try l.expectHeld(&.{answer.bytes()});
    // A question beside the prompt needs its own.
    var aside = try prompt.hold(.live);
    try l.fill(&aside, 90000, 200);
    try l.expectHeld(&.{ answer.bytes(), aside.bytes() });
    try l.expectHeld(&.{ turn.billed(), aside.billed(), prompt.billed(), answer.billed() });
    try l.expectFrom(&prompt, 0);
    try l.expectFrom(&answer, 0);
    try l.expectFrom(&turn, 0);
    aside.deinit();
    try l.expectHeld(&.{answer.bytes()});
    turn.deinit();
    prompt.deinit();
    try l.expectHeld(&.{answer.billed()});
    try l.expectFrom(&answer, 0);
    answer.deinit();
    try l.expectHeld(&.{});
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
    try l.expectHeld(&.{ live.billed(), kept.billed() });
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
    try l.expectHeld(&.{ old.bytes(), turn.bytes() });
    old.deinit();
    try l.expectHeld(&.{turn.bytes()});
    try testing.expectEqual(prompt.array().ctx, turn.array().ctx);
    turn.deinit();
    try testing.expectEqual(3000 * Lab.width * 4, prompt.billed());
    try l.expectHeld(&.{prompt.billed()});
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

/// The states of some chats, and all that a server does to them in any order, failed steps among it.
const Chats = struct {
    const max = 12;
    const One = struct {
        r: Rows,
        ids: std.ArrayList(f32) = .empty,
        /// Saved rows are not taken back.
        floor: usize = 0,
        live: bool,
        /// A step of its own failed: its request ends, sooner or later.
        failed: bool = false,
        /// `mlx.errorCount` when it came.
        errors: u64,

        fn end(o: *One) void {
            o.r.deinit();
            o.ids.deinit(testing.allocator);
        }
    };
    l: Lab,
    rnd: std.Random,
    /// One in so many of the steps that could fail does.
    rare: u8,
    /// Few holders share buffers more often, many make longer ones.
    most: usize,
    width: usize,
    all: std.ArrayList(One) = .empty,
    next: f32 = 1,

    /// `every`: the rows are looked at behind so many steps, which computes all that waits. At 1 no step waits for another.
    fn anyOrder(seed: u64, steps: usize, width: usize, every: usize) !void {
        var prng: std.Random.DefaultPrng = .init(seed);
        const rare = [_]u8{ 2, 8, 32, 128 };
        var c: Chats = .{ .l = try .init(), .rnd = prng.random(), .rare = rare[seed % rare.len], .most = 4 + 4 * (seed / rare.len % 3), .width = width };
        defer c.l.deinit();
        defer mlx.dropLatchedErrorUnless(false);
        defer c.all.deinit(testing.allocator);
        for (0..steps) |step| {
            errdefer std.debug.print("shared rows: seed {d}, step {d}, {d} holders of {d} numbers a row\n", .{ seed, step, c.all.items.len, width });
            try c.one();
            if (step % every == 0) try c.check();
        }
        try c.run();
        for (c.all.items) |*o| o.end();
        try c.l.expectHeld(&.{});
    }

    fn one(c: *Chats) !void {
        const rnd = c.rnd;
        const what = rnd.uintLessThan(u8, 24);
        const n = c.all.items.len;
        if (n == 0 or (what == 0 and n < c.most))
            return c.all.append(testing.allocator, .{ .r = .{ .width = c.width, .dtype = .float32 }, .live = true, .errors = mlx.errorCount() });
        const k = rnd.uintLessThan(usize, n);
        const o = &c.all.items[k];
        const some = 1 + rnd.uintLessThan(usize, if (rnd.uintLessThan(u8, 6) == 0) 400 else 90);
        switch (what) {
            0, 1 => return c.run(),
            2 => if (rnd.uintLessThan(u8, c.rare) == 0) return c.fail(rnd.boolean()),
            3, 4 => c.end(k),
            5 => if (!o.failed and n < c.most) try c.hold(k, rnd.boolean()),
            // A turn begins, or runs to its end: the prompt is saved, then the answer.
            6, 7 => if (!o.failed and o.r.whole() and n < c.most) {
                try c.hold(k, true);
                try c.write(n, some, false);
                if (what == 6 or n + 3 > c.most) return;
                try c.hold(n, false);
                try c.write(n, some, false);
                try c.hold(n, false);
                c.end(n);
            },
            else => if (o.live and !o.failed) {
                if (what <= 11) {
                    o.r.used = rnd.intRangeAtMost(usize, o.floor, o.r.used);
                    o.ids.shrinkRetainingCapacity(o.r.used);
                    // What is taken back is not always written again before the next one asks.
                    if (what <= 9) return;
                }
                try c.write(k, if (what <= 14) some else 1 + rnd.uintLessThan(usize, 3), what == 15 and rnd.uintLessThan(u8, c.rare) == 0);
            },
        }
    }

    /// Another holder of what `k` has, the last one in the list.
    fn hold(c: *Chats, k: usize, live: bool) !void {
        const o = &c.all.items[k];
        o.floor = o.ids.items.len;
        const errors = if (o.r.whole()) mlx.errorCount() else o.errors;
        try c.all.append(testing.allocator, .{ .r = try o.r.hold(if (live) .live else .kept), .ids = try o.ids.clone(testing.allocator), .floor = o.floor, .live = live, .errors = errors });
    }

    fn end(c: *Chats, k: usize) void {
        const o = &c.all.items[k];
        if (o.failed and c.rnd.boolean()) o.r.spoil();
        o.end();
        _ = c.all.swapRemove(k);
    }

    /// `n` new rows, computed now or left for later; or a step that may fail while it is built.
    fn write(c: *Chats, k: usize, n: usize, faulty: bool) !void {
        const o = &c.all.items[k];
        var new: [400]f32 = undefined;
        for (new[0..n]) |*x| {
            x.* = c.next;
            c.next += 1;
        }
        const whole = o.r.whole();
        if (faulty) mlx.armLatchingFaultForTest(1 + c.rnd.uintLessThan(u64, 12));
        const done = c.l.add(&o.r, new[0..n]);
        mlx.armLatchingFaultForTest(0);
        if (!whole) return testing.expectError(error.RowsGone, done);
        done catch |e| {
            if (!faulty) return e;
            o.failed = true;
            return mlx.dropLatchedErrorUnless(false);
        };
        try o.ids.appendSlice(testing.allocator, new[0..n]);
        if (c.rnd.boolean()) try mlx.check(mlx.mlx_array_eval(o.r.array()));
    }

    /// Every step runs to its end. Each holder has its rows then, and what is billed is what MLX holds.
    fn run(c: *Chats) !void {
        for (c.all.items) |*o| if (o.r.at != null) try mlx.check(mlx.mlx_array_eval(o.r.array()));
        try c.check();
        var billed: [max]u64 = undefined;
        for (c.all.items, billed[0..c.all.items.len]) |*o, *n| n.* = o.r.billed();
        try c.l.expectHeld(billed[0..c.all.items.len]);
    }

    /// The steps not computed yet fail, and leave nothing right in the buffers they write: a longer one or a copy is
    /// theirs whole. `calm`: all of them ran before, and something else failed.
    fn fail(c: *Chats, calm: bool) !void {
        if (calm) try c.run();
        var stays: [max]bool = @splat(false);
        for (c.all.items, stays[0..c.all.items.len]) |*o, *x| if (o.r.at) |h| {
            x.* = calm and h.of.writer == null and o.r.whole();
            if (h.of.writer == h and !mlx.arrayIsAvailable(h.of.buf)) o.failed = true;
        };
        for (c.all.items) |*o| if (o.r.at) |h| if (!mlx.arrayIsAvailable(h.of.buf)) try c.l.junk(&o.r);
        mlx.latchErrorForTest("[METAL] Command buffer execution failed: Insufficient Memory");
        mlx.dropLatchedErrorUnless(false);
        for (c.all.items, stays[0..c.all.items.len]) |*o, x| if (x) try testing.expect(o.r.whole());
        try c.check();
        // Memory is short: states go, and the failed requests between them.
        for (0..c.rnd.uintLessThan(usize, 4)) |_| if (c.all.items.len > 0) c.end(c.rnd.uintLessThan(usize, c.all.items.len));
        try c.check();
    }

    /// A state that calls itself whole has its own rows, any other is neither read nor written.
    fn check(c: *Chats) !void {
        for (c.all.items) |*o| if (!o.failed) {
            if (o.r.whole()) {
                try c.l.expect(&o.r, o.ids.items);
                continue;
            }
            try testing.expect(mlx.errorCount() != o.errors);
            if (o.live) try testing.expectError(error.RowsGone, c.l.add(&o.r, &.{0}));
            try c.l.expectGone(&o.r);
        };
        // What every move relies on: nobody in a copy ends within the rows it took, and both still have the same there.
        for (c.all.items) |*o| if (o.r.at) |h| if (h.of.copy) |copy| for (c.all.items) |*x| if (x.r.at) |other| if (other.of == copy) {
            const n = h.of.copied;
            try testing.expect(x.r.used >= n);
            const both = @min(n, o.r.used);
            try testing.expectEqualSlices(f32, o.ids.items[0..both], x.ids.items[0..both]);
        };
    }
};

test "shared rows: any order of writes, rollbacks, forks, ends and failed steps leaves every holder its own rows, each buffer billed once" {
    // 25: a state moved into a copy whose step had failed.
    for ([_]u64{ 1, 2, 3, 4, 5, 25 }) |seed| {
        try Chats.anyOrder(seed, 400, Lab.width, 5);
        // Most buffers under a page, and all of many pages.
        try Chats.anyOrder(seed, 400, 8, 1);
        try Chats.anyOrder(seed, 400, 512, 1);
    }
}

test "shared rows: held memory is compared in whole pages, and a buffer or a block of rows too many is seen" {
    // Two buffers of 3,750 and 10,000 rows, as Metal holds them and to the byte.
    const two = [_]u64{ 960_000, 2_560_000 };
    for ([_]u64{ 3_538_944, 3_520_000 }) |held| {
        try testing.expect(Lab.fits(held, &two));
        for ([_]u64{ 64 * Lab.width * 4, two[0], two[1] }) |more| try testing.expect(!Lab.fits(held + more, &two));
        try testing.expect(!Lab.fits(held, two[0..1]));
    }
}

test "shared rows: a state does not move into a copy whose step failed" {
    const l = try Lab.init();
    defer l.deinit();
    defer mlx.dropLatchedErrorUnless(false);
    var first = Lab.rows();
    try l.fill(&first, 0, 100);
    var prompt = try first.hold(.kept);
    defer prompt.deinit();
    try l.fill(&first, 100, 200);
    var answer = try first.hold(.kept);
    first.deinit();
    // Another turn from the prompt copies it, in a step that fails.
    var turn = try prompt.hold(.live);
    try reviewLazy(&l, &turn, 5000, 10);
    try l.junk(&turn);
    mlx.latchErrorForTest("[METAL] Command buffer execution failed: Insufficient Memory");
    // The answer is evicted before that request ends.
    answer.deinit();
    turn.deinit();
    try testing.expect(prompt.whole());
    try l.expectFrom(&prompt, 0);
}

test "shared rows: a buffer written again below what was copied from it is not the copy's equal any more" {
    const l = try Lab.init();
    defer l.deinit();
    defer mlx.dropLatchedErrorUnless(false);
    var first = Lab.rows();
    try l.fill(&first, 0, 200);
    // Another request's failure takes this one, which so keeps the others from moving.
    var lost = try first.hold(.kept);
    mlx.latchErrorForTest("[metal::malloc] unable to allocate");
    var prompt = try first.hold(.kept);
    defer prompt.deinit();
    try l.fill(&first, 200, 50);
    var answer = try first.hold(.kept);
    first.deinit();
    // Two turns from the answer: one in place, one in a copy of all 250 rows. Then only the copy stays.
    var a = try answer.hold(.live);
    try l.fill(&a, 250, 10);
    var b = try answer.hold(.live);
    defer b.deinit();
    try l.fill(&b, 250, 10);
    a.deinit();
    answer.deinit();
    // The prompt is answered again, in other words.
    var again = try prompt.hold(.live);
    try l.fill(&again, 7000, 40);
    var other = try again.hold(.kept);
    defer other.deinit();
    again.deinit();
    lost.deinit();
    try l.expectFrom(&prompt, 0);
    try l.expectFrom(&b, 0);
    try testing.expect(other.whole());
    const v = try other.view(other.used, l.s);
    defer _ = mlx.mlx_array_free(v);
    try mlx.check(mlx.mlx_array_eval(v));
    try testing.expectEqual(7000, mlx.mlx_array_data_float32(v).?[200 * Lab.width]);
}

test "shared rows: a step that fails on the stream takes what was kept beside it, also when its request has left" {
    const l = try Lab.init();
    defer l.deinit();
    defer mlx.dropLatchedErrorUnless(false);
    var live = Lab.rows();
    try l.fill(&live, 0, 100);
    var kept = try live.hold(.kept);
    defer kept.deinit();
    // No inverse: MLX finds out on the stream's own thread.
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    var none = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none);
    try mlx.check(mlx.mlx_zeros(&x, &.{ Lab.width, Lab.width }, 2, .float32, l.s));
    try mlx.check(mlx_linalg_inv(&none, x, l.s));
    mlx.installErrorHandler();
    try live.append(none, l.s);
    try reviewSubmit(&.{live.array()});
    live.deinit();
    for (0..2000) |_| if (kept.whole()) @import("../util/crt.zig").sleepMs(1);
    try testing.expect(!kept.whole());
}

extern "c" fn mlx_linalg_inv(res: *A, a: A, s: S) c_int;

test "rows-once review: a copy that was cut short does not stand for the rows of the buffer it came from" {
    const l = try Lab.init();
    defer l.deinit();
    var first = Lab.rows();
    try l.fill(&first, 0, 300);
    var prompt = try first.hold(.kept);
    defer prompt.deinit();
    try l.fill(&first, 300, 100);
    // A second request goes on from the prompt while the first still writes, so it copies 300 rows.
    var second = try prompt.hold(.live);
    try l.fill(&second, 1000, 10);
    var saved = try second.hold(.kept);
    defer saved.deinit();
    second.deinit();
    // Its saved state is cut, the copy moves into a short buffer.
    Lab.cut(&saved, 100);
    first.deinit();
    try l.expectFrom(&prompt, 0);
}

test "rows-once review: a copy written over below what it copied does not stand for the rows of the buffer it came from" {
    const l = try Lab.init();
    defer l.deinit();
    var first = Lab.rows();
    try l.fill(&first, 0, 300);
    var prompt = try first.hold(.kept);
    defer prompt.deinit();
    try l.fill(&first, 300, 100);
    var second = try prompt.hold(.live);
    try l.fill(&second, 1000, 10);
    // A third request goes on from row 200 of what the second one saved, and that is evicted before its first row.
    var saved = try second.hold(.kept);
    second.deinit();
    var part = try saved.hold(.kept);
    Lab.cut(&part, 200);
    var third = try part.hold(.live);
    defer third.deinit();
    part.deinit();
    saved.deinit();
    try l.fill(&third, 2000, 150);
    first.deinit();
    try l.expectFrom(&prompt, 0);
}

test "rows-once review: a live holder reads no rows that another one's failed step may have spoiled" {
    const l = try Lab.init();
    defer l.deinit();
    defer mlx.dropLatchedErrorUnless(false);
    var first = Lab.rows();
    defer first.deinit();
    try l.fill(&first, 0, 100);
    var beside = try first.hold(.live);
    defer beside.deinit();
    try l.fill(&first, 100, 10);
    mlx.latchErrorForTest("[metal::malloc] unable to allocate");
    try testing.expect(!beside.whole());
    try l.expectGone(&beside);
}

test "rows-once review: a saved state whose writer's last step did run is not lost to a later error" {
    const l = try Lab.init();
    defer l.deinit();
    defer mlx.dropLatchedErrorUnless(false);
    var first = Lab.rows();
    try l.fill(&first, 0, 100);
    var saved = try first.hold(.kept);
    defer saved.deinit();
    try reviewLazy(&l, &first, 100, 1);
    first.deinit();
    // The step runs to its end, the cache asks for its bill as it does at every publish, and only then something fails.
    try mlx.check(mlx.mlx_array_eval(saved.array()));
    _ = saved.billed();
    mlx.latchErrorForTest("[metal::malloc] unable to allocate");
    try testing.expect(saved.whole());
}

// ── review: each test below states what should hold; the ones that fail are findings

/// `n` rows of the ids from `from` on, evaluated, for a write that stays lazy.
fn reviewRows(from: usize, n: usize) !A {
    const all = try testing.allocator.alloc([Lab.width]f32, n);
    defer testing.allocator.free(all);
    for (all, from..) |*to, i| to.* = @splat(@floatFromInt(i));
    return mlx.mlx_array_new_data(all.ptr, &.{ @intCast(n), Lab.width }, 2, .float32);
}

/// Appends without evaluating anything.
fn reviewLazy(l: *const Lab, r: *Rows, from: usize, n: usize) !void {
    const x = try reviewRows(from, n);
    defer _ = mlx.mlx_array_free(x);
    try r.append(x, l.s);
}

fn reviewSubmit(xs: []const A) !void {
    const vec = mlx.mlx_vector_array_new_data(xs.ptr, xs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_async_eval(vec));
}

/// Work that keeps the stream busy for a while, under way when `start` returns; its memory stays the same until `end`.
const Busy = struct {
    x: A,
    y: A,

    fn start(l: *const Lab) !Busy {
        var b: Busy = .{ .x = mlx.mlx_array_new(), .y = mlx.mlx_array_new() };
        const n = 3000;
        try mlx.check(mlx.mlx_ones(&b.x, &.{ n, n }, 2, .float32, l.s));
        try mlx.check(mlx.mlx_array_eval(b.x));
        _ = mlx.mlx_synchronize(l.s);
        const before = Lab.active();
        try mlx.check(mlx.mlx_matmul(&b.y, b.x, b.x, l.s));
        try reviewSubmit(&.{b.y});
        for (0..2000) |_| if (Lab.active() < before + 4 * n * n) @import("../util/crt.zig").sleepMs(1);
        return b;
    }

    /// Waits for the work: the next test's base must not hold its buffers.
    fn end(b: *Busy) void {
        _ = mlx.mlx_array_eval(b.y);
        for ([_]A{ b.x, b.y }) |x| _ = mlx.mlx_array_free(x);
    }
};

test "rows-once review: a step that broke off is never computed" {
    const l = try Lab.init();
    defer l.deinit();
    var live = Lab.rows();
    try l.fill(&live, 0, 100);
    var kept = try live.hold(.kept);
    defer kept.deinit();
    // The step's rows hang on work that never ran: on a pair, on sums the other Mac no longer joins.
    try reviewLazy(&l, &live, 100, 400);
    var step = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(step);
    try mlx.check(mlx.mlx_array_set(&step, live.array()));
    live.spoil();
    live.deinit();
    _ = mlx.mlx_synchronize(l.s);
    try testing.expect(!mlx.arrayIsAvailable(step));
}

test "rows-once review: a copy that could not be made leaves no error for the next request" {
    mlx.installErrorHandler();
    const l = try Lab.init();
    defer l.deinit();
    defer mlx.dropLatchedErrorUnless(false);
    var made: usize = 0;
    // Each call of the move fails once.
    for (1..20) |k| {
        var live = Lab.rows();
        try l.fill(&live, 0, 100);
        var kept = try live.hold(.kept);
        defer kept.deinit();
        try l.fill(&live, 100, 400);
        const long = kept.array().ctx;
        mlx.armLatchingFaultForTest(k);
        live.deinit();
        const failed = mlx.latchingFaultFiredForTest();
        mlx.armLatchingFaultForTest(0);
        if (!failed) made = k;
        try testing.expectEqual(failed, kept.array().ctx == long);
        try testing.expect(!mlx.errorPending() and kept.whole());
        try l.expectFrom(&kept, 0);
        if (made > 0) break;
    }
    try testing.expect(made > 3);
}

test "rows-once review: kept rows whose copy was still under way when its writer left are lost with it" {
    const l = try Lab.init();
    defer l.deinit();
    defer mlx.dropLatchedErrorUnless(false);
    var live = Lab.rows();
    try l.fill(&live, 0, 100);
    var kept = try live.hold(.kept);
    defer kept.deinit();
    var busy: Busy = try .start(&l);
    defer busy.end();
    // Past the end: the kept rows move into the new buffer, which the stream has not made yet.
    try reviewLazy(&l, &live, 100, 10);
    try reviewSubmit(&.{live.array()});
    live.deinit();
    const under_way = !mlx.arrayIsAvailable(kept.array());
    mlx.latchErrorForTest("[METAL] Command buffer execution failed: Insufficient Memory");
    if (!under_way) return error.SkipZigTest;
    try testing.expect(!kept.whole());
}

test "rows-once review: the bill holds at every moment, also while a copy is made" {
    const l = try Lab.init();
    defer l.deinit();
    const row = Lab.width * 4;
    var live = Lab.rows();
    try l.fill(&live, 0, 2000);
    var kept = try live.hold(.kept);
    defer kept.deinit();
    try l.fill(&live, 2000, 8000);
    try l.expectHeld(&.{live.billed()});
    const base = Lab.active();
    var busy: Busy = try .start(&l);
    defer busy.end();
    const beside = Lab.active() - base;
    const before = kept.array().ctx;
    live.deinit();
    const held = Lab.active() - beside - l.base;
    try testing.expect(kept.array().ctx != before);
    std.debug.print("a chat left a short state: billed {d} rows, held {d} rows ({d} before)\n", .{ kept.billed() / row, held / row, (base - l.base) / row });
    try testing.expect(held <= Lab.paged(&.{kept.billed()}));
}

test "shared rows: while a longer buffer is made, the bill has the short one too" {
    const l = try Lab.init();
    defer l.deinit();
    var live = Lab.rows();
    defer live.deinit();
    try l.fill(&live, 0, 2000);
    var kept = try live.hold(.kept);
    defer kept.deinit();
    const short = live.bytes();
    var busy: Busy = try .start(&l);
    defer busy.end();
    // The step past the end and the one built behind it, neither run yet.
    for (0..2) |k| {
        try reviewLazy(&l, &live, 2000 + k, 1);
        try reviewSubmit(&.{live.array()});
        if (mlx.arrayIsAvailable(live.array())) return error.SkipZigTest;
        try testing.expectEqual(short + live.bytes(), live.billed());
        try testing.expectEqual(0, kept.billed());
    }
    try mlx.check(mlx.mlx_array_eval(live.array()));
    try testing.expectEqual(live.bytes(), live.billed());
}

test "shared rows: a failure of the work before a move stays for the request it belongs to" {
    const l = try Lab.init();
    defer l.deinit();
    defer mlx.dropLatchedErrorUnless(false);
    var live = Lab.rows();
    try l.fill(&live, 0, 100);
    var kept = try live.hold(.kept);
    defer kept.deinit();
    try l.fill(&live, 100, 400);
    var busy: Busy = try .start(&l);
    defer busy.end();
    const fails = try std.Thread.spawn(.{}, struct {
        fn run() void {
            @import("../util/crt.zig").sleepMs(3);
            mlx.latchErrorForTest("[METAL] Command buffer execution failed: Insufficient Memory");
        }
    }.run, .{});
    if (mlx.arrayIsAvailable(busy.y)) return error.SkipZigTest;
    live.deinit();
    fails.join();
    try testing.expect(mlx.errorPending());
    // They were written before that work.
    try testing.expect(kept.whole());
    try l.expectFrom(&kept, 0);
}

test "rows-once review: two that go on from one state in one unevaluated graph" {
    const l = try Lab.init();
    defer l.deinit();
    for ([_]bool{ false, true }) |second_first| for ([_]usize{ 1000, 900 }) |start| {
        var live = Lab.rows();
        try l.fill(&live, 0, 900);
        if (start > 900) try l.fill(&live, 900, start - 900);
        var kept = try live.hold(.kept);
        live.deinit();
        // Room behind the state in one case, none in the other.
        var a = try kept.hold(.live);
        var b = try kept.hold(.live);
        try reviewLazy(&l, &a, start, 5);
        const a5 = try a.view(a.used, l.s);
        defer _ = mlx.mlx_array_free(a5);
        try reviewLazy(&l, &b, start, 7);
        const k = try kept.view(kept.used, l.s);
        defer _ = mlx.mlx_array_free(k);
        // `a` takes two rows back and writes others there while `a5` still wants the old ones.
        a.used -= 2;
        try reviewLazy(&l, &a, start + 3, 300);
        if (second_first) try reviewSubmit(&.{ b.array(), k, a.array(), a5 }) else try reviewSubmit(&.{ a5, a.array(), k, b.array() });
        try l.expectFrom(&a, 0);
        try l.expectFrom(&b, 0);
        try l.expectFrom(&kept, 0);
        var c = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(c);
        try mlx.check(mlx.mlx_contiguous(&c, a5, false, l.s));
        try mlx.check(mlx.mlx_array_eval(c));
        for (0..start + 5) |i| try testing.expectEqual(@as(f32, @floatFromInt(i)), mlx.mlx_array_data_float32(c).?[i * Lab.width]);
        a.deinit();
        b.deinit();
        try l.expectFrom(&kept, 0);
        kept.deinit();
    };
}

test "rows-once review: any order of lazy writes, views, rollbacks, forks and ends leaves every reader its own rows" {
    const l = try Lab.init();
    defer l.deinit();
    const a = testing.allocator;
    const One = struct { r: Rows, ids: std.ArrayList(f32) = .empty, floor: usize = 0, live: bool };
    const Seen = struct { x: A, ids: []f32 };
    var next: f32 = 0;
    for (0..12) |seed| {
        var all: std.ArrayList(One) = .empty;
        defer all.deinit(a);
        var seen: std.ArrayList(Seen) = .empty;
        defer seen.deinit(a);
        var prng: std.Random.DefaultPrng = .init(seed);
        const rnd = prng.random();
        for (0..400) |_| {
            const k = if (all.items.len == 0) 0 else rnd.uintLessThan(usize, all.items.len);
            const what = rnd.uintLessThan(u8, 14);
            if (all.items.len == 0 or (what == 0 and all.items.len < 10)) {
                try all.append(a, .{ .r = Lab.rows(), .live = true });
            } else if (what <= 2 and all.items.len < 10) {
                const o = &all.items[k];
                const live = rnd.boolean();
                o.floor = o.ids.items.len;
                try all.append(a, .{ .r = try o.r.hold(if (live) .live else .kept), .ids = try o.ids.clone(a), .floor = o.floor, .live = live });
            } else if (what == 3) {
                var o = all.swapRemove(k);
                o.r.deinit();
                o.ids.deinit(a);
            } else if (what <= 6) {
                // A reader built now and run at any time later.
                const o = &all.items[k];
                if (o.r.used > 0 and seen.items.len < 60) try seen.append(a, .{ .x = try o.r.view(o.r.used, l.s), .ids = try a.dupe(f32, o.ids.items) });
            } else if (what == 7) {
                if (all.items[k].r.used > 0) try reviewSubmit(&.{all.items[k].r.array()});
            } else if (all.items[k].live) {
                const o = &all.items[k];
                if (what == 8) {
                    o.r.used = rnd.intRangeAtMost(usize, o.floor, o.r.used);
                    o.ids.shrinkRetainingCapacity(o.r.used);
                }
                const n = 1 + rnd.uintLessThan(usize, if (what == 9) 90 else 3);
                const from: usize = @intFromFloat(next);
                try reviewLazy(&l, &o.r, from, n);
                for (from..from + n) |i| try o.ids.append(a, @floatFromInt(i));
                next += @floatFromInt(n);
            }
        }
        rnd.shuffle(Seen, seen.items);
        for (seen.items) |v| {
            var c = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c);
            try mlx.check(mlx.mlx_contiguous(&c, v.x, false, l.s));
            try mlx.check(mlx.mlx_array_eval(c));
            const got = mlx.mlx_array_data_float32(c).?;
            for (v.ids, 0..) |x, i| for (got[i * Lab.width ..][0..Lab.width]) |y| try testing.expectEqual(x, y);
            _ = mlx.mlx_array_free(v.x);
            a.free(v.ids);
        }
        for (all.items) |*o| {
            try l.expect(&o.r, o.ids.items);
            o.r.deinit();
            o.ids.deinit(a);
        }
        try l.expectHeld(&.{});
    }
}

test "rows-once review: what a step past the buffer's end holds, and which steps copy" {
    const l = try Lab.init();
    defer l.deinit();
    const row = Lab.width * 4;
    const n = 100_000;
    var live = Lab.rows();
    try l.fill(&live, 0, n);
    var kept = try live.hold(.kept);
    defer kept.deinit();
    defer live.deinit();
    try l.expectHeld(&.{live.bytes()});
    var base: usize = Lab.active();
    const was = base - l.base;
    var peak: usize = 0;
    for ([_][]const u8{ "crosses the end", "the one behind it", "a reader waits, crosses nothing" }, 0..) |name, i| {
        const reader = if (i == 2) try live.view(live.used, l.s) else mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(reader);
        _ = mlx.mlx_synchronize(l.s);
        base = Lab.active();
        _ = mlx.mlx_reset_peak_memory();
        const place = if (mlx.arrayIsAvailable(live.array())) mlx.mlx_array_data_float32(live.array()) else null;
        const timer: @import("../util/io_util.zig").Stopwatch = .init(testing.io);
        try l.fill(&live, n + i, 1);
        const ns = timer.read();
        _ = mlx.mlx_get_peak_memory(&peak);
        std.debug.print("step {s}: held {d} rows before, peak {d}, buffer {d} rows, in place {}, {d} us\n", .{ name, (base - l.base) / row, (peak - l.base) / row, live.bytes() / row, place == mlx.mlx_array_data_float32(live.array()), ns / 1000 });
        // Beside the buffers, a few rows for the step's own.
        if (i == 0) try testing.expect(peak - l.base <= was + Lab.paged(&.{live.bytes()}) + 8 * row);
        if (i == 1) try testing.expect(peak - base <= 8 * row);
    }
}

test "rows-once review: a long chat's growth on the GPU, and writes behind work under way" {
    const cpu = mlx.noGpuBackend();
    if (!cpu and mlx.virtualGpu()) return error.SkipZigTest;
    const s = if (cpu) mlx.mlx_default_cpu_stream_new() else mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var was: usize = 0;
    _ = mlx.mlx_set_cache_limit(&was, 0);
    defer _ = mlx.mlx_set_cache_limit(&was, was);
    _ = mlx.mlx_clear_cache();
    // DeepSeek-V4.1 on one of two Macs: three layers with a row every second token and one with a row a token, bf16.
    const tokens: usize = if (cpu) 8192 else 1 << 19;
    for ([_]bool{ false, true }) |reader| {
        const base = Lab.active();
        var all: [8]Rows = undefined;
        for (&all, 0..) |*r, i| r.* = .{ .width = if (i % 2 == 0) 512 else 128, .dtype = .bfloat16 };
        defer for (&all) |*r| r.deinit();
        const add = struct {
            fn add(r: *Rows, n: usize, st: S) !void {
                var x = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(x);
                try mlx.check(mlx.mlx_ones(&x, &.{ @intCast(n), @intCast(r.width) }, 2, r.dtype, st));
                try r.append(x, st);
            }
        }.add;
        for (&all, 0..) |*r, i| {
            try add(r, if (i < 6) tokens / 2 else tokens, s);
            try mlx.check(mlx.mlx_array_eval(r.array()));
        }
        _ = mlx.mlx_synchronize(s);
        const used = Lab.active();
        // Each step reads every row, as the index does. With `reader` the next one is built while it runs, as a lone plain
        // step can be; without, behind its end, as a round with drafts is.
        var last: A = .{ .ctx = null };
        defer if (last.ctx != null) {
            _ = mlx.mlx_array_free(last);
        };
        var cross: u64 = 0;
        var peak: [2]usize = undefined;
        const steps = 64;
        var timer: @import("../util/io_util.zig").Stopwatch = .init(testing.io);
        _ = mlx.mlx_reset_peak_memory();
        for (0..steps + 1) |k| {
            var out: [16]A = undefined;
            var n: usize = 0;
            defer for (out[0..n]) |x| {
                _ = mlx.mlx_array_free(x);
            };
            for (&all, 0..) |*r, i| {
                if (i >= 6 or k % 2 == 0) try add(r, 1, s);
                out[n] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_array_set(&out[n], r.array()));
                n += 1;
                const v = try r.view(r.used, s);
                defer _ = mlx.mlx_array_free(v);
                out[n] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_sum(&out[n], v, false, s));
                n += 1;
            }
            try reviewSubmit(out[0..n]);
            if (last.ctx != null) try mlx.check(mlx.mlx_array_eval(last));
            _ = mlx.mlx_array_set(&last, out[n - 1]);
            if (k == 0 or !reader) {
                try mlx.check(mlx.mlx_array_eval(last));
                _ = mlx.mlx_synchronize(s);
                // MLX lets a launch's inputs go just behind its end.
                @import("../util/crt.zig").sleepMs(1);
            }
            if (k == 0) {
                cross = timer.read();
                _ = mlx.mlx_get_peak_memory(&peak[0]);
                _ = mlx.mlx_reset_peak_memory();
                timer.reset();
            }
        }
        _ = mlx.mlx_synchronize(s);
        const each = timer.read() / steps;
        @import("../util/crt.zig").sleepMs(1);
        _ = mlx.mlx_get_peak_memory(&peak[1]);
        var held: u64 = 0;
        for (&all) |*r| held += Lab.paged(&.{r.bytes()});
        std.debug.print("{d} tokens, {s}: {d} MB of rows, the step past the end {d} us and {d} MB at most, each step behind it {d} us and {d} MB at most over {d} MB\n", .{ tokens, if (reader) "a reader under way at each append" else "none under way, 1 ms of rest a step", used / 1_000_000, cross / 1000, peak[0] / 1_000_000, each / 1000, peak[1] / 1_000_000, held / 1_000_000 });
        // The smallest buffer is a 25th of all. MLX copies one that a launch still reads, and must copy none that nobody reads.
        try testing.expectEqual(reader, peak[1] - base >= held + held / 32);
    }
}
