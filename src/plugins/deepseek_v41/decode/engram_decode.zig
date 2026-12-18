//! Engram rows kept across a conversation's turns in an LRU (`MLX_SERVE_DSV41_ENGRAM_LRU_MB`, read at load: its size in
//! MiB, 1 to 16384; unset: 256), a decode read's misses read at high parallelism.
//!
//! A DSpark verify's 6 rows read 24 n-gram ids a table, past the page cache (the direct Engram reads; a pread a
//! half-row in oMLX's layout, one a record in a repacked table), on a prefetch thread from the forward's start, a row a
//! GCD work item (about 9-10 reads in flight); the first Engram layer waits for the first table's: ~2.0 ms a round, the
//! GPU idle ~1.0 ms of it (tp1, w-20261101-1811: 0.98 ms median at layer 1's entry, the verify's largest gap). Instead:
//! - one LRU of rows over the tables (keyed by table and id, `lru_mb` MiB with its index), kept across requests: a
//!   prompt grid's distinct rows go in as the whole-table read hands its spans over (ENGRAM_DIRECT; 310,174 rows over
//!   the two tables for a 16K-token prompt), and so does every row a decode read reads;
//! - a decode read takes every id the LRU holds from it and reads the others on a pool of `pool_threads` threads, each
//!   read (a repacked table's record, else a row's codes or its scales) a work item;
//! - a DSpark round's verify rows are read into the LRU before its verify asks for them (`early`): its first row
//!   (`t1`) as the draft starts, the drafted rows once the draft's ids are read back, a table at a time on one serial
//!   GCD queue, each read a work item of the pool; a decode read waits for a live early read of its rows
//!   (`awaitEarly`) instead of reading them again. Each rank reads its own tables into its own LRU.
//! The LRU's bytes are billed at the load beside the host's own (`bill.engram_store_bytes`): fewer slot rows where they
//! do not fit beside them; the load line says how many. Exact: a row's bytes are the table's whichever way they come.

const std = @import("std");
const builtin = @import("builtin");

/// The LRU's bytes in MiB (`MLX_SERVE_DSV41_ENGRAM_LRU_MB`), set at load.
/// This file's process state, one copy across `-Dunits` units.
const State = struct {
    lru_mb: u32 = default_mb,
    /// A tensor pair's load: the prompt's Engram reads take the pair's grid reader and first-grid reads (engram.zig's
    /// `Prefetch`).
    pair_line: bool = false,
    /// `dsv41-engram-gcd`: a decode pass's `Prefetch` runs as a GCD work item (engram.zig), set at load.
    decode_gcd: bool = false,
    lru: Lru = .{},
    mutex: Lock = .{},
    pool: Pool = .{},
    /// The pool's threads when it starts (`dsv41-engram-readers`, set at load), and the most a job takes (0: all; a
    /// ubench's sweep).
    readers: usize = pool_threads,
    job_limit: usize = 0,
    /// Two early reads a table: a round's `t1` and its drafted rows can both be in flight.
    early_jobs: [max_tables][early_per_table]Early = @splat(@splat(.{})),
    /// The serial queue the early reads run on, made at the first one.
    early_queue: ?*anyopaque = null,
    /// Under `mutex`.
    counts: Counts = .{},
};
pub const shared_state = @import("../../../sdk/util/shared.zig").Shared(State, "dsv41_engram_decode", .{}, @This());
pub inline fn ps() *State {
    return shared_state.get();
}
pub const default_mb: u32 = 256;
pub const max_mb: u32 = 16384;
/// The decode reads' pool (the caller reads beside it): its threads by default, and the most `dsv41-engram-readers`
/// may ask for.
pub const pool_threads = 64;
pub const max_readers = 256;
/// The most ids one early read takes (a group round's first rows, 32 states at 24 columns; a lone verify's 6 rows),
/// and the tables it may serve.
pub const max_early = @import("../deepseek_v41.zig").group_slots * 24;
pub const max_tables = 4;
pub const early_per_table = 2;
/// The longest row part (codes, scales or biases) an early read holds.
pub const max_part = 512;

pub const Error = error{EngramLruSetting};

/// `value`: null or empty `default_mb`; a whole number of MiB in [1, `max_mb`]; anything else refused by name.
pub fn parseMb(value: ?[]const u8) Error!u32 {
    const v = value orelse return default_mb;
    if (v.len == 0) return default_mb;
    const n = std.fmt.parseInt(u32, v, 10) catch return error.EngramLruSetting;
    if (n == 0 or n > max_mb) return error.EngramLruSetting;
    return n;
}

/// What the load bills for the LRU (`bill.engram_store_bytes`): the bytes `setting` (`MLX_SERVE_DSV41_ENGRAM_LRU_MB`)
/// names, read here because the bill runs before the load sets `lru_mb`; a refused value bills the default (the load
/// refuses it by name).
pub fn billBytes(setting: ?[]const u8) u64 {
    return @as(u64, parseMb(setting) catch default_mb) << 20;
}

/// A pthread mutex: the LRU's users are the prefetch threads, GCD workers and the model's thread, with no `Io` among them.
/// None on Windows, which opens no Engram table (`engram.Table.open`).
const Lock = struct {
    m: if (windows) struct {} else std.c.pthread_mutex_t = .{},
    const windows = builtin.os.tag == .windows;
    fn lock(l: *Lock) void {
        if (comptime !windows) _ = std.c.pthread_mutex_lock(&l.m);
    }
    fn unlock(l: *Lock) void {
        if (comptime !windows) _ = std.c.pthread_mutex_unlock(&l.m);
    }
};

const alloc = std.heap.c_allocator;
const nil: u32 = std.math.maxInt(u32);

/// The LRU: `cap` slots of a row each (codes, scales, biases: `wlen + slen + blen` B, the geometry of the first table it
/// serves; a table of another geometry is read as before), found by key through chained buckets, ordered by use in a
/// list (head: the most recent). Its arrays come to at most `lru_mb` MiB.
const Lru = struct {
    ready: bool = false,
    wlen: usize = 0,
    slen: usize = 0,
    blen: usize = 0,
    row: usize = 0,
    cap: u32 = 0,
    used: u32 = 0,
    keys: []u64 = &.{},
    data: []u8 = &.{},
    hnext: []u32 = &.{},
    prev: []u32 = &.{},
    next: []u32 = &.{},
    buckets: []u32 = &.{},
    shift: u6 = 0,
    head: u32 = nil,
    tail: u32 = nil,

    /// The arrays for `budget` B at this geometry: `cap` rows of `row + 20` B and a bucket for each (rounded up to a
    /// power of two: at most 8 B a row more). False (nothing kept) where they cannot be had.
    fn init(l: *Lru, budget: u64, wlen: usize, slen: usize, blen: usize) bool {
        const row = wlen + slen + blen;
        const n64 = budget / (row + 28);
        if (row == 0 or n64 < 2) return false;
        const n: u32 = @intCast(@min(n64, nil - 1));
        var nb: u64 = 2;
        var bits: u6 = 1;
        while (nb < n) {
            nb <<= 1;
            bits += 1;
        }
        l.* = .{ .wlen = wlen, .slen = slen, .blen = blen, .row = row, .cap = n, .shift = @intCast(64 - @as(u7, bits)) };
        l.keys = alloc.alloc(u64, n) catch return l.drop();
        l.data = alloc.alloc(u8, @as(usize, n) * row) catch return l.drop();
        l.hnext = alloc.alloc(u32, n) catch return l.drop();
        l.prev = alloc.alloc(u32, n) catch return l.drop();
        l.next = alloc.alloc(u32, n) catch return l.drop();
        l.buckets = alloc.alloc(u32, @intCast(nb)) catch return l.drop();
        @memset(l.buckets, nil);
        l.ready = true;
        return true;
    }

    /// Everything let go of; false.
    fn drop(l: *Lru) bool {
        alloc.free(l.keys);
        alloc.free(l.data);
        alloc.free(l.hnext);
        alloc.free(l.prev);
        alloc.free(l.next);
        alloc.free(l.buckets);
        l.* = .{};
        return false;
    }

    fn fits(l: *const Lru, wlen: usize, slen: usize, blen: usize) bool {
        return l.ready and l.wlen == wlen and l.slen == slen and l.blen == blen;
    }

    fn bucketOf(l: *const Lru, key: u64) usize {
        return @intCast((key *% 0x9E3779B97F4A7C15) >> l.shift);
    }

    fn find(l: *const Lru, key: u64) ?u32 {
        var s = l.buckets[l.bucketOf(key)];
        while (s != nil) : (s = l.hnext[s]) {
            if (l.keys[s] == key) return s;
        }
        return null;
    }

    fn unlinkList(l: *Lru, s: u32) void {
        const p = l.prev[s];
        const n = l.next[s];
        if (p != nil) l.next[p] = n else l.head = n;
        if (n != nil) l.prev[n] = p else l.tail = p;
    }

    fn pushFront(l: *Lru, s: u32) void {
        l.prev[s] = nil;
        l.next[s] = l.head;
        if (l.head != nil) l.prev[l.head] = s;
        l.head = s;
        if (l.tail == nil) l.tail = s;
    }

    fn touch(l: *Lru, s: u32) void {
        if (l.head == s) return;
        l.unlinkList(s);
        l.pushFront(s);
    }

    fn unlinkHash(l: *Lru, s: u32) void {
        const bk = l.bucketOf(l.keys[s]);
        var p: u32 = nil;
        var x = l.buckets[bk];
        while (x != nil and x != s) : (x = l.hnext[x]) p = x;
        if (x == nil) return;
        if (p == nil) l.buckets[bk] = l.hnext[s] else l.hnext[p] = l.hnext[s];
    }

    /// Row `key`'s bytes in: an id already held only made the most recent (its bytes are the table's either way), a new
    /// one in a free slot or the least recently used one's.
    fn put(l: *Lru, key: u64, w: []const u8, s: []const u8, b: []const u8) void {
        if (l.find(key)) |x| {
            l.touch(x);
            return;
        }
        var x: u32 = undefined;
        if (l.used < l.cap) {
            x = l.used;
            l.used += 1;
        } else {
            x = l.tail;
            l.unlinkList(x);
            l.unlinkHash(x);
        }
        l.keys[x] = key;
        const bk = l.bucketOf(key);
        l.hnext[x] = l.buckets[bk];
        l.buckets[bk] = x;
        l.pushFront(x);
        const d = l.data[@as(usize, x) * l.row ..][0..l.row];
        @memcpy(d[0..l.wlen], w);
        @memcpy(d[l.wlen..][0..l.slen], s);
        @memcpy(d[l.wlen + l.slen ..][0..l.blen], b);
    }

    /// Row `key`'s bytes copied out when held (it made the most recent).
    fn get(l: *Lru, key: u64, w: []u8, s: []u8, b: []u8) bool {
        const x = l.find(key) orelse return false;
        l.touch(x);
        const d = l.data[@as(usize, x) * l.row ..][0..l.row];
        @memcpy(w, d[0..l.wlen]);
        @memcpy(s, d[l.wlen..][0..l.slen]);
        @memcpy(b, d[l.wlen + l.slen ..][0..l.blen]);
        return true;
    }

    /// The rows held now and the arrays' bytes.
    fn bytes(l: *const Lru) u64 {
        return @as(u64, l.cap) * (l.row + 20) + l.buckets.len * @sizeOf(u32);
    }
};


fn keyOf(fd: c_int, id: u32) u64 {
    return (@as(u64, @as(u32, @bitCast(fd))) << 32) | id;
}

/// The LRU at this geometry: made at its first use (`lru_mb` MiB), null where it serves another geometry or cannot be
/// had. Under the mutex.
fn lruFor(wlen: usize, slen: usize, blen: usize) ?*Lru {
    if (!ps().lru.ready and !ps().lru.init(@as(u64, ps().lru_mb) << 20, wlen, slen, blen)) return null;
    return if (ps().lru.fits(wlen, slen, blen)) &ps().lru else null;
}

/// A prompt grid's table read whole: its distinct ids and their rows (`w`, `s`, `b` in the ids' order) into the LRU.
pub fn keep(fd: c_int, wlen: usize, slen: usize, blen: usize, ids: []const u32, w: []const u8, s: []const u8, b: []const u8) void {
    if (ids.len == 0) return;
    ps().mutex.lock();
    defer ps().mutex.unlock();
    const l = lruFor(wlen, slen, blen) orelse return;
    for (ids, 0..) |id, i| l.put(keyOf(fd, id), w[i * wlen ..][0..wlen], s[i * slen ..][0..slen], b[i * blen ..][0..blen]);
}

/// A decode read of table `fd`'s `ids`: each one the LRU holds copied into its place in `w`, `s` and `b` (rows of `wlen`,
/// `slen`, `blen` B), `held` saying which; the count held.
pub fn take(fd: c_int, ids: []const u32, wlen: usize, slen: usize, blen: usize, w: []u8, s: []u8, b: []u8, held: []bool) usize {
    @memset(held, false);
    ps().mutex.lock();
    defer ps().mutex.unlock();
    const l = lruFor(wlen, slen, blen) orelse return 0;
    var n: usize = 0;
    for (ids, 0..) |id, i| {
        if (!l.get(keyOf(fd, id), w[i * wlen ..][0..wlen], s[i * slen ..][0..slen], b[i * blen ..][0..blen])) continue;
        held[i] = true;
        n += 1;
    }
    return n;
}

/// Table `fd`'s `ids` the LRU does not hold, packed into `out` (at least as long); none is made recent.
pub fn missing(fd: c_int, ids: []const u32, out: []u32) []u32 {
    ps().mutex.lock();
    defer ps().mutex.unlock();
    var n: usize = 0;
    for (ids) |id| {
        if (ps().lru.ready and ps().lru.find(keyOf(fd, id)) != null) continue;
        out[n] = id;
        n += 1;
    }
    return out[0..n];
}

/// The rows a decode read read (those `held` does not mark) into the LRU.
pub fn putMisses(fd: c_int, ids: []const u32, held: []const bool, wlen: usize, slen: usize, blen: usize, w: []const u8, s: []const u8, b: []const u8) void {
    ps().mutex.lock();
    defer ps().mutex.unlock();
    const l = lruFor(wlen, slen, blen) orelse return;
    for (ids, 0..) |id, i| {
        if (i < held.len and held[i]) continue;
        l.put(keyOf(fd, id), w[i * wlen ..][0..wlen], s[i * slen ..][0..slen], b[i * blen ..][0..blen]);
    }
}

// ── the decode reads' pool ──

/// One parallel job: `f(ctx, i)` for each `i` below `n`, claimed one at a time.
const Job = struct {
    ctx: *const anyopaque,
    f: *const fn (ctx: *const anyopaque, i: usize) void,
    n: usize,
    claim: std.atomic.Value(usize) = .init(0),
    done: std.atomic.Value(usize) = .init(0),

    fn drain(j: *Job) void {
        while (true) {
            const i = j.claim.fetchAdd(1, .monotonic);
            if (i >= j.n) return;
            j.f(j.ctx, i);
            _ = j.done.fetchAdd(1, .release);
        }
    }
};

/// `pool_threads` threads parked on a GCD semaphore; the job they help with (`current`, on its caller's stack), and how
/// many of them are looking at it (the caller lets it go only when none is).
const Pool = struct {
    started: bool = false,
    width: usize = 0,
    wake: ?*anyopaque = null,
    current: std.atomic.Value(?*Job) = .init(null),
    inside: std.atomic.Value(u32) = .init(0),
    gate: Lock = .{},
};

const dispatch_time_forever: u64 = std.math.maxInt(u64);
extern "c" fn dispatch_semaphore_create(value: isize) ?*anyopaque;
extern "c" fn dispatch_semaphore_wait(dsema: ?*anyopaque, timeout: u64) isize;
extern "c" fn dispatch_semaphore_signal(dsema: ?*anyopaque) isize;

fn worker() void {
    while (true) {
        _ = dispatch_semaphore_wait(ps().pool.wake, dispatch_time_forever);
        _ = ps().pool.inside.fetchAdd(1, .seq_cst);
        if (ps().pool.current.load(.seq_cst)) |j| j.drain();
        _ = ps().pool.inside.fetchSub(1, .seq_cst);
    }
}

/// The pool's threads, at its first job (as many as start; none: the caller reads alone). Under `pool.gate`.
fn startPool() void {
    ps().pool.started = true;
    if (comptime !builtin.os.tag.isDarwin()) return;
    ps().pool.wake = dispatch_semaphore_create(0) orelse return;
    for (0..@min(ps().readers, max_readers)) |_| {
        const t = std.Thread.spawn(.{ .stack_size = 512 * 1024 }, worker, .{}) catch break;
        t.detach();
        ps().pool.width += 1;
    }
}

/// The pool's threads (0 before its first job, or where none started).
pub fn poolWidth() usize {
    ps().pool.gate.lock();
    defer ps().pool.gate.unlock();
    return ps().pool.width;
}

/// `f(ctx, i)` for every `i` below `n`, on the pool's threads and the caller's; returns when all are done. One job at a
/// time.
pub fn parallel(ctx: *const anyopaque, n: usize, f: *const fn (ctx: *const anyopaque, i: usize) void) void {
    if (n == 0) return;
    ps().pool.gate.lock();
    defer ps().pool.gate.unlock();
    if (!ps().pool.started) startPool();
    var job: Job = .{ .ctx = ctx, .f = f, .n = n };
    const lim = if (ps().job_limit == 0) ps().pool.width else @min(ps().job_limit, ps().pool.width);
    const k = if (comptime builtin.os.tag.isDarwin()) @min(n - 1, lim) else 0;
    if (k > 0) {
        ps().pool.current.store(&job, .seq_cst);
        for (0..k) |_| _ = dispatch_semaphore_signal(ps().pool.wake);
    }
    job.drain();
    while (job.done.load(.acquire) < n) std.atomic.spinLoopHint();
    if (k > 0) {
        ps().pool.current.store(null, .seq_cst);
        while (ps().pool.inside.load(.seq_cst) != 0) std.atomic.spinLoopHint();
    }
}

// ── a verify's rows, read while its draft runs ──

/// An early read's reader: `ids`' rows of the table at `ctx` into `w`, `s` and `b` (`Table.read`'s layout); false on a
/// failed read.
pub const ReadFn = *const fn (ctx: *const anyopaque, ids: []const u32, w: []u8, s: []u8, b: []u8) bool;

/// What the early reads and the decode reads beside them did (`counts`).
pub const Counts = struct {
    /// Ids an early read was asked for, and the rows it read (the others the LRU held or a live read was reading).
    early_asked: u64 = 0,
    early_rows: u64 = 0,
    /// Decode reads that waited for a live early read of their rows, and the µs they waited.
    early_waits: u64 = 0,
    early_wait_us: u64 = 0,
    /// A decode read's rows: those the LRU held when it looked, those it read itself.
    held: u64 = 0,
    read: u64 = 0,

    /// `c` less `before`, field by field.
    pub fn since(c: Counts, before: Counts) Counts {
        var out: Counts = undefined;
        inline for (@typeInfo(Counts).@"struct".field_names) |f| @field(out, f) = @field(c, f) - @field(before, f);
        return out;
    }
};

/// The counts so far.
pub fn counts() Counts {
    ps().mutex.lock();
    defer ps().mutex.unlock();
    return ps().counts;
}

/// One early read: what it reads and where. `live` (under the mutex) from its claim until its rows are in the LRU.
const Early = struct {
    live: bool = false,
    ctx: *const anyopaque = undefined,
    read: ReadFn = undefined,
    fd: c_int = 0,
    wlen: usize = 0,
    slen: usize = 0,
    blen: usize = 0,
    n: usize = 0,
    ids: [max_early]u32 = undefined,
    w: [max_early * max_part]u8 = undefined,
    s: [max_early * max_part]u8 = undefined,
    b: [max_early * max_part]u8 = undefined,

    /// The rows read, put in the LRU and the job let go in one hold of the mutex, so a decode read that stops waiting
    /// finds them there. A failed read puts none: the decode read reads them itself.
    fn run(e: *Early) void {
        const n = e.n;
        const w = e.w[0 .. n * e.wlen];
        const s = e.s[0 .. n * e.slen];
        const b = e.b[0 .. n * e.blen];
        const ok = e.read(e.ctx, e.ids[0..n], w, s, b);
        ps().mutex.lock();
        defer ps().mutex.unlock();
        if (ok) if (lruFor(e.wlen, e.slen, e.blen)) |l| {
            for (e.ids[0..n], 0..) |id, i| l.put(keyOf(e.fd, id), w[i * e.wlen ..][0..e.wlen], s[i * e.slen ..][0..e.slen], b[i * e.blen ..][0..e.blen]);
            ps().counts.early_rows += n;
        };
        e.live = false;
    }

    fn runC(ctx: ?*anyopaque) callconv(.c) void {
        run(@ptrCast(@alignCast(ctx.?)));
    }
};

/// Whether a live early read of table `fd` reads `id`. Under the mutex.
fn reading(fd: c_int, id: u32) bool {
    for (&ps().early_jobs) |*jobs| for (jobs) |*j| {
        if (j.live and j.fd == fd and std.mem.indexOfScalar(u32, j.ids[0..j.n], id) != null) return true;
    };
    return false;
}

/// A free early job of table `slot` claimed for those of `ids` (the first `max_early` new ones) the LRU does not hold
/// and no live early read reads; null where none is left, no job is free or the LRU serves another geometry.
fn claim(slot: usize, ctx: *const anyopaque, read: ReadFn, fd: c_int, wlen: usize, slen: usize, blen: usize, ids: []const u32) ?*Early {
    if (slot >= max_tables or ids.len == 0 or wlen > max_part or slen > max_part or blen > max_part) return null;
    ps().mutex.lock();
    defer ps().mutex.unlock();
    ps().counts.early_asked += ids.len;
    const e = for (&ps().early_jobs[slot]) |*j| {
        if (!j.live) break j;
    } else return null;
    const l = lruFor(wlen, slen, blen) orelse return null;
    var n: usize = 0;
    for (ids) |id| {
        if (n == max_early) break;
        if (l.find(keyOf(fd, id)) != null or reading(fd, id) or std.mem.indexOfScalar(u32, e.ids[0..n], id) != null) continue;
        e.ids[n] = id;
        n += 1;
    }
    if (n == 0) return null;
    e.ctx = ctx;
    e.read = read;
    e.fd = fd;
    e.wlen = wlen;
    e.slen = slen;
    e.blen = blen;
    e.n = n;
    e.live = true;
    return e;
}

const qos_user_initiated: c_uint = 0x19;
extern "c" fn dispatch_queue_attr_make_with_qos_class(attr: ?*anyopaque, qos_class: c_uint, relative_priority: c_int) ?*anyopaque;
extern "c" fn dispatch_queue_create(label: [*:0]const u8, attr: ?*anyopaque) ?*anyopaque;
extern "c" fn dispatch_async_f(queue: ?*anyopaque, context: ?*anyopaque, work: *const fn (?*anyopaque) callconv(.c) void) void;

/// Table `slot`'s rows of `ids` (descriptor `fd`, the table at `ctx`, read by `read`) that the LRU does not hold and no
/// live early read reads, read into the LRU behind the early reads asked before; returns at once, with the rows it
/// asked for (0: none to read, or no job free). One queue keeps the tables in the order a forward takes them.
pub fn early(slot: usize, ctx: *const anyopaque, read: ReadFn, fd: c_int, wlen: usize, slen: usize, blen: usize, ids: []const u32) usize {
    if (comptime !builtin.os.tag.isDarwin()) return 0;
    if (ps().early_queue == null) {
        ps().early_queue = dispatch_queue_create("dsv41.engram.early", dispatch_queue_attr_make_with_qos_class(null, qos_user_initiated, 0)) orelse return 0;
    }
    const e = claim(slot, ctx, read, fd, wlen, slen, blen, ids) orelse return 0;
    const n = e.n;
    dispatch_async_f(ps().early_queue, e, Early.runC);
    return n;
}

/// A decode read of table `fd`'s `ids` waits here while a live early read reads one of them, so it takes those rows
/// from the LRU rather than reading them again; the µs it waited (0: no early read had them).
pub fn awaitEarly(fd: c_int, ids: []const u32) u64 {
    var t0: i64 = 0;
    while (true) {
        {
            ps().mutex.lock();
            defer ps().mutex.unlock();
            const coming = for (ids) |id| {
                if (reading(fd, id)) break true;
            } else false;
            if (!coming) {
                if (t0 == 0) return 0;
                const us: u64 = @intCast(@max(nowUs() - t0, 0));
                ps().counts.early_waits += 1;
                ps().counts.early_wait_us += us;
                return us;
            }
        }
        if (t0 == 0) t0 = nowUs();
        std.Thread.yield() catch {};
    }
}

/// A decode read's rows: `held` the LRU held when it looked, `read` it read itself.
pub fn noteDecode(held: usize, read: usize) void {
    ps().mutex.lock();
    defer ps().mutex.unlock();
    ps().counts.held += held;
    ps().counts.read += read;
}

/// Monotonic µs (0 on Windows, which opens no Engram table).
pub fn nowUs() i64 {
    if (comptime builtin.os.tag == .windows) return 0;
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i64, @intCast(ts.sec)) * 1_000_000 + @divTrunc(@as(i64, @intCast(ts.nsec)), 1000);
}

fn anyLive() bool {
    ps().mutex.lock();
    defer ps().mutex.unlock();
    for (&ps().early_jobs) |*jobs| for (jobs) |*j| if (j.live) return true;
    return false;
}

/// At a table's close: the early reads in flight waited for, then the LRU let go of (the next load makes a new one; a
/// later table may take the same descriptor).
pub fn forget(fd: c_int) void {
    _ = fd;
    while (anyLive()) std.Thread.yield() catch {};
    ps().mutex.lock();
    defer ps().mutex.unlock();
    if (ps().lru.ready) _ = ps().lru.drop();
}

/// The LRU's rows held, its slots and its arrays' bytes now.
pub fn size() struct { rows: u64, cap: u64, bytes: u64 } {
    ps().mutex.lock();
    defer ps().mutex.unlock();
    return .{ .rows = ps().lru.used, .cap = ps().lru.cap, .bytes = if (ps().lru.ready) ps().lru.bytes() else 0 };
}

// ── tests ──

const testing = std.testing;

fn resetForTest() void {
    if (ps().lru.ready) _ = ps().lru.drop();
}

test "engram decode setting: the LRU's MiB (unset 256; 1 to 16384), anything else refused by name" {
    try testing.expectEqual(@as(u32, 256), try parseMb(null));
    try testing.expectEqual(@as(u32, 256), try parseMb(""));
    try testing.expectEqual(@as(u32, 1), try parseMb("1"));
    try testing.expectEqual(@as(u32, 16384), try parseMb("16384"));
    for ([_][]const u8{ "0", "16385", "-1", "256M", " 256", "1.5" }) |v| try testing.expectError(error.EngramLruSetting, parseMb(v));
    // Billed at the size its setting names, before a load sets `lru_mb`; a refused value bills the default.
    try testing.expectEqual(@as(u64, 300 << 20), billBytes("300"));
    try testing.expectEqual(@as(u64, default_mb) << 20, billBytes("lots"));
}

test "engram decode LRU: a grid's rows taken by id across tables, the least recently used giving way, a used row kept" {
    const saved = ps().lru_mb;
    defer {
        ps().lru_mb = saved;
        resetForTest();
    }
    ps().lru_mb = 1;
    resetForTest();
    // 1 MiB at 8 + 4 B rows (40 B with the index): 26,214 slots
    const a: c_int = 9999;
    const z: c_int = 9998;
    const w37 = [16]u8{ 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2 };
    const s37 = [8]u8{ 10, 10, 10, 10, 20, 20, 20, 20 };
    const w7z: [8]u8 = @splat(5);
    const s7z: [4]u8 = @splat(50);
    keep(a, 8, 4, 0, &.{ 3, 7 }, &w37, &s37, &.{});
    keep(z, 8, 4, 0, &.{7}, &w7z, &s7z, &.{});
    try testing.expectEqual(@as(u64, 3), size().rows);
    try testing.expectEqual(@as(u64, (1 << 20) / 40), size().cap);
    try testing.expect(size().bytes <= 1 << 20);
    var w: [24]u8 = @splat(0);
    var s: [12]u8 = @splat(0);
    var held: [3]bool = undefined;
    // table a's 7 and 3 held, 5 not; table z's 7 is its own row
    try testing.expectEqual(@as(usize, 2), take(a, &.{ 7, 5, 3 }, 8, 4, 0, &w, &s, &.{}, &held));
    try testing.expectEqualSlices(bool, &.{ true, false, true }, &held);
    try testing.expectEqualSlices(u8, &[24]u8{ 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1 }, &w);
    try testing.expectEqualSlices(u8, &[12]u8{ 20, 20, 20, 20, 0, 0, 0, 0, 10, 10, 10, 10 }, &s);
    try testing.expectEqual(@as(usize, 1), take(z, &.{7}, 8, 4, 0, w[0..8], s[0..4], &.{}, held[0..1]));
    try testing.expectEqual(@as(u8, 5), w[0]);
    // asked without a read: table a lacks 5 and 9, table z holds its 7
    var out: [3]u32 = undefined;
    try testing.expectEqualSlices(u32, &.{ 5, 9 }, missing(a, &.{ 7, 5, 9 }, &out));
    try testing.expectEqual(@as(usize, 0), missing(z, &.{7}, &out).len);
    // the read row (5) put in; held rows are not put again
    @memset(w[8..16], 9);
    putMisses(a, &.{ 7, 5, 3 }, &.{ true, false, true }, 8, 4, 0, &w, &s, &.{});
    try testing.expectEqual(@as(u64, 4), size().rows);
    try testing.expectEqual(@as(usize, 1), take(a, &.{5}, 8, 4, 0, w[0..8], s[0..4], &.{}, held[0..1]));
    try testing.expectEqual(@as(u8, 9), w[0]);
    // another geometry is not served
    try testing.expectEqual(@as(usize, 0), take(a, &.{7}, 16, 4, 0, w[0..16], s[0..4], &.{}, held[0..1]));
    // a grid of cap - 1 new rows: three of the four held give way in order of use, table a's 3 (used just now) stays
    const cap: usize = @intCast(size().cap);
    try testing.expectEqual(@as(usize, 1), take(a, &.{3}, 8, 4, 0, w[0..8], s[0..4], &.{}, held[0..1]));
    const ids = try testing.allocator.alloc(u32, cap - 1);
    defer testing.allocator.free(ids);
    for (ids, 0..) |*x, i| x.* = @intCast(1000 + i);
    const wb = try testing.allocator.alloc(u8, ids.len * 8);
    defer testing.allocator.free(wb);
    @memset(wb, 7);
    const sb = try testing.allocator.alloc(u8, ids.len * 4);
    defer testing.allocator.free(sb);
    @memset(sb, 7);
    keep(a, 8, 4, 0, ids, wb, sb, &.{});
    try testing.expectEqual(@as(u64, cap), size().rows);
    // given way: z's 7, a's 7 and 5 (used before a's 3); a's 3 and the grid's rows held
    try testing.expectEqual(@as(usize, 0), take(z, &.{7}, 8, 4, 0, w[0..8], s[0..4], &.{}, held[0..1]));
    try testing.expectEqual(@as(usize, 0), take(a, &.{ 7, 5 }, 8, 4, 0, w[0..16], s[0..8], &.{}, held[0..2]));
    try testing.expectEqual(@as(usize, 2), take(a, &.{ 3, 1000 }, 8, 4, 0, w[0..16], s[0..8], &.{}, held[0..2]));
    try testing.expectEqual(@as(u8, 1), w[0]);
    try testing.expectEqual(@as(u8, 7), w[8]);
    // dropped at a table's close
    forget(a);
    try testing.expectEqual(@as(u64, 0), size().rows);
}

test "engram decode pool: every item once, on the pool's threads and the caller's, job after job" {
    const Count = struct {
        hits: [1000]std.atomic.Value(u32) = @splat(.init(0)),
        fn one(ctx: *const anyopaque, i: usize) void {
            const c: *const @This() = @ptrCast(@alignCast(ctx));
            _ = @constCast(&c.hits[i]).fetchAdd(1, .monotonic);
        }
    };
    for ([_]usize{ 1, 2, 65, 1000, 7, 1000 }) |n| {
        var c: Count = .{};
        parallel(&c, n, Count.one);
        for (c.hits[0..n]) |*h| try testing.expectEqual(@as(u32, 1), h.load(.monotonic));
        for (c.hits[n..]) |*h| try testing.expectEqual(@as(u32, 0), h.load(.monotonic));
    }
    if (comptime builtin.os.tag.isDarwin()) try testing.expect(ps().pool.width > 0);
}

/// A table reader for the early-read tests: row `id`'s codes are `id, id`, its scale `id * 10`; every call counted.
const FakeRead = struct {
    var calls: std.atomic.Value(usize) = .init(0);
    var got: [8]u32 = undefined;
    var n: usize = 0;
    fn read(ctx: *const anyopaque, ids: []const u32, w: []u8, s: []u8, b: []u8) bool {
        _ = ctx;
        _ = b;
        _ = calls.fetchAdd(1, .monotonic);
        n = ids.len;
        for (ids, 0..) |id, i| {
            if (i < got.len) got[i] = id;
            w[2 * i] = @truncate(id);
            w[2 * i + 1] = @truncate(id);
            s[i] = @truncate(id * 10);
        }
        return true;
    }
};

test "engram decode early read: the ids the LRU does not hold read on the queue into it" {
    if (comptime !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    const saved = ps().lru_mb;
    defer {
        ps().lru_mb = saved;
        resetForTest();
    }
    ps().lru_mb = 1;
    resetForTest();
    FakeRead.calls.store(0, .monotonic);
    const fd: c_int = 4444;
    keep(fd, 2, 1, 0, &.{5}, &.{ 5, 5 }, &.{50}, &.{});
    const tag: u8 = 0;
    // 5 is held, 6 repeats: 6 and 8 read
    try testing.expectEqual(@as(usize, 2), early(1, &tag, FakeRead.read, fd, 2, 1, 0, &.{ 6, 5, 8, 6 }));
    while (anyLive()) std.Thread.yield() catch {};
    try testing.expectEqual(@as(usize, 1), FakeRead.calls.load(.monotonic));
    try testing.expectEqualSlices(u32, &.{ 6, 8 }, FakeRead.got[0..FakeRead.n]);
    var w: [6]u8 = undefined;
    var s: [3]u8 = undefined;
    var held: [3]bool = undefined;
    try testing.expectEqual(@as(usize, 3), take(fd, &.{ 8, 5, 6 }, 2, 1, 0, &w, &s, &.{}, &held));
    try testing.expectEqualSlices(u8, &.{ 8, 8, 5, 5, 6, 6 }, &w);
    try testing.expectEqualSlices(u8, &.{ 80, 50, 60 }, &s);
    // nothing new: no read
    try testing.expectEqual(@as(usize, 0), early(1, &tag, FakeRead.read, fd, 2, 1, 0, &.{ 5, 6 }));
    while (anyLive()) std.Thread.yield() catch {};
    try testing.expectEqual(@as(usize, 1), FakeRead.calls.load(.monotonic));
}

test "engram decode early read: a claim skips held and live rows, a decode read waits for the live read and finds its rows" {
    const saved = ps().lru_mb;
    defer {
        ps().lru_mb = saved;
        resetForTest();
    }
    ps().lru_mb = 1;
    resetForTest();
    FakeRead.calls.store(0, .monotonic);
    const fd: c_int = 4445;
    const other: c_int = 4446;
    keep(fd, 2, 1, 0, &.{5}, &.{ 5, 5 }, &.{50}, &.{});
    const before = counts();
    const tag: u8 = 0;
    // `t1`'s read: 5 is held; 7 and 9 claimed
    const a = claim(0, &tag, FakeRead.read, fd, 2, 1, 0, &.{ 5, 7, 9 }).?;
    try testing.expectEqualSlices(u32, &.{ 7, 9 }, a.ids[0..a.n]);
    // the drafted rows while it is live: 7 is being read, so only 11 and 13
    const b = claim(0, &tag, FakeRead.read, fd, 2, 1, 0, &.{ 7, 11, 13, 11 }).?;
    try testing.expectEqualSlices(u32, &.{ 11, 13 }, b.ids[0..b.n]);
    // both jobs of table 0 live: no third; another table's descriptor has its own rows
    try testing.expect(claim(0, &tag, FakeRead.read, fd, 2, 1, 0, &.{15}) == null);
    try testing.expect(!reading(other, 7));
    // a decode read of 9 and 13 waits for both reads, a read of rows no early read has does not
    try testing.expectEqual(@as(u64, 0), awaitEarly(fd, &.{ 5, 21 }));
    try testing.expectEqual(@as(u64, 0), awaitEarly(other, &.{ 7, 9 }));
    // the reads finish on another thread 2 ms after this read starts waiting for them
    const Runner = struct {
        fn go(x: *Early, y: *Early) void {
            const ts = std.c.timespec{ .sec = 0, .nsec = 2 * std.time.ns_per_ms };
            _ = std.c.nanosleep(&ts, null);
            x.run();
            y.run();
        }
    };
    const th = try std.Thread.spawn(.{}, Runner.go, .{ a, b });
    const waited = awaitEarly(fd, &.{ 9, 13 });
    th.join();
    try testing.expect(waited >= 1000);
    // what it then takes is the reads' rows; nothing live is left
    var w: [8]u8 = undefined;
    var s: [4]u8 = undefined;
    var held: [4]bool = undefined;
    try testing.expectEqual(@as(usize, 4), take(fd, &.{ 9, 13, 7, 11 }, 2, 1, 0, &w, &s, &.{}, &held));
    try testing.expectEqualSlices(u8, &.{ 9, 9, 13, 13, 7, 7, 11, 11 }, &w);
    try testing.expectEqualSlices(u8, &.{ 90, 130, 70, 110 }, &s);
    try testing.expect(!anyLive());
    const c = counts().since(before);
    try testing.expectEqual(@as(u64, 3 + 4 + 1), c.early_asked);
    try testing.expectEqual(@as(u64, 4), c.early_rows);
    try testing.expectEqual(@as(u64, 1), c.early_waits);
    try testing.expectEqual(@as(usize, 2), FakeRead.calls.load(.monotonic));
}

test "dsv41 group slots: the early Engram read takes every state's first row" {
    const saved = ps().lru_mb;
    defer {
        ps().lru_mb = saved;
        resetForTest();
    }
    ps().lru_mb = 1;
    resetForTest();
    const tag: u8 = 0;
    var ids: [32 * 24]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i);
    const job = claim(0, &tag, FakeRead.read, 4447, 2, 1, 0, &ids).?;
    defer job.run();
    try testing.expectEqual(ids.len, job.n);
}
