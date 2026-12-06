//! A batched decode's pooled KV (`KvPool`). Each layer keeps every member slot's keys and values in one
//! `[rows, kv_heads, T, head_dim]` array. A tick then appends every member's row with one scatter and reads them all
//! with one masked SDPA, at any row count. With a cache per slot, every row paid its own append, pad and concat
//! kernels on every layer of every tick, and a batch of hundreds of slots did not scale.
//!
//! A member's `KVCache` is lent (`KVCache.lent`). Its own buffers are freed, while its offsets and `step` stay current.
//! Any `KVCache` call that reads or writes rows takes them back first (`KVCache.settle`, then `reclaim`). A slot the
//! tick does not carry goes home at the next `bind`. A member keeps its row until it leaves, and free rows are reused.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const abi = @import("../../abi/plugin.zig");
const KVCache = @import("cache.zig").KVCache;
const materializedOwnedCopy = @import("../../mlx/array.zig").materializedOwnedCopy;

pub const loner = abi.RowsView.loner;

/// Columns grow in chunks of this many tokens, rows by a quarter. A grow copies the pool. A fixed row chunk would
/// hold dozens of empty rows as long as the longest member, which is many gigabytes at long contexts.
const T_CHUNK = 128;
/// The pool holds at most this many times the keys its rows use (rows times the longest row, against their sum). It is
/// the stacked arm's `MAX_PAD_WASTE`. Past it, the longest slots attend alone.
pub const MAX_WASTE: f64 = 1.5;

pub const KvPool = struct {
    allocator: std.mem.Allocator = std.heap.c_allocator,
    s: mlx.mlx_stream = .{ .ctx = null },
    /// Per cache layer. A null array is a layer no member holds.
    k: []mlx.mlx_array = &.{},
    v: []mlx.mlx_array = &.{},
    heads: c_int = 0,
    head_dim: c_int = 0,
    v_head_dim: c_int = 0,
    dtype: mlx.mlx_dtype = .bfloat16,
    row_cap: usize = 0,
    t_cap: usize = 0,
    /// Pool row to member, `row_cap` long. Null is a free row.
    members: []?*KVCache = &.{},
    live: usize = 0,
    tick: Tick = .{},

    const Tick = struct {
        n: usize = 0,
        /// Pooled rows this tick. 0 means the pool serves no row.
        m: usize = 0,
        hi: usize = 0,
        t: usize = 0,
        identity: bool = false,
        rows: []u32 = &.{},
        scatter_rows: mlx.mlx_array = .{ .ctx = null },
        scatter_cols: mlx.mlx_array = .{ .ctx = null },
        /// Batch rows of the pooled rows, in scatter order. Null when every row is pooled.
        k_take: mlx.mlx_array = .{ .ctx = null },
        q_rows: mlx.mlx_array = .{ .ctx = null },
        out_rows: mlx.mlx_array = .{ .ctx = null },
        mask: mlx.mlx_array = .{ .ctx = null },
        /// This tick's `[hi, H, t, D]` read of each layer, made by `view`.
        k_views: []mlx.mlx_array = &.{},
        v_views: []mlx.mlx_array = &.{},
    };

    pub fn deinit(self: *KvPool) void {
        self.endTick();
        for (self.members) |m| if (m) |c| self.reclaimRow(c) catch self.forgetRow(c);
        self.dissolve();
    }

    /// Frees what the last tick made. Its graph keeps what it still reads.
    pub fn endTick(self: *KvPool) void {
        const t = &self.tick;
        inline for (.{ "scatter_rows", "scatter_cols", "k_take", "q_rows", "out_rows", "mask" }) |f| freeArr(&@field(t, f));
        for (t.k_views) |*a| freeArr(a);
        for (t.v_views) |*a| freeArr(a);
        self.allocator.free(t.k_views);
        self.allocator.free(t.v_views);
        self.allocator.free(t.rows);
        t.* = .{};
    }

    /// Binds a batched tick over `caches`, in batch order. Members the tick does not carry go home. The slots the waste
    /// rule admits join, shortest first, and the rest are loners that read their own views. Then it sizes the pool to
    /// its rows and longest row, and builds the tick's gathers and mask.
    pub fn bind(self: *KvPool, caches: []const *KVCache, s: mlx.mlx_stream) !void {
        self.s = s;
        self.endTick();
        const a = self.allocator;
        const n = caches.len;
        const present = try a.alloc(bool, self.row_cap);
        defer a.free(present);
        @memset(present, false);
        for (caches) |c| if (c.lent == self) {
            present[c.lent_row] = true;
        };
        for (self.members, 0..) |m, r| if (m) |c| if (!present[r]) try self.reclaimRow(c);

        // Candidates are members and poolable slots, shortest first. Keep the longest prefix the waste rule admits.
        const Cand = struct { b: usize, len: usize };
        const cand = try a.alloc(Cand, n);
        defer a.free(cand);
        var nc: usize = 0;
        for (caches, 0..) |c, b| {
            if (c.lent == self or self.poolable(c)) {
                cand[nc] = .{ .b = b, .len = c.entries[firstLayer(c)].offset };
                nc += 1;
            }
        }
        std.sort.pdq(Cand, cand[0..nc], {}, struct {
            fn lt(_: void, x: Cand, y: Cand) bool {
                return x.len < y.len;
            }
        }.lt);
        var keep: usize = 0;
        var sum: f64 = 0;
        for (cand[0..nc], 0..) |cd, i| {
            sum += @floatFromInt(cd.len + 1);
            const rows: f64 = @floatFromInt(i + 1);
            if (rows * @as(f64, @floatFromInt(cd.len + 1)) <= MAX_WASTE * sum) keep = i + 1;
        }
        if (keep < 2) keep = 0;
        for (cand[keep..nc]) |cd| if (caches[cd.b].lent == self) try self.reclaimRow(caches[cd.b]);
        self.dissolve();
        if (keep == 0) return self.bindLoners(n);

        // Size the pool for the members plus the joiners, then copy the joiners in.
        var joiners: usize = 0;
        var need_t: usize = 0;
        for (cand[0..keep]) |cd| {
            if (caches[cd.b].lent != self) joiners += 1;
            need_t = @max(need_t, cd.len + 1);
        }
        if (self.live == 0 and joiners > 0) try self.adoptGeometry(caches[cand[0].b]);
        var hi: usize = 0;
        var free_below: usize = 0;
        for (self.members, 0..) |m, r| {
            if (m != null) hi = r + 1;
        }
        for (self.members[0..hi]) |m| {
            if (m == null) free_below += 1;
        }
        const rows_hi = hi + (joiners -| free_below);
        try self.resize(rows_hi, need_t);
        for (cand[0..keep]) |cd| {
            const c = caches[cd.b];
            if (c.lent == self) continue;
            const r = for (self.members, 0..) |m, i| {
                if (m == null) break i;
            } else unreachable;
            try self.join(c, r);
        }
        try self.buildTick(caches);
    }

    /// A tick the pool serves no row of. Every row reads its own view.
    fn bindLoners(self: *KvPool, n: usize) !void {
        self.tick.rows = try self.allocator.alloc(u32, n);
        @memset(self.tick.rows, loner);
        self.tick.n = n;
    }

    /// Whether `c` can join. It needs dense storage, every held layer a full buffer from position 0 at one length, and
    /// the layers and widths the pool holds.
    fn poolable(self: *const KvPool, c: *const KVCache) bool {
        if (c.lent != null or c.config.scheme != .off) return false;
        var len: ?usize = null;
        for (c.entries, 0..) |*e, l| {
            const held = l < self.k.len and self.k[l].ctx != null;
            if (!e.initialized) {
                if (self.live > 0 and held) return false;
                continue;
            }
            if (e.base != 0 or e.keep != 0 or e.window != 0 or e.keys.ctx == null) return false;
            if (self.live > 0) {
                if (!held) return false;
                const ks = mlx.getShape(e.keys);
                const vs = mlx.getShape(e.values);
                if (ks.len != 4 or ks[1] != self.heads or ks[3] != self.head_dim or vs[3] != self.v_head_dim) return false;
                if (mlx.mlx_array_dtype(e.keys) != self.dtype) return false;
            }
            if (len) |x| if (x != e.offset) return false;
            len = e.offset;
        }
        return len != null and len.? > 0;
    }

    fn adoptGeometry(self: *KvPool, c: *const KVCache) !void {
        const l = firstLayer(c);
        const ks = mlx.getShape(c.entries[l].keys);
        self.heads = ks[1];
        self.head_dim = ks[3];
        self.v_head_dim = mlx.getShape(c.entries[l].values)[3];
        self.dtype = mlx.mlx_array_dtype(c.entries[l].keys);
        if (self.k.len != c.entries.len) {
            self.allocator.free(self.k);
            self.allocator.free(self.v);
            self.k = try self.allocator.alloc(mlx.mlx_array, c.entries.len);
            self.v = try self.allocator.alloc(mlx.mlx_array, c.entries.len);
            for (self.k, self.v) |*kk, *vv| {
                kk.* = .{ .ctx = null };
                vv.* = .{ .ctx = null };
            }
        }
        // An empty array marks a held layer. `resize` allocates every held layer.
        for (c.entries, 0..) |*e, i| {
            if (!e.initialized or self.k[i].ctx != null) continue;
            self.k[i] = try zeros(self.s, &.{ 0, self.heads, 0, self.head_dim }, self.dtype);
            self.v[i] = try zeros(self.s, &.{ 0, self.heads, 0, self.v_head_dim }, self.dtype);
        }
        self.row_cap = 0;
        self.t_cap = 0;
    }

    /// Makes rows `[0, rows)` and columns `[0, cols)` fit. Grows in chunks, and shrinks when under half is used. Each
    /// layer's copy is evaluated before the next starts, so the transient is one layer's old and new arrays.
    fn resize(self: *KvPool, rows: usize, cols: usize) !void {
        var new_rows = self.row_cap;
        if (rows > new_rows or rows * 2 <= new_rows) new_rows = @max(rows + rows / 4, rows + 1);
        var new_t = self.t_cap;
        if (cols > new_t or (new_t > T_CHUNK and (cols + T_CHUNK) * 2 <= new_t)) new_t = roundUp(cols + T_CHUNK / 4, T_CHUNK);
        if (new_rows == self.row_cap and new_t == self.t_cap) return;
        const keep_rows: c_int = @intCast(@min(new_rows, self.row_cap));
        const keep_t: c_int = @intCast(@min(new_t, self.t_cap));
        for (self.k, self.v) |*kk, *vv| {
            if (kk.ctx == null) continue;
            inline for (.{ kk, vv }) |buf| {
                const d = mlx.getShape(buf.*)[3];
                var fresh = try zeros(self.s, &.{ @intCast(new_rows), self.heads, @intCast(new_t), d }, self.dtype);
                errdefer _ = mlx.mlx_array_free(fresh);
                if (keep_rows > 0 and keep_t > 0) {
                    const part = try slice4(self.s, buf.*, .{ 0, 0, 0, 0 }, .{ keep_rows, self.heads, keep_t, d });
                    defer _ = mlx.mlx_array_free(part);
                    try sliceUpdate4(self.s, &fresh, part, .{ 0, 0, 0, 0 }, .{ keep_rows, self.heads, keep_t, d });
                }
                try mlx.check(mlx.mlx_array_eval(fresh));
                _ = mlx.mlx_array_free(buf.*);
                buf.* = fresh;
            }
        }
        const members = try self.allocator.alloc(?*KVCache, new_rows);
        @memset(members, null);
        for (self.members[0..@min(new_rows, self.members.len)], 0..) |m, r| members[r] = m;
        self.allocator.free(self.members);
        self.members = members;
        self.row_cap = new_rows;
        self.t_cap = new_t;
    }

    /// Copies `c`'s rows into pool row `r` and frees its own buffers.
    fn join(self: *KvPool, c: *KVCache, r: usize) !void {
        const rc: c_int = @intCast(r);
        for (c.entries, 0..) |*e, l| {
            if (!e.initialized) continue;
            const len: c_int = @intCast(e.offset);
            try self.copyIn(&self.k[l], e.keys, rc, len, self.head_dim);
            try self.copyIn(&self.v[l], e.values, rc, len, self.v_head_dim);
            inline for (.{ "keys", "values", "key_view", "value_view" }) |f| freeArr(&@field(e, f));
            e.shared_view = false;
        }
        c.lent = self;
        c.lent_row = @intCast(r);
        self.members[r] = c;
        self.live += 1;
    }

    fn copyIn(self: *KvPool, pool: *mlx.mlx_array, own: mlx.mlx_array, rc: c_int, len: c_int, d: c_int) !void {
        const src = try slice4(self.s, own, .{ 0, 0, 0, 0 }, .{ 1, self.heads, len, d });
        defer _ = mlx.mlx_array_free(src);
        try sliceUpdate4(self.s, pool, src, .{ rc, 0, 0, 0 }, .{ rc + 1, self.heads, len, d });
    }

    /// Gives `c` its rows back (`KVCache.settle`) and frees the pool once no member is left.
    pub fn reclaim(self: *KvPool, c: *KVCache) !void {
        try self.reclaimRow(c);
        self.dissolve();
    }

    /// Drops `c`'s row without copying it, because the cache is being freed or overwritten.
    pub fn forget(self: *KvPool, c: *KVCache) void {
        self.forgetRow(c);
        self.dissolve();
    }

    /// Copies `c`'s rows, each layer into an exact-size buffer of its own. The copies are dispatched together, so
    /// nothing outside the pool still reads its arrays when the next tick writes them in place.
    fn reclaimRow(self: *KvPool, c: *KVCache) !void {
        const r = c.lent_row;
        if (r >= self.members.len or self.members[r] != c) return error.KvPoolRowLost;
        const rc: c_int = @intCast(r);
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        for (c.entries, 0..) |*e, l| {
            if (!e.initialized or l >= self.k.len or self.k[l].ctx == null) continue;
            const len: c_int = @intCast(e.offset);
            try self.copyOut(self.k[l], &e.keys, &e.key_view, rc, len, self.head_dim, vec);
            try self.copyOut(self.v[l], &e.values, &e.value_view, rc, len, self.v_head_dim, vec);
        }
        try mlx.check(mlx.mlx_async_eval(vec));
        self.forgetRow(c);
    }

    fn copyOut(self: *KvPool, pool: mlx.mlx_array, buf: *mlx.mlx_array, view_: *mlx.mlx_array, rc: c_int, len: c_int, d: c_int, vec: mlx.mlx_vector_array) !void {
        const src = try slice4(self.s, pool, .{ rc, 0, 0, 0 }, .{ rc + 1, self.heads, len, d });
        defer _ = mlx.mlx_array_free(src);
        const own = try materializedOwnedCopy(self.s, src);
        freeArr(buf);
        buf.* = own;
        freeArr(view_);
        try mlx.check(mlx.mlx_array_set(view_, own));
        _ = mlx.mlx_vector_array_append_value(vec, own);
    }

    fn forgetRow(self: *KvPool, c: *KVCache) void {
        const r = c.lent_row;
        c.lent = null;
        if (r >= self.members.len or self.members[r] != c) return;
        self.members[r] = null;
        self.live -= 1;
    }

    /// What the pool holds for `c`. It is an even share of everything the pool allocated, free rows and spare columns
    /// included, so its members' admission bills add up to the pool, as a cache's bill covers its own capacity.
    pub fn lentBytes(self: *const KvPool, c: *const KVCache) u64 {
        if (self.live == 0) return 0;
        var total: u64 = 0;
        for (c.entries, 0..) |e, l| {
            if (!e.initialized or l >= self.k.len or self.k[l].ctx == null) continue;
            const item: u64 = mlx.mlx_array_itemsize(self.k[l]);
            total += @as(u64, @intCast(self.heads)) * @as(u64, @intCast(self.head_dim + self.v_head_dim)) * item * self.t_cap * self.row_cap;
        }
        return total / self.live;
    }

    fn dissolve(self: *KvPool) void {
        if (self.live > 0) return;
        for (self.k) |*a| freeArr(a);
        for (self.v) |*a| freeArr(a);
        self.allocator.free(self.k);
        self.allocator.free(self.v);
        self.allocator.free(self.members);
        self.k = &.{};
        self.v = &.{};
        self.members = &.{};
        self.row_cap = 0;
        self.t_cap = 0;
    }

    fn buildTick(self: *KvPool, caches: []const *KVCache) !void {
        const a = self.allocator;
        const t = &self.tick;
        const n = caches.len;
        t.n = n;
        t.rows = try a.alloc(u32, n);
        var hi: usize = 0;
        for (self.members, 0..) |m, r| {
            if (m != null) hi = r + 1;
        }
        var m: usize = 0;
        var len_max: usize = 0;
        for (caches, 0..) |c, b| {
            if (c.lent == self) {
                t.rows[b] = c.lent_row;
                m += 1;
                len_max = @max(len_max, c.entries[firstLayer(c)].offset);
            } else t.rows[b] = loner;
        }
        t.m = m;
        t.hi = hi;
        t.t = len_max + 1;
        const srows = try a.alloc(i32, m);
        defer a.free(srows);
        const scols = try a.alloc(i32, m);
        defer a.free(scols);
        const ktake = try a.alloc(i32, m);
        defer a.free(ktake);
        const qrows = try a.alloc(i32, hi);
        defer a.free(qrows);
        const lim = try a.alloc(i32, hi);
        defer a.free(lim);
        const outr = try a.alloc(i32, n);
        defer a.free(outr);
        @memset(qrows, 0);
        @memset(lim, 1);
        var j: usize = 0;
        var lone: usize = 0;
        t.identity = m == n and hi == n;
        for (caches, 0..) |c, b| {
            const r = t.rows[b];
            if (r == loner) {
                outr[b] = @intCast(hi + lone);
                lone += 1;
                continue;
            }
            const len = c.entries[firstLayer(c)].offset;
            srows[j] = @intCast(r);
            scols[j] = @intCast(len);
            ktake[j] = @intCast(b);
            j += 1;
            qrows[r] = @intCast(b);
            lim[r] = @intCast(len + 1);
            outr[b] = @intCast(r);
            if (r != b) t.identity = false;
        }
        t.scatter_rows = intArray(srows);
        t.scatter_cols = intArray(scols);
        if (m < n) t.k_take = intArray(ktake);
        t.q_rows = intArray(qrows);
        t.out_rows = intArray(outr);
        const lim_a = intArray(lim);
        defer _ = mlx.mlx_array_free(lim_a);
        t.mask = try additiveMask(self.s, lim_a, hi, t.t, self.dtype);
        t.k_views = try a.alloc(mlx.mlx_array, self.k.len);
        t.v_views = try a.alloc(mlx.mlx_array, self.k.len);
        for (t.k_views, t.v_views) |*x, *y| {
            x.* = .{ .ctx = null };
            y.* = .{ .ctx = null };
        }
    }

    /// The tick's append at `layer`. One scatter writes every pooled row at its length, and each loner appends to its
    /// own cache. `caches` is in the order `bind` saw.
    pub fn append(self: *KvPool, caches: []const *KVCache, layer: u32, k: mlx.mlx_array, v: mlx.mlx_array, keep: u32) !void {
        const t = &self.tick;
        if (caches.len != t.n) return error.KvPoolTickMismatch;
        for (caches, t.rows, 0..) |c, r, b| {
            if (r != loner) continue;
            const k_b = try KVCache.sliceStackedRow(self.s, k, b);
            defer _ = mlx.mlx_array_free(k_b);
            const v_b = try KVCache.sliceStackedRow(self.s, v, b);
            defer _ = mlx.mlx_array_free(v_b);
            var dv = try c.update(layer, k_b, v_b, self.s, keep);
            dv.deinit();
        }
        if (t.m == 0) return;
        if (keep != 0 or layer >= self.k.len or self.k[layer].ctx == null) return error.KvPoolLayerNotPooled;
        if (mlx.getShape(k)[2] != 1) return error.KvPoolOneRowOnly;
        inline for (.{ .{ &self.k[layer], k, self.head_dim }, .{ &self.v[layer], v, self.v_head_dim } }) |p| {
            var rows_kv = p[1];
            var taken: mlx.mlx_array = .{ .ctx = null };
            defer if (taken.ctx != null) {
                _ = mlx.mlx_array_free(taken);
            };
            if (t.k_take.ctx != null) {
                taken = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_take_axis(&taken, p[1], t.k_take, 0, self.s));
                rows_kv = taken;
            }
            var upd = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(upd);
            try mlx.check(mlx.mlx_reshape(&upd, rows_kv, &[_]c_int{ @intCast(t.m), 1, self.heads, 1, p[2] }, 5, self.s));
            const idx = [_]mlx.mlx_array{ t.scatter_rows, t.scatter_cols };
            const vec = mlx.mlx_vector_array_new_data(&idx, idx.len);
            defer _ = mlx.mlx_vector_array_free(vec);
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_scatter(&out, p[0].*, vec, upd, &[_]c_int{ 0, 2 }, 2, self.s));
            _ = mlx.mlx_array_free(p[0].*);
            p[0].* = out;
        }
        for (caches, t.rows) |c, r| {
            if (r == loner) continue;
            c.entries[layer].offset += 1;
            if (layer == 0) c.step += 1;
        }
    }

    /// The tick's read of `layer` after its append.
    pub fn view(self: *KvPool, layer: u32, out: *abi.RowsView) !void {
        const t = &self.tick;
        out.* = .{};
        if (t.m == 0) return;
        if (layer >= self.k.len or self.k[layer].ctx == null) return error.KvPoolLayerNotPooled;
        const hi: c_int = @intCast(t.hi);
        const cols: c_int = @intCast(t.t);
        if (t.k_views[layer].ctx == null) {
            t.k_views[layer] = try slice4(self.s, self.k[layer], .{ 0, 0, 0, 0 }, .{ hi, self.heads, cols, self.head_dim });
            t.v_views[layer] = try slice4(self.s, self.v[layer], .{ 0, 0, 0, 0 }, .{ hi, self.heads, cols, self.v_head_dim });
        }
        out.* = .{
            .k = .{ .ctx = t.k_views[layer].ctx },
            .v = .{ .ctx = t.v_views[layer].ctx },
            .mask = .{ .ctx = t.mask.ctx },
            .q_rows = .{ .ctx = t.q_rows.ctx },
            .out_rows = .{ .ctx = t.out_rows.ctx },
            .rows = t.rows.ptr,
            .n = @intCast(t.n),
            .identity = t.identity,
        };
    }
};

/// The first layer `c` holds keys at. Every held layer has the same length.
fn firstLayer(c: *const KVCache) usize {
    for (c.entries, 0..) |e, l| {
        if (e.initialized) return l;
    }
    return 0;
}

fn roundUp(x: usize, chunk: usize) usize {
    return (x + chunk - 1) / chunk * chunk;
}

fn freeArr(a: *mlx.mlx_array) void {
    _ = mlx.mlx_array_free(a.*);
    a.* = mlx.mlx_array_new();
}

fn intArray(xs: []const i32) mlx.mlx_array {
    return mlx.mlx_array_new_data(xs.ptr, &[_]c_int{@intCast(xs.len)}, 1, .int32);
}

fn zeros(s: mlx.mlx_stream, shape: []const c_int, dt: mlx.mlx_dtype) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_zeros(&out, shape.ptr, shape.len, dt, s));
    return out;
}

fn slice4(s: mlx.mlx_stream, a: mlx.mlx_array, start: [4]c_int, stop: [4]c_int) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, a, &start, 4, &stop, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
    return out;
}

fn sliceUpdate4(s: mlx.mlx_stream, buf: *mlx.mlx_array, upd: mlx.mlx_array, start: [4]c_int, stop: [4]c_int) !void {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice_update(&out, buf.*, upd, &start, 4, &stop, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
    _ = mlx.mlx_array_free(buf.*);
    buf.* = out;
}

/// `[rows, 1, 1, cols]` in `dt`. 0 where the column is below the row's `lim`, -inf past it.
fn additiveMask(s: mlx.mlx_stream, lim: mlx.mlx_array, rows: usize, cols: usize, dt: mlx.mlx_dtype) !mlx.mlx_array {
    var pos = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pos);
    try mlx.check(mlx.mlx_arange(&pos, 0, @floatFromInt(cols), 1, .int32, s));
    var pos4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pos4);
    try mlx.check(mlx.mlx_reshape(&pos4, pos, &[_]c_int{ 1, 1, 1, @intCast(cols) }, 4, s));
    var lim4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lim4);
    try mlx.check(mlx.mlx_reshape(&lim4, lim, &[_]c_int{ @intCast(rows), 1, 1, 1 }, 4, s));
    var valid = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(valid);
    try mlx.check(mlx.mlx_less(&valid, pos4, lim4, s));
    const zero_f = mlx.mlx_array_new_float(0);
    defer _ = mlx.mlx_array_free(zero_f);
    const ninf_f = mlx.mlx_array_new_float(-std.math.inf(f32));
    defer _ = mlx.mlx_array_free(ninf_f);
    var zero = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(zero);
    try mlx.check(mlx.mlx_astype(&zero, zero_f, dt, s));
    var ninf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ninf);
    try mlx.check(mlx.mlx_astype(&ninf, ninf_f, dt, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_where(&out, valid, zero, ninf, s));
    return out;
}

// ── tests ──

const testing = std.testing;
const parity = @import("../testing/parity.zig");
const ops = @import("../../mlx/ops.zig");
const slot_reads = @import("../bases/blocks/slot_reads.zig");
const DenseKVView = @import("../blocks/attention/kv_view.zig").DenseKVView;

const t_layers = 2;
const t_heads = 2;
const t_qheads = 4;
const t_dim = 64;

/// A cache of `len` random rows on every layer. The same seed fills a twin with the same rows.
fn testCache(seed: u64, len: c_int, s: mlx.mlx_stream) !KVCache {
    var prng = std.Random.DefaultPrng.init(seed);
    var c = try KVCache.init(testing.allocator, t_layers);
    errdefer c.deinit();
    for (0..t_layers) |l| {
        const k = try parity.testRandWeightBf16(prng.random(), &.{ 1, t_heads, len, t_dim }, s);
        defer _ = mlx.mlx_array_free(k);
        const v = try parity.testRandWeightBf16(prng.random(), &.{ 1, t_heads, len, t_dim }, s);
        defer _ = mlx.mlx_array_free(v);
        var dv = try c.update(@intCast(l), k, v, s, 0);
        dv.deinit();
    }
    return c;
}

/// One tick. `pool` binds `pooled` and appends the same new rows the twins take one slot at a time. Then every layer's
/// pooled read, loners included, must equal bit for bit the stacked read of the pooled twins, with each loner's own
/// read after it, gathered back to batch order.
fn expectTick(pool: *KvPool, pooled: []const *KVCache, twins: []const *KVCache, seed: u64, s: mlx.mlx_stream) !void {
    try pool.bind(pooled, s);
    defer pool.endTick();
    var prng = std.Random.DefaultPrng.init(seed);
    const n: c_int = @intCast(pooled.len);
    for (0..t_layers) |l| {
        const k = try parity.testRandWeightBf16(prng.random(), &.{ n, t_heads, 1, t_dim }, s);
        defer _ = mlx.mlx_array_free(k);
        const v = try parity.testRandWeightBf16(prng.random(), &.{ n, t_heads, 1, t_dim }, s);
        defer _ = mlx.mlx_array_free(v);
        const q = try parity.testRandWeightBf16(prng.random(), &.{ n, t_qheads, 1, t_dim }, s);
        defer _ = mlx.mlx_array_free(q);
        try pool.append(pooled, @intCast(l), k, v, 0);
        try KVCache.appendFromStacked(k, v, twins, @intCast(l), s, 0, false);

        var g = ops.Graph.init(testing.allocator, s);
        defer g.deinit();
        var pv: abi.RowsView = .{};
        try pool.view(@intCast(l), &pv);
        var lone: [8]usize = undefined;
        var lone_views: [8]DenseKVView = undefined;
        var nl: usize = 0;
        var stack_views: [8]DenseKVView = undefined;
        var stack_rows: [8]i32 = undefined;
        var ns: usize = 0;
        // A tick the pool serves no row of. Every row reads its own view.
        const all_loners: [8]u32 = @splat(loner);
        const rows = if (pv.rows) |r| r[0..pv.n] else all_loners[0..pooled.len];
        for (twins, rows, 0..) |t, r, b| {
            const dv = try t.denseView(@intCast(l), s);
            if (r == loner) {
                lone_views[nl] = (try pooled[b].denseView(@intCast(l), s));
                lone[nl] = b;
                nl += 1;
            } else {
                stack_views[ns] = dv;
                stack_rows[ns] = @intCast(b);
                ns += 1;
            }
        }
        if (pv.k.ctx == null) {
            // Every row read its own view, so its cache took the row as its twin did.
            for (pooled, twins) |c, t| try expectSameRows(c, t, @intCast(l), s);
            continue;
        }
        const got = try slot_reads.pooled(&g, q, &pv, lone_views[0..nl], lone[0..nl], 0.125);
        // The pooled twins stacked in pool-row order (their batch rows' queries), then each loner on its own view.
        const idx = try g.fromSlice(i32, stack_rows[0..ns], &.{@intCast(ns)});
        const want_pooled = try slot_reads.stacked(&g, try g.take(q, idx, 0), stack_views[0..ns], 1, 0.125);
        var parts: [9]ops.Array = undefined;
        parts[0] = want_pooled;
        var order: [8]i32 = undefined;
        for (0..ns) |j| order[@intCast(stack_rows[j])] = @intCast(j);
        for (0..nl) |j| {
            const tv = try twins[lone[j]].denseView(@intCast(l), s);
            const q_b = try g.take(q, try g.fromSlice(i32, &.{@intCast(lone[j])}, &.{1}), 0);
            parts[j + 1] = try g.call(mlx.mlx_fast_scaled_dot_product_attention, .{ q_b, tv.k, tv.v, @as(f32, 0.125), "", ops.Array{}, ops.Array{}, false });
            order[lone[j]] = @intCast(ns + j);
        }
        const all = try g.concat(parts[0 .. nl + 1], 0);
        const want = try g.take(all, try g.fromSlice(i32, order[0..pooled.len], &.{n}), 0);
        try testing.expect(try parity.bf16BitsEqual(got, want));
    }
}

/// A cache back from the pool holds its twin's rows, offsets and step.
fn expectHome(c: *KVCache, twin: *KVCache, s: mlx.mlx_stream) !void {
    try c.settle();
    try testing.expect(c.lent == null);
    try testing.expectEqual(twin.step, c.step);
    for (0..t_layers) |l| try expectSameRows(c, twin, @intCast(l), s);
}

/// Layer `l` of `c` and `twin` hold the same rows, bit for bit. They are compared as contiguous copies, because a view
/// is a strided slice of its buffer.
fn expectSameRows(c: *KVCache, twin: *KVCache, l: u32, s: mlx.mlx_stream) !void {
    try testing.expectEqual(twin.entries[l].offset, c.entries[l].offset);
    const a = try c.denseView(l, s);
    const b = try twin.denseView(l, s);
    inline for (.{ .{ a.k, b.k }, .{ a.v, b.v } }) |pair| {
        const x = try materializedOwnedCopy(s, pair[0]);
        defer _ = mlx.mlx_array_free(x);
        const y = try materializedOwnedCopy(s, pair[1]);
        defer _ = mlx.mlx_array_free(y);
        try testing.expect(try parity.bf16BitsEqual(x, y));
    }
}

test "kv pool reads rows like the padded stack and gives them back bit for bit" {
    if (!parity.mlxDeviceUsable() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const lens = [_]c_int{ 5, 9, 7 };
    var cs: [3]KVCache = undefined;
    var ts: [3]KVCache = undefined;
    for (lens, 0..) |len, i| {
        cs[i] = try testCache(i + 1, len, s);
        ts[i] = try testCache(i + 1, len, s);
    }
    defer for (&cs, &ts) |*c, *t| {
        c.deinit();
        t.deinit();
    };
    var pool: KvPool = .{ .allocator = testing.allocator };
    defer pool.deinit();
    const pooled = [_]*KVCache{ &cs[0], &cs[1], &cs[2] };
    const twins = [_]*KVCache{ &ts[0], &ts[1], &ts[2] };
    for (0..3) |t| try expectTick(&pool, &pooled, &twins, 100 + t, s);
    try testing.expectEqual(@as(usize, 3), pool.live);
    for (&cs, &ts) |*c, *t| try expectHome(c, t, s);
    try testing.expectEqual(@as(usize, 0), pool.live);
    try testing.expectEqual(@as(usize, 0), pool.k.len);
}

test "kv pool leaves the longest row out, sends a dropped member home and reuses its row" {
    if (!parity.mlxDeviceUsable() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const lens = [_]c_int{ 4, 6, 40, 5, 7 };
    var cs: [5]KVCache = undefined;
    var ts: [5]KVCache = undefined;
    for (lens, 0..) |len, i| {
        cs[i] = try testCache(i + 11, len, s);
        ts[i] = try testCache(i + 11, len, s);
    }
    defer for (&cs, &ts) |*c, *t| {
        c.deinit();
        t.deinit();
    };
    var pool: KvPool = .{ .allocator = testing.allocator };
    defer pool.deinit();
    // Rows by length are cs[0] in row 0, cs[1] in row 1 and cs[4] in row 2.
    // cs[2] (40) would triple the pool, so it reads alone.
    try expectTick(&pool, &.{ &cs[0], &cs[1], &cs[4], &cs[2] }, &.{ &ts[0], &ts[1], &ts[4], &ts[2] }, 200, s);
    try testing.expect(cs[2].lent == null and cs[0].lent != null and cs[1].lent != null and cs[4].lent != null);
    try testing.expectEqual(@as(u32, 1), cs[1].lent_row);
    // cs[1] sits this tick out. It goes home, and its row is free.
    try expectTick(&pool, &.{ &cs[0], &cs[4], &cs[2] }, &.{ &ts[0], &ts[4], &ts[2] }, 201, s);
    try testing.expect(cs[1].lent == null);
    try expectHome(&cs[1], &ts[1], s);
    // A joiner takes the free row.
    try expectTick(&pool, &.{ &cs[0], &cs[4], &cs[2], &cs[3] }, &.{ &ts[0], &ts[4], &ts[2], &ts[3] }, 202, s);
    try testing.expectEqual(@as(u32, 1), cs[3].lent_row);
    for ([_]usize{ 0, 2, 3, 4 }) |i| try expectHome(&cs[i], &ts[i], s);
}

test "kv pool grows for a longer joiner and keeps every row" {
    if (!parity.mlxDeviceUsable() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const lens = [_]c_int{ 100, 110, 290, 300 };
    var cs: [4]KVCache = undefined;
    var ts: [4]KVCache = undefined;
    for (lens, 0..) |len, i| {
        cs[i] = try testCache(i + 21, len, s);
        ts[i] = try testCache(i + 21, len, s);
    }
    defer for (&cs, &ts) |*c, *t| {
        c.deinit();
        t.deinit();
    };
    var pool: KvPool = .{ .allocator = testing.allocator };
    defer pool.deinit();
    try expectTick(&pool, &.{ &cs[0], &cs[1] }, &.{ &ts[0], &ts[1] }, 300, s);
    const t_before = pool.t_cap;
    try expectTick(&pool, &.{ &cs[0], &cs[1], &cs[2], &cs[3] }, &.{ &ts[0], &ts[1], &ts[2], &ts[3] }, 301, s);
    try testing.expect(pool.t_cap > t_before);
    for (&cs) |*c| try testing.expect(c.lent != null);
    for (&cs, &ts) |*c, *t| try expectHome(c, t, s);
}

test "kv pool for a few long rows stays about their size, and their bills add up to it" {
    if (!parity.mlxDeviceUsable() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var cs: [3]KVCache = undefined;
    var ts: [3]KVCache = undefined;
    for (&cs, &ts, 0..) |*c, *t, i| {
        c.* = try testCache(i + 31, 900, s);
        t.* = try testCache(i + 31, 900, s);
    }
    defer for (&cs, &ts) |*c, *t| {
        c.deinit();
        t.deinit();
    };
    var pool: KvPool = .{ .allocator = testing.allocator };
    defer pool.deinit();
    try expectTick(&pool, &.{ &cs[0], &cs[1], &cs[2] }, &.{ &ts[0], &ts[1], &ts[2] }, 400, s);
    try testing.expect(pool.row_cap <= 4);
    const per_row: u64 = t_layers * t_heads * (t_dim + t_dim) * 2 * pool.t_cap;
    var billed: u64 = 0;
    for (&cs) |*c| billed += c.residentBytes();
    // Each member's share rounds down, so the bills add up to the pool within a byte per member.
    try testing.expect(billed <= per_row * pool.row_cap and billed + cs.len >= per_row * pool.row_cap);
    for (&cs, &ts) |*c, *t| try expectHome(c, t, s);
}
