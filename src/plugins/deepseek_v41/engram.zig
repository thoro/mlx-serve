//! DeepSeek-V4.1 Engram: the n-gram hash of DeepSeek's `inference/engram.py`,
//! the on-disk tables it indexes, and the gated add into the residual stream.
//! The codes stay on disk. A split MXFP8 table can keep its scales in RAM for prompt reads.
const std = @import("std");
const builtin = @import("builtin");
const env = @import("../../env.zig");
const log = @import("../../sdk/util/log.zig");
const crt = @import("../../sdk/util/crt.zig");
const mlx = @import("../../mlx/ffi.zig");
const Shard = shard_mod.Shard;
const Config = @import("config.zig").Config;
const shard_mod = @import("../../sdk/weights/shard.zig");
const table_files = @import("../../sdk/weights/engram_table.zig");
const QuantMode = @import("../../sdk/quant/params.zig").QuantMode;
/// the tables read past the page cache through their blocks.
const eg_read = @import("prompt/engram_read.zig");
const edir = @import("prompt/engram_direct.zig");
/// the Engram LRU a decode read takes its rows from, its misses
/// read on a pool; a prompt grid's rows and the rounds' bonus rows go into it.
const edec = @import("decode/engram_decode.zig");
const gguf_claim = @import("../../sdk/quant/gguf/claim.zig");
const gguf_root = @import("../../sdk/quant/gguf/root.zig");
const ds41_gguf = @import("../../sdk/quant/gguf/arch/deepseek41.zig");

pub const Positions = [2][2]usize;

pub const MAX_LAYERS = 4;
pub const MAX_NGRAM = 8;
pub const MAX_HEADS = 16;
pub const MAX_COLS = (MAX_NGRAM - 1) * MAX_HEADS;

/// numpy's `default_rng(seed)`: SeedSequence entropy mixing feeding PCG64
/// (XSL-RR), and `integers()`'s Lemire draw. The hash multipliers come from it;
/// any other generator rehashes the whole table.
pub const NumpyRng = struct {
    state: u128,
    inc: u128,

    const MULT: u128 = (@as(u128, 2549297995355413924) << 64) | 4865540595714422341;

    pub fn init(seed: u32) NumpyRng {
        const INIT_A: u32 = 0x43b0d7e5;
        const MULT_A: u32 = 0x931e8875;
        const INIT_B: u32 = 0x8b51f9dd;
        const MULT_B: u32 = 0x58f38ded;
        const hashmix = struct {
            fn f(value: u32, hash_const: *u32) u32 {
                var v = value ^ hash_const.*;
                hash_const.* *%= MULT_A;
                v *%= hash_const.*;
                return v ^ (v >> 16);
            }
        }.f;
        const mix = struct {
            fn f(x: u32, y: u32) u32 {
                const r = 0xca01f9dd *% x -% 0x4973f715 *% y;
                return r ^ (r >> 16);
            }
        }.f;
        var pool: [4]u32 = undefined;
        var hc = INIT_A;
        for (&pool, 0..) |*p, i| p.* = hashmix(if (i == 0) seed else 0, &hc);
        for (0..4) |src| for (0..4) |dst| {
            if (src != dst) pool[dst] = mix(pool[dst], hashmix(pool[src], &hc));
        };
        var words: [8]u32 = undefined;
        var hb = INIT_B;
        for (&words, 0..) |*w, i| {
            var v = pool[i % 4] ^ hb;
            hb *%= MULT_B;
            v *%= hb;
            w.* = v ^ (v >> 16);
        }
        var u: [4]u64 = undefined;
        for (&u, 0..) |*x, k| x.* = @as(u64, words[2 * k]) | (@as(u64, words[2 * k + 1]) << 32);
        var r: NumpyRng = .{ .state = 0, .inc = ((@as(u128, u[2]) << 64 | u[3]) << 1) | 1 };
        r.step();
        r.state +%= @as(u128, u[0]) << 64 | u[1];
        r.step();
        return r;
    }

    fn step(self: *NumpyRng) void {
        self.state = self.state *% MULT +% self.inc;
    }

    fn next64(self: *NumpyRng) u64 {
        self.step();
        const x: u64 = @truncate((self.state >> 64) ^ self.state);
        return std.math.rotr(u64, x, @as(u32, @truncate(self.state >> 122)));
    }

    /// A draw in [0, n): numpy's 64-bit Lemire arm, the one `integers` takes
    /// for any range wider than 32 bits.
    pub fn below(self: *NumpyRng, n: u64) u64 {
        std.debug.assert(n > 1 << 32);
        var m: u128 = @as(u128, self.next64()) * n;
        var leftover: u64 = @truncate(m);
        if (leftover < n) {
            const threshold = (std.math.maxInt(u64) - (n - 1)) % n;
            while (leftover < threshold) {
                m = @as(u128, self.next64()) * n;
                leftover = @truncate(m);
            }
        }
        return @intCast(m >> 64);
    }
};

fn isPrime(n: u64) bool {
    if (n < 2) return false;
    if (n % 2 == 0) return n == 2;
    var i: u64 = 3;
    while (i * i <= n) : (i += 2) {
        if (n % i == 0) return false;
    }
    return true;
}

/// The per-layer hash constants: one odd multiplier per lookback, one prime
/// bucket per (n-gram size, head), and each bucket's first row.
pub const Hash = struct {
    /// The compressed id of a token that takes no part in an n-gram (an image span's): every n-gram
    /// reaching back to or past it hashes as all-pad, as the release's `engram_hash` blocks them.
    pub const DEAD: u32 = std.math.maxInt(u32);

    n_layers: u32,
    max_ngram: u32,
    heads: u32,
    pad: u32,
    mult: [MAX_LAYERS][MAX_NGRAM]u64 = @splat(@splat(0)),
    primes: [MAX_LAYERS][MAX_COLS]u64 = @splat(@splat(0)),
    offsets: [MAX_LAYERS][MAX_COLS]u64 = @splat(@splat(0)),

    /// `pad` is the compressed id of the config's pad token. Refuses a config
    /// whose prime buckets do not add up to its declared table rows.
    pub fn init(cfg: *const Config, pad: u32) !Hash {
        const n_layers = cfg.dsv41_n_engram_layers;
        var h: Hash = .{ .n_layers = n_layers, .max_ngram = cfg.dsv41_engram_max_ngram, .heads = cfg.dsv41_engram_n_heads, .pad = pad };
        if (n_layers > MAX_LAYERS or h.max_ngram < 2 or h.max_ngram > MAX_NGRAM or h.heads == 0 or h.heads > MAX_HEADS) return error.EngramGeometry;
        const bound = (@as(u64, std.math.maxInt(i64)) / cfg.dsv41_engram_compressed_vocab) / 2;
        if (bound <= 1 << 32) return error.EngramGeometry;
        var p = cfg.dsv41_engram_vocab_size - 1;
        for (0..n_layers) |l| {
            var rng = NumpyRng.init(10007 * @as(u32, cfg.dsv41_engram_layers[l]));
            for (0..h.max_ngram) |k| h.mult[l][k] = rng.below(bound) * 2 + 1;
            var off: u64 = 0;
            for (0..h.cols()) |c| {
                p += 1;
                while (!isPrime(p)) p += 1;
                h.primes[l][c] = p;
                h.offsets[l][c] = off;
                off += p;
            }
            if (off != cfg.dsv41_engram_rows[l]) return error.EngramTableRows;
        }
        return h;
    }

    pub fn cols(self: *const Hash) u32 {
        return (self.max_ngram - 1) * self.heads;
    }

    /// Row ids of the n-grams ending at each of `ids`, which follow `hist` (the
    /// request's earlier compressed ids). `out` is `[ids.len][n_layers][cols]`.
    /// Look-back stops at the sequence start, where the slots read `pad`.
    pub fn rows(self: *const Hash, hist: []const u32, ids: []const u32, out: []u32) void {
        const nc = self.cols();
        std.debug.assert(out.len == ids.len * self.n_layers * nc);
        for (ids, 0..) |_, i| {
            const pos = hist.len + i;
            var toks: [MAX_NGRAM]u64 = undefined;
            var blocked = false;
            for (0..self.max_ngram) |s| {
                const t: u32 = if (pos < s) self.pad else if (pos - s >= hist.len) ids[pos - s - hist.len] else hist[pos - s];
                blocked = blocked or t == DEAD;
                toks[s] = if (blocked) self.pad else t;
            }
            for (0..self.n_layers) |l| {
                const dst = out[(i * self.n_layers + l) * nc ..][0..nc];
                var rolling = toks[0] *% self.mult[l][0];
                for (1..self.max_ngram) |k| {
                    rolling ^= toks[k] *% self.mult[l][k];
                    for (0..self.heads) |hd| {
                        const c = (k - 1) * self.heads + hd;
                        dst[c] = @intCast(rolling % self.primes[l][c] + self.offsets[l][c]);
                    }
                }
            }
        }
    }
};

/// Token id to compressed id: raw little-endian u32s (`engram-token-map.u32`,
/// the repack), a JSON list (`engram_token_map.json`, pipenetwork packs), or,
/// for a pack that ships none (oMLX's), the one DeepSeek's `engram.py` derives
/// from V4.1's tokenizer.
pub fn loadTokenMap(gpa: std.mem.Allocator, dir_path: []const u8, vocab: u32, compressed: u32) ![]u32 {
    const io = std.Io.Threaded.global_single_threaded.io();
    // A GGUF picked by its file (`--mlx-gguf`) is the pack of its folder.
    const root = if (std.mem.endsWith(u8, dir_path, ".gguf")) std.fs.path.dirname(dir_path) orelse dir_path else dir_path;
    var dir = try std.Io.Dir.cwd().openDir(io, root, .{});
    defer dir.close(io);
    const map = try gpa.alloc(u32, vocab);
    errdefer gpa.free(map);
    if (dir.readFileAlloc(io, "engram-token-map.u32", gpa, .limited(64 << 20))) |raw| {
        defer gpa.free(raw);
        if (raw.len != @as(usize, vocab) * 4) return error.EngramTokenMap;
        for (map, 0..) |*v, i| v.* = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
    } else |_| {
        if (dir.readFileAlloc(io, "engram_token_map.json", gpa, .limited(64 << 20))) |raw| {
            defer gpa.free(raw);
            const parsed = std.json.parseFromSlice([]const u32, gpa, raw, .{}) catch return error.EngramTokenMap;
            defer parsed.deinit();
            if (parsed.value.len != vocab) return error.EngramTokenMap;
            @memcpy(map, parsed.value);
        } else |_| {
            unpackTokenMap(map, v41_token_map) catch return error.EngramTokenMapMissing;
            if (std.mem.max(u32, map) + 1 != compressed) return error.EngramTokenMapMissing;
        }
    }
    var hi: u32 = 0;
    for (map) |v| hi = @max(hi, v);
    // Every multiplier derives from the compressed vocab: a map built for
    // another tokenizer would silently rehash the whole table.
    if (hi + 1 != compressed) return error.EngramTokenMap;
    return map;
}

/// V4.1's map (`tests/dump_dsv41_token_map.py`): one bit per token id, set where
/// the token opens the next compressed id, then every other token's id as a u32.
const v41_token_map = @embedFile("../../fixtures/dsv41_engram_token_map.bin");

fn unpackTokenMap(map: []u32, raw: []const u8) !void {
    const bits = (map.len + 7) / 8;
    if (raw.len < bits) return error.EngramTokenMap;
    var next: u32 = 0;
    var at = bits;
    for (map, 0..) |*v, t| {
        if ((raw[t / 8] >> @intCast(t % 8)) & 1 != 0) {
            v.* = next;
            next += 1;
        } else {
            if (at + 4 > raw.len) return error.EngramTokenMap;
            v.* = std.mem.readInt(u32, raw[at..][0..4], .little);
            at += 4;
        }
    }
    if (at != raw.len) return error.EngramTokenMap;
}

/// One layer's table, read per lookup from disk: the repack's flat mxfp8
/// records (code bytes, then one e8m0 scale per 32), or an MLX affine
/// table inside a safetensors shard (weight / scales / biases tensors).
pub const Table = struct {
    split: ?Shard = null,
    /// Global interval stored on disk, null for a whole table (including a whole file on a split rank).
    file_rows: ?[2]u64 = null,
    fd: c_int,
    rows: u64,
    head_dim: u32,
    mode: QuantMode,
    bits: u32,
    group_size: u32,
    w_off: u64,
    w_stride: u64,
    wlen: usize,
    s_off: u64,
    s_stride: u64,
    slen: usize,
    b_off: u64 = 0,
    /// The table sits in a shard the preflight bills (`preflight.modelDiskBytes`), so `shardBytes` takes it back out.
    in_shards: bool = false,
    /// The file reads past the page cache (`readDirect`).
    direct: bool = false,
    /// The codes' own descriptor, which reads past the page cache (`openCodes`); -1: none.
    cfd: c_int = -1,
    /// Set while the page cache has no room for the codes (`pastCache`): they are read through `cfd`.
    past_cache: std.atomic.Value(bool) = .init(false),
    scales: []const u8 = &.{},
    /// The first table's optional pageable view, owned from load until all readers join at unload.
    first_mapping: ?eg_read.Mapping = null,

    pub fn range(self: *const Table) [2]u64 {
        const tp = self.split orelse return .{ 0, self.rows };
        return tp.rowRange(self.rows);
    }

    fn fileRow(self: *const Table, row: u64) u64 {
        return row - (if (self.file_rows) |bounds| bounds[0] else 0);
    }

    fn codesAt(self: *const Table, row: u64) u64 {
        return self.w_off + self.fileRow(row) * self.w_stride;
    }

    fn scalesAt(self: *const Table, row: u64) u64 {
        return self.s_off + self.fileRow(row) * self.s_stride;
    }

    fn biasesAt(self: *const Table, row: u64) u64 {
        return self.b_off + self.fileRow(row) * self.s_stride;
    }

    fn owns(self: *const Table, row: u64) bool {
        const lo, const hi = self.range();
        return row >= lo and row < hi;
    }

    pub fn mapFirstCodes(self: *Table) void {
        if (!self.direct and self.first_mapping == null)
            self.first_mapping = eg_read.Mapping.open(self.fd, @intCast(fileSize(self.fd)));
    }

    /// A second descriptor for the codes of a resident pack's table, read past the page cache while `pastCache` says
    /// so; the scales stay on `fd`. A row's codes sit in a table far larger than memory and are seldom read twice,
    /// its scales a page of a few thousand that every chunk reads again: with no memory to spare the cache evicted
    /// the scales to hold the codes, and every row cost two reads.
    pub fn openCodes(self: *Table) void {
        if (comptime !builtin.os.tag.isDarwin()) return;
        if (self.records() or self.mode == .gguf or self.cfd >= 0) return;
        var path: [std.c.PATH_MAX]u8 = undefined;
        if (std.c.fcntl(self.fd, std.c.F.GETPATH, &path) == -1) return;
        const fd = crt.openRead(@ptrCast(&path));
        if (fd < 0) return;
        _ = std.c.fcntl(fd, std.c.F.RDAHEAD, @as(c_int, 0));
        edir.register(fd);
        self.cfd = fd;
    }

    pub fn pastCache(self: *Table, on: bool) void {
        self.past_cache.store(on and self.cfd >= 0, .release);
    }

    fn wfd(self: *const Table) c_int {
        return if (self.past_cache.load(.acquire)) self.cfd else self.fd;
    }

    /// The table read past the page cache: a streamed bank's slot rows hold the memory the cache would (on a resident
    /// pack the cache serves a warm prompt's rows faster).
    pub fn readDirect(self: *Table) void {
        edir.register(self.fd);
        self.direct = true;
    }

    /// Only split MXFP8 has a separate contiguous scale tensor and no biases.
    pub fn scaleBytes(self: *const Table) usize {
        if (self.mode != .mxfp8 or self.slen == 0 or self.s_stride != self.slen or self.records()) return 0;
        const lo, const hi = self.range();
        return std.math.cast(usize, std.math.mul(u64, hi - lo, self.slen) catch return 0) orelse 0;
    }

    pub fn keepScales(self: *Table) !void {
        if (comptime builtin.os.tag == .windows) return;
        const n = self.scaleBytes();
        if (n == 0 or self.scales.len != 0) return;
        const buf = try std.heap.page_allocator.alloc(u8, n);
        errdefer std.heap.page_allocator.free(buf);
        const file: std.Io.File = .{ .handle = self.fd, .flags = .{ .nonblocking = false } };
        const io = std.Io.Threaded.global_single_threaded.io();
        const base = self.scalesAt(self.range()[0]);
        var pos: usize = 0;
        while (pos < n) {
            const len = @min(n - pos, 8 << 20);
            if (try file.readPositionalAll(io, buf[pos..][0..len], base + pos) != len) return error.EngramRead;
            pos += len;
        }
        self.scales = buf;
    }

    /// A decode read's work items a row (`readHeld`): one where the row is one read (a repacked table's record, or its
    /// codes beside scales held in RAM), else its codes, its scales and an affine table's biases apart.
    fn rowReads(self: *const Table) usize {
        if (self.records() or self.scales.len > 0) return 1;
        return if (self.mode == .affine) 3 else 2;
    }

    /// Row `row`'s scales from the copy `keepScales` holds; false past its end.
    fn heldScales(self: *const Table, dst: []u8, row: u64) bool {
        const off = (row - self.range()[0]) * self.s_stride;
        if (off + dst.len > self.scales.len) return false;
        @memcpy(dst, self.scales[@intCast(off)..][0..dst.len]);
        return true;
    }

    fn readScales(self: *const Table, block: *edir.Block, dst: []u8, row: u64) bool {
        if (self.scales.len != 0) return self.heldScales(dst, row);
        return block.read(self.fd, dst, self.scalesAt(row));
    }

    pub fn close(self: *Table) void {
        // the LRU let go of (its early reads in flight waited for).
        edec.forget(self.fd);
        if (self.first_mapping) |m| m.close();
        std.heap.page_allocator.free(self.scales);
        // The direct Engram reads: the descriptor's block registration dropped with it.
        edir.unregister(self.fd);
        crt.close(self.fd);
        if (self.cfd >= 0) {
            edir.unregister(self.cfd);
            crt.close(self.cfd);
        }
    }

    /// A repacked table (`engram/engram-manifest.json`): a row's codes then its scales, one record a row, read with
    /// one call (`edir.readRecord`).
    pub fn records(self: *const Table) bool {
        return self.mode != .affine and self.w_stride == self.s_stride and self.s_off == self.w_off + self.wlen and
            self.wlen + self.slen <= edir.max_record;
    }
    /// Bytes this table occupies inside the pack's billed safetensors shards (read by
    /// pread, never resident); a repack table lives outside them.
    pub fn shardBytes(self: *const Table) u64 {
        if (!self.in_shards) return 0;
        return self.rows * (self.w_stride + self.s_stride * @as(u64, if (self.mode == .affine) 2 else 1));
    }

    /// Layer `layer`'s table in `dir`; `index` is its position among the
    /// config's Engram layers.
    pub fn open(gpa: std.mem.Allocator, dir_path: []const u8, index: usize, layer: usize, rows: u64, head_dim: u32) !Table {
        return openFor(gpa, dir_path, index, layer, rows, head_dim, null);
    }

    pub fn openFor(gpa: std.mem.Allocator, dir_path: []const u8, index: usize, layer: usize, rows: u64, head_dim: u32, split: ?Shard) !Table {
        var t = try openStored(gpa, dir_path, index, layer, rows, head_dim);
        errdefer t.close();
        if (t.split) |part| {
            const tp = split orelse return error.EngramCutRequiresSplit;
            if (part.rank != tp.rank or part.size != tp.size) return error.EngramCutPartMismatch;
        }
        t.split = split;
        return t;
    }

    /// The preflight precedes the load plan. Both the shard subtraction and the scale bill use whole-group bytes.
    pub fn bill(gpa: std.mem.Allocator, dir_path: []const u8, index: usize, layer: usize, rows: u64, head_dim: u32) !struct { shard: u64, scales: usize } {
        var t = try openStored(gpa, dir_path, index, layer, rows, head_dim);
        defer t.close();
        t.split = null;
        return .{ .shard = t.shardBytes(), .scales = t.scaleBytes() };
    }

    fn openStored(gpa: std.mem.Allocator, dir_path: []const u8, index: usize, layer: usize, rows: u64, head_dim: u32) !Table {
        if (comptime builtin.os.tag == .windows) return error.EngramUnsupportedOnWindows; // its tables open through std.c.open
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const io = std.Io.Threaded.global_single_threaded.io();
        if (try openGgufTable(a, io, dir_path, index, layer, rows, head_dim)) |t| return t;
        var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{});
        defer dir.close(io);
        if (dir.readFileAlloc(io, "engram/engram-manifest.json", a, .limited(16 << 20))) |raw| {
            const Layer = struct { layer_id: u32, file: []const u8, rows: u64, record_bytes: u32, quant: struct { bits: u32, group_size: u32, mode: []const u8, head_dim: u32 } };
            const M = struct { layers: []const Layer };
            const man = std.json.parseFromSliceLeaky(M, a, raw, .{ .ignore_unknown_fields = true }) catch return error.EngramManifest;
            for (man.layers) |ly| {
                if (ly.layer_id != layer) continue;
                const rec: u32 = head_dim + head_dim / 32;
                if (ly.rows != rows or ly.record_bytes != rec or ly.quant.bits != 8 or ly.quant.group_size != 32 or
                    !std.mem.eql(u8, ly.quant.mode, "mxfp8") or ly.quant.head_dim != head_dim) return error.EngramManifest;
                if (std.mem.indexOfAny(u8, ly.file, "/\\") != null) return error.EngramManifest;
                const path = try std.fmt.allocPrint(a, "engram/{s}", .{ly.file});
                const fd = try openAt(a, dir_path, path);
                errdefer crt.close(fd);
                if (fileSize(fd) != rows * rec) return error.EngramTableSize;
                return mxfp8Records(fd, rows, head_dim, 0);
            }
            return error.EngramManifest;
        } else |_| {}
        const spec = for (try table_files.discover(a, io, dir, null)) |spec| {
            if (spec.layer == layer) break spec;
        } else return error.EngramTableMissing;
        const fd = try openAt(a, dir_path, spec.file);
        errdefer crt.close(fd);
        var hl: [8]u8 = undefined;
        if (crt.pread(fd, &hl, 8, 0) != 8) return error.EngramTableHeader;
        const hlen = std.mem.readInt(u64, &hl, .little);
        if (hlen > 16 << 20) return error.EngramTableHeader;
        const hbuf = try a.alloc(u8, @intCast(hlen));
        if (crt.pread(fd, hbuf.ptr, hbuf.len, 8) != @as(isize, @intCast(hlen))) return error.EngramTableHeader;
        const hdr = std.json.parseFromSliceLeaky(std.json.Value, a, hbuf, .{}) catch return error.EngramTableHeader;
        if (hdr != .object) return error.EngramTableHeader;
        const meta = hdr.object.get("__metadata__") orelse std.json.Value{ .object = .empty };
        const cut = try shard_mod.TensorCut.fromMetadata(a, meta);
        const base = 8 + hlen;
        const layout = try spec.layout(a, hdr, meta, cut, fileSize(fd) -| base);
        if (layout.rows != rows) return error.EngramTableSize;
        const affine = spec.affine();
        const wcols, const scols, _ = layout.cols;
        if (affine) {
            if (head_dim == 0 or head_dim % scols != 0 or (wcols * 32) % head_dim != 0) return error.EngramTableGeometry;
        } else if (wcols != head_dim) return error.EngramTableGeometry;
        const wlen = wcols * @as(usize, if (affine) 4 else 1);
        const slen = scols * @as(usize, if (affine) 2 else 1);
        return .{
            .fd = fd,
            .split = layout.part,
            .file_rows = if (layout.part) |tp| tp.rowRange(rows) else null,
            .rows = rows,
            .head_dim = head_dim,
            .mode = if (affine) .affine else .mxfp8,
            .bits = if (affine) std.math.cast(u32, wcols * 32 / head_dim) orelse return error.EngramTableGeometry else 8,
            .group_size = @intCast(head_dim / scols),
            .w_off = base + layout.starts[0],
            .w_stride = wlen,
            .wlen = @intCast(wlen),
            .s_off = base + layout.starts[1],
            .s_stride = slen,
            .slen = @intCast(slen),
            .b_off = if (affine) base + layout.starts[2] else 0,
            .in_shards = spec.billed,
        };
    }

    /// A `--mlx-gguf` set's Engram (`ggufTable`), null when `dir_path` is not a GGUF we serve.
    fn openGgufTable(a: std.mem.Allocator, io: std.Io, dir_path: []const u8, index: usize, layer: usize, rows: u64, head_dim: u32) !?Table {
        const shard = gguf_claim.servablePath(io, a, dir_path) orelse return null;
        var set = try gguf_root.gguf.File.open(a, shard);
        defer set.deinit();
        return try ggufTable(a, &set, index, layer, rows, head_dim);
    }

    /// Engram table `index` (layer `layer`) of the GGUF `set`, read in place. IQ4_NL rows with the block scales inside
    /// each row (`slen` 0): in their own file beside the first shard (`deepseek41.engram_file_key`), or the re-split's
    /// shard 6, a run of the one `ple_table`. The DS4 layout keeps the release's fp8 records in the set as I8.
    fn ggufTable(a: std.mem.Allocator, set: *const gguf_root.gguf.File, index: usize, layer: usize, rows: u64, head_dim: u32) !Table {
        var nb: [64]u8 = undefined;
        const leaf = try std.fmt.bufPrint(&nb, "blk.{d}." ++ ds41_gguf.engram_leaf, .{layer});
        if (set.getString(ds41_gguf.engram_file_key)) |name| {
            if (std.mem.indexOfAny(u8, name, "/\\") != null) return error.EngramTableMissing;
            const dir = std.fs.path.dirname(set.paths[0]) orelse return error.EngramTableMissing;
            const path = try std.fs.path.join(a, &.{ dir, name });
            var f = gguf_root.gguf.File.open(a, path) catch return error.EngramTableMissing;
            defer f.deinit();
            const loc = f.locate(leaf) orelse return error.EngramTableMissing;
            const t = loc.tensor;
            if (t.ty != .iq4_nl or t.n_dims != 2 or t.dims[0] != head_dim or t.dims[1] != rows) return error.EngramTableGeometry;
            const row = t.data.len / rows;
            const fd = try openAt(a, dir, name);
            return .{ .fd = fd, .rows = rows, .head_dim = head_dim, .mode = .gguf, .bits = 4, .group_size = 32, .w_off = loc.offset, .w_stride = row, .wlen = row, .s_off = 0, .s_stride = 0, .slen = 0 };
        }
        if (set.locate(leaf)) |loc| {
            const t = loc.tensor;
            const rec = head_dim + head_dim / 32;
            if (t.ty != ds41_gguf.engram_row_type or t.n_dims != 2 or t.dims[0] != rec or t.dims[1] != rows) return error.EngramTableGeometry;
            const fd = try openAt(a, std.fs.path.dirname(loc.path) orelse ".", std.fs.path.basename(loc.path));
            errdefer crt.close(fd);
            if (fileSize(fd) < loc.offset + rows * rec) return error.EngramTableSize;
            return mxfp8Records(fd, rows, head_dim, loc.offset);
        }
        const loc = set.locate(ds41_gguf.ple_table) orelse return error.EngramTableMissing;
        const t = loc.tensor;
        const start = try ds41_gguf.pleRowStart(set, index);
        if (t.ty != .iq4_nl or t.n_dims != 2 or t.dims[0] != head_dim or t.dims[1] < start + rows) return error.EngramTableGeometry;
        const row = t.data.len / t.dims[1];
        const fd = try openAt(a, std.fs.path.dirname(loc.path) orelse ".", std.fs.path.basename(loc.path));
        return .{ .fd = fd, .rows = rows, .head_dim = head_dim, .mode = .gguf, .bits = 4, .group_size = 32, .w_off = loc.offset + start * row, .w_stride = row, .wlen = row, .s_off = 0, .s_stride = 0, .slen = 0 };
    }

    /// named apart from the method `records`, the plugin's.
    /// `rows` mxfp8 records from `base`: `head_dim` e4m3 codes, then one e8m0 scale per 32.
    fn mxfp8Records(fd: c_int, rows: u64, head_dim: u32, base: u64) Table {
        const rec: u64 = head_dim + head_dim / 32;
        return .{ .fd = fd, .rows = rows, .head_dim = head_dim, .mode = .mxfp8, .bits = 8, .group_size = 32, .w_off = base, .w_stride = rec, .wlen = head_dim, .s_off = base + head_dim, .s_stride = rec, .slen = head_dim / 32 };
    }

    /// Rows `ids` as they sit on disk (host only, any thread).
    pub const Raw = struct {
        w: []align(4) u8,
        s: []align(4) u8,
        b: []align(4) u8,

        pub fn deinit(self: Raw, gpa: std.mem.Allocator) void {
            gpa.free(self.w);
            gpa.free(self.s);
            gpa.free(self.b);
        }
    };

    fn recordBytes(self: *const Table) usize {
        return self.wlen + self.slen + (if (self.mode == .affine) self.slen else 0);
    }

    fn allocRaw(self: *const Table, gpa: std.mem.Allocator, n: usize) !Raw {
        const w = try gpa.alignedAlloc(u8, .@"4", n * self.wlen);
        errdefer gpa.free(w);
        const s = try gpa.alignedAlloc(u8, .@"4", n * self.slen);
        errdefer gpa.free(s);
        const b = try gpa.alignedAlloc(u8, .@"4", if (self.mode == .affine) n * self.slen else 0);
        return .{ .w = w, .s = s, .b = b };
    }

    /// Rows [from, from + n) of `src` in a Raw of their own (caller frees).
    fn rowsOf(self: *const Table, gpa: std.mem.Allocator, src: Raw, from: usize, n: usize) !Raw {
        const raw = try self.allocRaw(gpa, n);
        @memcpy(raw.w, src.w[from * self.wlen ..][0..raw.w.len]);
        @memcpy(raw.s, src.s[from * self.slen ..][0..raw.s.len]);
        if (raw.b.len > 0) @memcpy(raw.b, src.b[from * self.slen ..][0..raw.b.len]);
        return raw;
    }

    fn copyRow(self: *const Table, dst: Raw, to: usize, src: Raw, from: usize) void {
        @memcpy(dst.w[to * self.wlen ..][0..self.wlen], src.w[from * self.wlen ..][0..self.wlen]);
        @memcpy(dst.s[to * self.slen ..][0..self.slen], src.s[from * self.slen ..][0..self.slen]);
        if (dst.b.len > 0) @memcpy(dst.b[to * self.slen ..][0..self.slen], src.b[from * self.slen ..][0..self.slen]);
    }

    /// `raws`, `counts[i]` rows of raw i, end to end as one `Raw` (caller frees): one `dequant` then serves them all.
    pub fn join(self: *const Table, gpa: std.mem.Allocator, raws: []const Raw, counts: []const usize) !Raw {
        var total: usize = 0;
        for (counts) |n| total += n;
        const out = try self.allocRaw(gpa, total);
        var at: usize = 0;
        for (raws, counts) |raw, n| for (0..n) |r| {
            self.copyRow(out, at, raw, r);
            at += 1;
        };
        return out;
    }

    pub fn read(self: *const Table, gpa: std.mem.Allocator, ids: []const u32) !Raw {
        return self.readCounted(gpa, ids, null);
    }

    fn readCounted(self: *const Table, gpa: std.mem.Allocator, ids: []const u32, hits: ?*usize) !Raw {
        // A prompt's spans repeat rows (common n-grams): each distinct row is read once.
        if (ids.len > GCD_ROWS) if (try self.readDistinct(gpa, ids, hits)) |r| return r;
        return self.readAll(gpa, ids, hits);
    }

    /// `read` of the distinct ids, copied out to every position; null when no id repeats.
    fn readDistinct(self: *const Table, gpa: std.mem.Allocator, ids: []const u32, hits: ?*usize) !?Raw {
        const n = ids.len;
        const order = try gpa.alloc(u64, n);
        defer gpa.free(order);
        for (order, ids, 0..) |*o, id, i| o.* = (@as(u64, id) << 32) | i;
        radixSortAsc(u64, 32, gpa, order);
        const uniq = try gpa.alloc(u32, n);
        defer gpa.free(uniq);
        const slot = try gpa.alloc(u32, n);
        defer gpa.free(slot);
        var nu: usize = 0;
        for (order) |o| {
            const id: u32 = @intCast(o >> 32);
            if (nu == 0 or uniq[nu - 1] != id) {
                uniq[nu] = id;
                nu += 1;
            }
            slot[@as(u32, @truncate(o))] = @intCast(nu - 1);
        }
        if (nu == n) return null;
        const u = try self.readAll(gpa, uniq[0..nu], hits);
        defer u.deinit(gpa);
        const raw = try self.allocRaw(gpa, n);
        for (slot, 0..) |k, i| self.copyRow(raw, i, u, k);
        return raw;
    }

    // Cache hits start ready. A worker marks each miss ready after reading all its parts.
    const Lookup = struct { ok: []bool, hits: *usize, pooled: bool = false, method: eg_read.Method = .off, used: ?*eg_read.Method = null, mapping: ?eg_read.Mapping = null };

    /// Each thread reads a run of file offsets. A grid lookup marks the individual rows it could supply.
    fn readSorted(self: *const Table, gpa: std.mem.Allocator, ids: []const u32, cap: usize, lookup: ?Lookup) !Raw {
        const n = ids.len;
        const raw = try self.allocRaw(gpa, n);
        errdefer raw.deinit(gpa);
        if (lookup) |l| {
            if (n == 0) return raw;
            if (self.split != null and (!self.owns(ids[0]) or !self.owns(ids[n - 1]))) return error.EngramRead;
            var valid = n;
            while (valid > 0 and ids[valid - 1] >= self.rows) valid -= 1;
            @memset(l.ok[valid..], false);
            const hits = edec.take(self.fd, ids[0..valid], self.wlen, self.slen, if (self.mode == .affine) self.slen else 0, raw.w, raw.s, raw.b, l.ok[0..valid]);
            l.hits.* += hits;
            if (hits == valid) return raw;
        }
        // A `.mmap` read comes with the table's kept mapping (`firstReader`).
        const mapped = if (lookup) |l| l.mapping else null;
        if (lookup) |l| {
            if (l.used) |used| used.* = l.method;
        }
        const Runs = struct {
            t: *const Table,
            ids: []const u32,
            raw: Raw,
            ok: ?[]bool,
            bad: std.atomic.Value(bool) = .init(false),
            parts: usize,
            mapped: ?eg_read.Mapping,
            fn part(ctx: ?*anyopaque, k: usize) callconv(.c) void {
                const r: *@This() = @ptrCast(@alignCast(ctx.?));
                r.go(k * r.ids.len / r.parts, (k + 1) * r.ids.len / r.parts);
            }
            fn go(r: *@This(), first: usize, last: usize) void {
                var sb: edir.Block = .{};
                var bb: edir.Block = .{};
                const tb = r.t;
                const rec = tb.records();
                const codes_fd = if (r.ok != null) tb.wfd() else tb.fd;
                const read_scales = tb.slen > 0 or r.ok == null;
                const len = tb.wlen + (if (rec) tb.slen else 0);
                for (first..last) |i| {
                    if (r.ok) |ok| if (ok[i]) continue;
                    const row: u64 = r.ids[i];
                    const w = r.raw.w[i * tb.wlen ..][0..tb.wlen];
                    const s = r.raw.s[i * tb.slen ..][0..tb.slen];
                    const good = tb.owns(row) and blk: {
                        const off = tb.codesAt(row);
                        const src = if (r.mapped) |m| m.row(off, len) else null;
                        if (src) |bytes| {
                            @memcpy(w, bytes[0..w.len]);
                            if (rec) {
                                @memcpy(s, bytes[w.len..]);
                                break :blk true;
                            }
                        } else if (rec) {
                            break :blk edir.readRecord(tb.fd, w, s, off);
                        } else if (!edir.readRow(codes_fd, w, off)) break :blk false;
                        break :blk (!read_scales or tb.readScales(&sb, s, row)) and
                            (tb.mode != .affine or bb.read(tb.fd, r.raw.b[i * tb.slen ..][0..tb.slen], tb.biasesAt(row)));
                    };
                    if (r.ok) |ok| {
                        ok[i] = good;
                    } else if (!good) {
                        r.bad.store(true, .release);
                        return;
                    }
                }
            }
        };
        const parts = std.math.clamp(n / PAR_ROWS_PER_THREAD, 1, @min(cap, @as(usize, GRID_THREADS)));
        var runs: Runs = .{ .t = self, .ids = ids, .raw = raw, .ok = if (lookup) |l| l.ok else null, .parts = parts, .mapped = mapped };
        // Reuse dispatch workers for the first table's short deadlines. Each run owns its row status and bytes.
        if (builtin.os.tag.isDarwin() and parts > 1 and lookup != null and lookup.?.pooled) {
            dispatch_apply_f(parts, dispatch_get_global_queue(qos_user_initiated, 0), &runs, Runs.part);
            return raw;
        }
        var threads: [GRID_THREADS]?std.Thread = @splat(null);
        for (threads[1..parts], 1..) |*slot, k| slot.* = std.Thread.spawn(.{}, Runs.go, .{ &runs, k * n / parts, (k + 1) * n / parts }) catch null;
        runs.go(0, n / parts);
        for (threads[1..parts], 1..) |th, k| {
            if (th) |thread| thread.join() else runs.go(k * n / parts, (k + 1) * n / parts);
        }
        if (runs.bad.load(.acquire)) return error.EngramRead;
        return raw;
    }
    fn readAll(self: *const Table, gpa: std.mem.Allocator, ids: []const u32, hits: ?*usize) !Raw {
        const n = ids.len;
        const raw = try self.allocRaw(gpa, n);
        errdefer raw.deinit(gpa);
        var job: Job = .{ .t = self, .ids = ids, .w = raw.w, .s = raw.s, .b = raw.b };
        if (builtin.os.tag.isDarwin() and n <= GCD_ROWS) {
            // a decode token's or verify's rows wait at the first Engram layer while the GPU idles: the
            // rows the LRU holds copied out of it, the others read on its pool.
            try self.readHeld(&job, hits);
            return raw;
        }
        // A DSpark verify's 6 x 24 rows wait at the first Engram layer: 16 rows per thread, this one included.
        // A direct read waits on the drive, not on a page fault: twice the threads.
        const parts = std.math.clamp(n / PAR_ROWS_PER_THREAD, 1, @as(usize, if (self.direct) PAR_THREADS_DIRECT else PAR_THREADS));
        if (parts > 1) {
            var threads: [PAR_THREADS_DIRECT]?std.Thread = @splat(null);
            for (threads[1..parts], 1..) |*t, k| t.* = std.Thread.spawn(.{}, Job.runVoid, .{ &job, k, parts }) catch null;
            var failed = !job.run(0, parts);
            for (threads[1..parts], 1..) |t, k| {
                if (t) |th| th.join() else failed = !job.run(k, parts) or failed;
            }
            if (failed or job.bad.load(.acquire)) return error.EngramRead;
        } else if (!job.run(0, 1)) return error.EngramRead;
        return raw;
    }

    /// A decode batch's joined read (`Prefetch.readJoined`) through the LRU (`readHeld`): the rows the draft's early
    /// reads put there are taken, not read again. Past `HELD_ROWS` ids, `read`.
    fn readDecode(self: *const Table, gpa: std.mem.Allocator, ids: []const u32, hits: ?*usize) !Raw {
        if (ids.len > HELD_ROWS) return self.readCounted(gpa, ids, hits);
        const raw = try self.allocRaw(gpa, ids.len);
        errdefer raw.deinit(gpa);
        var job: Job = .{ .t = self, .ids = ids, .w = raw.w, .s = raw.s, .b = raw.b };
        try self.readHeld(&job, hits);
        return raw;
    }

    /// `job`'s rows (at most `HELD_ROWS`) the LRU holds copied out of it, the others read on the LRU's
    /// pool, each read (a repacked table's record, else a row's codes, scales or biases) a work item, then put in the LRU.
    fn readHeld(self: *const Table, job: *Job, hits: ?*usize) !void {
        const n = job.ids.len;
        if (self.split != null) for (job.ids) |id| {
            if (!self.owns(id)) return error.EngramRead;
        };
        const bl: usize = if (self.mode == .affine) self.slen else 0;
        const parts = self.rowReads();
        var held: [HELD_ROWS]bool = undefined;
        var pos: [HELD_ROWS]u32 = undefined;
        var np: usize = 0;
        // A DSpark verify's rows read while its draft ran (`edec.early`) are taken once in the LRU, not read again.
        _ = edec.awaitEarly(self.fd, job.ids);
        const nh = edec.take(self.fd, job.ids, self.wlen, self.slen, bl, job.w, job.s, job.b, held[0..n]);
        edec.noteDecode(nh, n - nh);
        if (hits) |h| h.* += nh;
        if (nh == n) return;
        for (held[0..n], 0..) |h, i| if (!h) {
            pos[np] = @intCast(i);
            np += 1;
        };
        const rest: Job.Parts = .{ .job = job, .pos = pos[0..np], .parts = parts };
        edec.parallel(&rest, np * parts, Job.Parts.one);
        if (job.bad.load(.acquire)) return error.EngramRead;
        edec.putMisses(self.fd, job.ids, held[0..n], self.wlen, self.slen, bl, job.w, job.s, job.b);
    }
    /// `ids`' rows read into the LRU behind the early reads asked before, for the verify that reads them next
    /// (engram_decode.zig `early`, the table's own slot `slot`); returns at once with the rows it asked for.
    pub fn readEarly(self: *const Table, slot: usize, ids: []const u32) usize {
        var local: [edec.max_early]u32 = undefined;
        return edec.early(slot, self, readInto, self.fd, self.wlen, self.slen, if (self.mode == .affine) self.slen else 0, self.localIds(ids, &local));
    }

    pub fn localIds(self: *const Table, ids: []const u32, buf: []u32) []const u32 {
        if (self.split == null) return ids;
        var n: usize = 0;
        for (ids) |id| {
            if (n == buf.len) break;
            if (!self.owns(id)) continue;
            buf[n] = id;
            n += 1;
        }
        return buf[0..n];
    }
    /// `ids`' rows into `w`, `s` and `b` (`Table.read`'s layout), each read a work item of the LRU's pool as a decode
    /// read's misses are (`readHeld`); false on a failed read.
    fn readInto(ctx: *const anyopaque, ids: []const u32, w: []u8, s: []u8, b: []u8) bool {
        const self: *const Table = @ptrCast(@alignCast(ctx));
        if (ids.len > edec.max_early) return false;
        var job: Job = .{ .t = self, .ids = ids, .w = w, .s = s, .b = b };
        var pos: [edec.max_early]u32 = undefined;
        for (pos[0..ids.len], 0..) |*p, i| p.* = @intCast(i);
        const parts = self.rowReads();
        const rest: Job.Parts = .{ .job = &job, .pos = pos[0..ids.len], .parts = parts };
        edec.parallel(&rest, ids.len * parts, Job.Parts.one);
        return !job.bad.load(.acquire);
    }
    /// The first `n` rows of `raw` dequantized: f32 `[n, head_dim]` (caller frees).
    pub fn dequant(self: *const Table, raw: Raw, n: usize, s: mlx.mlx_stream) !mlx.mlx_array {
        if (self.mode == .gguf) {
            // IQ4_NL blocks in the kernels' split row layout.
            const kernels = gguf_root.kernels;
            const rb = kernels.rowBytes(.iq4_nl, self.head_dim);
            const tmp = try std.heap.page_allocator.alloc(u8, n * rb);
            defer std.heap.page_allocator.free(tmp);
            kernels.packRows(.iq4_nl, self.head_dim, tmp, raw.w[0 .. n * self.wlen]);
            const wa = mlx.mlx_array_new_data(tmp.ptr, &[_]c_int{ @intCast(n), @intCast(rb) }, 2, .uint8);
            defer _ = mlx.mlx_array_free(wa);
            return kernels.dequantize(.iq4_nl, wa, .float32, s);
        }
        const wcols: c_int = @intCast(self.wlen / 4);
        const scols: c_int = @intCast(if (self.mode == .affine) self.slen / 2 else self.slen);
        const rows: c_int = @intCast(n);
        const wa = mlx.mlx_array_new_data(raw.w.ptr, &[_]c_int{ rows, wcols }, 2, .uint32);
        defer _ = mlx.mlx_array_free(wa);
        const sdt: mlx.mlx_dtype = if (self.mode == .affine) .bfloat16 else .uint8;
        const sa = mlx.mlx_array_new_data(raw.s.ptr, &[_]c_int{ rows, scols }, 2, sdt);
        defer _ = mlx.mlx_array_free(sa);
        const ba: mlx.mlx_array = if (self.mode == .affine) mlx.mlx_array_new_data(raw.b.ptr, &[_]c_int{ rows, scols }, 2, .bfloat16) else .{ .ctx = null };
        defer if (ba.ctx != null) {
            _ = mlx.mlx_array_free(ba);
        };
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_dequantize(&out, wa, sa, ba, mlx.mlx_optional_int.some(@intCast(self.group_size)), mlx.mlx_optional_int.some(@intCast(self.bits)), self.mode.cstr(), .{ .ctx = null }, .{ .value = .float32, .has_value = true }, s));
        return out;
    }

    /// Rows `ids`, dequantized: f32 `[ids.len, head_dim]` (caller frees).
    pub fn gather(self: *const Table, gpa: std.mem.Allocator, ids: []const u32, s: mlx.mlx_stream) !mlx.mlx_array {
        const raw = try self.read(gpa, ids);
        defer raw.deinit(gpa);
        return self.dequant(raw, ids.len, s);
    }

    /// Asks the kernel to read every `stride`-th of `ids` from `first` into the page cache now
    /// (`F_RDADVISE`: asynchronous, no copy), so the preads behind it find the rows cached or in
    /// flight and a batch of random rows costs about one SSD latency, not one per row. An
    /// out-of-range id is left for `read` to refuse.
    fn advise(self: *const Table, ids: []const u32, first: usize, stride: usize) void {
        if (comptime !builtin.os.tag.isDarwin()) return;
        var i = first;
        while (i < ids.len) : (i += stride) {
            const r: u64 = ids[i];
            if (!self.owns(r)) continue;
            rdadvise(self.fd, self.codesAt(r), self.wlen);
            if (self.slen > 0) rdadvise(self.fd, self.scalesAt(r), self.slen);
            if (self.mode == .affine) rdadvise(self.fd, self.biasesAt(r), self.slen);
        }
    }

    /// How many of `ids`' code rows the page cache holds, asked of the kernel (`mincore` over a mapping of the codes):
    /// nothing is read and no page is brought in. A table read past the cache holds none. Null when the kernel
    /// cannot be asked.
    pub fn cached(self: *const Table, ids: []const u32) ?usize {
        if (comptime builtin.os.tag == .windows) return null;
        if (self.direct or self.past_cache.load(.acquire)) return 0;
        const page = std.heap.pageSize();
        const lo = self.w_off / page * page;
        const len = std.math.cast(usize, self.codesAt(if (self.file_rows) |bounds| bounds[1] else self.rows) - lo) orelse return null;
        if (len == 0) return 0;
        const map = std.c.mmap(null, len, .{ .READ = true }, .{ .TYPE = .SHARED }, self.fd, @intCast(lo));
        if (map == std.c.MAP_FAILED) return null;
        const base: [*]align(std.heap.page_size_min) u8 = @ptrCast(@alignCast(map));
        defer _ = std.c.munmap(base, len);
        var held: usize = 0;
        for (ids) |id| {
            if (!self.owns(id)) continue;
            const at: usize = @intCast(self.codesAt(id) - lo);
            const first = at / page * page;
            // A row's codes can lie across a page boundary.
            var in: [8]u8 = @splat(0);
            const pages = (at + self.wlen - first + page - 1) / page;
            if (pages > in.len) continue;
            const from: [*]align(std.heap.page_size_min) u8 = @alignCast(base + first);
            if (std.c.mincore(from, pages * page, &in) != 0) return null;
            var all = true;
            for (in[0..pages]) |p| all = all and p & 1 != 0;
            held += @intFromBool(all);
        }
        return held;
    }

    /// Rows `ids` (sorted, in range) read through the page cache on up to `threads` threads and dropped: the page cache
    /// keeps them for a later prompt (the chunk plan, `Dsv41Model.plan`).
    pub fn warmRows(self: *const Table, gpa: std.mem.Allocator, ids: []const u32, threads: usize) !void {
        const raw = try self.readSorted(gpa, ids, threads, null);
        raw.deinit(gpa);
    }

    /// `cached`, a row the Engram LRU holds counted too: the prompt plan's tests hold their rows there. `spare` is at
    /// least `ids.len` long.
    pub fn cachedOrKept(self: *const Table, ids: []const u32, spare: []u32) ?usize {
        const rest = edec.missing(self.fd, ids, spare);
        return (self.cached(rest) orelse return null) + (ids.len - rest.len);
    }

    const Job = struct {
        t: *const Table,
        ids: []const u32,
        w: []u8,
        s: []u8,
        b: []u8,
        bad: std.atomic.Value(bool) = .init(false),

        fn runVoid(self: *Job, first: usize, stride: usize) void {
            _ = self.run(first, stride);
        }
        /// one read of the job's rows at `pos`, a work item of the LRU's pool: item `i` is
        /// row `pos[i / parts]`'s record (a repacked table, `parts` 1), else its codes, scales or biases (`i % parts`).
        const Parts = struct {
            job: *Job,
            pos: []const u32,
            parts: usize,
            fn one(ctx: *const anyopaque, i: usize) void {
                const p: *const Parts = @ptrCast(@alignCast(ctx));
                const j = p.job;
                const t = j.t;
                const k: usize = p.pos[i / p.parts];
                const r: u64 = j.ids[k];
                const part = i % p.parts;
                if (!(t.owns(r) and readPart(t, j, k, r, part))) j.bad.store(true, .release);
            }
            /// Row `r`'s read `part` into the job's row `k`: a repacked table's record (`records`), its codes then its
            /// scales, in one read; else its codes (and its scales from the copy in RAM, `keepScales`), scales or
            /// biases.
            fn readPart(t: *const Table, j: *const Job, k: usize, r: u64, part: usize) bool {
                if (t.records()) return edir.readRecord(t.fd, j.w[k * t.wlen ..][0..t.wlen], j.s[k * t.slen ..][0..t.slen], t.codesAt(r));
                return switch (part) {
                    0 => edir.readRow(t.wfd(), j.w[k * t.wlen ..][0..t.wlen], t.codesAt(r)) and
                        (t.scales.len == 0 or t.heldScales(j.s[k * t.slen ..][0..t.slen], r)),
                    1 => edir.readRow(t.fd, j.s[k * t.slen ..][0..t.slen], t.scalesAt(r)),
                    else => edir.readRow(t.fd, j.b[k * t.slen ..][0..t.slen], t.biasesAt(r)),
                };
            }
        };
        /// Every `stride`-th row from `first`, read past the page cache: preads run in parallel where faults on one
        /// mapping would serialize.
        fn run(self: *Job, first: usize, stride: usize) bool {
            const t = self.t;
            const rec = t.records();
            var i = first;
            while (i < self.ids.len) : (i += stride) {
                const r: u64 = self.ids[i];
                if (rec) {
                    // a repacked table: the row's record, its codes then its scales, in one read
                    if (!t.owns(r) or !edir.readRecord(t.fd, self.w[i * t.wlen ..][0..t.wlen], self.s[i * t.slen ..][0..t.slen], t.codesAt(r))) {
                        self.bad.store(true, .release);
                        return false;
                    }
                    continue;
                }
                if (!t.owns(r) or
                    !edir.readRow(t.wfd(), self.w[i * t.wlen ..][0..t.wlen], t.codesAt(r)) or
                    !edir.readRow(t.fd, self.s[i * t.slen ..][0..t.slen], t.scalesAt(r)) or
                    (t.mode == .affine and !edir.readRow(t.fd, self.b[i * t.slen ..][0..t.slen], t.biasesAt(r))))
                {
                    self.bad.store(true, .release);
                    return false;
                }
            }
            return true;
        }
    };
};

/// Whether the page cache has no room for a prompt's Engram codes: under an eighth of RAM free or reclaimable, a
/// chunk's code pages (16 KiB a row read) push the tables' scales out of it.
pub fn cacheTight(available: u64, total: u64) bool {
    return available < total / 8;
}

pub fn scaleCopyFits(bytes: u64, available: u64, total: u64) bool {
    return bytes != 0 and total != 0 and available >= bytes and !cacheTight(available - bytes, total);
}

pub const ReadOrder = enum {
    off,
    half,
    @"half-map",

    /// A tensor pair's first grid publishes its lead early and reads the first table's codes through a kept mapping.
    pub fn configured() ReadOrder {
        return if (edec.ps().pair_line) .@"half-map" else .off;
    }
};

/// Engram rows read ahead on a thread of its own: per grid (a run of `len` tokens from position `at`),
/// layer by layer and span by span, the order the forward asks for them, so the SSD reads hide behind
/// the GPU work of the spans, layers and chunks before.
pub const Prefetch = struct {
    gpa: std.mem.Allocator,
    tables: []const *const Table,
    grids: []Grid,
    span: usize,
    nc: usize,
    stop: std.atomic.Value(bool) = .init(false),
    thread: ?std.Thread = null,
    /// `edec.ps().decode_gcd`: a decode prefetch runs as a GCD work item, which signals this semaphore at its end.
    gcd_end: ?*anyopaque = null,
    grid_reader: bool,
    /// A tensor pair's first grid reads a table whose sampled rows are cached whole, on one thread (`firstReader`).
    first_read: bool = false,
    order: ReadOrder = .off,
    /// Once its reads are done, a tensor pair's first prefetch touches its first grid's first-table rows through the
    /// table's kept mapping (`warmFirstMapping`).
    warm_map: bool = false,
    trace: bool,
    /// A batch's grids (one a state, `startBatch`) read a layer at a time across all of them, as its forward asks.
    across: bool = false,
    /// What `take` spent waiting for rows the drive had not handed over yet: the forward's time at an Engram layer
    /// with nothing for the GPU to do.
    waited_ms: i64 = 0,
    /// The takes that waited, and their wait in µs.
    waits: u32 = 0,
    waited_us: i64 = 0,
    /// A batch's table reads made for every grid in one call (`readJoined`); the reader thread's count.
    joined: std.atomic.Value(u32) = .init(0),
    /// When the reader thread began and ended (`crt.monotonicMs`; 0: not yet), for the chunk's wait line.
    read_t0_ms: std.atomic.Value(i64) = .init(0),
    read_t1_ms: std.atomic.Value(i64) = .init(0),

    /// A split grid keeps the full chunk's [token][table][column] hashes. Its runs select len local positions.
    pub const Spec = struct { at: usize, len: usize, ids: []const u32, runs: ?Positions = null, prompt_rank: ?u32 = null, first: bool = false, lead_spans: usize = 1 };

    const Grid = struct {
        at: usize,
        len: usize,
        ids: []u32,
        items: []Item,
        runs: ?Positions,
        transfers: []Transfer = &.{},
        prompt_rank: ?u32,
        first: bool,
        /// Spans consumed by half A, or the first span of a prompt without scheduled halves.
        lead_spans: usize,
        stats: [MAX_LAYERS]Stats = @splat(.{}),
    };
    const Stats = struct {
        method: eg_read.Method = .off,
        prepare_ms: i64 = 0,
        lookup_ms: i64 = 0,
        distinct: usize = 0,
        lead_distinct: usize = 0,
        order: ReadOrder = .off,
        threads: usize = 0,
        lead_ready_ms: i64 = 0,
        hits: usize = 0,
        finished_ms: i64 = 0,
        read_ms: ?i64 = null,
        wait_ms: i64 = 0,
        taken: usize = 0,
        /// Rows touched through the kept mapping after a read through the descriptor (`warmFirstMapping`).
        warmed: usize = 0,
    };
    const Item = struct {
        raw: ?Table.Raw = null,
        bad_row: bool = false,
        state: std.atomic.Value(u8) = .init(pending),
    };
    const pending = 0;
    const done = 1;
    const failed = 2;
    const consumed = 3;

    /// Reads `specs` in order. Copies what it is given; the returned value must not move (the thread holds it).
    pub fn start(gpa: std.mem.Allocator, tables: []const *const Table, specs: []const Spec, nc: usize, span: usize) !*Prefetch {
        return startOrdered(gpa, tables, specs, nc, span, false);
    }

    /// `start` for a batch of states, one grid each: every grid's rows of a layer before the next layer's.
    pub fn startBatch(gpa: std.mem.Allocator, tables: []const *const Table, specs: []const Spec, nc: usize, span: usize) !*Prefetch {
        return startOrdered(gpa, tables, specs, nc, span, true);
    }

    fn startOrdered(gpa: std.mem.Allocator, tables: []const *const Table, specs: []const Spec, nc: usize, span: usize, across: bool) !*Prefetch {
        const self = try gpa.create(Prefetch);
        errdefer gpa.destroy(self);
        const own_tables = try gpa.dupe(*const Table, tables);
        errdefer gpa.free(own_tables);
        const grids = try gpa.alloc(Grid, specs.len);
        var made: usize = 0;
        errdefer {
            for (grids[0..made]) |g| freeGrid(gpa, g);
            gpa.free(grids);
        }
        var prompt = false;
        for (specs, grids) |sp, *g| {
            prompt = prompt or sp.prompt_rank != null;
            const ids = try gpa.dupe(u32, sp.ids);
            errdefer gpa.free(ids);
            const items = try gpa.alloc(Item, tables.len * ((sp.len + span - 1) / span));
            @memset(items, .{});
            errdefer gpa.free(items);
            g.* = .{ .at = sp.at, .len = sp.len, .ids = ids, .items = items, .runs = sp.runs, .prompt_rank = sp.prompt_rank, .first = sp.first, .lead_spans = sp.lead_spans };
            if (tables.len > 0 and tables[0].split != null and (!across or made == 0)) {
                g.transfers = try gpa.alloc(Transfer, tables.len);
                @memset(g.transfers, .{});
            }
            made += 1;
        }
        self.* = .{
            .gpa = gpa, .tables = own_tables, .grids = grids, .span = span, .nc = nc, .across = across,
            .grid_reader = prompt and edec.ps().pair_line,
            .trace = prompt and env.on(.DSV41_ENGRAM_TRACE),
            .order = if (prompt and specs[0].at == 0) ReadOrder.configured() else .off,
            .first_read = prompt and specs.len != 0 and specs[0].at == 0 and edec.ps().pair_line,
            .warm_map = prompt and !across and specs.len != 0 and specs[0].at == 0 and edec.ps().pair_line,
        };
        if (comptime builtin.os.tag.isDarwin()) if (!prompt and edec.ps().decode_gcd) if (dispatch_semaphore_create(0)) |sem| {
            self.gcd_end = sem;
            dispatch_async_f(dispatch_get_global_queue(qos_user_initiated, 0), self, runItem);
            return self;
        };
        self.thread = try std.Thread.spawn(.{}, run, .{self});
        return self;
    }

    fn runItem(ctx: ?*anyopaque) callconv(.c) void {
        const self: *Prefetch = @ptrCast(@alignCast(ctx.?));
        self.run();
        _ = dispatch_semaphore_signal(self.gcd_end);
    }

    fn freeGrid(gpa: std.mem.Allocator, g: Grid) void {
        for (g.items) |*item| if (item.raw) |r| r.deinit(gpa);
        for (g.transfers) |*x| x.deinit(gpa);
        gpa.free(g.transfers);
        gpa.free(g.items);
        gpa.free(g.ids);
    }

    fn run(self: *Prefetch) void {
        self.read_t0_ms.store(crt.monotonicMs(), .release);
        const read = self.readGrids();
        self.read_t1_ms.store(crt.monotonicMs(), .release);
        if (read and self.warm_map) self.warmFirstMapping();
    }

    fn readGrids(self: *Prefetch) bool {
        if (self.tables.len > 0 and self.tables[0].split != null) {
            for (self.grids, 0..) |*g, i| {
                for (g.transfers, 0..) |*x, layer| {
                    if (self.stop.load(.acquire)) return false;
                    self.prepare(if (self.across) self.grids else self.grids[i..][0..1], layer, x) catch {
                        x.state.store(failed, .release);
                        continue;
                    };
                    x.state.store(done, .release);
                }
                if (self.across) break;
            }
            return true;
        }
        if (self.across) {
            const joined = self.joins();
            for (0..self.tables.len) |layer| {
                if (joined) {
                    if (!self.readJoined(layer)) return false;
                } else for (self.grids) |*g| if (!self.readGrid(g, layer)) return false;
            }
        } else for (self.grids) |*g| for (0..self.tables.len) |layer| if (!self.readGrid(g, layer)) return false;
        return true;
    }

    /// Each rank sorts the same hashes. A slot names either a local read or a record in its owner's segment.
    const Slot = packed struct(u32) { owner: u4, index: u28 };
    const Transfer = struct {
        state: std.atomic.Value(u8) = .init(pending),
        local: ?Table.Raw = null,
        slots: []Slot = &.{},
        bytes: []u8 = &.{},
        reads: usize = 0,
        wait_us: i64 = 0,

        fn deinit(x: *Transfer, a: std.mem.Allocator) void {
            if (x.local) |raw| raw.deinit(a);
            a.free(x.slots);
            a.free(x.bytes);
            x.* = .{ .state = .init(consumed) };
        }
    };

    fn prepare(self: *Prefetch, grids: []Grid, layer: usize, x: *Transfer) !void {
        const a = self.gpa;
        const t = self.tables[layer];
        const tp = t.split.?;
        const g = &grids[0];
        const stats = &g.stats[layer];
        const started = crt.monotonicMs();
        var total: usize = 0;
        var local: usize = 0;
        for (grids) |*part| {
            total += part.ids.len / self.tables.len;
            local += part.len * self.nc;
        }
        const refs = try a.alloc(u64, total);
        defer a.free(refs);
        x.slots = try a.alloc(Slot, local);
        const remote = std.math.maxInt(u32);
        var at: usize = 0;
        var dst: usize = 0;
        for (grids) |*part| {
            const stride = self.nc * self.tables.len;
            for (0..part.ids.len / stride) |tok| {
                const mine = if (part.runs) |runs| for (runs) |r| {
                    if (tok >= r[0] and tok < r[1]) break true;
                } else false else true;
                for (part.ids[tok * stride + layer * self.nc ..][0..self.nc]) |id| {
                    refs[at] = (@as(u64, id) << 32) | (if (mine) dst else remote);
                    at += 1;
                    dst += @intFromBool(mine);
                }
            }
        }
        std.debug.assert(dst == local);
        radixSortAsc(u64, 32, a, refs);
        const ids = try a.alloc(u32, total);
        defer a.free(ids);
        const send = try a.alloc(u32, total);
        defer a.free(send);
        var counts: [8]usize = @splat(0);
        var n: usize = 0;
        var i: usize = 0;
        while (i < total) {
            const id = refs[i] >> 32;
            if (id >= t.rows) return error.EngramRead;
            // Invert the floor boundaries, including a cut through a head's prime bucket.
            const owner = ((id + 1) * tp.size - 1) / t.rows;
            const own = owner == tp.rank;
            var crosses = g.runs == null;
            while (i < total and refs[i] >> 32 == id) : (i += 1) {
                const pos: u32 = @truncate(refs[i]);
                if (pos != remote) x.slots[pos] = .{ .owner = @intCast(owner), .index = @intCast(if (own) n else counts[owner]) };
                // On a sequence pair the owner sends iff at least one consumer is on the other rank.
                if (own != (pos != remote)) crosses = true;
            }
            if (own) {
                ids[n] = @intCast(id);
                if (crosses) send[counts[owner]] = @intCast(n);
                n += 1;
            }
            if (crosses) counts[owner] += 1;
        }
        // A failed read still joins the same gather. Its status word fails the layer on every rank.
        const width = t.recordBytes();
        x.bytes = try a.alloc(u8, 4 + std.mem.alignForward(usize, std.mem.max(usize, &counts) * width, 4));
        @memset(x.bytes, 0);
        stats.distinct = n;
        x.local = self.readOwned(t, g, layer, ids[0..n]) catch {
            x.bytes[0] = 1;
            return;
        };
        x.reads = n - stats.hits;
        const raw = x.local.?;
        for (send[0..counts[tp.rank]], 0..) |src, j| {
            const row = x.bytes[4 + j * width ..][0..width];
            @memcpy(row[0..t.wlen], raw.w[src * t.wlen ..][0..t.wlen]);
            @memcpy(row[t.wlen..][0..t.slen], raw.s[src * t.slen ..][0..t.slen]);
            if (raw.b.len > 0) @memcpy(row[t.wlen + t.slen ..], raw.b[src * t.slen ..][0..t.slen]);
        }
        stats.finished_ms = crt.monotonicMs();
        stats.read_ms = stats.finished_ms - started;
    }

    fn readOwned(self: *Prefetch, t: *const Table, g: *Grid, layer: usize, ids: []const u32) !Table.Raw {
        const stats = &g.stats[layer];
        if (g.prompt_rank == null) return t.readDecode(self.gpa, ids, &stats.hits);
        var sample: [32]u32 = undefined;
        const n = @min(ids.len, sample.len);
        for (sample[0..n], 0..) |*id, i| id.* = ids[i * ids.len / n];
        const warm = self.first_read and g.at == 0 and n > 0 and (t.cached(sample[0..n]) orelse 0) == n;
        const map = if (warm) t.first_mapping else null;
        stats.method = if (map != null) .mmap else if (warm) .layer else .off;
        stats.threads = if (warm) 1 else if (t.direct) GRID_THREADS else PAR_THREADS;
        const ok = try self.gpa.alloc(bool, ids.len);
        defer self.gpa.free(ok);
        const raw = try t.readSorted(self.gpa, ids, stats.threads, .{ .ok = ok, .hits = &stats.hits, .pooled = g.first, .mapping = map });
        errdefer raw.deinit(self.gpa);
        if (std.mem.indexOfScalar(bool, ok, false) != null) return error.EngramRead;
        return raw;
    }

    fn group(self: *Prefetch, at: usize) ![]Grid {
        if (self.across) return self.grids;
        for (self.grids, 0..) |*g, i| if (g.at == at) return self.grids[i..][0..1];
        return error.EngramRead;
    }

    pub fn packet(self: *Prefetch, at: usize, layer: usize) ![]const u8 {
        const x = &(try self.group(at))[0].transfers[layer];
        if (x.state.load(.acquire) == pending) {
            const t0 = edec.nowUs();
            while (x.state.load(.acquire) == pending) std.Thread.yield() catch {};
            x.wait_us = edec.nowUs() - t0;
            self.waits += 1;
            self.waited_us += x.wait_us;
            self.waited_ms += @divTrunc(x.wait_us, 1000);
        }
        if (x.state.load(.acquire) != done) return error.EngramRead;
        return x.bytes;
    }

    pub const Timing = struct { layer: usize, submit_us: i64, wait_us: i64 };

    pub fn receive(self: *Prefetch, at: usize, layer: usize, wire: []const u8, trace: ?Timing) !void {
        const t0 = if (trace != null) edec.nowUs() else 0;
        const grids = try self.group(at);
        const x = &grids[0].transfers[layer];
        defer x.deinit(self.gpa);
        const t = self.tables[layer];
        const tp = t.split.?;
        const segment = x.bytes.len;
        if (segment == 0 or wire.len != segment * tp.size) return error.EngramRead;
        for (0..tp.size) |r| if (wire[r * segment] != 0) return error.EngramRead;
        const width = t.recordBytes();
        var pos: usize = 0;
        for (grids) |*g| {
            const spans = g.items.len / self.tables.len;
            for (g.items[layer * spans ..][0..spans], 0..) |*item, k| {
                const count = @min(self.span, g.len - k * self.span) * self.nc;
                const raw = try t.allocRaw(self.gpa, count);
                item.raw = raw;
                for (x.slots[pos..][0..count], 0..) |s, j| {
                    if (s.owner == tp.rank) {
                        t.copyRow(raw, j, x.local.?, s.index);
                    } else {
                        const row = wire[s.owner * segment + 4 + s.index * width ..][0..width];
                        @memcpy(raw.w[j * t.wlen ..][0..t.wlen], row[0..t.wlen]);
                        @memcpy(raw.s[j * t.slen ..][0..t.slen], row[t.wlen..][0..t.slen]);
                        if (raw.b.len > 0) @memcpy(raw.b[j * t.slen ..][0..t.slen], row[t.wlen + t.slen ..]);
                    }
                }
                pos += count;
                item.state.store(done, .release);
            }
        }
        if (trace) |time| {
            var rows: usize = 0;
            for (grids) |*g| rows += g.ids.len / (self.tables.len * self.nc);
            log.info("[dsv41-engram] split=on rank={d} pos={d} rows={d} layer={d} rows_read={d} send_bytes={d} recv_bytes={d} read_wait_us={d} submit_us={d} exchange_wait_us={d} unpack_us={d}\n", .{
                tp.rank, at, rows, time.layer, x.reads, segment, segment * (tp.size - 1), x.wait_us, time.submit_us, time.wait_us, edec.nowUs() - t0,
            });
        }
    }

    /// Whether a batch's reads of a table go out as one call (`readJoined`): two or more decode grids of one span each.
    fn joins(self: *const Prefetch) bool {
        if (self.grids.len < 2) return false;
        for (self.grids) |*g| if (g.prompt_rank != null or g.len == 0 or g.len >= grid_rows or g.items.len != self.tables.len) return false;
        return true;
    }

    /// Table `layer`'s rows of every grid read in one call, the drive taking every state's reads at once rather than a
    /// state's at a time; each grid's span then gets its own rows, the bytes a read of its ids alone returns.
    fn readJoined(self: *Prefetch, layer: usize) bool {
        if (self.stop.load(.acquire)) return false;
        const table = self.tables[layer];
        const all: ?Table.Raw = self.readJoinedRows(table, layer) catch null;
        defer if (all) |r| r.deinit(self.gpa);
        var row: usize = 0;
        for (self.grids) |*g| {
            const item = &g.items[layer];
            const n = g.len * self.nc;
            item.raw = if (all) |r| table.rowsOf(self.gpa, r, row, n) catch null else null;
            item.state.store(if (item.raw != null) done else failed, .release);
            row += n;
        }
        _ = self.joined.fetchAdd(1, .release);
        return true;
    }

    fn readJoinedRows(self: *Prefetch, table: *const Table, layer: usize) !Table.Raw {
        var total: usize = 0;
        for (self.grids) |*g| total += g.len;
        const ids = try self.gpa.alloc(u32, total * self.nc);
        defer self.gpa.free(ids);
        var at: usize = 0;
        for (self.grids) |*g| for (0..g.len) |t| {
            @memcpy(ids[at..][0..self.nc], g.ids[(t * self.tables.len + layer) * self.nc ..][0..self.nc]);
            at += self.nc;
        };
        return table.readDecode(self.gpa, ids, null);
    }

    /// Touches the first table's code pages of the first grid's rows through the kept mapping, behind the descriptor's
    /// read: a page's first touch through a mapping faults, so a prompt that starts with these rows again then reads
    /// them through the mapping without faults. Nothing is copied: the forward's rows are the reads' own.
    fn warmFirstMapping(self: *Prefetch) void {
        if (self.grids.len == 0 or self.tables.len == 0) return;
        const g = &self.grids[0];
        const t = self.tables[0];
        const map = t.first_mapping orelse return;
        // A read through the mapping touched the pages itself. Codes read past the page cache stay out of it.
        if (g.at != 0 or g.stats[0].method == .mmap or t.direct or t.past_cache.load(.acquire)) return;
        const len = t.wlen + (if (t.records()) t.slen else 0);
        if (len == 0) return;
        const stride = self.tables.len * self.nc;
        var seen: u8 = 0;
        var warmed: usize = 0;
        for (0..g.ids.len / stride) |tok| {
            if (self.stop.load(.acquire)) break;
            for (g.ids[tok * stride ..][0..self.nc]) |id| {
                if (!t.owns(id)) continue;
                const bytes = map.row(t.codesAt(id), len) orelse continue;
                seen +%= bytes[0] +% bytes[len - 1];
                warmed += 1;
            }
        }
        std.mem.doNotOptimizeAway(seen);
        g.stats[0].warmed = warmed;
    }

    fn readGrid(self: *Prefetch, g: *Grid, layer: usize) bool {
        const n_spans = g.items.len / self.tables.len;
        if (self.stop.load(.acquire)) return false;
        const prompt = g.prompt_rank != null;
        const stats = &g.stats[layer];
        const timed = self.trace and prompt;
        const start_ms = if (timed) crt.monotonicMs() else 0;
        defer if (timed) {
            stats.finished_ms = crt.monotonicMs();
            stats.read_ms = stats.finished_ms - start_ms;
        };
        if (self.grid_reader and prompt) {
            self.readDeadlines(g, layer, n_spans) catch |err| {
                if (err == error.Canceled) return false;
                failTable(g, layer, n_spans);
                return true;
            };
        } else if (g.len >= grid_rows and self.tables[layer].direct) {
            self.readGridTable(g, self.tables[layer], layer, n_spans);
        } else for (0..n_spans) |k| {
            if (self.stop.load(.acquire)) return false;
            const item = &g.items[layer * n_spans + k];
            item.raw = self.readSpan(g, self.tables[layer], layer, k, if (timed) &stats.hits else null) catch null;
            item.state.store(if (item.raw != null) done else failed, .release);
        }
        return true;
    }

    /// Keep the admission reader on a cold first grid. Sample code pages before choosing a whole-table read.
    fn firstReader(self: *const Prefetch, g: *const Grid, layer: usize, order: bool) eg_read.Method {
        const table = self.tables[layer];
        if (!self.first_read or g.at != 0 or g.len == 0 or table.direct or table.past_cache.load(.acquire)) return .off;
        const method: eg_read.Method = if (order and table.first_mapping != null) .mmap else .layer;
        var ids: [32]u32 = undefined;
        const n = @min(ids.len, g.len);
        for (ids[0..n], 0..) |*id, i| {
            const tok = i * g.len / n;
            id.* = g.ids[(tok * self.tables.len + layer) * self.nc + i % self.nc];
        }
        return if ((table.cached(ids[0..n]) orelse 0) == n) method else .off;
    }

    /// References sort by file row, then position. The first position gives the span that needs the read.
    fn readDeadlines(self: *Prefetch, g: *Grid, layer: usize, n_spans: usize) !void {
        const a = self.gpa;
        const table = self.tables[layer];
        const items = g.items[layer * n_spans ..][0..n_spans];
        const stats = &g.stats[layer];
        const width = self.span * self.nc;
        if (n_spans == 0) return;
        const started = if (self.trace) crt.monotonicMs() else 0;
        const order = self.order != .off and g.at == 0 and layer == 0 and g.lead_spans > 0 and g.lead_spans < n_spans;
        const reader = self.firstReader(g, layer, order);
        const half = order and reader != .off;
        if (half) stats.order = if (table.first_mapping == null) .half else self.order;
        stats.method = reader;
        stats.threads = if (reader != .off) 1 else if (table.direct) GRID_THREADS else PAR_THREADS;
        if (half and env.one(.PREFILL_TRACE)) log.info("[dsv41-engram] rank={d} pos={d} order={s} lead_spans={d}/{d} reader={s} workers={d}\n", .{
            g.prompt_rank.?, g.at, @tagName(stats.order), g.lead_spans, n_spans, @tagName(reader), stats.threads,
        });
        const refs = try a.alloc(u64, g.len * self.nc);
        defer a.free(refs);
        for (0..g.len) |tok| {
            const ids = g.ids[(tok * self.tables.len + layer) * self.nc ..][0..self.nc];
            for (ids, tok * self.nc..) |id, pos| refs[pos] = (@as(u64, id) << 32) | pos;
        }
        std.mem.sort(u64, refs, {}, std.sort.asc(u64));
        if (reader != .off and !half) return self.readFirstTable(table, items, refs, width, reader, stats, started, g.lead_spans);
        const deadlines = try a.alloc(std.ArrayList(u32), if (half) 2 else n_spans);
        defer a.free(deadlines);
        @memset(deadlines, .empty);
        defer for (deadlines) |*d| d.deinit(a);
        for (refs, 0..) |ref, i| {
            if (i > 0 and refs[i - 1] >> 32 == ref >> 32) continue;
            const first: u32 = @truncate(ref);
            const span = first / width;
            const batch = if (half) @intFromBool(span >= g.lead_spans) else span;
            try deadlines[batch].append(a, @intCast(i));
            stats.distinct += 1;
        }
        // Each read fills all future uses before publishing its first span.
        for (items, 0..) |*item, k| item.raw = try table.allocRaw(a, @min(width, refs.len - k * width));
        const cap = if (half) @max(deadlines[0].items.len, deadlines[1].items.len) else @min(width, refs.len);
        const ids = try a.alloc(u32, cap);
        defer a.free(ids);
        const ok = try a.alloc(bool, cap);
        defer a.free(ok);
        if (self.trace) stats.prepare_ms = crt.monotonicMs() - started;
        var published: usize = 0;
        for (deadlines, 0..) |d, batch| {
            if (self.stop.load(.acquire)) return error.Canceled;
            for (d.items, 0..) |first, i| ids[i] = @intCast(refs[first] >> 32);
            const n = d.items.len;
            // Prompt misses stay local to the grid so they cannot evict decode rows.
            const t0 = if (self.trace) crt.monotonicMs() else 0;
            const u = try table.readSorted(a, ids[0..n], stats.threads, .{
                .ok = ok[0..n], .hits = &stats.hits, .pooled = half or (g.first and layer == 0), .method = reader, .used = &stats.method,
                .mapping = if (stats.order == .@"half-map") table.first_mapping else null,
            });
            if (self.trace) stats.lookup_ms += crt.monotonicMs() - t0;
            defer u.deinit(a);
            for (d.items, ids[0..n], 0..) |first, id, i| {
                for (refs[first..]) |ref| {
                    if (ref >> 32 != id) break;
                    const pos: u32 = @truncate(ref);
                    const dst = &items[pos / width];
                    if (!ok[i]) {
                        dst.bad_row = true;
                        continue;
                    }
                    table.copyRow(dst.raw.?, pos % width, u, i);
                }
            }
            const end = if (!half) batch + 1 else if (batch == 0) g.lead_spans else items.len;
            for (items[published..end]) |*item| item.state.store(if (item.bad_row) failed else done, .release);
            published = end;
            if (end == g.lead_spans and self.trace) stats.lead_ready_ms = crt.monotonicMs();
            if (half and batch == 0) stats.lead_distinct = n;
        }
    }

    /// One dispatch per table. Publish in forward order so layer 1 can consume a span while the next is copied.
    fn readFirstTable(self: *Prefetch, t: *const Table, items: []Item, refs: []const u64, width: usize, reader: eg_read.Method, stats: *Stats, started: i64, lead_spans: usize) !void {
        const a = self.gpa;
        const ids = try a.alloc(u32, refs.len);
        defer a.free(ids);
        const slots = try a.alloc(u32, refs.len);
        defer a.free(slots);
        var n: usize = 0;
        for (refs) |ref| {
            const id: u32 = @intCast(ref >> 32);
            if (n == 0 or ids[n - 1] != id) {
                ids[n] = id;
                n += 1;
            }
            slots[@as(u32, @truncate(ref))] = @intCast(n - 1);
        }
        stats.distinct = n;
        const ok = try a.alloc(bool, n);
        defer a.free(ok);
        if (self.stop.load(.acquire)) return error.Canceled;
        const t0 = if (self.trace) crt.monotonicMs() else 0;
        if (self.trace) stats.prepare_ms = t0 - started;
        const u = try t.readSorted(a, ids[0..n], 1, .{
            .ok = ok, .hits = &stats.hits, .pooled = true, .method = reader, .used = &stats.method,
        });
        defer u.deinit(a);
        if (self.trace) stats.lookup_ms = crt.monotonicMs() - t0;
        for (items, 0..) |*item, k| {
            if (self.stop.load(.acquire)) return error.Canceled;
            const span_slots = slots[k * width .. @min((k + 1) * width, refs.len)];
            const raw = try t.allocRaw(a, span_slots.len);
            item.raw = raw;
            for (span_slots, 0..) |slot, i| {
                if (!ok[slot]) {
                    item.bad_row = true;
                    break;
                }
                t.copyRow(raw, i, u, slot);
            }
            item.state.store(if (item.bad_row) failed else done, .release);
            if (k + 1 == lead_spans and self.trace) stats.lead_ready_ms = crt.monotonicMs();
        }
    }

    /// The direct Engram reads: table `layer`'s rows of the whole grid: its ids sorted and made distinct, read once
    /// (`Table.readSorted`), then each span's rows copied out of them; every span of the table done together (the layer
    /// reads them all before its eval). A failed read fails every span of the table, as a failed span read fails that
    /// span.
    fn readGridTable(self: *Prefetch, g: *Grid, table: *const Table, layer: usize, n_spans: usize) void {
        const nc = self.nc;
        const nt = self.tables.len;
        const all = self.gpa.alloc(u32, g.len * nc) catch return failTable(g, layer, n_spans);
        defer self.gpa.free(all);
        for (0..g.len) |tok| @memcpy(all[tok * nc ..][0..nc], g.ids[(tok * nt + layer) * nc ..][0..nc]);
        const uniq = self.gpa.dupe(u32, all) catch return failTable(g, layer, n_spans);
        defer self.gpa.free(uniq);
        radixSortAsc(u32, 0, self.gpa, uniq);
        var nu: usize = 0;
        for (0..uniq.len) |i| {
            if (nu == 0 or uniq[nu - 1] != uniq[i]) {
                uniq[nu] = uniq[i];
                nu += 1;
            }
        }
        // the table on up to `GRID_THREADS` threads.
        const u = table.readSorted(self.gpa, uniq[0..nu], GRID_THREADS, null) catch return failTable(g, layer, n_spans);
        defer u.deinit(self.gpa);
        for (0..n_spans) |k| {
            const lo = k * self.span;
            const hi = @min(g.len, lo + self.span);
            const item = &g.items[layer * n_spans + k];
            item.raw = spanRows(self.gpa, table, uniq[0..nu], u, all[lo * nc .. hi * nc]) catch null;
            item.state.store(if (item.raw != null) done else failed, .release);
        }
        // the grid's distinct rows into the LRU, once its spans are handed over.
        edec.keep(table.fd, table.wlen, table.slen, if (table.mode == .affine) table.slen else 0, uniq[0..nu], u.w, u.s, u.b);
    }
    fn failTable(g: *Grid, layer: usize, n_spans: usize) void {
        for (g.items[layer * n_spans ..][0..n_spans]) |*item| {
            if (item.state.load(.acquire) == pending) item.state.store(failed, .release);
        }
    }
    /// The rows of `ids` (each one of `uniq`, sorted) copied out of `u` (`uniq`'s rows in order): a new `Raw` the
    /// caller frees, laid out as `Table.read` lays out `ids`'s.
    fn spanRows(gpa: std.mem.Allocator, table: *const Table, uniq: []const u32, u: Table.Raw, ids: []const u32) !Table.Raw {
        const raw = try table.allocRaw(gpa, ids.len);
        errdefer raw.deinit(gpa);
        for (ids, 0..) |id, i| {
            var lo: usize = 0;
            var hi: usize = uniq.len;
            while (lo < hi) {
                const mid = lo + (hi - lo) / 2;
                if (uniq[mid] < id) lo = mid + 1 else hi = mid;
            }
            if (lo == uniq.len or uniq[lo] != id) return error.EngramRead;
            table.copyRow(raw, i, u, lo);
        }
        return raw;
    }
    fn readSpan(self: *Prefetch, g: *const Grid, table: *const Table, layer: usize, k: usize, hits: ?*usize) !Table.Raw {
        const lo = k * self.span;
        const hi = @min(g.len, lo + self.span);
        const mine = try self.gpa.alloc(u32, (hi - lo) * self.nc);
        defer self.gpa.free(mine);
        for (lo..hi) |t| @memcpy(mine[(t - lo) * self.nc ..][0..self.nc], g.ids[(t * self.tables.len + layer) * self.nc ..][0..self.nc]);
        return table.readCounted(self.gpa, mine, hits);
    }

    /// Does a grid start at `at` and cover `len` tokens? A position check only: `matches` decides what is handed over.
    pub fn covers(self: *const Prefetch, at: usize, len: usize) bool {
        for (self.grids) |*g| if (g.at == at and g.len >= len) return true;
        return false;
    }

    /// Does the grid `take` reads at `at` begin with `rows` (`Hash.rows` of a chunk) in spans of `span`, and no more
    /// than a span wider? Then each span hands over the rows a read of `rows` would; a position alone can carry another
    /// history's ids.
    pub fn matches(self: *const Prefetch, at: usize, rows: []const u32, span: usize) bool {
        if (self.span != span) return false;
        for (self.grids) |*g| if (g.at == at) {
            const per_token = if (g.len == 0) 0 else g.ids.len / g.len;
            return g.ids.len >= rows.len and g.ids.len - rows.len <= span * per_token and std.mem.eql(u32, g.ids[0..rows.len], rows);
        };
        return false;
    }

    /// All ranks must derive the same packet size, even if only one adopted a speculative grid.
    pub fn matchesSpec(self: *const Prefetch, spec: Spec, span: usize) bool {
        if (self.tables[0].split == null) return self.matches(spec.at, spec.ids, span);
        for (self.grids) |*g| if (g.at == spec.at) {
            for (g.transfers) |*x| if (x.state.load(.acquire) == consumed) return false;
            return self.span == span and g.len == spec.len and std.meta.eql(g.runs, spec.runs) and std.mem.eql(u32, g.ids, spec.ids);
        };
        return false;
    }

    /// Whether `take` of the same span would return without waiting: its rows are read, or its read failed.
    pub fn ready(self: *const Prefetch, at: usize, layer: usize, k: usize) bool {
        for (self.grids) |*g| if (g.at == at) {
            return g.items[layer * (g.items.len / self.tables.len) + k].state.load(.acquire) != pending;
        };
        return true;
    }

    /// The rows of `layer`'s span `k` of the grid at `at`, once read (the caller frees them).
    pub fn take(self: *Prefetch, at: usize, layer: usize, k: usize) !Table.Raw {
        for (self.grids) |*g| if (g.at == at) {
            const item = &g.items[layer * (g.items.len / self.tables.len) + k];
            if (item.state.load(.acquire) == pending) {
                if (self.tables[layer].split != null) return error.EngramRead;
                const t0 = crt.monotonicMs();
                const t0_us = edec.nowUs();
                while (item.state.load(.acquire) == pending) std.Thread.yield() catch {};
                const wait = crt.monotonicMs() - t0;
                self.waited_ms += wait;
                self.waits += 1;
                self.waited_us += edec.nowUs() - t0_us;
                if (self.trace) g.stats[layer].wait_ms += wait;
            }
            if (item.state.load(.acquire) == failed) return error.EngramRead;
            const raw = item.raw orelse return error.EngramRead;
            item.raw = null;
            if (self.trace) g.stats[layer].taken += 1;
            return raw;
        };
        return error.EngramRead;
    }

    fn distinctRows(self: *const Prefetch, g: *const Grid, layer: usize) !usize {
        var seen = std.AutoHashMap(u32, void).init(self.gpa);
        defer seen.deinit();
        for (0..g.len) |tok| {
            for (g.ids[(tok * self.tables.len + layer) * self.nc ..][0..self.nc]) |id| try seen.put(id, {});
        }
        return seen.count();
    }

    fn report(self: *const Prefetch, g: *const Grid) void {
        for (g.stats[0..self.tables.len], 0..) |st, layer| {
            const ms = st.read_ms orelse continue;
            const distinct = if (self.grid_reader) st.distinct else self.distinctRows(g, layer) catch continue;
            log.info("[dsv41-engram-trace] rank={d} pos={d} rows={d} table={d} grid={d} refs={d} distinct={d} lru_hits={d} read_ms={d} take_wait_ms={d} taken={d}/{d} resident_scale_bytes={d} reader={s} worker_limit={d} ready_ms={d} prepare_ms={d} lookup_ms={d} order={s} lead_spans={d} lead_distinct={d} lead_ready_ms={d}\n", .{
                g.prompt_rank.?, g.at, g.len, layer, @intFromBool(self.grid_reader), g.len * self.nc,
                distinct, st.hits, ms, st.wait_ms, st.taken, g.items.len / self.tables.len, self.tables[layer].scales.len, @tagName(st.method),
                if (st.threads > 0) st.threads else if (self.tables[layer].direct) @as(usize, GRID_THREADS) else PAR_THREADS,
                st.finished_ms - self.read_t0_ms.load(.acquire), st.prepare_ms, st.lookup_ms, @tagName(st.order),
                g.lead_spans, st.lead_distinct, if (st.lead_ready_ms != 0) st.lead_ready_ms - self.read_t0_ms.load(.acquire) else 0,
            });
        }
    }

    /// Stops the thread, frees what was never taken and the prefetch itself.
    pub fn finish(self: *Prefetch) void {
        self.stop.store(true, .release);
        if (self.thread) |t| t.join();
        if (comptime builtin.os.tag.isDarwin()) if (self.gcd_end) |sem| {
            _ = dispatch_semaphore_wait(sem, std.math.maxInt(u64));
            dispatch_release(sem);
        };
        for (self.grids) |*g| {
            if (self.trace) self.report(g);
            freeGrid(self.gpa, g.*);
        }
        self.gpa.free(self.grids);
        self.gpa.free(self.tables);
        self.gpa.destroy(self);
    }
};

/// The most rows read a row a GCD work item (`Table.read`).
const GCD_ROWS = 512;
/// The most ids a decode read takes through the LRU (`Table.readHeld`): a decode batch's joined read, 64 rows
/// (`dec_rows`) at up to 32 columns (the release: 24).
const HELD_ROWS = 64 * 32;
comptime {
    if (HELD_ROWS < GCD_ROWS) @compileError("HELD_ROWS below GCD_ROWS");
}

/// Below this length the 2048-bucket histogram passes cost more than `std.mem.sort`.
const RADIX_MIN_LEN: usize = 512;

/// 11-bit LSD radix sort ascending on the upper bits starting at `start_shift` (stable for lower bits).
fn radixSortAsc(comptime T: type, comptime start_shift: u7, gpa: std.mem.Allocator, items: []T) void {
    if (items.len < RADIX_MIN_LEN) return std.mem.sort(T, items, {}, std.sort.asc(T));
    const buf = gpa.alloc(T, items.len) catch return std.mem.sort(T, items, {}, std.sort.asc(T));
    defer gpa.free(buf);
    const bits = 11;
    const mask: T = (1 << bits) - 1;
    var max_key: u32 = 0;
    for (items) |v| max_key = @max(max_key, @as(u32, @truncate(v >> start_shift)));
    if (max_key == 0) return;
    var src: []T = items;
    var dst: []T = buf;
    var shift: u7 = start_shift;
    while (shift < @bitSizeOf(T) and (max_key >> @intCast(shift - start_shift)) != 0) : (shift += bits) {
        var count: [1 << bits]u32 = @splat(0);
        for (src) |v| count[@intCast((v >> @intCast(shift)) & mask)] += 1;
        var sum: u32 = 0;
        for (&count) |*c| {
            const k = c.*;
            c.* = sum;
            sum += k;
        }
        for (src) |v| {
            const d: usize = @intCast((v >> @intCast(shift)) & mask);
            dst[count[d]] = v;
            count[d] += 1;
        }
        std.mem.swap([]T, &src, &dst);
    }
    if (src.ptr != items.ptr) @memcpy(items, src);
}
const qos_user_initiated: isize = 0x19;
extern "c" fn dispatch_get_global_queue(identifier: isize, flags: usize) ?*anyopaque;
extern "c" fn dispatch_async_f(queue: ?*anyopaque, context: ?*anyopaque, work: *const fn (?*anyopaque) callconv(.c) void) void;
extern "c" fn dispatch_semaphore_create(value: isize) ?*anyopaque;
extern "c" fn dispatch_semaphore_wait(dsema: ?*anyopaque, timeout: u64) isize;
extern "c" fn dispatch_semaphore_signal(dsema: ?*anyopaque) isize;
extern "c" fn dispatch_release(object: ?*anyopaque) void;
extern "c" fn dispatch_apply_f(iterations: usize, queue: ?*anyopaque, context: ?*anyopaque, work: *const fn (?*anyopaque, usize) callconv(.c) void) void;

const PAR_ROWS_PER_THREAD = 16;
const PAR_THREADS = 32;

/// The direct Engram reads: a prompt span's read threads when the reads go past the cache.
const PAR_THREADS_DIRECT = 64;
/// a prompt grid's table read's threads (the stock: 64), a deeper queue for the drive (a machine
/// parameter, not the cell's). The table's distinct rows, about 155K on a cold 16K card at about 4 KB each, one direct
/// pread a row; the first Engram layer otherwise waits on table 0 with the GPU idle. Exact: the same rows into the same
/// buffers; only how many threads read them.
const GRID_THREADS = 128;
comptime {
    if (GRID_THREADS < PAR_THREADS_DIRECT) @compileError("GRID_THREADS below the stock 64");
}
/// The direct Engram reads: a grid of at least this many tokens (a prompt's) reads each table whole.
const grid_rows = 1024;
fn preadAll(fd: c_int, dst: []u8, off: u64) bool {
    return crt.pread(fd, dst.ptr, dst.len, @intCast(off)) == @as(isize, @intCast(dst.len));
}

/// macOS `struct radvisory`.
const Radvisory = extern struct { ra_offset: i64, ra_count: c_int };

fn rdadvise(fd: c_int, off: u64, len: usize) void {
    var ra: Radvisory = .{ .ra_offset = @intCast(off), .ra_count = @intCast(len) };
    _ = std.c.fcntl(fd, std.c.F.RDADVISE, &ra);
}

fn fileSize(fd: c_int) u64 {
    return @intCast(@max(crt.seekEnd(fd), 0));
}

fn openAt(a: std.mem.Allocator, dir_path: []const u8, name: []const u8) !c_int {
    const path = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir_path, name }, 0);
    const fd = crt.openRead(path);
    if (fd < 0) return error.FileNotFound;
    // Rows are read at random: read-ahead would pull their neighbours in.
    if (comptime builtin.os.tag.isDarwin()) _ = std.c.fcntl(fd, std.c.F.RDAHEAD, @as(c_int, 0));
    return fd;
}

const testing = std.testing;

/// A tensor pair's prompt grid reader and first-grid reads on or off (`edec.ps().pair_line`) until `restore`.
pub const GridForTest = struct {
    was: bool,

    pub fn set(on: bool) GridForTest {
        const g: GridForTest = .{ .was = edec.ps().pair_line };
        edec.ps().pair_line = on;
        return g;
    }

    pub fn restore(g: GridForTest) void {
        edec.ps().pair_line = g.was;
    }
};

fn releaseConfig() Config {
    var cfg: Config = .{};
    cfg.model_type = "deepseek_v41";
    cfg.dsv41_n_engram_layers = 2;
    cfg.dsv41_engram_layers[0] = 1;
    cfg.dsv41_engram_layers[1] = 14;
    cfg.dsv41_engram_rows[0] = 384006168;
    cfg.dsv41_engram_rows[1] = 384016682;
    cfg.dsv41_engram_max_ngram = 4;
    cfg.dsv41_engram_vocab_size = 16000000;
    cfg.dsv41_engram_n_heads = 8;
    cfg.dsv41_engram_compressed_vocab = 99092;
    return cfg;
}

test "dsv41 engram: hash multipliers are numpy default_rng(10007 * layer) draws" {
    // The integers DeepSeek's engram.py derives for the release (also shipped
    // verbatim in the OpensourceWTF repack's engram-manifest.json).
    const cfg = releaseConfig();
    const h = try Hash.init(&cfg, 2);
    const want = [2][4]u64{
        .{ 76632096046245, 4839876093313, 35959672319349, 73987337458391 },
        .{ 67716810739261, 51510806800915, 30921347202721, 82619226485591 },
    };
    for (want, 0..) |row, l| try testing.expectEqualSlices(u64, &row, h.mult[l][0..4]);
}

test "dsv41 engram: prime buckets continue across layers and fill the declared tables" {
    const cfg = releaseConfig();
    const h = try Hash.init(&cfg, 2);
    try testing.expectEqualSlices(u64, &.{ 16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183 }, h.primes[0][0..8]);
    try testing.expectEqualSlices(u64, &.{ 16000781, 16000799, 16000813, 16000819, 16000841, 16000877, 16000879, 16000889 }, h.primes[1][16..24]);
    try testing.expectEqualSlices(u64, &.{ 0, 16000477, 32000964, 48001463, 64001970 }, h.offsets[1][0..5]);
    var bad = cfg;
    bad.dsv41_engram_rows[1] += 1;
    try testing.expectError(error.EngramTableRows, Hash.init(&bad, 2));
}

test "dsv41 engram: row ids match DeepSeek's NgramHashState across prefill and decode" {
    // inference/engram.py over compressed ids [3, 99091, 2, 77, 77, 1024], then
    // one decode step [5] at position 6 (identity token map, pad = 2).
    const cfg = releaseConfig();
    const h = try Hash.init(&cfg, 2);
    const prompt = [_]u32{ 3, 99091, 2, 77, 77, 1024 };
    var pre: [6 * 2 * 24]u32 = undefined;
    h.rows(&.{}, &prompt, &pre);
    try testing.expectEqualSlices(u32, &.{ 7010988, 29651738, 47710115, 48176674, 72877570, 81111450, 101228567, 120693201, 143450283, 146576661, 168605081, 191902092, 196072724, 214158605, 233287660, 246388310, 261549600, 286523983, 293659617, 313227845, 320939872, 340508126, 357771274, 372619255 }, pre[0..24]);
    try testing.expectEqualSlices(u32, &.{ 11344931, 28156158, 45201617, 61942444, 78326219, 85383927, 106445668, 125242217, 129707946, 158452422, 167536917, 177080926, 202551179, 221735906, 238090062, 254314270, 259798390, 277434364, 301936998, 307898224, 335252679, 339837629, 352557585, 368186488 }, pre[(5 * 2 + 1) * 24 ..][0..24]);
    var dec: [2 * 24]u32 = undefined;
    h.rows(&prompt, &.{5}, &dec);
    try testing.expectEqualSlices(u32, &.{ 14359625, 17064925, 34766379, 48382691, 68824895, 91643820, 111054239, 121732398, 132594636, 146910113, 174982973, 181797503, 206306954, 210573457, 224988242, 243323351, 267856496, 279543941, 298892988, 316569280, 333687525, 351365567, 362014820, 382511691 }, dec[0..24]);
    // A chunk boundary anywhere hashes the same rows.
    var split: [6 * 2 * 24]u32 = undefined;
    h.rows(&.{}, prompt[0..2], split[0 .. 2 * 48]);
    h.rows(prompt[0..2], prompt[2..], split[2 * 48 ..]);
    try testing.expectEqualSlices(u32, &pre, &split);
}

test "dsv41 engram: a dead token (an image span's) makes every n-gram across it the all-pad one" {
    const cfg = releaseConfig();
    const h = try Hash.init(&cfg, 2);
    // ... 3 [image] 77: the image's own row and 77's shifts past it read pad.
    const ids = [_]u32{ 3, Hash.DEAD, 77 };
    var got: [3 * 2 * 24]u32 = undefined;
    h.rows(&.{}, &ids, &got);
    var want: [3 * 2 * 24]u32 = undefined;
    h.rows(&.{}, &.{2}, want[48..96]); // the image's own row: every slot pad
    try testing.expectEqualSlices(u32, want[48..96], got[48..96]);
    h.rows(&.{ 2, 2 }, &.{77}, want[96..]); // 77 with only pad behind it
    try testing.expectEqualSlices(u32, want[96..], got[96..]);
    // The token before the image hashes as if nothing followed it (no look-ahead).
    h.rows(&.{}, &.{3}, want[0..48]);
    try testing.expectEqualSlices(u32, want[0..48], got[0..48]);
}

test "dsv41 engram: a read-ahead matches only the ids hashed from its own history, not its position and tokens alone" {
    const cfg = releaseConfig();
    const h = try Hash.init(&cfg, 2);
    const nc = h.cols();
    const chunk = [_]u32{ 77, 5, 1024 };
    var mine: [3 * 2 * 24]u32 = undefined;
    h.rows(&.{ 3, 99091, 2 }, &chunk, &mine);
    var other: [3 * 2 * 24]u32 = undefined;
    h.rows(&.{ 3, 41, 9 }, &chunk, &other);
    // Read ahead at 3 from the first history; a chunk of the same tokens at 3 after another history.
    const pf = try Prefetch.start(testing.allocator, &.{}, &.{.{ .at = 3, .len = 3, .ids = &mine }}, nc, 2);
    defer pf.finish();
    try testing.expect(pf.covers(3, 3));
    try testing.expect(!pf.matches(3, &other, 2));
    try testing.expect(pf.matches(3, &mine, 2));
    // A narrower chunk adopts the grid's first rows; another position or span partition does not.
    try testing.expect(pf.matches(3, mine[0 .. 2 * 2 * nc], 2));
    try testing.expect(!pf.matches(4, &mine, 2));
    try testing.expect(!pf.matches(3, &mine, 4));
}

test "dsv41 engram: a chunk adopts a read-ahead at most one span wider than itself" {
    const cfg = releaseConfig();
    const h = try Hash.init(&cfg, 2);
    const nc = h.cols();
    var ids: [3 * 2 * 24]u32 = undefined;
    h.rows(&.{ 3, 99091, 2 }, &.{ 77, 5, 1024 }, &ids);
    // A grid of three tokens in spans of one.
    const pf = try Prefetch.start(testing.allocator, &.{}, &.{.{ .at = 3, .len = 3, .ids = &ids }}, nc, 1);
    defer pf.finish();
    try testing.expect(pf.matches(3, &ids, 1));
    try testing.expect(pf.matches(3, ids[0 .. 2 * 2 * nc], 1));
    // One token would wait behind the reads of two spans it never takes.
    try testing.expect(!pf.matches(3, ids[0 .. 2 * nc], 1));
}

/// An MLX pack's layer-1 table in one shard: 4 rows, head_dim 64, 8-bit g32
/// (weight [4, 16] U32, scales/biases [4, 2] BF16 = 288 bytes); `prefix` nests
/// its names (oMLX's packs: `language_model.`).
pub fn writeAffineFixture(io: std.Io, dir: std.Io.Dir, comptime prefix: []const u8) !void {
    const n = prefix ++ "layers.1.engram.embed.";
    const hdr = "{\"" ++ n ++ "weight\":{\"dtype\":\"U32\",\"shape\":[4,16],\"data_offsets\":[0,256]}," ++
        "\"" ++ n ++ "scales\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[256,272]}," ++
        "\"" ++ n ++ "biases\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[272,288]}}";
    var shard: [8 + hdr.len + 288]u8 = @splat(0);
    std.mem.writeInt(u64, shard[0..8], hdr.len, .little);
    @memcpy(shard[8..][0..hdr.len], hdr);
    try dir.writeFile(io, .{ .sub_path = "model-00001.safetensors", .data = &shard });
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{" ++
        "\"" ++ n ++ "weight\":\"model-00001.safetensors\",\"" ++ n ++ "scales\":\"model-00001.safetensors\"," ++
        "\"" ++ n ++ "biases\":\"model-00001.safetensors\"}}" });
}

test "dsv41 engram: a table nested under language_model. (oMLX's packs) opens like a bare one" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeAffineFixture(io, td.dir, shard_mod.dsv41_text_prefix);
    var buf: [512]u8 = undefined;
    var t = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], 0, 1, 4, 64);
    defer t.close();
    try testing.expectEqual(@as(u64, 288), t.shardBytes());
}

/// oMLX's lossless layout: 4 rows of head_dim 64 as raw e4m3 codes (1.0) with row r's first scale 2^r, its second 0.5.
pub fn writeRawFp8Fixture(io: std.Io, dir: std.Io.Dir) !void {
    return writeRawFp8FixtureAt(io, dir, "engram/model-00002-of-00002.safetensors");
}

/// `writeRawFp8Fixture` with the table in `file`; a top-level `file` is a shard the index names.
fn writeRawFp8FixtureAt(io: std.Io, dir: std.Io.Dir, comptime file: []const u8) !void {
    const hdr = "{\"layers.1.engram.embed.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[4,64],\"data_offsets\":[0,256]}," ++
        "\"layers.1.engram.embed.scale\":{\"dtype\":\"F8_E8M0\",\"shape\":[4,2],\"data_offsets\":[256,264]}}";
    var shard: [8 + hdr.len + 264]u8 = undefined;
    std.mem.writeInt(u64, shard[0..8], hdr.len, .little);
    @memcpy(shard[8..][0..hdr.len], hdr);
    const data = shard[8 + hdr.len ..];
    @memset(data[0..256], 0x38); // e4m3 1.0
    for (0..4) |r| {
        data[256 + 2 * r] = @intCast(127 + r); // 2^r for the first 32 columns
        data[256 + 2 * r + 1] = 126; // 0.5 for the rest
    }
    const top = comptime std.mem.indexOfScalar(u8, file, '/') == null;
    if (!top) try dir.createDirPath(io, std.fs.path.dirname(file).?);
    try dir.writeFile(io, .{ .sub_path = file, .data = &shard });
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"omlx_deepseek_v41\":{\"version\":1,\"engram_tables\":{" ++
        "\"language_model.layers.1.engram.embed\":{\"weight_key\":\"layers.1.engram.embed.weight\",\"weight_file\":\"" ++ file ++ "\"," ++
        "\"scale_key\":\"layers.1.engram.embed.scale\",\"scale_file\":\"" ++ file ++ "\",\"bias_key\":null,\"bits\":null,\"group_size\":null}}}}" });
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = if (top)
        "{\"weight_map\":{\"layers.1.engram.embed.weight\":\"" ++ file ++ "\",\"layers.1.engram.embed.scale\":\"" ++ file ++ "\"}}"
    else
        "{\"weight_map\":{}}" });
}

test "dsv41 engram: oMLX's raw fp8 table inside a shard the index names bills its bytes there" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeRawFp8FixtureAt(io, td.dir, "model-00002-of-00002.safetensors");
    var buf: [512]u8 = undefined;
    var t = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], 0, 1, 4, 64);
    defer t.close();
    try testing.expectEqual(@as(u64, 4 * 64 + 4 * 2), t.shardBytes());
}

test "dsv41 engram: oMLX's lossless pack reads the release's raw fp8 table from the shard its config names" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeRawFp8Fixture(io, td.dir);
    var buf: [512]u8 = undefined;
    var t = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], 0, 1, 4, 64);
    defer t.close();
    try testing.expectEqual(@as(u64, 0), t.shardBytes());
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const rows = try t.gather(testing.allocator, &.{ 3, 0 }, s);
    defer _ = mlx.mlx_array_free(rows);
    try mlx.check(mlx.mlx_array_eval(rows));
    const v = mlx.mlx_array_data_float32(rows).?;
    try testing.expectEqual(@as(f32, 8), v[0]);
    try testing.expectEqual(@as(f32, 0.5), v[63]);
    try testing.expectEqual(@as(f32, 1), v[64]);
    try testing.expectEqual(@as(f32, 0.5), v[64 + 32]);
}

/// The DS4 layout's GGUF: an F32 tensor, then layer 1's table as I8 [66, 4] records of head_dim 64 holding
/// `writeRawFp8Fixture`'s rows (codes 1.0, row r's first scale 2^r, its second 0.5).
fn writeDs4Fixture(io: std.Io, dir: std.Io.Dir) !void {
    const a = testing.allocator;
    var b: std.ArrayList(u8) = .empty;
    defer b.deinit(a);
    try b.appendSlice(a, "GGUF" ++ std.mem.toBytes(@as(u32, 3)) ++ std.mem.toBytes(@as(u64, 2)) ++ std.mem.toBytes(@as(u64, 0)));
    const tensors = [_]struct { []const u8, []const u64, u32, u64 }{
        .{ "x", &.{8}, 0, 0 },
        .{ "blk.1." ++ ds41_gguf.engram_leaf, &.{ 66, 4 }, @intFromEnum(ds41_gguf.engram_row_type), 32 },
    };
    for (tensors) |t| {
        try b.appendSlice(a, &std.mem.toBytes(@as(u64, t[0].len)));
        try b.appendSlice(a, t[0]);
        try b.appendSlice(a, &std.mem.toBytes(@as(u32, @intCast(t[1].len))));
        for (t[1]) |d| try b.appendSlice(a, &std.mem.toBytes(d));
        try b.appendSlice(a, &std.mem.toBytes(t[2]));
        try b.appendSlice(a, &std.mem.toBytes(t[3]));
    }
    while (b.items.len % 32 != 0) try b.append(a, 0);
    try b.appendNTimes(a, 0, 32);
    for (0..4) |r| {
        try b.appendNTimes(a, 0x38, 64);
        try b.appendSlice(a, &.{ @intCast(127 + r), 126 });
    }
    try dir.writeFile(io, .{ .sub_path = "m.gguf", .data = b.items });
}

test "dsv41 engram: the DS4 layout's I8 table reads the release's fp8 records in place; another geometry is refused" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeDs4Fixture(io, td.dir);
    var buf: [512]u8 = undefined;
    const path = try std.fmt.allocPrint(testing.allocator, "{s}/m.gguf", .{buf[0..try td.dir.realPath(io, &buf)]});
    defer testing.allocator.free(path);
    var set = try gguf_root.gguf.File.open(testing.allocator, path);
    defer set.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var t = try Table.ggufTable(arena.allocator(), &set, 0, 1, 4, 64);
    defer t.close();
    try testing.expectEqual(@as(u64, 0), t.shardBytes());
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const rows = try t.gather(testing.allocator, &.{ 3, 0 }, s);
    defer _ = mlx.mlx_array_free(rows);
    try mlx.check(mlx.mlx_array_eval(rows));
    const v = mlx.mlx_array_data_float32(rows).?;
    try testing.expectEqual(@as(f32, 8), v[0]);
    try testing.expectEqual(@as(f32, 0.5), v[63]);
    try testing.expectEqual(@as(f32, 1), v[64]);
    try testing.expectEqual(@as(f32, 0.5), v[64 + 32]);
    try testing.expectError(error.EngramTableGeometry, Table.ggufTable(arena.allocator(), &set, 0, 1, 5, 64));
    try testing.expectError(error.EngramTableGeometry, Table.ggufTable(arena.allocator(), &set, 0, 1, 4, 32));
}

test "dsv41 engram: a DS4 GGUF's hash constants are the ones the plugin derives, its rows read in place (a real GGUF, env-gated)" {
    const path = std.mem.span(@import("../../env.zig").get(.MLX_SERVE_GGUF_TEST_MODEL) orelse return error.SkipZigTest);
    var set = try gguf_root.gguf.File.open(testing.allocator, path);
    defer set.deinit();
    if (set.getString("deepseek41.engram.encoding") == null) return error.SkipZigTest;
    const hp = try ds41_gguf.Hparams.read(&set);
    var cfg = releaseConfig();
    cfg.dsv41_n_engram_layers = hp.n_engram;
    cfg.dsv41_engram_max_ngram = hp.engram_ngram;
    cfg.dsv41_engram_n_heads = hp.engram_heads;
    cfg.dsv41_engram_vocab_size = hp.engram_vocab;
    cfg.dsv41_engram_compressed_vocab = hp.engram_compressed;
    for (0..hp.n_engram) |k| {
        cfg.dsv41_engram_layers[k] = @intCast(hp.engram_layers[k]);
        cfg.dsv41_engram_rows[k] = hp.engram_rows[k];
    }
    const map = try loadTokenMap(testing.allocator, path, hp.vocab, hp.engram_compressed);
    defer testing.allocator.free(map);
    const file_map = set.getArray("deepseek41.engram.token_map").?;
    try testing.expectEqual(map.len, file_map.len);
    for (map, 0..) |v, i| try testing.expectEqual(@as(i64, v), file_map.int(i));
    const h = try Hash.init(&cfg, map[hp.engram_pad]);
    const primes = set.getArray("deepseek41.engram.primes").?;
    const mults = set.getArray("deepseek41.engram.multipliers").?;
    for (0..hp.n_engram) |l| {
        for (0..h.cols()) |c| try testing.expectEqual(primes.int(l * h.cols() + c), @as(i64, @intCast(h.primes[l][c])));
        for (0..h.max_ngram) |k| try testing.expectEqual(mults.int(l * h.max_ngram + k), @as(i64, @intCast(h.mult[l][k])));
    }

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    for (0..hp.n_engram) |k| {
        var t = try Table.ggufTable(arena.allocator(), &set, k, hp.engram_layers[k], hp.engram_rows[k], hp.engram_dim);
        defer t.close();
        const rows = try t.gather(testing.allocator, &.{ 0, @intCast(hp.engram_rows[k] / 2), @intCast(hp.engram_rows[k] - 1) }, s);
        defer _ = mlx.mlx_array_free(rows);
        try mlx.check(mlx.mlx_array_eval(rows));
        var sq: f64 = 0;
        for (mlx.mlx_array_data_float32(rows).?[0 .. 3 * hp.engram_dim]) |v| {
            try testing.expect(std.math.isFinite(v));
            sq += v * v;
        }
        try testing.expect(sq > 0);
    }
}

test "dsv41 engram: rows asked of the kernel ahead read as a plain gather does; an out-of-range id is skipped there and refused by the read" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeRawFp8Fixture(io, td.dir);
    var buf: [512]u8 = undefined;
    var t = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], 0, 1, 4, 64);
    defer t.close();
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const ids = [_]u32{ 3, 1, 3, 0, 7 };
    t.advise(&ids, 0, 1);
    try testing.expectError(error.EngramRead, t.read(testing.allocator, &ids));
    const rows = try t.gather(testing.allocator, ids[0..4], s);
    defer _ = mlx.mlx_array_free(rows);
    try mlx.check(mlx.mlx_array_eval(rows));
    const v = mlx.mlx_array_data_float32(rows).?;
    for (ids[0..4], 0..) |id, i| {
        try testing.expectEqual(@as(f32, @floatFromInt(@as(u32, 1) << @intCast(id))), v[i * 64]);
        try testing.expectEqual(@as(f32, 0.5), v[i * 64 + 63]);
    }
}

test "dsv41 engram: the page cache's hold on a table's rows is counted without reading them" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const io = testing.io;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const wlen = 256;
    const rows: u64 = 1 << 18;
    // The first 64 KiB is written, so the cache holds its pages. The rest of the file is a hole nothing has read.
    var head: [64 << 10]u8 = undefined;
    @memset(&head, 0x38);
    try td.dir.writeFile(io, .{ .sub_path = "codes", .data = &head });
    const f = try td.dir.openFile(io, "codes", .{ .mode = .read_write });
    defer f.close(io);
    try testing.expectEqual(@as(c_int, 0), std.c.ftruncate(f.handle, @intCast(rows * wlen)));
    var t: Table = .{ .fd = f.handle, .rows = rows, .head_dim = wlen, .mode = .mxfp8, .bits = 8, .group_size = 32, .w_off = 0, .w_stride = wlen, .wlen = wlen, .s_off = rows * wlen, .s_stride = 1, .slen = 1 };
    const written = [_]u32{ 0, 1, 63, 64, 255 };
    const hole = [_]u32{ 1 << 17, (1 << 17) + 5000, (1 << 18) - 1 };
    // A Linux guest's view of a host directory (virtiofs) keeps no page cache the kernel reports.
    if (!builtin.os.tag.isDarwin() and t.cached(&written) == 0) return error.SkipZigTest;
    try testing.expectEqual(@as(?usize, written.len), t.cached(&written));
    try testing.expectEqual(@as(?usize, 0), t.cached(&hole));
    try testing.expectEqual(@as(?usize, written.len), t.cached(&(written ++ hole)));
    // An id past the table is not held.
    try testing.expectEqual(@as(?usize, 0), t.cached(&.{1 << 18}));
    // Records of 264 bytes: rows 15 and 62 lie across a 4 KiB and a 16 KiB page, both written. Row 248 ends in the hole.
    const records: Table = .{ .fd = f.handle, .rows = 1 << 17, .head_dim = wlen, .mode = .mxfp8, .bits = 8, .group_size = 32, .w_off = 0, .w_stride = 264, .wlen = wlen, .s_off = wlen, .s_stride = 264, .slen = 8 };
    try testing.expectEqual(@as(?usize, 2), records.cached(&.{ 15, 62, 248 }));
    // File row zero is the first owned id, even on rank 1.
    t.split = .{ .rank = 1, .size = 2 };
    t.file_rows = t.range();
    try testing.expectEqual(@as(?usize, 2), t.cached(&.{ 0, 1 << 17, (1 << 17) + 1, (1 << 18) - 1 }));
    // A table read past the cache holds none of its rows.
    t.direct = true;
    try testing.expectEqual(@as(?usize, 0), t.cached(&written));
}

test "dsv41 engram: a read split over threads lands every row where one thread puts it, and still refuses a bad id" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeRawFp8Fixture(io, td.dir);
    var buf: [512]u8 = undefined;
    var t = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], 0, 1, 4, 64);
    defer t.close();
    // A 6-row verify's 144 rows of one table.
    var ids: [144]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((i * 7 + i / 5) % 4);
    const raw = try t.read(testing.allocator, &ids);
    defer raw.deinit(testing.allocator);
    for (ids, 0..) |id, i| {
        try testing.expectEqual(@as(u8, @intCast(127 + id)), raw.s[2 * i]);
        try testing.expectEqual(@as(u8, 126), raw.s[2 * i + 1]);
        try testing.expect(std.mem.allEqual(u8, raw.w[64 * i ..][0..64], 0x38));
    }
    ids[100] = 7;
    try testing.expectError(error.EngramRead, t.read(testing.allocator, &ids));
}

test "dsv41 engram: reads of 1, 2 and 3 rows joined end to end are each read's rows in order, an affine table's biases with them" {
    const a = testing.allocator;
    const counts = [3]usize{ 1, 2, 3 };
    for ([_]QuantMode{ .mxfp8, .affine }) |mode| {
        const t: Table = .{ .fd = -1, .rows = 8, .head_dim = 32, .mode = mode, .bits = 8, .group_size = 32, .w_off = 0, .w_stride = 32, .wlen = 32, .s_off = 0, .s_stride = 2, .slen = 2 };
        var raws: [3]Table.Raw = undefined;
        var made: usize = 0;
        defer for (raws[0..made]) |r| r.deinit(a);
        for (&raws, counts, 0..) |*r, n, i| {
            r.* = try t.allocRaw(a, n);
            made += 1;
            for (r.w, 0..) |*b, j| b.* = @intCast((i * 64 + j) % 251);
            for (r.s, 0..) |*b, j| b.* = @intCast(100 + i * 8 + j);
            for (r.b, 0..) |*b, j| b.* = @intCast(200 + i * 8 + j);
        }
        const all = try t.join(a, &raws, &counts);
        defer all.deinit(a);
        try testing.expectEqual(6 * t.wlen, all.w.len);
        try testing.expectEqual(6 * t.slen, all.s.len);
        try testing.expectEqual(if (mode == .affine) 6 * t.slen else 0, all.b.len);
        var w: usize = 0;
        var sb: usize = 0;
        for (raws) |r| {
            try testing.expectEqualSlices(u8, r.w, all.w[w..][0..r.w.len]);
            try testing.expectEqualSlices(u8, r.s, all.s[sb..][0..r.s.len]);
            try testing.expectEqualSlices(u8, r.b, all.b[if (mode == .affine) sb else 0..][0..r.b.len]);
            w += r.w.len;
            sb += r.s.len;
        }
    }
}

test "dsv41 engram: a prefetch hands each span's rows as a gather of the same ids would" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeRawFp8Fixture(io, td.dir);
    var buf: [512]u8 = undefined;
    var t = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], 0, 1, 4, 64);
    defer t.close();
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    // 5 tokens, 2 layers, 2 columns: ids [(token * 2 + layer) * 2 + column]; spans of 2 leave a ragged last one.
    var ids: [5 * 2 * 2]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((i * 3 + 1) % 4);
    const tables = [_]*const Table{ &t, &t };
    // The second grid starts at token 5 and reads ids[0..8] again: a lookahead behind the first.
    var pf = try Prefetch.start(testing.allocator, &tables, &.{ .{ .at = 0, .len = 5, .ids = &ids }, .{ .at = 5, .len = 2, .ids = ids[0..8] } }, 2, 2);
    defer pf.finish();
    try testing.expect(pf.covers(5, 2) and pf.covers(0, 3) and !pf.covers(0, 6) and !pf.covers(4, 1));
    for (0..2) |layer| for (0..3) |k| {
        const lo = k * 2;
        const hi = @min(5, lo + 2);
        var mine: [4]u32 = undefined;
        for (lo..hi) |tok| @memcpy(mine[(tok - lo) * 2 ..][0..2], ids[(tok * 2 + layer) * 2 ..][0..2]);
        const want = try t.gather(testing.allocator, mine[0 .. (hi - lo) * 2], s);
        defer _ = mlx.mlx_array_free(want);
        const raw = try pf.take(0, layer, k);
        defer raw.deinit(testing.allocator);
        const got = try t.dequant(raw, (hi - lo) * 2, s);
        defer _ = mlx.mlx_array_free(got);
        try mlx.check(mlx.mlx_array_eval(want));
        try mlx.check(mlx.mlx_array_eval(got));
        const n = (hi - lo) * 2 * 64;
        try testing.expectEqualSlices(f32, mlx.mlx_array_data_float32(want).?[0..n], mlx.mlx_array_data_float32(got).?[0..n]);
    };
    // The lookahead grid is the same rows as a gather of its ids; the grid that was not asked for is freed unread.
    const ahead = try pf.take(5, 1, 0);
    defer ahead.deinit(testing.allocator);
    var mine: [4]u32 = undefined;
    for (0..2) |tok| @memcpy(mine[tok * 2 ..][0..2], ids[(tok * 2 + 1) * 2 ..][0..2]);
    const want = try t.gather(testing.allocator, &mine, s);
    defer _ = mlx.mlx_array_free(want);
    const got = try t.dequant(ahead, 4, s);
    defer _ = mlx.mlx_array_free(got);
    try mlx.check(mlx.mlx_array_eval(want));
    try mlx.check(mlx.mlx_array_eval(got));
    try testing.expectEqualSlices(f32, mlx.mlx_array_data_float32(want).?[0 .. 4 * 64], mlx.mlx_array_data_float32(got).?[0 .. 4 * 64]);
}

test "dsv41 plain engram gcd: a decode prefetch run as a GCD work item hands every span the rows its own thread hands" {
    if (comptime !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    const gpa = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeRawFp8Fixture(io, td.dir);
    var buf: [512]u8 = undefined;
    var t = try Table.open(gpa, buf[0..try td.dir.realPath(io, &buf)], 0, 1, 4, 64);
    defer t.close();
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const gcd_was = edec.ps().decode_gcd;
    defer edec.ps().decode_gcd = gcd_was;
    // A lone verify's grid: 5 tokens, 2 tables, 2 columns, spans of 2 (a ragged last one).
    var ids: [5 * 2 * 2]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((i * 3 + 1) % 4);
    const tables = [_]*const Table{ &t, &t };
    var rows: [2][2 * 3 * 4 * 64]f32 = undefined;
    for (0..2) |arm| {
        edec.ps().decode_gcd = arm == 1;
        var pf = try Prefetch.start(gpa, &tables, &.{.{ .at = 0, .len = 5, .ids = &ids }}, 2, 2);
        defer pf.finish();
        try testing.expectEqual(arm == 1, pf.gcd_end != null);
        try testing.expectEqual(arm == 0, pf.thread != null);
        for (0..2) |layer| for (0..3) |k| {
            const n = (@min(5, k * 2 + 2) - k * 2) * 2;
            const raw = try pf.take(0, layer, k);
            defer raw.deinit(gpa);
            const got = try t.dequant(raw, n, s);
            defer _ = mlx.mlx_array_free(got);
            try mlx.check(mlx.mlx_array_eval(got));
            @memset(rows[arm][(layer * 3 + k) * 4 * 64 ..][0 .. 4 * 64], 0);
            @memcpy(rows[arm][(layer * 3 + k) * 4 * 64 ..][0 .. n * 64], mlx.mlx_array_data_float32(got).?[0 .. n * 64]);
        };
    }
    try testing.expectEqualSlices(u32, @ptrCast(&rows[0]), @ptrCast(&rows[1]));
}

fn medianUs(xs: []i64) i64 {
    std.mem.sort(i64, xs, {}, std.sort.asc(i64));
    return xs[xs.len / 2];
}

test "dsv41 plain engram read ubench: a 1-row decode prefetch's start to its first table's rows, against a thread's and a GCD work item's start (DSV41_DEC_UBENCH)" {
    if (!env.on(.DSV41_DEC_UBENCH)) return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    const gpa = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeRawFp8Fixture(io, td.dir);
    var buf: [512]u8 = undefined;
    var t = try Table.open(gpa, buf[0..try td.dir.realPath(io, &buf)], 0, 1, 4, 64);
    defer t.close();
    // A decode step's grid: 1 token, 2 tables, 24 columns (the release's).
    const nc = 24;
    var ids: [2 * nc]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((i * 7 + 3) % 4);
    const tables = [_]*const Table{ &t, &t };
    const n = 200;
    var first: [n]i64 = undefined;
    var whole: [n]i64 = undefined;
    var first_gcd: [n]i64 = undefined;
    const gcd_was = edec.ps().decode_gcd;
    defer edec.ps().decode_gcd = gcd_was;
    for (0..2 * (n + 20)) |rr| {
        const rep = rr % (n + 20);
        const on = rr >= n + 20;
        edec.ps().decode_gcd = on and builtin.os.tag.isDarwin();
        const t0 = edec.nowUs();
        var pf = try Prefetch.start(gpa, &tables, &.{.{ .at = 0, .len = 1, .ids = &ids }}, nc, 64);
        const r0 = try pf.take(0, 0, 0);
        const t1 = edec.nowUs();
        r0.deinit(gpa);
        const r1 = try pf.take(0, 1, 0);
        r1.deinit(gpa);
        pf.finish();
        const t2 = edec.nowUs();
        if (rep >= 20 and on) first_gcd[rep - 20] = t1 - t0;
        if (rep >= 20 and !on) {
            first[rep - 20] = t1 - t0;
            whole[rep - 20] = t2 - t0;
        }
    }
    const Entry = struct {
        var at = std.atomic.Value(i64).init(0);
        fn run() void {
            at.store(edec.nowUs(), .release);
        }
    };
    var start: [n]i64 = undefined;
    var joined: [n]i64 = undefined;
    for (0..n + 20) |rep| {
        const t0 = edec.nowUs();
        const th = try std.Thread.spawn(.{}, Entry.run, .{});
        th.join();
        const t1 = edec.nowUs();
        if (rep >= 20) {
            start[rep - 20] = Entry.at.load(.acquire) - t0;
            joined[rep - 20] = t1 - t0;
        }
    }
    var gcd: [n]i64 = undefined;
    if (comptime builtin.os.tag.isDarwin()) {
        const Item = struct {
            var at = std.atomic.Value(i64).init(0);
            fn run(ctx: ?*anyopaque) callconv(.c) void {
                at.store(edec.nowUs(), .release);
                _ = dispatch_semaphore_signal(ctx);
            }
        };
        const sem = dispatch_semaphore_create(0);
        for (0..n + 20) |rep| {
            const t0 = edec.nowUs();
            dispatch_async_f(dispatch_get_global_queue(qos_user_initiated, 0), sem, Item.run);
            _ = dispatch_semaphore_wait(sem, std.math.maxInt(u64));
            if (rep >= 20) gcd[rep - 20] = Item.at.load(.acquire) - t0;
        }
    } else @memset(&gcd, 0);
    std.debug.print("\n[engram-read] 1-row decode prefetch, 2 tables x {d} columns, medians of {d}: start -> first table's rows {d} us on its thread, {d} us as a GCD item; start -> both taken and finished {d} us\n", .{ nc, n, medianUs(&first), medianUs(&first_gcd), medianUs(&whole) });
    std.debug.print("[engram-read] a bare thread's start {d} us, spawn -> joined {d} us; a GCD work item's start {d} us\n", .{ medianUs(&start), medianUs(&joined), medianUs(&gcd) });
}

test "dsv41 engram: a batch's prefetch reads a table's rows of every state in one call through the LRU, each state's the file's rows of its own ids" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 97;
    const wlen = 32;
    var disk: [rows * (wlen + 1)]u8 = undefined;
    for (&disk, 0..) |*b, i| b.* = @truncate(i * 19 + i / 13);
    try td.dir.writeFile(io, .{ .sub_path = "split", .data = &disk });
    const f = try td.dir.openFile(io, "split", .{});
    defer f.close(io);
    const mb = edec.ps().lru_mb;
    edec.ps().lru_mb = 1;
    defer edec.ps().lru_mb = mb;
    defer edec.forget(f.handle);
    const t: Table = .{ .fd = f.handle, .rows = rows, .head_dim = wlen, .mode = .mxfp8, .bits = 8, .group_size = 32, .w_off = 0, .w_stride = wlen, .wlen = wlen, .s_off = rows * wlen, .s_stride = 1, .slen = 1 };
    const ts = [_]*const Table{ &t, &t };
    const lens = [_]usize{ 1, 3, 1, 2, 4, 1, 1, 2, 1, 3, 1, 4, 2, 1, 1, 3 };
    // 5 states at 2 columns; 16 at the release's 24, past `GCD_ROWS` ids. Control: one id's row put in the LRU with
    // flipped codes comes back flipped at every place it is asked, so the joined read takes the LRU's rows (those the
    // draft's early reads put there) and reads them again from no file.
    for ([_][3]usize{ .{ 5, 2, 0 }, .{ 16, 24, 0 }, .{ 16, 24, 1 } }) |shape| {
        const n = shape[0];
        const nc = shape[1];
        const plant = shape[2] == 1;
        var store: [16][4 * 2 * 24]u32 = undefined;
        var specs: [16]Prefetch.Spec = undefined;
        var widest: usize = 0;
        for (0..n) |k| {
            const ids = store[k][0 .. lens[k] * ts.len * nc];
            for (ids, 0..) |*id, i| id.* = @intCast((i * 7 + k * 13 + 1) % rows);
            specs[k] = .{ .at = k, .len = lens[k], .ids = ids };
            widest = @max(widest, lens[k]);
        }
        edec.forget(f.handle);
        const planted: u32 = store[0][0];
        var flipped: [wlen]u8 = undefined;
        for (&flipped, disk[planted * wlen ..][0..wlen]) |*o, v| o.* = ~v;
        if (plant) edec.keep(f.handle, wlen, 1, 0, &.{planted}, &flipped, &.{disk[rows * wlen + planted]}, &.{});
        const held_was = edec.counts().held;
        const pf = try Prefetch.startBatch(a, &ts, specs[0..n], nc, widest);
        defer pf.finish();
        var hits: usize = 0;
        for (0..ts.len) |layer| for (0..n) |k| {
            const raw = try pf.take(k, layer, 0);
            defer raw.deinit(a);
            try testing.expectEqual(lens[k] * nc * wlen, raw.w.len);
            for (0..lens[k]) |tok| for (0..nc) |c| {
                const id: usize = store[k][(tok * ts.len + layer) * nc + c];
                const at = tok * nc + c;
                const want = if (plant and id == planted) &flipped else disk[id * wlen ..][0..wlen];
                hits += @intFromBool(plant and id == planted);
                try testing.expectEqualSlices(u8, want, raw.w[at * wlen ..][0..wlen]);
                try testing.expectEqual(disk[rows * wlen + id], raw.s[at]);
            };
        };
        pf.thread.?.join();
        pf.thread = null;
        try testing.expectEqual(@as(u32, ts.len), pf.joined.load(.acquire));
        if (plant) try testing.expect(hits > 0 and edec.counts().held - held_was >= hits);
    }
}

test "dsv41 engram: codes read past the page cache are the rows read through it" {
    if (comptime !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeRawFp8Fixture(io, td.dir);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    var plain = try Table.open(testing.allocator, dir, 0, 1, 4, 64);
    defer plain.close();
    const ids = [_]u32{ 3, 0, 2, 2, 1 };
    const through = try plain.read(testing.allocator, &ids);
    defer through.deinit(testing.allocator);
    // A table of its own: the rows the first one read sit in the LRU under that one's descriptor.
    var t = try Table.open(testing.allocator, dir, 0, 1, 4, 64);
    defer t.close();
    // Without its own descriptor the table stays on the cache whatever it is told.
    t.pastCache(true);
    try testing.expectEqual(t.fd, t.wfd());
    t.openCodes();
    try testing.expect(t.cfd >= 0 and t.cfd != t.fd);
    try testing.expectEqual(t.fd, t.wfd());
    t.pastCache(true);
    try testing.expectEqual(t.cfd, t.wfd());
    const past = try t.read(testing.allocator, &ids);
    defer past.deinit(testing.allocator);
    try testing.expectEqualSlices(u8, through.w, past.w);
    try testing.expectEqualSlices(u8, through.s, past.s);
    t.pastCache(false);
    try testing.expectEqual(t.fd, t.wfd());
    try testing.expect(cacheTight(24 << 30, 256 << 30) and !cacheTight(130 << 30, 256 << 30));
}

test "dsv41 engram: a prompt grid read whole past the cache (a streamed bank's table) hands each span the span read's rows" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeRawFp8Fixture(io, td.dir);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    var plain = try Table.open(testing.allocator, dir, 0, 1, 4, 64);
    defer plain.close();
    var direct = try Table.open(testing.allocator, dir, 0, 1, 4, 64);
    defer direct.close();
    direct.readDirect();
    try testing.expect(!plain.direct and direct.direct);
    // One layer, two columns, a grid of `grid_rows` tokens in spans of 256.
    const ids = try testing.allocator.alloc(u32, grid_rows * 2);
    defer testing.allocator.free(ids);
    for (ids, 0..) |*id, i| id.* = @intCast((i * 7 + 3) % 4);
    var pfs: [2]*Prefetch = undefined;
    for (&pfs, [_]*const Table{ &plain, &direct }) |*pf, t| pf.* = try Prefetch.start(testing.allocator, &.{t}, &.{.{ .at = 0, .len = grid_rows, .ids = ids }}, 2, 256);
    defer for (pfs) |pf| pf.finish();
    for (0..grid_rows / 256) |k| {
        const a = try pfs[0].take(0, 0, k);
        defer a.deinit(testing.allocator);
        const b = try pfs[1].take(0, 0, k);
        defer b.deinit(testing.allocator);
        try testing.expectEqualSlices(u8, a.w, b.w);
        try testing.expectEqualSlices(u8, a.s, b.s);
    }
}

test "dsv41 engram: a pack with no token map (oMLX's) gets V4.1's own tokenizer's" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    const map = try loadTokenMap(testing.allocator, dir, 129280, 99092);
    defer testing.allocator.free(map);
    // the, The, " the", " The", THE, " THE" normalize alike (engram.py's ids for the release tokenizer).
    for ([_]u32{ 1805, 671, 270, 455, 20852, 6367 }) |id| try testing.expectEqual(@as(u32, 237), map[id]);
    try testing.expectEqual(@as(u32, 2), map[2]);
    try testing.expectEqual(@as(u32, 99091), map[129279]);
    // Another tokenizer's sizes: the pack must ship its own.
    try testing.expectError(error.EngramTokenMapMissing, loadTokenMap(testing.allocator, dir, 129280, 99000));
    try testing.expectError(error.EngramTokenMapMissing, loadTokenMap(testing.allocator, dir, 151936, 99092));
}

test "dsv41 engram: an affine table bills the shard bytes it occupies, a repack table none" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeAffineFixture(io, td.dir, "");
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    var t = try Table.open(testing.allocator, dir, 0, 1, 4, 64);
    defer t.close();
    try testing.expectEqual(@as(u64, 288), t.shardBytes());

    try td.dir.createDirPath(io, "engram");
    try td.dir.writeFile(io, .{ .sub_path = "engram/engram-manifest.json", .data = "{\"layers\":[{\"layer_id\":1,\"file\":\"engram-L1.bin\",\"rows\":4,\"record_bytes\":66," ++
        "\"quant\":{\"bits\":8,\"group_size\":32,\"mode\":\"mxfp8\",\"head_dim\":64}}]}" });
    try td.dir.writeFile(io, .{ .sub_path = "engram/engram-L1.bin", .data = &@as([4 * 66]u8, @splat(0)) });
    var r = try Table.open(testing.allocator, dir, 0, 1, 4, 64);
    defer r.close();
    try testing.expectEqual(@as(u64, 0), r.shardBytes());
}

test "dsv41 engram: 11-bit LSD radix sort matches std.mem.sort across edge cases and high bits" {
    const gpa = testing.allocator;
    var empty: [0]u32 = .{};
    radixSortAsc(u32, 0, gpa, &empty);

    var one = [_]u32{42};
    radixSortAsc(u32, 0, gpa, &one);
    try testing.expectEqual(@as(u32, 42), one[0]);

    var prng = std.Random.DefaultPrng.init(0x9e3779b97f4a7c15);
    const rng = prng.random();
    const got = try gpa.alloc(u32, 4096);
    defer gpa.free(got);
    const want = try gpa.alloc(u32, 4096);
    defer gpa.free(want);
    for ([_]u32{ 0x7ff, 4095, 0x3f_ffff, 0xffff_ffff }) |mask| {
        for (got, 0..) |*v, i| v.* = if (i % 7 == 0) mask else if (i % 5 == 0) 17 else rng.int(u32) & mask;
        @memcpy(want, got);
        radixSortAsc(u32, 0, gpa, got);
        std.mem.sort(u32, want, {}, std.sort.asc(u32));
        try testing.expectEqualSlices(u32, want, got);
    }

    // Cover both sides of the radix cutover (`RADIX_MIN_LEN - 1` fallback and `RADIX_MIN_LEN` radix).
    for ([_]usize{ RADIX_MIN_LEN - 1, RADIX_MIN_LEN, 1024 }) |n| {
        const got64 = try gpa.alloc(u64, n);
        defer gpa.free(got64);
        const want64 = try gpa.alloc(u64, n);
        defer gpa.free(want64);
        for (got64, 0..) |*v, i| v.* = (@as(u64, rng.int(u32) & 0x8000_00ff) << 32) | i;
        @memcpy(want64, got64);
        radixSortAsc(u64, 32, gpa, got64);
        std.mem.sort(u64, want64, {}, std.sort.asc(u64));
        try testing.expectEqualSlices(u64, want64, got64);
    }
}

test "dsv41 engram grid reader hands over the span reader's bytes on both tables, including a cached short read" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 521;
    const wlen = 32;
    const stride = wlen + 1;
    var disk: [rows * stride]u8 = undefined;
    for (&disk, 0..) |*b, i| b.* = @truncate(i * 19 + i / 13);
    try td.dir.writeFile(io, .{ .sub_path = "split", .data = &disk });
    try td.dir.writeFile(io, .{ .sub_path = "records", .data = &disk });
    const split = try td.dir.openFile(io, "split", .{});
    defer split.close(io);
    const records = try td.dir.openFile(io, "records", .{ .mode = .read_write });
    defer records.close(io);
    const mb = edec.ps().lru_mb;
    edec.ps().lru_mb = 1;
    defer edec.ps().lru_mb = mb;
    defer edec.forget(records.handle);
    var tables = [_]Table{
        .{ .fd = split.handle, .rows = rows, .head_dim = wlen, .mode = .mxfp8, .bits = 8, .group_size = 32, .w_off = 0, .w_stride = wlen, .wlen = wlen, .s_off = rows * wlen, .s_stride = 1, .slen = 1 },
        .{ .fd = records.handle, .rows = rows, .head_dim = wlen, .mode = .mxfp8, .bits = 8, .group_size = 32, .w_off = 0, .w_stride = stride, .wlen = wlen, .s_off = wlen, .s_stride = stride, .slen = 1 },
    };
    tables[1].readDirect();
    defer edir.unregister(records.handle);
    const ts = [_]*const Table{ &tables[0], &tables[1] };
    const width = rows;
    const len = 2 * width + 5;
    var ids: [len * ts.len]u32 = undefined;
    for (0..len) |i| {
        ids[i * 2] = @intCast((3 * i + 1) % rows);
        ids[i * 2 + 1] = @intCast((rows - 1 + 7 * i) % rows);
    }
    ids[width * 2] = rows;
    const specs = [_]Prefetch.Spec{.{ .at = 17, .len = len, .ids = &ids, .first = true, .prompt_rank = 1 }};
    const trace = env.override(.MLX_SERVE_DIAG, "dsv41-engram-trace");
    defer trace.restore();
    const old = blk: {
        const off = GridForTest.set(false);
        defer off.restore();
        break :blk try Prefetch.start(a, &ts, &specs, 1, width);
    };
    defer old.finish();
    old.thread.?.join();
    old.thread = null;

    // Only the LRU can supply the last record after truncation. All other misses still come from disk.
    edec.forget(records.handle);
    const last = disk[(rows - 1) * stride ..];
    edec.keep(records.handle, wlen, 1, 0, &.{rows - 1}, last[0..wlen], last[wlen..], &.{});
    try records.setLength(io, disk.len - 1);
    const on = GridForTest.set(true);
    defer on.restore();
    const pf = try Prefetch.start(a, &ts, &specs, 1, width);
    defer pf.finish();
    for (0..ts.len) |layer| for (0..3) |k| {
        if (layer == 0 and k == 1) {
            try testing.expectError(error.EngramRead, old.take(17, layer, k));
            try testing.expectError(error.EngramRead, pf.take(17, layer, k));
            continue;
        }
        const want = try old.take(17, layer, k);
        defer want.deinit(a);
        const got = try pf.take(17, layer, k);
        defer got.deinit(a);
        try testing.expectEqualSlices(u8, want.w, got.w);
        try testing.expectEqualSlices(u8, want.s, got.s);
        try testing.expectEqualSlices(u8, want.b, got.b);
    };
    for ([_]*Prefetch{ old, pf }) |reader| {
        const stats = &reader.grids[0].stats;
        try testing.expectEqual(@as(usize, 2), stats[0].taken);
        try testing.expectEqual(@as(usize, 3), stats[1].taken);
        try testing.expectEqual(reader.waited_ms, stats[0].wait_ms + stats[1].wait_ms);
    }
    try testing.expectEqual(@as(usize, rows + 1), pf.grids[0].stats[0].distinct);
    try testing.expectEqual(@as(usize, rows), pf.grids[0].stats[1].distinct);
    try testing.expectEqual(@as(usize, 0), pf.grids[0].stats[0].hits);
    try testing.expectEqual(@as(usize, 1), pf.grids[0].stats[1].hits);
    try testing.expectEqual(@as(u64, 1), edec.size().rows);
}

test "dsv41 engram grid reader preserves affine biases and packed IQ4_NL rows" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    var data: [4 * 20]u8 = undefined;
    for (&data, 0..) |*b, i| b.* = @intCast(i);
    try td.dir.writeFile(io, .{ .sub_path = "table", .data = &data });
    const on = GridForTest.set(true);
    defer on.restore();
    const mb = edec.ps().lru_mb;
    edec.ps().lru_mb = 1;
    defer edec.ps().lru_mb = mb;
    for ([_]QuantMode{ .affine, .gguf }) |mode| {
        const file = try td.dir.openFile(io, "table", .{});
        const wlen: usize = if (mode == .affine) 16 else 18;
        const slen: usize = if (mode == .affine) 2 else 0;
        var t: Table = .{
            .fd = file.handle, .rows = 4, .head_dim = 32, .mode = mode, .bits = 4, .group_size = 32,
            .w_off = 0, .w_stride = wlen, .wlen = wlen, .s_off = 4 * wlen, .s_stride = slen, .slen = slen, .b_off = 4 * (wlen + slen),
        };
        defer t.close();
        t.readDirect();
        const ids = [_]u32{ 2, 0, 0, 1, 2, 3, 2, 3, 0, 1 };
        const pf = try Prefetch.start(a, &.{&t}, &.{.{ .at = 0, .len = 5, .ids = &ids, .prompt_rank = 0 }}, 2, 2);
        defer pf.finish();
        for (0..3) |k| {
            const got = try pf.take(0, 0, k);
            defer got.deinit(a);
            const mine = ids[k * 4 .. @min(ids.len, (k + 1) * 4)];
            try testing.expectEqual(mine.len * slen, got.s.len);
            try testing.expectEqual(mine.len * slen, got.b.len);
            for (mine, 0..) |id, j| {
                try testing.expectEqualSlices(u8, data[id * wlen ..][0..wlen], got.w[j * wlen ..][0..wlen]);
                try testing.expectEqualSlices(u8, data[t.s_off + id * slen ..][0..slen], got.s[j * slen ..][0..slen]);
                try testing.expectEqualSlices(u8, data[t.b_off + id * slen ..][0..slen], got.b[j * slen ..][0..slen]);
            }
        }
    }
}

test "dsv41 engram resident scales give both prompt tables the file reader's bytes after removing the file scales" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 71;
    const wlen = 64;
    const slen = 2;
    var tables: [2]Table = undefined;
    var opened: usize = 0;
    defer for (tables[0..opened]) |*t| t.close();
    for (&tables, [_][]const u8{ "first", "second" }, 0..) |*t, name, layer| {
        var data: [1 + rows * (wlen + slen)]u8 = undefined;
        for (&data, 0..) |*b, i| b.* = @truncate(i * 19 + layer * 43);
        try td.dir.writeFile(io, .{ .sub_path = name, .data = &data });
        const f = try td.dir.openFile(io, name, .{ .mode = .read_write });
        t.* = .{
            .fd = f.handle, .rows = rows, .head_dim = wlen, .mode = .mxfp8, .bits = 8, .group_size = 32,
            .w_off = 1, .w_stride = wlen, .wlen = wlen, .s_off = 1 + rows * wlen, .s_stride = slen, .slen = slen,
        };
        opened += 1;
    }
    const width = 64;
    const len = 2 * width + 3;
    var ids: [len * 2]u32 = undefined;
    for (0..len) |i| {
        ids[2 * i] = @intCast((3 * i + 6) % rows);
        ids[2 * i + 1] = @intCast((5 * i + 2) % rows);
    }
    ids[2 * width] = rows;
    const ts = [_]*const Table{ &tables[0], &tables[1] };
    const specs = [_]Prefetch.Spec{.{ .at = 0, .len = len, .ids = &ids, .prompt_rank = 0 }};
    const grid = GridForTest.set(true);
    defer grid.restore();
    const old = try Prefetch.start(a, &ts, &specs, 1, width);
    defer old.finish();
    old.thread.?.join();
    old.thread = null;

    for (&tables) |*t| {
        try t.keepScales();
        const f: std.Io.File = .{ .handle = t.fd, .flags = .{ .nonblocking = false } };
        try f.setLength(io, t.s_off);
        try t.keepScales();
    }
    const pf = try Prefetch.start(a, &ts, &specs, 1, width);
    defer pf.finish();
    for (0..ts.len) |layer| for (0..3) |k| {
        if (layer == 0 and k == 1) {
            try testing.expectError(error.EngramRead, old.take(0, layer, k));
            try testing.expectError(error.EngramRead, pf.take(0, layer, k));
            continue;
        }
        const want = try old.take(0, layer, k);
        defer want.deinit(a);
        const got = try pf.take(0, layer, k);
        defer got.deinit(a);
        try testing.expectEqualSlices(u8, want.w, got.w);
        try testing.expectEqualSlices(u8, want.s, got.s);
    };
}

test "dsv41 engram resident scales: a decode read takes them from RAM, one read a row, the file's bytes" {
    if (comptime !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 71;
    const wlen = 64;
    const slen = 2;
    var tables: [2]Table = undefined;
    var opened: usize = 0;
    defer for (tables[0..opened]) |*t| t.close();
    for (&tables, [_][]const u8{ "kept", "control" }) |*t, name| {
        var data: [1 + rows * (wlen + slen)]u8 = undefined;
        for (&data, 0..) |*b, i| b.* = @truncate(i * 19 + 7);
        try td.dir.writeFile(io, .{ .sub_path = name, .data = &data });
        const f = try td.dir.openFile(io, name, .{ .mode = .read_write });
        t.* = .{
            .fd = f.handle, .rows = rows, .head_dim = wlen, .mode = .mxfp8, .bits = 8, .group_size = 32,
            .w_off = 1, .w_stride = wlen, .wlen = wlen, .s_off = 1 + rows * wlen, .s_stride = slen, .slen = slen,
        };
        opened += 1;
    }
    // a verify's 6 rows of 4 ids
    var ids: [24]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((i * 29 + 3) % rows);
    const want = try tables[0].read(a, &ids);
    defer want.deinit(a);
    try tables[0].keepScales();
    try testing.expectEqual(@as(usize, 1), tables[0].rowReads());
    try testing.expectEqual(@as(usize, 2), tables[1].rowReads());
    // the files lose their scales, and the LRU the rows read above
    for (&tables) |*t| {
        const f: std.Io.File = .{ .handle = t.fd, .flags = .{ .nonblocking = false } };
        try f.setLength(io, t.s_off);
        edec.forget(t.fd);
    }
    const got = try tables[0].read(a, &ids);
    defer got.deinit(a);
    try testing.expectEqualSlices(u8, want.w, got.w);
    try testing.expectEqualSlices(u8, want.s, got.s);
    // control: without the copy in RAM the same read needs the file's scales
    try testing.expectError(error.EngramRead, tables[1].read(a, &ids));
}

test "dsv41 engram resident scales install only a complete split tensor" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try td.dir.writeFile(testing.io, .{ .sub_path = "short", .data = "01234" });
    const f = try td.dir.openFile(testing.io, "short", .{});
    var t = Table.mxfp8Records(f.handle, 4, 64, 0);
    defer t.close();
    try testing.expectEqual(0, t.scaleBytes());
    t.s_stride = t.slen;
    t.s_off = 1;
    t.w_stride = t.wlen;
    try testing.expectEqual(8, t.scaleBytes());
    try testing.expectError(error.EngramRead, t.keepScales());
    try testing.expectEqual(0, t.scales.len);
    for ([_]QuantMode{ .affine, .gguf }) |mode| {
        t.mode = mode;
        try testing.expectEqual(0, t.scaleBytes());
    }

    const GiB: u64 = 1 << 30;
    try testing.expect(scaleCopyFits(6 * GiB, 38 * GiB, 256 * GiB));
    try testing.expect(!scaleCopyFits(6 * GiB, 38 * GiB - 1, 256 * GiB));
    try testing.expect(!scaleCopyFits(6 * GiB, 0, 256 * GiB));
    try testing.expect(!scaleCopyFits(6 * GiB, 38 * GiB, 0));
}

test "dsv41 engram resident scales dequantize to the same Metal words as a gather" {
    if (comptime !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeRawFp8Fixture(testing.io, td.dir);
    var buf: [512]u8 = undefined;
    var t = try Table.open(a, buf[0..try td.dir.realPath(testing.io, &buf)], 0, 1, 4, 64);
    defer t.close();
    const ids = [_]u32{ 3, 1, 0, 3, 2 };
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const want = try t.gather(a, &ids, s);
    defer _ = mlx.mlx_array_free(want);
    try mlx.check(mlx.mlx_array_eval(want));
    edec.forget(t.fd);
    try t.keepScales();
    const grid = GridForTest.set(true);
    defer grid.restore();
    const pf = try Prefetch.start(a, &.{&t}, &.{.{ .at = 0, .len = ids.len, .ids = &ids, .prompt_rank = 0 }}, 1, ids.len);
    defer pf.finish();
    const raw = try pf.take(0, 0, 0);
    defer raw.deinit(a);
    const got = try t.dequant(raw, ids.len, s);
    defer _ = mlx.mlx_array_free(got);
    try mlx.check(mlx.mlx_array_eval(got));
    const n = ids.len * t.head_dim;
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(mlx.mlx_array_data_float32(want).?[0..n]), std.mem.sliceAsBytes(mlx.mlx_array_data_float32(got).?[0..n]));
}

test "dsv41 engram pack bench reads the same 8192 prompt tokens twice" {
    // The scales resident, as a tensor pair's load keeps them where they fit; the codes on their own descriptor.
    const dir = env.span(.DSV41_BENCH_ENGRAM) orelse return error.SkipZigTest;
    const a = testing.allocator;
    const cfg = releaseConfig();
    const hash = try Hash.init(&cfg, 2);
    var tables: [2]Table = undefined;
    var opened: usize = 0;
    defer for (tables[0..opened]) |*t| t.close();
    for (&tables, 0..) |*t, k| {
        t.* = try Table.open(a, dir, k, cfg.dsv41_engram_layers[k], cfg.dsv41_engram_rows[k], 256);
        opened += 1;
        if (t.scaleBytes() == 0) return error.ExpectedSplitMxfp8Table;
        t.openCodes();
    }
    const start = crt.monotonicMs();
    for (&tables) |*t| try t.keepScales();
    std.debug.print("resident_scale_bytes={d} scale_load_ms={d}\n", .{ tables[0].scales.len + tables[1].scales.len, crt.monotonicMs() - start });
    const len = 8192;
    const span = 256;
    var prng = std.Random.DefaultPrng.init(41);
    var tokens: [len]u32 = undefined;
    for (&tokens) |*t| t.* = prng.random().uintLessThan(u32, cfg.dsv41_engram_compressed_vocab);
    const ids = try a.alloc(u32, len * tables.len * hash.cols());
    defer a.free(ids);
    hash.rows(&.{}, &tokens, ids);
    const grid = GridForTest.set(true);
    defer grid.restore();
    for ([_][]const u8{ "first", "repeat" }) |pass| {
        const t0 = crt.monotonicMs();
        const pf = try Prefetch.start(a, &.{ &tables[0], &tables[1] }, &.{.{ .at = 0, .len = len, .ids = ids, .prompt_rank = 0 }}, hash.cols(), span);
        defer pf.finish();
        for (0..tables.len) |layer| for (0..len / span) |k| (try pf.take(0, layer, k)).deinit(a);
        std.debug.print("pass={s} grid_ms={d}\n", .{ pass, crt.monotonicMs() - t0 });
    }
}

test "dsv41 EG2 a first grid's cached tables read on one thread return the file's span bytes for every layout" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 911;
    var bytes: [17 + rows * 66]u8 = undefined;
    for (&bytes, 0..) |*b, i| b.* = @truncate(i * 19 + i / 13);
    try td.dir.writeFile(testing.io, .{ .sub_path = "table", .data = &bytes });
    const f = try td.dir.openFile(testing.io, "table", .{});
    var split = Table{ .fd = f.handle, .rows = rows, .head_dim = 64, .mode = .mxfp8, .bits = 8, .group_size = 32, .w_off = 17, .w_stride = 64, .wlen = 64, .s_off = 17 + rows * 64, .s_stride = 2, .slen = 2 };
    defer split.close();
    try split.keepScales();
    const f2 = try td.dir.openFile(testing.io, "table", .{});
    var records = Table.mxfp8Records(f2.handle, rows, 64, 17);
    defer records.close();
    const f3 = try td.dir.openFile(testing.io, "table", .{});
    var affine = Table{ .fd = f3.handle, .rows = rows, .head_dim = 64, .mode = .affine, .bits = 4, .group_size = 32, .w_off = 17, .w_stride = 32, .wlen = 32, .s_off = 17 + rows * 32, .s_stride = 4, .slen = 4, .b_off = 17 + rows * 36 };
    defer affine.close();
    const f4 = try td.dir.openFile(testing.io, "table", .{});
    var iq = Table{ .fd = f4.handle, .rows = rows, .head_dim = 64, .mode = .gguf, .bits = 4, .group_size = 32, .w_off = 17, .w_stride = 36, .wlen = 36, .s_off = 0, .s_stride = 0, .slen = 0 };
    defer iq.close();
    const layers = [_]*const Table{ &split, &records, &affine, &iq };
    // Some guest filesystems expose no page residency, even for freshly written files.
    if (!builtin.os.tag.isDarwin() and (split.cached(&.{0}) orelse 0) == 0) return error.SkipZigTest;
    const tokens = 1031;
    const span = 128;
    var ids: [tokens * layers.len]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((i * 43 + i / 7) % rows);
    ids[129 * layers.len] = rows;
    const grid = GridForTest.set(true);
    defer grid.restore();
    // The first grid's tables are read through the descriptor (no kept mapping), the next grid's by deadline.
    const pf = try Prefetch.start(a, &layers, &.{
        .{ .at = 0, .len = tokens, .ids = &ids, .prompt_rank = 1, .first = true },
        .{ .at = tokens, .len = 1, .ids = ids[0..layers.len], .prompt_rank = 1 },
    }, 1, span);
    defer pf.finish();
    for (layers, 0..) |t, l| {
        for (0..(tokens + span - 1) / span) |k| {
            if (l == 0 and k == 1) {
                try testing.expectError(error.EngramRead, pf.take(0, l, k));
                continue;
            }
            const raw = try pf.take(0, l, k);
            defer raw.deinit(a);
            const start = k * span;
            for (start..@min(tokens, start + span), 0..) |token, j| {
                const id = ids[layers.len * token + l];
                try testing.expectEqualSlices(u8, bytes[t.w_off + id * t.w_stride ..][0..t.wlen], raw.w[j * t.wlen ..][0..t.wlen]);
                try testing.expectEqualSlices(u8, bytes[t.s_off + id * t.s_stride ..][0..t.slen], raw.s[j * t.slen ..][0..t.slen]);
                if (t.mode == .affine) try testing.expectEqualSlices(u8, bytes[t.b_off + id * t.s_stride ..][0..t.slen], raw.b[j * t.slen ..][0..t.slen]);
            }
        }
        try testing.expectEqual(eg_read.Method.layer, pf.grids[0].stats[l].method);
    }
    for (0..layers.len) |l| {
        (try pf.take(tokens, l, 0)).deinit(a);
        try testing.expectEqual(eg_read.Method.off, pf.grids[1].stats[l].method);
    }
}

test "dsv41 EG3 releases the first warm spans with exact rows and reads the later tables whole" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    var bytes: [128][33]u8 = undefined;
    for (&bytes, 0..) |*row, i| @memset(row, @intCast(i));
    try td.dir.writeFile(testing.io, .{ .sub_path = "rows", .data = std.mem.asBytes(&bytes) });
    const f = try td.dir.openFile(testing.io, "rows", .{});
    var t = Table.mxfp8Records(f.handle, bytes.len, 32, 0);
    defer t.close();
    if (!builtin.os.tag.isDarwin() and (t.cached(&.{0}) orelse 0) == 0) return error.SkipZigTest;
    // Without the first table's kept mapping its lead reads through the descriptor, with it through the mapping.
    for ([_]bool{ false, true }) |mapped| {
        if (mapped) t.mapFirstCodes();
        const grid = GridForTest.set(true);
        defer grid.restore();
        const span = 8;
        var ids: [39 * 2]u32 = undefined;
        for (&ids, 0..) |*id, pos| id.* = @intCast(pos % 23);
        ids[11 * 2] = bytes.len;
        const pf = try Prefetch.start(a, &.{ &t, &t }, &.{
            .{ .at = 0, .len = 39, .ids = &ids, .prompt_rank = 1 },
            .{ .at = 39, .len = 16, .ids = ids[0..32], .prompt_rank = 1 },
        }, 1, span);
        defer pf.finish();
        for (0..2) |layer| for (0..5) |k| {
            if (layer == 0 and k == 1) {
                try testing.expectError(error.EngramRead, pf.take(0, layer, k));
                continue;
            }
            const raw = try pf.take(0, layer, k);
            defer raw.deinit(a);
            for (k * span..@min((k + 1) * span, 39), 0..) |tok, j| {
                const row = bytes[ids[2 * tok + layer]];
                try testing.expectEqualSlices(u8, row[0..32], raw.w[j * 32 ..][0..32]);
                try testing.expectEqual(row[32], raw.s[j]);
            }
        };
        pf.thread.?.join();
        pf.thread = null;
        const st = pf.grids[0].stats[0];
        try testing.expectEqual(@as(eg_read.Method, if (mapped) .mmap else .layer), st.method);
        try testing.expectEqual(@as(ReadOrder, if (mapped) .@"half-map" else .half), st.order);
        try testing.expectEqual(8, st.lead_distinct);
        try testing.expectEqual(24, st.distinct);
        try testing.expectEqual(eg_read.Method.layer, pf.grids[0].stats[1].method);
        try testing.expectEqual(eg_read.Method.off, pf.grids[1].stats[0].method);
    }
}

test "dsv41 EG warm: a first grid read through the descriptor leaves its first-table rows touched through the kept mapping" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    var bytes: [128][33]u8 = undefined;
    for (&bytes, 0..) |*row, i| @memset(row, @intCast(i));
    try td.dir.writeFile(testing.io, .{ .sub_path = "rows", .data = std.mem.asBytes(&bytes) });
    const f = try td.dir.openFile(testing.io, "rows", .{});
    var t = Table.mxfp8Records(f.handle, bytes.len, 32, 0);
    defer t.close();
    // The mapped reader takes the first table only where the kernel reports its pages cached.
    const mapped_reader = builtin.os.tag.isDarwin() or (t.cached(&.{0}) orelse 0) != 0;
    t.mapFirstCodes();
    try testing.expect(t.first_mapping != null);
    const grid = GridForTest.set(true);
    defer grid.restore();
    const span = 8;
    var ids: [39 * 2]u32 = undefined;
    for (&ids, 0..) |*id, pos| id.* = @intCast(pos % 23);
    ids[11 * 2] = bytes.len;
    // The lead, the reader it gives the first table, and the rows touched through the mapping: a lead of the whole grid
    // reads it through the descriptor (by deadline where the kernel reports no cached pages), then touches its 38 valid
    // rows; a first span's lead reads it through the mapping and touches none.
    const Case = struct { lead_spans: usize, method: eg_read.Method, warmed: usize };
    for ([_]Case{
        .{ .lead_spans = 5, .method = if (mapped_reader) .layer else .off, .warmed = 38 },
        .{ .lead_spans = 1, .method = .mmap, .warmed = 0 },
    }) |c| {
        if (c.method == .mmap and !mapped_reader) continue;
        const pf = try Prefetch.start(a, &.{ &t, &t }, &.{
            .{ .at = 0, .len = 39, .ids = &ids, .prompt_rank = 1, .lead_spans = c.lead_spans },
            .{ .at = 39, .len = 16, .ids = ids[0..32], .prompt_rank = 1 },
        }, 1, span);
        defer pf.finish();
        // The rows handed over are the file's whichever way they were read.
        for (0..2) |layer| for (0..5) |k| {
            if (layer == 0 and k == 1) {
                try testing.expectError(error.EngramRead, pf.take(0, layer, k));
                continue;
            }
            const raw = try pf.take(0, layer, k);
            defer raw.deinit(a);
            for (k * span..@min((k + 1) * span, 39), 0..) |tok, j| {
                const row = bytes[ids[2 * tok + layer]];
                try testing.expectEqualSlices(u8, row[0..32], raw.w[j * 32 ..][0..32]);
                try testing.expectEqual(row[32], raw.s[j]);
            }
        };
        pf.thread.?.join();
        pf.thread = null;
        try testing.expectEqual(c.method, pf.grids[0].stats[0].method);
        try testing.expectEqual(c.warmed, pf.grids[0].stats[0].warmed);
        // Only the first grid's first table: a later chunk never reads through the mapping.
        try testing.expectEqual(@as(usize, 0), pf.grids[0].stats[1].warmed);
        try testing.expectEqual(@as(usize, 0), pf.grids[1].stats[0].warmed);
    }
}

test "dsv41 EG2 a cold first table keeps the admission reader" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const f = try td.dir.createFile(testing.io, "cold", .{ .read = true });
    const rows = 1 << 18;
    try f.setLength(testing.io, rows * 32);
    var t: Table = .{ .fd = f.handle, .rows = rows, .head_dim = 32, .mode = .gguf, .bits = 4, .group_size = 32, .w_off = 0, .w_stride = 32, .wlen = 32, .s_off = 0, .s_stride = 0, .slen = 0 };
    defer t.close();
    t.mapFirstCodes();
    var ids: [64]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i * (rows / ids.len));
    const grid = GridForTest.set(true);
    defer grid.restore();
    const pf = try Prefetch.start(a, &.{&t}, &.{.{ .at = 0, .len = ids.len, .ids = &ids, .first = true, .prompt_rank = 0 }}, 1, 16);
    defer pf.finish();
    const zero: [16 * 32]u8 = @splat(0);
    for (0..4) |k| {
        const raw = try pf.take(0, 0, k);
        defer raw.deinit(a);
        try testing.expectEqualSlices(u8, &zero, raw.w);
    }
    try testing.expectEqual(eg_read.Method.off, pf.grids[0].stats[0].method);
    try testing.expectEqual(ReadOrder.off, pf.grids[0].stats[0].order);
}

test "dsv41 Engram split owns floor boundaries, including uneven and empty ranges" {
    for ([_]u64{ 3, 17, 384004848 }) |rows| for ([_]u32{ 2, 4, 8 }) |size| {
        var t: Table = undefined;
        t.rows = rows;
        t.split = null;
        try testing.expectEqual([2]u64{ 0, rows }, t.range());
        var lo: u64 = 0;
        for (0..size) |rank| {
            t.split = .{ .rank = @intCast(rank), .size = size };
            const hi = rows * (rank + 1) / size;
            try testing.expectEqual([2]u64{ lo, hi }, t.range());
            try testing.expect(!t.owns(hi));
            if (hi > lo) try testing.expect(t.owns(lo) and t.owns(hi - 1));
            lo = hi;
        }
    };
}

test "dsv41 Engram split exchanges only peer rows for two prompt halves and joins a decode batch" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    var disk: [9 * 36]u8 = undefined;
    for (&disk, 0..) |*b, i| b.* = @truncate(i * 19 + 7);
    try td.dir.writeFile(testing.io, .{ .sub_path = "rows", .data = &disk });
    const file = try td.dir.openFile(testing.io, "rows", .{});
    var full: Table = .{ .fd = file.handle, .rows = 9, .head_dim = 32, .mode = .affine, .bits = 8, .group_size = 32, .w_off = 0, .w_stride = 32, .wlen = 32, .s_off = 288, .s_stride = 2, .slen = 2, .b_off = 306 };
    defer full.close();
    const ids = [_]u32{ 0, 4, 3, 5, 2, 8, 2, 8, 1, 4, 3, 5, 2, 7 };
    for ([_]bool{ true, false }) |prompt| {
        var tables = [_]Table{ full, full };
        var readers: [2]*Prefetch = undefined;
        var made: usize = 0;
        defer for (readers[0..made]) |pf| pf.finish();
        var packets: [2][]const u8 = undefined;
        for (&tables, 0..) |*t, rank| {
            t.split = .{ .rank = @intCast(rank), .size = 2 };
            const runs: Positions = if (rank == 0) .{ .{ 0, 2 }, .{ 4, 6 } } else .{ .{ 2, 4 }, .{ 6, 7 } };
            readers[rank] = if (prompt)
                try Prefetch.start(a, &.{t}, &.{.{ .at = 0, .len = if (rank == 0) 4 else 3, .ids = &ids, .prompt_rank = @intCast(rank), .runs = runs }}, 2, 2)
            else
                try Prefetch.startBatch(a, &.{t}, &.{ .{ .at = 0, .len = 2, .ids = ids[0..4] }, .{ .at = 1, .len = 1, .ids = ids[4..6] } }, 2, 2);
            made += 1;
            packets[rank] = try readers[rank].packet(0, 0);
        }
        try testing.expectEqual(packets[0].len, packets[1].len);
        // Only row 2 goes right, 4 and 5 go left. Decode needs all three distinct rows of each rank.
        const sent: usize = if (prompt) 2 else 3;
        try testing.expectEqual(4 + 36 * sent, packets[0].len);
        const wire = try std.mem.concat(a, u8, &packets);
        defer a.free(wire);
        for (readers, 0..) |pf, rank| {
            try pf.receive(0, 0, wire, null);
            const want: []const u32 = if (!prompt) ids[0..6] else if (rank == 0) &.{ 0, 4, 3, 5, 1, 4, 3, 5 } else &.{ 2, 8, 2, 8, 2, 7 };
            const width = 4;
            for (0..2) |k| {
                const actual = try pf.take(if (prompt) 0 else k, 0, if (prompt) k else 0);
                defer actual.deinit(a);
                const expected = try full.read(a, want[k * width .. @min(want.len, (k + 1) * width)]);
                defer expected.deinit(a);
                try testing.expectEqualSlices(u8, expected.w, actual.w);
                try testing.expectEqualSlices(u8, expected.s, actual.s);
                try testing.expectEqualSlices(u8, expected.b, actual.b);
            }
        }
    }
}

test "dsv41 Engram split keeps just the local scale interval and refuses foreign reads" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeRawFp8Fixture(testing.io, td.dir);
    var path: [512]u8 = undefined;
    const dir = path[0..try td.dir.realPath(testing.io, &path)];
    var t = try Table.open(testing.allocator, dir, 0, 1, 4, 64);
    defer t.close();
    try testing.expectEqual(@as(usize, 8), t.scaleBytes());
    t.split = .{ .rank = 1, .size = 2 };
    try t.keepScales();
    try testing.expectEqualSlices(u8, &.{ 129, 126, 130, 126 }, t.scales);
    const raw = try t.readDecode(testing.allocator, &.{ 3, 2 }, null);
    defer raw.deinit(testing.allocator);
    try testing.expectEqualSlices(u8, &.{ 130, 126, 129, 126 }, raw.s);
    try testing.expectError(error.EngramRead, t.read(testing.allocator, &.{1}));
}

test "dsv41 Engram split replicated rows gather once per grid and report a short read to every rank" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    var disk: [10][33]u8 = undefined;
    for (&disk, 0..) |*row, id| @memset(row, @intCast(id));
    try td.dir.writeFile(testing.io, .{ .sub_path = "rows", .data = std.mem.asBytes(&disk) });
    const file = try td.dir.openFile(testing.io, "rows", .{});
    var t = Table.mxfp8Records(file.handle, 11, 32, 0);
    defer t.close();
    const ids = [_]u32{ 0, 1, 2, 4, 5, 6, 7, 8, 9, 0, 4, 9 };
    const cur: Prefetch.Spec = .{ .at = 1, .len = 3, .ids = &ids, .prompt_rank = 0 };
    const next: Prefetch.Spec = .{ .at = 4, .len = 1, .ids = &.{ 0, 5, 7, 10 } };
    var tables: [4]Table = @splat(t);
    var readers: [4]*Prefetch = undefined;
    var made: usize = 0;
    defer for (readers[0..made]) |pf| pf.finish();
    for (&tables, &readers, 0..) |*table, *reader, rank| {
        table.split = .{ .rank = @intCast(rank), .size = 4 };
        reader.* = try Prefetch.start(a, &.{table}, &.{ cur, next }, 4, 2);
        made += 1;
        try testing.expect(reader.*.matchesSpec(cur, 2));
        try testing.expect(!reader.*.matchesSpec(.{ .at = 1, .len = 2, .ids = ids[0..8] }, 2));
    }
    for ([_]usize{ 1, 4 }) |at| {
        var packets: [4][]const u8 = undefined;
        for (readers, &packets) |pf, *packet| packet.* = try pf.packet(at, 0);
        const wire = try std.mem.concat(a, u8, &packets);
        defer a.free(wire);
        for (readers) |pf| {
            if (at == 4) {
                try testing.expectError(error.EngramRead, pf.receive(at, 0, wire, null));
                continue;
            }
            try pf.receive(at, 0, wire, null);
            try testing.expect(!pf.matchesSpec(cur, 2));
            for (0..2) |k| {
                const raw = try pf.take(at, 0, k);
                defer raw.deinit(a);
                for (raw.s, k * 8..) |s, i| try testing.expectEqual(ids[i], s);
            }
        }
    }
}

test "dsv41 Engram cut reads global ids through the prompt, mapping, decode and scale paths only for its part" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    const cutter = @import("../../sdk/weights/dist_cut.zig");
    for ([_]bool{ false, true }) |affine| for ([_]u32{ 0, 1 }) |rank| {
        var td = testing.tmpDir(.{ .iterate = true });
        defer td.cleanup();
        if (affine) try writeAffineFixture(io, td.dir, "language_model.") else try writeRawFp8Fixture(io, td.dir);
        var path: [512]u8 = undefined;
        const dir = path[0..try td.dir.realPath(io, &path)];
        var full = try Table.open(a, dir, 0, 1, 4, 64);
        defer full.close();
        const file = if (affine) "model-00001.safetensors" else "engram/model-00002-of-00002.safetensors";
        const f = try td.dir.openFile(io, file, .{ .mode = .read_write });
        defer f.close(io);
        var bytes: [288]u8 = undefined;
        for (&bytes, 0..) |*b, i| b.* = @truncate(i * 19 + 7);
        try f.writePositionalAll(io, bytes[0..if (affine) @as(usize, 288) else 264], full.w_off);
        const whole = (try f.stat(io)).size;
        try cutter.cutTestEngram(td.dir, rank);
        try testing.expectEqual(whole, cutter.wholeFileBytes(io, td.dir, file));
        try testing.expectError(error.EngramCutRequiresSplit, Table.open(a, dir, 0, 1, 4, 64));
        try testing.expectError(error.EngramCutPartMismatch, Table.openFor(a, dir, 0, 1, 4, 64, .{ .rank = 1 - rank, .size = 2 }));
        try testing.expectError(error.EngramCutPartMismatch, Table.openFor(a, dir, 0, 1, 4, 64, .{ .rank = rank, .size = 4 }));
        const tp: Shard = .{ .rank = rank, .size = 2 };
        try testing.expectError(error.EngramTableSize, Table.openFor(a, dir, 0, 1, 5, 64, tp));
        var t = try Table.openFor(a, dir, 0, 1, 4, 64, tp);
        defer t.close();
        const bill = try Table.bill(a, dir, 0, 1, 4, 64);
        try testing.expectEqual(full.shardBytes(), bill.shard);
        try testing.expectEqual(full.scaleBytes(), bill.scales);
        try testing.expectEqual(full.shardBytes(), t.shardBytes());
        try testing.expectEqual(full.scaleBytes() / 2, t.scaleBytes());
        const ids = [_]u32{ 2 * rank, 2 * rank + 1 };
        const foreign = [_]u32{2 * (1 - rank)};
        const want = try full.read(a, &ids);
        defer want.deinit(a);
        t.advise(&ids, 0, 1);
        t.openCodes();
        t.pastCache(true);
        const direct = try t.read(a, &ids);
        defer direct.deinit(a);
        try expectRaw(want, direct);
        t.pastCache(false);
        t.mapFirstCodes();
        try testing.expect(t.first_mapping != null);
        for ([_]bool{ false, true }) |resident| {
            if (resident) try t.keepScales();
            if (resident and !affine) try testing.expectEqualSlices(u8, want.s, t.scales);
            edec.forget(t.fd);
            var ok: [2]bool = undefined;
            var hits: usize = 0;
            const prompt = try t.readSorted(a, &ids, 1, .{ .ok = &ok, .hits = &hits, .mapping = t.first_mapping });
            defer prompt.deinit(a);
            try testing.expect(ok[0] and ok[1] and hits == 0);
            try expectRaw(want, prompt);
            const sorted = try t.readSorted(a, &ids, 1, null);
            defer sorted.deinit(a);
            try expectRaw(want, sorted);
            const decode = try t.readDecode(a, &ids, null);
            defer decode.deinit(a);
            try expectRaw(want, decode);
            try testing.expectError(error.EngramRead, t.read(a, &foreign));
            try testing.expectError(error.EngramRead, t.readDecode(a, &foreign, null));
            try testing.expectError(error.EngramRead, t.readSorted(a, &foreign, 1, null));
            try testing.expectEqual(0, t.readEarly(0, &foreign));
        }
    };
}

fn expectRaw(want: Table.Raw, got: Table.Raw) !void {
    try testing.expectEqualSlices(u8, want.w, got.w);
    try testing.expectEqualSlices(u8, want.s, got.s);
    try testing.expectEqualSlices(u8, want.b, got.b);
}

/// Open descriptors retain each rank's file after the temporary directory closes.
pub fn cutPairForTest() ![2]Table {
    var cuts: [2]Table = undefined;
    var opened: usize = 0;
    errdefer for (cuts[0..opened]) |*t| t.close();
    for (&cuts, 0..) |*t, rank| {
        var td = testing.tmpDir(.{ .iterate = true });
        defer td.cleanup();
        try writeRawFp8Fixture(testing.io, td.dir);
        try @import("../../sdk/weights/dist_cut.zig").cutTestEngram(td.dir, @intCast(rank));
        var path: [512]u8 = undefined;
        const dir = path[0..try td.dir.realPath(testing.io, &path)];
        t.* = try Table.openFor(testing.allocator, dir, 0, 1, 4, 64, .{ .rank = @intCast(rank), .size = 2 });
        opened += 1;
    }
    return cuts;
}

test "dsv41 Engram cut mixed and fully cut pairs exchange the whole pair's exact prompt and decode bytes" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const diag = env.override(.MLX_SERVE_DIAG, env.dsv41_pair_diag);
    defer diag.restore();
    const grid = GridForTest.set(true);
    defer grid.restore();
    const gcd = edec.ps().decode_gcd;
    defer edec.ps().decode_gcd = gcd;
    edec.ps().decode_gcd = env.on(.DSV41_ENGRAM_GCD) and builtin.os.tag.isDarwin();
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeRawFp8Fixture(testing.io, td.dir);
    var path: [512]u8 = undefined;
    var whole = try Table.open(a, path[0..try td.dir.realPath(testing.io, &path)], 0, 1, 4, 64);
    defer whole.close();
    var cuts = try cutPairForTest();
    defer for (&cuts) |*t| t.close();
    const ids = [_]u32{ 0, 3, 1, 2, 1, 3, 0, 2 };
    for ([_]u2{ 0, 2, 1, 3 }) |mask| for ([_]bool{ true, false }) |prompt| {
        var tables = [_]Table{ if (mask & 1 != 0) cuts[0] else whole, if (mask & 2 != 0) cuts[1] else whole };
        var readers: [2]*Prefetch = undefined;
        var made: usize = 0;
        defer for (readers[0..made]) |pf| pf.finish();
        var packets: [2][]const u8 = undefined;
        for (&tables, 0..) |*t, rank| {
            t.split = .{ .rank = @intCast(rank), .size = 2 };
            const spec: Prefetch.Spec = if (prompt)
                .{ .at = 0, .len = 2, .ids = &ids, .prompt_rank = @intCast(rank), .runs = .{ .{ 2 * rank, 2 * rank + 2 }, .{ 0, 0 } } }
            else
                .{ .at = 0, .len = 4, .ids = &ids };
            readers[rank] = try Prefetch.start(a, &.{t}, &.{spec}, 2, 4);
            made += 1;
            packets[rank] = try readers[rank].packet(0, 0);
        }
        const wire = try std.mem.concat(a, u8, &packets);
        defer a.free(wire);
        for (readers, 0..) |pf, rank| {
            try pf.receive(0, 0, wire, null);
            const got = try pf.take(0, 0, 0);
            defer got.deinit(a);
            const want = try whole.read(a, if (prompt) ids[rank * 4 ..][0..4] else &ids);
            defer want.deinit(a);
            try expectRaw(want, got);
        }
    };
}

test "dsv41 Engram cut accepts an empty owned interval without reading row zero" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = testing.allocator;
    var td = testing.tmpDir(.{ .iterate = true });
    defer td.cleanup();
    try writeRawFp8Fixture(testing.io, td.dir);
    var path: [512]u8 = undefined;
    const dir = path[0..try td.dir.realPath(testing.io, &path)];
    try @import("../../sdk/weights/dist_cut.zig").run(testing.io, a, &.{ dir, "--rank", "0", "--size", "8", "--engram" });
    var t = try Table.openFor(a, dir, 0, 1, 4, 64, .{ .rank = 0, .size = 8 });
    defer t.close();
    try testing.expectEqual([2]u64{ 0, 0 }, t.range());
    try testing.expectEqual(0, t.scaleBytes());
    try testing.expectError(error.EngramRead, t.read(a, &.{0}));
}

test "dsv41 Engram cut refuses a wrong physical shape or a partly listed table" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    var td = testing.tmpDir(.{ .iterate = true });
    defer td.cleanup();
    try writeRawFp8Fixture(io, td.dir);
    try @import("../../sdk/weights/dist_cut.zig").cutTestEngram(td.dir, 1);
    var path: [512]u8 = undefined;
    const dir = path[0..try td.dir.realPath(io, &path)];
    const file = "engram/model-00002-of-00002.safetensors";
    const bytes = try td.dir.readFileAlloc(io, file, a, .limited(4096));
    defer a.free(bytes);
    const tp: Shard = .{ .rank = 1, .size = 2 };
    const n = std.mem.indexOf(u8, bytes, "[2,64]").? + 1;
    bytes[n] = '4';
    try td.dir.writeFile(io, .{ .sub_path = file, .data = bytes });
    try testing.expectError(error.EngramTableSize, Table.openFor(a, dir, 0, 1, 4, 64, tp));
    bytes[n] = '2';
    bytes[std.mem.indexOf(u8, bytes, ",layers.1.engram.embed.scale").? + 1] = 'L';
    try td.dir.writeFile(io, .{ .sub_path = file, .data = bytes });
    try testing.expectError(error.InvalidEngramCut, Table.openFor(a, dir, 0, 1, 4, 64, tp));
}
