//! The index scorer's integer route, MLX-free: which query heads and keys it takes, their int8 codes, and the proof
//! that its dot is the f32 word today's scorer makes. Std only, tested by `zig build test`.
//!
//! Index queries and keys are FP4 values (`ropeQat(.fp4_ue8m0)`): every 32 channels are m x 2^e, m one of 0, 0.5, 1,
//! 1.5, 2, 3, 4, 6. So a 128-channel vector is often a vector of small integers times one power of two. `encode`
//! finds that power (the unit) and takes the vector when every channel is at most 127 units: then
//! `q . k = (sum of int8 products) x 2^(eq + ek)`.
//!
//! Why the f32 word is the same. Every product and every partial sum of a taken pair is a whole number of
//! 2^(eq + ek), and no sum of them passes 128 x 127 x 127 < 2^21 units. f32 holds every such number, so adding the
//! products in f32 never rounds, in any order, fused or not. The integer sum, converted and scaled by powers of two,
//! is that same number.
//!
//! The sign of a zero. An exact zero from products that cancel is +0 in f32 and +0 here. A dot whose 128 products
//! are all zero can be -0 in f32, depending on where the sum starts. A taken vector has more than half its channels
//! nonzero, so two taken vectors share a nonzero channel and that case cannot reach the integer route.

const std = @import("std");

pub const channels = 128;
pub const heads = 32;
const block = 32;

/// The exponent byte of a vector the integer route leaves to today's scorer.
pub const refused: i8 = -128;
/// A taken vector's unit is 2^e with e within this of 0, so a scaled dot is far from f32's range ends.
pub const exp_max = 48;
/// A taken vector has more nonzero channels than this (half).
pub const min_nonzero = channels / 2;
/// A taken value is under 2^(unit + 7): at most 127 units.
pub const span_max = 6;

pub const Why = enum(u8) { taken, not_finite, sparse, range, exponent };

pub const Code = struct {
    /// The unit's exponent, or `refused`.
    e: i8,
    c: [channels]i8,
    why: Why,
    nonzero: u8,

    pub fn taken(self: *const Code) bool {
        return self.e != refused;
    }
};

/// A vector's int8 codes and unit, as `kernels/idx_i8_code.metal` writes them.
pub fn encode(v: *const [channels]f32) Code {
    var out: Code = .{ .e = refused, .c = @splat(0), .why = .taken, .nonzero = 0 };
    var unit: i32 = 1000;
    var top: i32 = -1000;
    var bad = false;
    for (v) |x| {
        const mag = @as(u32, @bitCast(x)) & 0x7fff_ffff;
        if (mag == 0) continue;
        const ex: i32 = @intCast(mag >> 23);
        out.nonzero += 1;
        // Subnormals, infinities and NaNs.
        if (ex == 0 or ex == 255) bad = true;
        unit = @min(unit, ex - 150 + @as(i32, @ctz(mag | 0x80_0000)));
        top = @max(top, ex - 127);
    }
    out.why = if (bad) .not_finite else if (out.nonzero <= min_nonzero) .sparse else if (top - unit > span_max) .range else if (unit < -exp_max or unit > exp_max) .exponent else .taken;
    if (out.why != .taken) return out;
    out.e = @intCast(unit);
    const s = pow2(-unit);
    for (&out.c, v) |*c, x| c.* = @intFromFloat(x * s);
    return out;
}

/// 2^e as f32, e in the normal range.
pub fn pow2(e: i32) f32 {
    return @bitCast(@as(u32, @intCast(e + 127)) << 23);
}

/// `dsv41-idx-split7`: a query vector one binade past `span_max` (every code at most 254 in magnitude, unit at most
/// `split_unit_max`) is split: its codes c are c - (c >> 1) and c >> 1, both int8, and its exponent byte is the unit
/// plus `split_bias`, which lands in [`split_first`, 127], apart from the taken units and `refused`.
pub const split_bias = 97;
pub const split_unit_max = 30;
pub const split_first = exp_max + 1;

/// A split vector's two int8 parts and its exponent byte, as kernels/idx_i8_code.metal writes them under IDX_SPLIT7;
/// null where the vector is taken whole or refused.
pub const Split = struct { hi: [channels]i8, lo: [channels]i8, byte: i8, unit: i32 };

pub fn encodeSplit(v: *const [channels]f32) ?Split {
    const whole = encode(v);
    if (whole.taken() or whole.why != .range) return null;
    var unit: i32 = 1000;
    var top: i32 = -1000;
    for (v) |x| {
        const mag = @as(u32, @bitCast(x)) & 0x7fff_ffff;
        if (mag == 0) continue;
        const ex: i32 = @intCast(mag >> 23);
        unit = @min(unit, ex - 150 + @as(i32, @ctz(mag | 0x80_0000)));
        top = @max(top, ex - 127);
    }
    if (top - unit != span_max + 1 or unit < -exp_max or unit > split_unit_max) return null;
    var out: Split = .{ .hi = undefined, .lo = undefined, .byte = @intCast(unit + split_bias), .unit = unit };
    const s = pow2(-unit);
    for (v, &out.hi, &out.lo) |x, *h, *l| {
        const c: i32 = @intFromFloat(x * s);
        if (@abs(c) > 254) return null;
        h.* = @intCast(c - (c >> 1));
        l.* = @intCast(c >> 1);
    }
    return out;
}

/// Every folded weight lies on the 2^-63 lattice. Even after a key's ±48 shift, every nonzero
/// partial sum is normal and its magnitude is bounded by 32 heads times 2^21 times 2^41 times 2^48.
pub const unit_weight_exp = 40;

fn unitWeightOk(weight: f32, eq: i32) bool {
    const mag = @as(u32, @bitCast(weight)) & 0x7fff_ffff;
    const exponent = @as(i32, @intCast(mag >> 23)) - 127 + eq;
    return mag == 0 or (exponent >= -unit_weight_exp and exponent <= unit_weight_exp);
}

/// The integer route's sum of products.
pub fn dotInt(q: *const Code, k: *const Code) i32 {
    var s: i32 = 0;
    for (q.c, k.c) |a, b| s += @as(i32, a) * @as(i32, b);
    return s;
}

/// The integer route's f32 dot, as `kernels/idx_nax_wide_i8.metal` makes it: the sum converted, then two exact scales.
pub fn dotCoded(q: *const Code, k: *const Code) f32 {
    return @as(f32, @floatFromInt(dotInt(q, k))) * pow2(q.e) * pow2(k.e);
}

/// Whether a prompt chunk's launches should take the int8 scorer, from the counts of the chunk before it: the coded
/// share of its cells, coded query rows times coded key tiles, is at least three fifths. A refused row or tile costs
/// more on the int8 scorer's bf16 arm than on the wide scorer, so under about half coded the wide scorer is the faster.
pub fn worth(rows: u64, rows_coded: u64, tiles: u64, tiles_coded: u64) bool {
    if (rows == 0 or tiles == 0) return false;
    return 5 * @as(u128, rows_coded) * tiles_coded >= 3 * @as(u128, rows) * tiles;
}

// ── The scorer's row order, as kernels/idx_nax_wide_i8.metal makes it ──────────────────────────────────────

/// Rows a threadgroup takes, and the threadgroups and rows of an order block.
pub const tg_rows = 24;
pub const block_tgs = 6;
pub const block_rows = block_tgs * tg_rows;

/// Whether any of a row's 32 exponent bytes is `refused`, by the kernel's word arithmetic on eight little-endian
/// words: a byte is 0x80 where the word with that bit flipped has a zero byte.
pub fn rowRefused(exps: *const [32]i8) bool {
    var any: u32 = 0;
    for (0..8) |w| {
        const x = std.mem.readInt(u32, @ptrCast(exps[4 * w ..][0..4]), .little) ^ 0x80808080;
        any |= (x -% 0x01010101) & ~x & 0x80808080;
    }
    return any != 0;
}

/// A block's order: `order[slot]` is the row (within the block) that takes the slot. Lane i of simdgroup g looks at
/// row 32 g + i; a row's slot is its count among the rows of its kind before it, the refused rows first.
pub fn blockOrder(coded: []const bool, order: []u8) void {
    var sums: [8][2]u32 = @splat(.{ 0, 0 });
    for (coded, 0..) |c, row| sums[row / 32][@intFromBool(c)] += 1;
    var refused_all: u32 = 0;
    for (sums) |g| refused_all += g[0];
    for (coded, 0..) |c, row| {
        // The exclusive prefix sum over the lanes before this one, and the simdgroups before this one.
        var at: u32 = if (c) refused_all else 0;
        for (sums[0 .. row / 32]) |g| at += g[@intFromBool(c)];
        for (coded[row - row % 32 .. row]) |before| at += @intFromBool(before == c);
        order[at] = @intCast(row);
    }
}

// ── Vectors for the kernels' contract (idx_int8_contract.zig) ──────────────────────────────────────────────

/// A vector the coder takes: every channel a nonzero whole number of 2^`e`, at most 100 of them. With `refuse` one
/// channel is 1000 units, past what a code holds. Every value is exact in bf16.
pub fn drawVector(rnd: std.Random, v: []f64, e: i32, refuse: bool) void {
    const unit = std.math.ldexp(@as(f64, 1), e);
    for (v) |*x| {
        const n: f64 = @floatFromInt(rnd.intRangeAtMost(i32, 1, 100));
        x.* = (if (rnd.boolean()) n else -n) * unit;
    }
    if (refuse) v[rnd.uintLessThan(usize, v.len)] = 1000 * unit;
}

// ── FP4 values, as kernels/rope_tail.metal (QK == 2) and kernels/fp8_header.metal make them ────────────────

/// The least power of two at or above `a`.
pub fn pow2ceil(a: f32) f32 {
    const ab: u32 = @bitCast(a);
    return @bitCast((((ab >> 23) & 0xff) + @intFromBool(ab & 0x7f_ffff != 0)) << 23);
}

/// The nearest FP4 mantissa (ties to the even code), signed as `v`; a small negative gives -0.
pub fn e2m1(v: f32) f32 {
    const m = @abs(v);
    const k: usize = @as(usize, @intFromBool(m > 0.25)) + @intFromBool(m > 1.25) + @intFromBool(m > 2.5) + @intFromBool(m > 5.0) + @intFromBool(m >= 0.75) + @intFromBool(m >= 1.75) + @intFromBool(m >= 3.5);
    const lut = [8]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };
    const sign: f32 = if (v > 0) 1.0 else if (v < 0) -1.0 else v;
    return sign * lut[k];
}

/// A value rounded to bf16 (nearest, ties to even), widened back.
pub fn bf16(x: f32) f32 {
    const b: u32 = @bitCast(x);
    return @bitCast((b +% 0x7fff +% ((b >> 16) & 1)) & 0xffff_0000);
}

/// The fp4 / 32 / ue8m0 round trip of a vector, in place.
pub fn fp4(v: *[channels]f32) void {
    var b: usize = 0;
    while (b < channels) : (b += block) {
        var amax: f32 = 0;
        for (v[b..][0..block]) |x| amax = @max(amax, @abs(x));
        const sixth: f32 = 1.0 / 6.0;
        const scale = pow2ceil(@max(amax, 6.0 * std.math.floatMin(f32)) * sixth);
        for (v[b..][0..block]) |*x| x.* = bf16(e2m1(std.math.clamp(x.* / scale, -6.0, 6.0)) * scale);
    }
}

/// Each block's scale exponent as the round trip leaves it readable: the least power of two at or above a sixth of the
/// block's largest value. Null for a block of zeros.
pub fn blockExps(v: *const [channels]f32) [channels / block]?i32 {
    var out: [channels / block]?i32 = undefined;
    for (&out, 0..) |*e, b| {
        var amax: f32 = 0;
        for (v[b * block ..][0..block]) |x| amax = @max(amax, @abs(x));
        e.* = if (amax == 0 or !std.math.isNormal(amax)) null else @as(i32, @intCast((@as(u32, @bitCast(pow2ceil(amax / 6.0))) >> 23) & 0xff)) - 127;
    }
    return out;
}

/// Binades between a vector's largest and smallest block scale (blocks of zeros aside).
pub fn blockSpread(v: *const [channels]f32) u8 {
    var lo: i32 = std.math.maxInt(i32);
    var hi: i32 = std.math.minInt(i32);
    for (blockExps(v)) |e| if (e) |x| {
        lo = @min(lo, x);
        hi = @max(hi, x);
    };
    return if (hi < lo) 0 else @intCast(@min(255, hi - lo));
}

// ── today's arithmetic, on the host ──────────────────────────────────────────────────────────────

pub const Order = enum {
    /// `kernels/idx_score.metal`: channels in order from +0, a multiply then an add.
    scalar,
    /// The same with each step fused.
    scalar_fused,
    /// Channels from the last to the first.
    reversed,
    /// Each 32-channel block summed alone, then the four sums.
    blocks,
    /// Pairs, then pairs of pairs.
    pairwise,
    /// The sum starts at the first product, not at +0 (the one order that can give -0).
    first_product,
};

/// `q . k` in f32, the products added in `order`.
pub fn dotF32(q: *const [channels]f32, k: *const [channels]f32, order: Order) f32 {
    switch (order) {
        .scalar => {
            var s: f32 = 0;
            for (q, k) |a, b| s += a * b;
            return s;
        },
        .scalar_fused => {
            var s: f32 = 0;
            for (q, k) |a, b| s = @mulAdd(f32, a, b, s);
            return s;
        },
        .reversed => {
            var s: f32 = 0;
            var i: usize = channels;
            while (i > 0) : (i -= 1) s += q[i - 1] * k[i - 1];
            return s;
        },
        .blocks => {
            var part: [channels / block]f32 = undefined;
            for (&part, 0..) |*p, b| {
                p.* = 0;
                for (q[b * block ..][0..block], k[b * block ..][0..block]) |x, y| p.* = @mulAdd(f32, x, y, p.*);
            }
            return (part[0] + part[1]) + (part[2] + part[3]);
        },
        .pairwise => {
            var t: [channels]f32 = undefined;
            for (&t, q, k) |*p, a, b| p.* = a * b;
            var n: usize = channels;
            while (n > 1) : (n /= 2) for (0..n / 2) |i| {
                t[i] = t[2 * i] + t[2 * i + 1];
            };
            return t[0];
        },
        .first_product => {
            var s: f32 = q[0] * k[0];
            for (q[1..], k[1..]) |a, b| s += a * b;
            return s;
        },
    }
}

/// `dotF32` with the products added in the order `perm` gives.
pub fn dotPermuted(q: *const [channels]f32, k: *const [channels]f32, perm: *const [channels]u8) f32 {
    var s: f32 = 0;
    for (perm) |i| s += q[i] * k[i];
    return s;
}

/// A cell's score from its 32 head dots, as `kernels/idx_nax_wide.metal` sums them: a lane's four heads (h, h + 8,
/// h + 16, h + 24), then the eight lanes in pairs. `fused`: each multiply joined to its add, as a compiler may.
pub fn scoreWide(d: *const [heads]f32, w: *const [heads]f32, fused: bool) f32 {
    var acc: [8]f32 = undefined;
    for (&acc, 0..) |*a, fm| {
        var r: [4]f32 = undefined;
        for (&r, 0..) |*x, i| x.* = if (d[fm + 8 * i] < 0) 0 else d[fm + 8 * i];
        a.* = if (fused)
            @mulAdd(f32, r[3], w[fm + 24], @mulAdd(f32, r[2], w[fm + 16], @mulAdd(f32, r[0], w[fm], r[1] * w[fm + 8])))
        else
            ((r[0] * w[fm] + r[1] * w[fm + 8]) + r[2] * w[fm + 16]) + r[3] * w[fm + 24];
    }
    for ([_]usize{ 1, 2, 4 }) |bit| {
        var next: [8]f32 = undefined;
        for (&next, 0..) |*x, fm| x.* = acc[fm] + acc[fm ^ bit];
        acc = next;
    }
    return acc[0];
}

/// The pick stage's order key (`kernels/topk_header.metal`): larger key, larger score; -0 sits one below +0.
pub fn orderKey(f: f32) u32 {
    const u: u32 = @bitCast(f);
    return if (u & 0x8000_0000 != 0) ~u else u | 0x8000_0000;
}

// ── what a run of vectors would do (the `dsv41-idx8-stats` diag) ───────────────────────────────────────

/// Counts over vectors: how many the integer route takes, why not, and how many whole groups (a query row's 32 heads,
/// a 32-key tile) it takes.
pub const Stats = struct {
    vectors: u64 = 0,
    why: [std.enums.values(Why).len]u64 = @splat(0),
    /// Vectors by `blockSpread`, the last bin 12 and more.
    spread: [13]u64 = @splat(0),
    /// Per block index: the sum of the blocks' scale exponents and how many were not zero (a mean shows a block that is
    /// always larger).
    block_exp: [channels / block]i64 = @splat(0),
    block_n: [channels / block]u64 = @splat(0),
    /// Vectors by nonzero channels in sixteenths of 128, the last bin all 128.
    nonzero: [9]u64 = @splat(0),
    groups: u64 = 0,
    groups_taken: u64 = 0,

    /// `v`: whole vectors; every `group` of them in order is one group (a last short one counts).
    pub fn add(self: *Stats, v: []const f32, group: usize) void {
        const n = v.len / channels;
        var all = true;
        for (0..n) |i| {
            const one = v[i * channels ..][0..channels];
            const code = encode(one);
            self.vectors += 1;
            self.why[@backingInt(code.why)] += 1;
            self.spread[@min(blockSpread(one), self.spread.len - 1)] += 1;
            for (blockExps(one), 0..) |e, b| if (e) |x| {
                self.block_exp[b] += x;
                self.block_n[b] += 1;
            };
            self.nonzero[code.nonzero / 16] += 1;
            all = all and code.taken();
            if ((i + 1) % group == 0 or i + 1 == n) {
                self.groups += 1;
                self.groups_taken += @intFromBool(all);
                all = true;
            }
        }
    }

    pub fn takenShare(self: *const Stats) f64 {
        return if (self.vectors == 0) 0 else @as(f64, @floatFromInt(self.why[0])) / @as(f64, @floatFromInt(self.vectors));
    }

    pub fn groupShare(self: *const Stats) f64 {
        return if (self.groups == 0) 0 else @as(f64, @floatFromInt(self.groups_taken)) / @as(f64, @floatFromInt(self.groups));
    }
};

// ── tests ────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;

fn bits(x: f32) u32 {
    return @bitCast(x);
}

/// A vector as the indexer makes one: normal draws, block b scaled by 2^exps[b], rounded to bf16, then fp4.
fn drawFp4(rnd: std.Random, exps: [4]i32) [channels]f32 {
    var v: [channels]f32 = undefined;
    for (&v, 0..) |*x, i| x.* = bf16(rnd.floatNorm(f32) * std.math.ldexp(@as(f32, 1.0), exps[i / block]));
    fp4(&v);
    return v;
}

/// Block exponents `spread` binades apart: one block at the top, one at the bottom, the others between.
fn drawExps(rnd: std.Random, base: i32, spread: i32) [4]i32 {
    var e: [4]i32 = undefined;
    for (&e) |*x| x.* = base + rnd.intRangeAtMost(i32, 0, spread);
    e[rnd.uintLessThan(usize, 4)] = base;
    var hi = rnd.uintLessThan(usize, 4);
    if (e[hi] == base and spread > 0) hi = (hi + 1) % 4;
    e[hi] = base + spread;
    return e;
}

/// A vector the route takes, its blocks up to 3 binades apart.
fn drawTaken(rnd: std.Random, base: i32) [channels]f32 {
    while (true) {
        const v = drawFp4(rnd, drawExps(rnd, base, rnd.intRangeAtMost(i32, 0, 3)));
        if (encode(&v).taken()) return v;
    }
}

const orders = std.enums.values(Order);

/// Every order of the f32 sum gives `want`'s word.
fn expectEveryOrder(want: f32, q: *const [channels]f32, k: *const [channels]f32, rnd: std.Random) !void {
    for (orders) |o| try testing.expectEqual(bits(want), bits(dotF32(q, k, o)));
    var perm: [channels]u8 = undefined;
    for (&perm, 0..) |*p, i| p.* = @intCast(i);
    for (0..4) |_| {
        rnd.shuffle(u8, &perm);
        try testing.expectEqual(bits(want), bits(dotPermuted(q, k, &perm)));
    }
}

test "dsv41 idx int8 proof: fp4 values are the eight mantissas times a block's power of two, small negatives -0" {
    const lut = [_]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };
    // Ties go to the even code: 0.25 down, 0.75 up, 1.25 down, 1.75 up, 2.5 down, 3.5 up, 5 down.
    for ([_][2]f32{ .{ 0.25, 0 }, .{ 0.26, 0.5 }, .{ 0.75, 1 }, .{ 1.25, 1 }, .{ 1.26, 1.5 }, .{ 1.75, 2 }, .{ 2.5, 2 }, .{ 2.6, 3 }, .{ 3.5, 4 }, .{ 5, 4 }, .{ 5.1, 6 }, .{ 6, 6 } }) |c| {
        try testing.expectEqual(c[1], e2m1(c[0]));
        try testing.expectEqual(-c[1], e2m1(-c[0]));
    }
    try testing.expectEqual(@as(u32, 0x8000_0000), bits(e2m1(-0.1)));
    try testing.expectEqual(@as(u32, 0), bits(e2m1(0.1)));
    try testing.expectEqual(@as(f32, 4), pow2ceil(2.5));
    try testing.expectEqual(@as(f32, 4), pow2ceil(4));
    try testing.expectEqual(@as(f32, 0.125), pow2ceil(0.07));

    var prng = std.Random.DefaultPrng.init(0xf4);
    const rnd = prng.random();
    for (0..2000) |_| {
        const v = drawFp4(rnd, drawExps(rnd, rnd.intRangeAtMost(i32, -20, 20), rnd.intRangeAtMost(i32, 0, 12)));
        for (0..4) |b| {
            var amax: f32 = 0;
            for (v[b * block ..][0..block]) |x| amax = @max(amax, @abs(x));
            // The block's largest value is 3, 4 or 6 scales, so the scale is one of three powers of two.
            const scale = pow2ceil(amax / 6.0);
            for (v[b * block ..][0..block]) |x| {
                const m = @abs(x) / scale;
                try testing.expect(std.mem.indexOfScalar(f32, &lut, m) != null);
                try testing.expectEqual(bits(x), bits(bf16(x)));
            }
        }
    }
}

test "dsv41 idx int8 proof: a taken pair's dot is one f32 word in every order, and the integer route's" {
    var prng = std.Random.DefaultPrng.init(0x1d8);
    const rnd = prng.random();
    // Vectors and taken vectors by block spread; pairs proven.
    var seen: [13]u32 = @splat(0);
    var took: [13]u32 = @splat(0);
    var proven: u32 = 0;
    var negative: u32 = 0;
    for (0..13) |spread| for (0..3000) |_| {
        // Queries and keys at their own magnitudes; either side, or both, carries the spread.
        const s: i32 = @intCast(spread);
        const side = rnd.uintLessThan(u8, 3);
        const q = drawFp4(rnd, drawExps(rnd, rnd.intRangeAtMost(i32, -12, 6), if (side != 1) s else rnd.intRangeAtMost(i32, 0, 2)));
        const k = drawFp4(rnd, drawExps(rnd, rnd.intRangeAtMost(i32, -3, 2), if (side != 0) s else rnd.intRangeAtMost(i32, 0, 2)));
        const qc = encode(&q);
        const kc = encode(&k);
        for ([_]*const [channels]f32{ &q, &k }, [_]*const Code{ &qc, &kc }) |v, c| {
            const sp = @min(blockSpread(v), seen.len - 1);
            seen[sp] += 1;
            took[sp] += @intFromBool(c.taken());
            // The only refusal these draws meet is too many units.
            try testing.expect(c.why == .taken or c.why == .range);
        }
        if (!qc.taken() or !kc.taken()) continue;
        proven += 1;
        const want = dotCoded(&qc, &kc);
        negative += @intFromBool(want < 0);
        // The codes are the values: nothing was rounded on the way in.
        for (q, qc.c) |x, c| try testing.expectEqual(bits(x + 0.0), bits(@as(f32, @floatFromInt(c)) * pow2(qc.e) + 0.0));
        try testing.expect(@abs(dotInt(&qc, &kc)) <= channels * 127 * 127);
        try expectEveryOrder(want, &q, &k, rnd);
        // An exact zero is +0 on both routes.
        if (want == 0) try testing.expectEqual(@as(u32, 0), bits(want));
    };
    // Block scales up to 3 binades apart always fit 127 units: the largest value is under 8 scales of the top block,
    // the unit at least half a scale of the bottom one. 7 apart never fit.
    for (0..4) |s| {
        try testing.expect(seen[s] > 1000);
        try testing.expectEqual(seen[s], took[s]);
    }
    for (7..13) |s| {
        try testing.expect(seen[s] > 1000);
        try testing.expectEqual(@as(u32, 0), took[s]);
    }
    try testing.expect(proven > 10000 and negative > proven / 4);
    for (seen, took, 0..) |n, t, s| std.debug.print("[idx-int8] block spread {d}: {d} of {d} vectors taken\n", .{ s, t, n });
}

test "dsv41 idx int8 proof: the largest codes and the exponent ends stay exact" {
    var prng = std.Random.DefaultPrng.init(0x7f);
    const rnd = prng.random();
    for ([_]i32{ -exp_max, -1, 0, exp_max }) |eq| for ([_]i32{ -exp_max, 3, exp_max }) |ek| for ([_]f32{ 1, -1 }) |sign| {
        var q: [channels]f32 = undefined;
        var k: [channels]f32 = undefined;
        // One odd code pins the unit; every other channel is the largest code.
        for (&q, &k, 0..) |*a, *b, i| {
            a.* = (if (i == 0) @as(f32, 1) else 127) * pow2(eq);
            b.* = sign * (if (i == 0) @as(f32, 1) else 127) * pow2(ek);
        }
        const qc = encode(&q);
        const kc = encode(&k);
        try testing.expect(qc.taken() and kc.taken());
        try testing.expectEqual(eq, @as(i32, qc.e));
        try testing.expectEqual(@as(i32, @intFromFloat(sign)) * (127 * 127 * 127 + 1), dotInt(&qc, &kc));
        try expectEveryOrder(dotCoded(&qc, &kc), &q, &k, rnd);
    };
    // FP4's own largest: mantissa 6 in a block three binades over the unit's, on both sides.
    var q: [channels]f32 = @splat(48);
    q[0] = 0.5;
    const qc = encode(&q);
    try testing.expect(qc.taken());
    try testing.expectEqual(@as(i8, 96), qc.c[1]);
    try testing.expectEqual(@as(i32, 127 * 96 * 96 + 1), dotInt(&qc, &qc));
    try expectEveryOrder(dotCoded(&qc, &qc), &q, &q, rnd);
}

test "dsv41 idx int8 proof: the route refuses what it cannot do, and wide spreads do round by order" {
    var prng = std.Random.DefaultPrng.init(0xbad);
    const rnd = prng.random();
    const base = drawFp4(rnd, .{ 0, 0, 0, 0 });
    try testing.expectEqual(Why.taken, encode(&base).why);

    // More than 127 units: 255 beside a 1.
    var v = base;
    v[0] = 1;
    v[1] = 255;
    try testing.expectEqual(Why.range, encode(&v).why);
    // Values that are not small integers of one unit: plain normal draws.
    for (0..200) |_| {
        for (&v) |*x| x.* = rnd.floatNorm(f32);
        try testing.expectEqual(Why.range, encode(&v).why);
        for (&v) |*x| x.* = bf16(x.*);
        try testing.expect(!encode(&v).taken());
    }
    // Half the channels zero or fewer.
    v = base;
    for (v[0..min_nonzero]) |*x| x.* = -0.0;
    for (v[min_nonzero..]) |*x| x.* = 1;
    try testing.expectEqual(Why.sparse, encode(&v).why);
    v[0] = 1;
    try testing.expectEqual(Why.taken, encode(&v).why);
    v = @splat(0);
    try testing.expectEqual(Why.sparse, encode(&v).why);
    // Out of the exponent window, and what is not a normal number.
    for ([_]i32{ exp_max + 1, -exp_max - 1 }) |e| {
        v = @splat(pow2(e));
        try testing.expectEqual(Why.exponent, encode(&v).why);
    }
    v = @splat(pow2(exp_max));
    try testing.expectEqual(Why.taken, encode(&v).why);
    for ([_]f32{ std.math.inf(f32), -std.math.inf(f32), std.math.nan(f32), std.math.floatTrueMin(f32) }) |x| {
        v = base;
        v[77] = x;
        try testing.expectEqual(Why.not_finite, encode(&v).why);
    }
    // A refused vector carries no codes.
    try testing.expectEqual(refused, encode(&v).e);
    for (encode(&v).c) |c| try testing.expectEqual(@as(i8, 0), c);

    // The refusal is needed: 12 binades apart on both sides, the f32 sum depends on its order.
    var differ: u32 = 0;
    for (0..2000) |_| {
        const e = [4]i32{ 12, 0, 12, 0 };
        const q = drawFp4(rnd, e);
        const k = drawFp4(rnd, e);
        try testing.expect(!encode(&q).taken() and !encode(&k).taken());
        const a = dotF32(&q, &k, .scalar);
        for (orders) |o| {
            if (bits(dotF32(&q, &k, o)) != bits(a)) {
                differ += 1;
                break;
            }
        }
    }
    try testing.expect(differ > 100);
}

test "dsv41 idx int8 proof: a zero dot is +0 on the integer route, and the one -0 case is never taken" {
    var prng = std.Random.DefaultPrng.init(0x20);
    const rnd = prng.random();
    // Products that cancel: +0 in every order and by the codes.
    for (0..500) |_| {
        var q = drawFp4(rnd, .{ 0, 1, 0, 2 });
        var k = drawFp4(rnd, .{ -1, 0, 1, 0 });
        for (0..channels / 2) |i| {
            q[2 * i + 1] = q[2 * i];
            k[2 * i + 1] = -k[2 * i];
        }
        const qc = encode(&q);
        const kc = encode(&k);
        if (!qc.taken() or !kc.taken()) continue;
        try testing.expectEqual(@as(i32, 0), dotInt(&qc, &kc));
        try testing.expectEqual(@as(u32, 0), bits(dotCoded(&qc, &kc)));
        try expectEveryOrder(0.0, &q, &k, rnd);
    }
    // Every product -0: one order of the f32 sum gives -0, another +0, so the codes could not say which.
    var q: [channels]f32 = @splat(0);
    var k: [channels]f32 = @splat(-0.0);
    for (q[0..min_nonzero]) |*x| x.* = 1;
    for (k[min_nonzero..]) |*x| x.* = 1;
    for (q[min_nonzero..]) |*x| x.* = -0.0;
    try testing.expectEqual(@as(u32, 0x8000_0000), bits(dotF32(&q, &k, .first_product)));
    try testing.expectEqual(@as(u32, 0), bits(dotF32(&q, &k, .scalar)));
    try testing.expect(!encode(&q).taken() and !encode(&k).taken());
    // No two taken vectors have all products zero: each has more than half its channels nonzero.
    for (0..20000) |_| {
        var a = drawFp4(rnd, .{ 0, 0, 0, 0 });
        var b = drawFp4(rnd, .{ 0, 0, 0, 0 });
        for (&a, &b) |*x, *y| {
            if (rnd.boolean()) x.* = 0;
            if (rnd.boolean()) y.* = -0.0;
        }
        var live: u32 = 0;
        for (a, b) |x, y| live += @intFromBool(x * y != 0);
        if (live == 0) try testing.expect(!encode(&a).taken() or !encode(&b).taken());
        if (encode(&a).taken() and encode(&b).taken()) try testing.expect(live > 0);
    }
}

test "dsv41 idx int8 proof: the same dots give the same score word through relu, weight and head sum, and the same order key" {
    var prng = std.Random.DefaultPrng.init(0x5c0);
    const rnd = prng.random();
    var zero_scores: u32 = 0;
    for (0..4000) |trial| {
        const k = drawTaken(rnd, 0);
        const kc = encode(&k);
        var today: [heads]f32 = undefined;
        var coded: [heads]f32 = undefined;
        var w: [heads]f32 = undefined;
        for (&today, &coded, &w, 0..) |*t, *c, *wh, h| {
            var q = drawTaken(rnd, rnd.intRangeAtMost(i32, -8, 4));
            // Some trials: every head at or under zero (a zero score), or an exact zero dot.
            if (trial % 4 == 1) {
                if (dotF32(&q, &k, .scalar) > 0) for (&q) |*x| {
                    x.* = -x.*;
                };
            }
            if (trial % 4 == 2 and h % 3 == 0) for (0..channels / 2) |i| {
                q[2 * i] = k[2 * i + 1];
                q[2 * i + 1] = -k[2 * i];
            };
            const qc = encode(&q);
            try testing.expect(qc.taken() and kc.taken());
            t.* = dotF32(&q, &k, if (h % 2 == 0) .scalar_fused else .reversed);
            c.* = dotCoded(&qc, &kc);
            // Head weights as the model's: bf16 values times 1 / 64.
            wh.* = bf16(rnd.floatNorm(f32)) / 64.0;
            if (trial % 8 == 1) wh.* = -@abs(wh.*);
        }
        for ([_]bool{ false, true }) |fused| {
            const a = scoreWide(&today, &w, fused);
            const b = scoreWide(&coded, &w, fused);
            try testing.expectEqual(bits(a), bits(b));
            try testing.expectEqual(orderKey(a), orderKey(b));
            zero_scores += @intFromBool(a == 0);
        }
    }
    try testing.expect(zero_scores > 500);
    // Why the word matters: the two zeros have different keys, so a flipped sign could move a pick at a cut of zero.
    try testing.expectEqual(@as(u32, 0x8000_0000), orderKey(0.0));
    try testing.expectEqual(@as(u32, 0x7fff_ffff), orderKey(-0.0));
    // Every head under zero and every weight negative: the score is -0 on both routes (relu gives +0, the weight flips it).
    const d: [heads]f32 = @splat(-3);
    const w: [heads]f32 = @splat(-0.25);
    try testing.expectEqual(@as(u32, 0x8000_0000), bits(scoreWide(&d, &w, true)));
}

test "dsv41 idx int8 proof: the contract's drawn vectors are taken, and refused where asked" {
    var prng = std.Random.DefaultPrng.init(0xc0de);
    const rnd = prng.random();
    for (0..2000) |n| {
        var wide: [channels]f64 = undefined;
        const e = rnd.intRangeAtMost(i32, -exp_max, exp_max);
        const refuse = n % 3 == 0;
        drawVector(rnd, &wide, e, refuse);
        var v: [channels]f32 = undefined;
        for (&v, wide) |*d, x| {
            d.* = @floatCast(x);
            // Exact in bf16: the low 16 bits of the f32 are zero.
            try testing.expectEqual(@as(u32, 0), bits(d.*) & 0xffff);
        }
        const c = encode(&v);
        try testing.expectEqual(!refuse, c.taken());
        if (refuse) try testing.expectEqual(Why.range, c.why);
        if (!refuse) for (c.c, v) |code, x| try testing.expectEqual(x, @as(f32, @floatFromInt(code)) * pow2(c.e));
    }
}

test "dsv41 idx int8 proof: the scorer's row order takes every row once, a block's refused rows first" {
    var prng = std.Random.DefaultPrng.init(0x0bd);
    const rnd = prng.random();
    // The word arithmetic finds a refused exponent wherever it sits, and nowhere else.
    for (0..4000) |n| {
        var exps: [32]i8 = undefined;
        for (&exps) |*e| e.* = rnd.intRangeAtMost(i8, -exp_max, exp_max);
        if (n % 5 == 0) exps[rnd.uintLessThan(usize, 32)] = 127;
        if (n % 3 == 0) exps[rnd.uintLessThan(usize, 32)] = refused;
        if (n % 7 == 0) exps[rnd.uintLessThan(usize, 32)] = refused;
        try testing.expectEqual(std.mem.indexOfScalar(i8, &exps, refused) != null, rowRefused(&exps));
    }
    for ([_]usize{ 1, 17, 24, 25, 70, 128, 143, 144, 145, 256, 300 }) |L| for ([_]u32{ 0, 15, 50, 85, 100 }) |percent| {
        var coded: [300]bool = undefined;
        for (coded[0..L]) |*c| c.* = rnd.uintLessThan(u32, 100) < percent;
        var taken: [300]u8 = @splat(0);
        // Every threadgroup of the launch, each making its block's order for itself.
        for (0..(L + tg_rows - 1) / tg_rows) |ty| {
            const b0 = ty / block_tgs * block_rows;
            const bn = @min(block_rows, L - b0);
            var order: [block_rows]u8 = @splat(0xff);
            blockOrder(coded[b0..][0..bn], &order);
            var refused_n: usize = 0;
            for (coded[b0..][0..bn]) |c| refused_n += @intFromBool(!c);
            for (order[0..bn], 0..) |row, slot| try testing.expectEqual(slot >= refused_n, coded[b0 + row]);
            // Simdgroup sg takes slots sg, sg + 8 and sg + 16 of the threadgroup's 24.
            for (0..8) |sg| for (0..3) |rr| {
                const slot = ty * tg_rows - b0 + sg + rr * 8;
                if (slot < bn) taken[b0 + order[slot]] += 1;
            };
        }
        for (taken[0..L]) |n| try testing.expectEqual(@as(u8, 1), n);
    };
}

test "dsv41 idx int8 proof: a chunk takes the int8 scorer only where three fifths of the last chunk's cells were coded" {
    try testing.expect(worth(2048, 2048, 8192, 8192));
    // The pair's real prompts: 83% of the rows and every tile; and their lowest chunk, 0.667.
    try testing.expect(worth(2048, 1700, 8192, 8192));
    try testing.expect(worth(3, 2, 1000, 1000));
    try testing.expect(worth(5, 3, 100, 100));
    try testing.expect(!worth(5, 3, 100, 99));
    try testing.expect(!worth(128, 70, 16256, 16256));
    // Nothing counted yet.
    try testing.expect(!worth(0, 0, 8192, 8192));
    try testing.expect(!worth(2048, 2048, 0, 0));
    try testing.expect(!worth(2048, 0, 8192, 8192));
}

test "dsv41 idx int8 proof: stats count vectors, reasons and whole groups" {
    var prng = std.Random.DefaultPrng.init(0x57);
    const rnd = prng.random();
    var v: [70 * channels]f32 = undefined;
    for (0..70) |i| {
        const one = drawFp4(rnd, if (i == 40) .{ 0, 9, 0, 0 } else .{ 0, 1, 0, 1 });
        @memcpy(v[i * channels ..][0..channels], &one);
    }
    var st: Stats = .{};
    st.add(&v, 32);
    try testing.expectEqual(@as(u64, 70), st.vectors);
    try testing.expectEqual(@as(u64, 69), st.why[@backingInt(Why.taken)]);
    try testing.expectEqual(@as(u64, 1), st.why[@backingInt(Why.range)]);
    // Groups of 32, 32 and 6: the second holds the refused vector.
    try testing.expectEqual(@as(u64, 3), st.groups);
    try testing.expectEqual(@as(u64, 2), st.groups_taken);
    var wide: u64 = 0;
    for (st.spread[7..]) |n| wide += n;
    try testing.expectEqual(@as(u64, 1), wide);
    // Block 1 of one vector is 9 binades up: its mean exponent stands out by 9 / 70.
    try testing.expectEqual(@as(u64, 70), st.block_n[1]);
    try testing.expect(st.block_exp[1] > st.block_exp[0] + 60 and st.block_exp[1] < st.block_exp[0] + 90);
}

test "dsv41 idx int8 proof: share of normal draws the route takes, by how far the blocks' scales lie apart" {
    var prng = std.Random.DefaultPrng.init(0xe2);
    const rnd = prng.random();
    // Blocks of one scale: every vector is taken.
    var flat: Stats = .{};
    var v: [512 * channels]f32 = undefined;
    for (0..512) |i| @memcpy(v[i * channels ..][0..channels], &drawFp4(rnd, .{ 0, 0, 0, 0 }));
    flat.add(&v, 32);
    try testing.expectEqual(@as(u64, 512), flat.why[@backingInt(Why.taken)]);
    try testing.expectEqual(flat.groups, flat.groups_taken);
    // Each block's scale off by a normal draw of `sd` binades: what share of vectors, and of groups of 32, is taken.
    for ([_]f32{ 0.5, 1.0, 1.5, 2.0, 3.0 }) |sd| {
        var st: Stats = .{};
        for (0..8) |_| {
            for (0..512) |i| {
                var e: [4]i32 = undefined;
                for (&e) |*x| x.* = @intFromFloat(@round(rnd.floatNorm(f32) * sd));
                @memcpy(v[i * channels ..][0..channels], &drawFp4(rnd, e));
            }
            st.add(&v, 32);
        }
        std.debug.print("[idx-int8] block scale sd {d:.1} binades: vectors taken {d:.4}, groups of 32 taken {d:.4}\n", .{ sd, st.takenShare(), st.groupShare() });
        if (sd <= 0.5) try testing.expect(st.takenShare() > 0.99);
    }
}

test "dsv41 idx unit scale: the exponent bounds preserve score words and reject two wrong folds" {
    var prng = std.Random.DefaultPrng.init(0x928);
    const rng = prng.random();
    var dots: [heads]f32 = undefined;
    var scaled: [heads]f32 = undefined;
    var weights: [heads]f32 = undefined;
    var folded: [heads]f32 = undefined;
    for (0..4096) |i| {
        const ek: i32 = if (i % 2 == 0) -exp_max else exp_max;
        for (0..heads) |h| {
            const eq = rng.intRangeAtMost(i32, -exp_max, exp_max);
            const fw_exp = rng.intRangeAtMost(i32, -40, 40);
            weights[h] = (if (rng.boolean()) @as(f32, 1) else -1) * (1 + rng.float(f32)) * pow2(fw_exp - eq);
            if (h % 11 == 0) weights[h] = -0.0;
            try testing.expect(unitWeightOk(weights[h], eq));
            folded[h] = weights[h] * pow2(eq);
            dots[h] = @floatFromInt(rng.intRangeAtMost(i32, -2064512, 2064512));
            scaled[h] = dots[h] * pow2(eq) * pow2(ek);
        }
        for ([_]bool{ false, true }) |fused|
            try testing.expectEqual(orderKey(scoreWide(&scaled, &weights, fused)), orderKey(scoreWide(&dots, &folded, fused) * pow2(ek)));
    }
    // Ignoring either bound loses a finite score before the inverse key shift restores its scale.
    for ([_]i32{ -120, 100 }, [_]i32{ -48, 48 }) |ew, eq| {
        const w = pow2(ew);
        try testing.expect(!unitWeightOk(w, eq));
        const forced = (w * pow2(eq)) * pow2(-eq);
        try testing.expect(orderKey(forced) != orderKey(w));
    }
    try testing.expect(unitWeightOk(pow2(-40), 0) and unitWeightOk(pow2(40), 0));
    try testing.expect(!unitWeightOk(pow2(-41), 0) and !unitWeightOk(pow2(41), 0));
}

test "dsv41 idx split7 proof: a split vector's two parts add to its codes, its byte sits apart, and the factored head sum keeps its words up to 2^22" {
    var prng = std.Random.DefaultPrng.init(0x5917);
    const rng = prng.random();
    // The bytes: taken units, split units and `refused` never meet.
    try testing.expect(split_first == exp_max + 1 and -exp_max + split_bias >= split_first and split_unit_max + split_bias <= 127);
    var n_split: usize = 0;
    for (0..20000) |i| {
        // FP4 rows whose blocks lie 0..5 binades apart: some taken, some one binade past the span, some refused.
        var v: [channels]f32 = undefined;
        for (&v) |*x| x.* = @floatCast(rng.floatNorm(f64));
        var b: usize = 0;
        while (b < channels) : (b += block) for (v[b..][0..block]) |*x| {
            x.* *= pow2(@as(i32, @intCast((i + b / block) % 6)) - 3);
        };
        fp4(&v);
        const whole = encode(&v);
        const sp = encodeSplit(&v) orelse continue;
        n_split += 1;
        try testing.expect(!whole.taken());
        const s = pow2(-sp.unit);
        var dot_parts: i64 = 0;
        var dot_whole: f64 = 0;
        var k: [channels]i8 = undefined;
        for (&k) |*x| x.* = @intCast(rng.intRangeAtMost(i32, -127, 127));
        for (v, sp.hi, sp.lo, k) |x, h, l, kk| {
            try testing.expectEqual(@as(f32, @floatFromInt(@as(i32, h) + l)), x * s);
            try testing.expect(@abs(@as(i32, h)) <= 127 and @abs(@as(i32, l)) <= 127);
            dot_parts += @as(i64, h) * kk + @as(i64, l) * kk;
            dot_whole += @as(f64, x * s) * @as(f64, @floatFromInt(kk));
        }
        try testing.expectEqual(dot_whole, @as(f64, @floatFromInt(dot_parts)));
        try testing.expect(@abs(dot_parts) < (1 << 22));
        try testing.expectEqual(@as(i8, @intCast(sp.unit + split_bias)), sp.byte);
        try testing.expect(sp.byte >= split_first);
    }
    try testing.expect(n_split > 1000);
    // The unit-scale proof's words at dots up to 128 x 254 x 127 (a split row's c . k), both bounds in force.
    var dots: [heads]f32 = undefined;
    var scaled: [heads]f32 = undefined;
    var weights: [heads]f32 = undefined;
    var folded: [heads]f32 = undefined;
    for (0..4096) |i| {
        const ek: i32 = if (i % 2 == 0) -exp_max else exp_max;
        for (0..heads) |h| {
            const eq = rng.intRangeAtMost(i32, -exp_max, split_unit_max);
            const fw_exp = rng.intRangeAtMost(i32, -40, 40);
            weights[h] = (if (rng.boolean()) @as(f32, 1) else -1) * (1 + rng.float(f32)) * pow2(fw_exp - eq);
            try testing.expect(unitWeightOk(weights[h], eq));
            folded[h] = weights[h] * pow2(eq);
            dots[h] = @floatFromInt(rng.intRangeAtMost(i32, -128 * 254 * 127, 128 * 254 * 127));
            scaled[h] = dots[h] * pow2(eq) * pow2(ek);
        }
        for ([_]bool{ false, true }) |fused|
            try testing.expectEqual(orderKey(scoreWide(&scaled, &weights, fused)), orderKey(scoreWide(&dots, &folded, fused) * pow2(ek)));
    }
}
