const uint i = thread_position_in_grid.x;
const uint v = i >> 5;
const uint lane = i & 31u;
const size_t at = size_t(v) * 128 + lane * 4;
float f[4];
// Exponents biased by 2048, so the reductions are unsigned.
uint lo = 0xFFFFu, hi = 0u, nz = 0u, bad = 0u;
#pragma clang loop unroll(full)
for (int j = 0; j < 4; ++j) {
  // The value as bf16, which is what the scorer's bf16 arm reads.
  f[j] = float(bfloat(x[at + j]));
  const uint mag = as_type<uint>(f[j]) & 0x7FFFFFFFu;
  if (mag != 0u) {
    const int ex = int(mag >> 23);
    nz += 1u;
    bad |= uint(ex == 0 || ex == 255);
    lo = metal::min(lo, uint(ex + 1898) + metal::ctz(mag | 0x800000u));
    hi = metal::max(hi, uint(ex + 1921));
  }
}
const int unit = int(metal::simd_min(lo)) - 2048;
const int top = int(metal::simd_max(hi)) - 2048;
nz = metal::simd_sum(nz);
bad = metal::simd_max(bad);
const bool ok = bad == 0u && nz > uint(NZ) && top - unit <= SPAN && unit >= -EMAX && unit <= EMAX;
const float s = as_type<float>(uint(127 - (ok ? unit : 0)) << 23);
#pragma clang loop unroll(full)
for (int j = 0; j < 4; ++j) codes[at + j] = ok ? int8_t(int(f[j] * s)) : int8_t(0);
#ifdef IDX_WIDE_SPAN
// A vector too wide for int8 by at most IDX_WIDE_SPAN binades keeps no codes; its exponent byte is its unit past the
// coded window (idx_int8.zig `wide_bias`), which the scorer's bf16 x int8 arm reads.
const bool wide = !ok && bad == 0u && nz > uint(NZ) && top - unit <= SPAN + IDX_WIDE_SPAN && unit >= -IDX_WIDE_EXP && unit <= IDX_WIDE_EXP;
if (lane == 0u) exps[v] = ok ? int8_t(unit) : wide ? int8_t(unit + IDX_WIDE_BIAS) : int8_t(-128);
#else
if (lane == 0u) exps[v] = ok ? int8_t(unit) : int8_t(-128);
#endif
