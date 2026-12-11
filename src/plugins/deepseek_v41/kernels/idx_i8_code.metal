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
#ifdef IDX_SPLIT7
// One binade past the span: each code c (|c| <= 254) is c - (c >> 1) here and c >> 1 in `qlo`, both int8, and the
// exponent byte is the unit plus IDX_SPLIT_BIAS (49..127, apart from the taken units and -128).
const bool near = !ok && bad == 0u && nz > uint(NZ) && top - unit == SPAN + 1 && unit >= -EMAX && unit <= IDX_SPLIT_UNIT_MAX;
const float s = as_type<float>(uint(127 - ((ok || near) ? unit : 0)) << 23);
int cw[4];
int mx = 0;
#pragma clang loop unroll(full)
for (int j = 0; j < 4; ++j) {
  cw[j] = (ok || near) ? int(f[j] * s) : 0;
  mx = metal::max(mx, metal::abs(cw[j]));
}
const bool split = near && metal::simd_max(mx) <= 254;
#pragma clang loop unroll(full)
for (int j = 0; j < 4; ++j) {
  codes[at + j] = ok ? int8_t(cw[j]) : (split ? int8_t(cw[j] - (cw[j] >> 1)) : int8_t(0));
  qlo[at + j] = split ? int8_t(cw[j] >> 1) : int8_t(0);
}
if (lane == 0u) exps[v] = ok ? int8_t(unit) : (split ? int8_t(unit + IDX_SPLIT_BIAS) : int8_t(-128));
#else
const float s = as_type<float>(uint(127 - (ok ? unit : 0)) << 23);
#pragma clang loop unroll(full)
for (int j = 0; j < 4; ++j) codes[at + j] = ok ? int8_t(int(f[j] * s)) : int8_t(0);
if (lane == 0u) exps[v] = ok ? int8_t(unit) : int8_t(-128);
#endif
