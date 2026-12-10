const uint lane = thread_index_in_simdgroup;
// EC experts a simdgroup: a lane keeps one sum an expert (the sum a simdgroup of its own adds), reading x once.
const int e0 = (threadgroup_position_in_grid.x * SGS + simdgroup_index_in_threadgroup) * EC;
const int E = w_shape[0], D = w_shape[1];
if (e0 >= E) return;
// The eight bf16 values at `p` as the floats v[0..7] (the float a bf16 value converts to): one load of four words,
// or (BF 2) two of four 16-bit values, which widen by a shift alone.
#define GATE_X8(v, p) \
  if (BF == 2) { \
    const device ushort4* h_ = (const device ushort4*)(p); \
    const float4 lo_ = as_type<float4>(uint4(h_[0]) << 16), hi_ = as_type<float4>(uint4(h_[1]) << 16); \
    v[0] = lo_.x; v[1] = lo_.y; v[2] = lo_.z; v[3] = lo_.w; \
    v[4] = hi_.x; v[5] = hi_.y; v[6] = hi_.z; v[7] = hi_.w; \
  } else { \
    const uint4 q_ = *(const device uint4*)(p); \
    v[0] = as_type<float>(q_.x << 16); v[1] = as_type<float>(q_.x & 0xFFFF0000u); \
    v[2] = as_type<float>(q_.y << 16); v[3] = as_type<float>(q_.y & 0xFFFF0000u); \
    v[4] = as_type<float>(q_.z << 16); v[5] = as_type<float>(q_.z & 0xFFFF0000u); \
    v[6] = as_type<float>(q_.w << 16); v[7] = as_type<float>(q_.w & 0xFFFF0000u); \
  }
if (BF != 0) {
  // bf16 x and w by words, and RC rows of x a simdgroup, so a gate row is read once for them.
  const int L = x_shape[0];
  const int l0 = threadgroup_position_in_grid.y * RC;
  float acc[RC][EC];
  for (int r = 0; r < RC; ++r)
    for (int c = 0; c < EC; ++c) acc[r][c] = 0.0f;
  for (int k = lane * 8; k < D; k += 256) {
    float xv[RC][8];
    for (int r = 0; r < RC; ++r) GATE_X8(xv[r], x + size_t(min(l0 + r, L - 1)) * D + k);
    for (int c = 0; c < EC; ++c) {
      float wv[8];
      GATE_X8(wv, w + size_t(min(e0 + c, E - 1)) * D + k);
      for (int r = 0; r < RC; ++r)
        for (int j = 0; j < 8; ++j) acc[r][c] += xv[r][j] * wv[j];
    }
  }
  for (int r = 0; r < RC; ++r)
    for (int c = 0; c < EC; ++c) {
      const float s = metal::simd_sum(acc[r][c]);
      if (lane == 0 && e0 + c < E && l0 + r < L) logits[size_t(l0 + r) * E + e0 + c] = s;
    }
} else {
  const int l = threadgroup_position_in_grid.y;
  const device auto* xr = x + size_t(l) * D;
  float acc[EC];
  for (int c = 0; c < EC; ++c) acc[c] = 0.0f;
  for (int k = lane * 8; k < D; k += 256)
    for (int j = 0; j < 8; ++j) {
      const float xv = float(xr[k + j]);
      for (int c = 0; c < EC; ++c) acc[c] += xv * float(w[size_t(min(e0 + c, E - 1)) * D + k + j]);
    }
  for (int c = 0; c < EC; ++c) {
    const float s = metal::simd_sum(acc[c]);
    if (lane == 0 && e0 + c < E) logits[size_t(l) * E + e0 + c] = s;
  }
}
