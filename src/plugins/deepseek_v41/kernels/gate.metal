const uint lane = thread_index_in_simdgroup;
// EC experts a simdgroup: a lane keeps one sum an expert (the sum a simdgroup of its own adds), reading x once.
const int e0 = (threadgroup_position_in_grid.x * SGS + simdgroup_index_in_threadgroup) * EC;
const int l = threadgroup_position_in_grid.y;
const int E = w_shape[0], D = w_shape[1];
if (e0 >= E) return;
const device auto* xr = x + size_t(l) * D;
float acc[EC];
for (int c = 0; c < EC; ++c) acc[c] = 0.0f;
if (BF != 0) {
  // bf16 x and w: eight values a load, widened by their bits (the float a bf16 value converts to).
  for (int k = lane * 8; k < D; k += 256) {
    const uint4 xq = *(const device uint4*)(xr + k);
    const float xv[8] = {as_type<float>(xq.x << 16), as_type<float>(xq.x & 0xFFFF0000u), as_type<float>(xq.y << 16), as_type<float>(xq.y & 0xFFFF0000u), as_type<float>(xq.z << 16), as_type<float>(xq.z & 0xFFFF0000u), as_type<float>(xq.w << 16), as_type<float>(xq.w & 0xFFFF0000u)};
    if (BF == 2) {
      // The experts' sums taken in turn, a value at a time: each sum keeps its order.
      float wv[EC][8];
      for (int c = 0; c < EC; ++c) {
        const uint4 wq = *(const device uint4*)(w + size_t(min(e0 + c, E - 1)) * D + k);
        wv[c][0] = as_type<float>(wq.x << 16);
        wv[c][1] = as_type<float>(wq.x & 0xFFFF0000u);
        wv[c][2] = as_type<float>(wq.y << 16);
        wv[c][3] = as_type<float>(wq.y & 0xFFFF0000u);
        wv[c][4] = as_type<float>(wq.z << 16);
        wv[c][5] = as_type<float>(wq.z & 0xFFFF0000u);
        wv[c][6] = as_type<float>(wq.w << 16);
        wv[c][7] = as_type<float>(wq.w & 0xFFFF0000u);
      }
      for (int j = 0; j < 8; ++j)
        for (int c = 0; c < EC; ++c) acc[c] += xv[j] * wv[c][j];
      continue;
    }
    for (int c = 0; c < EC; ++c) {
      const uint4 wq = *(const device uint4*)(w + size_t(min(e0 + c, E - 1)) * D + k);
      const float wv[8] = {as_type<float>(wq.x << 16), as_type<float>(wq.x & 0xFFFF0000u), as_type<float>(wq.y << 16), as_type<float>(wq.y & 0xFFFF0000u), as_type<float>(wq.z << 16), as_type<float>(wq.z & 0xFFFF0000u), as_type<float>(wq.w << 16), as_type<float>(wq.w & 0xFFFF0000u)};
      for (int j = 0; j < 8; ++j) acc[c] += xv[j] * wv[j];
    }
  }
} else {
  for (int k = lane * 8; k < D; k += 256)
    for (int j = 0; j < 8; ++j) {
      const float xv = float(xr[k + j]);
      for (int c = 0; c < EC; ++c) acc[c] += xv * float(w[size_t(min(e0 + c, E - 1)) * D + k + j]);
    }
}
for (int c = 0; c < EC; ++c) {
  const float s = metal::simd_sum(acc[c]);
  if (lane == 0 && e0 + c < E) logits[size_t(l) * E + e0 + c] = s;
}
