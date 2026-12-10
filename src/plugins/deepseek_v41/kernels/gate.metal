const uint lane = thread_index_in_simdgroup;
// EC experts a simdgroup: a lane keeps one sum an expert (the sum a simdgroup of its own adds), reading x once.
const int e0 = (threadgroup_position_in_grid.x * SGS + simdgroup_index_in_threadgroup) * EC;
const int l = threadgroup_position_in_grid.y;
const int E = w_shape[0], D = w_shape[1];
if (e0 >= E) return;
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
