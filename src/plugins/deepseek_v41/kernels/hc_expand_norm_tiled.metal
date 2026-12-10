// hc_expand_norm.metal at WG threads a row: thread tid runs the stock threads v = s * WG + tid (s < TG / WG), each over
// its columns d = v, v + TG, ... in order, with the stock statements; each stock thread's square sum is reduced by the
// stock simd sum and the TG / 32 partials are added in the stock order. The normed rows come from registers, not from a
// read of the rows just stored (the same words: the stored row is `hb`).
const int l = threadgroup_position_in_grid.y;
const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int D = y_shape[1];
constexpr int S = TG / WG;
constexpr int C = (DD + TG - 1) / TG;
CARRIER_INIT
const auto pr = post + l * HC;
const auto cb = comb + l * HC * HC;
float cp[HC];
for (int j = 0; j < HC; ++j) cp[j] = cpre[l * HC + j];
threadgroup float t_s[TG / 32];
T held[S][C];
#pragma clang loop unroll(full)
for (int s = 0; s < S; ++s) {
  float ss = 0.0f;
  #pragma clang loop unroll(full)
  for (int c = 0; c < C; ++c) {
    const int d = c * TG + s * WG + int(tid);
    if (d >= D) continue;
    const float xv = float(y[size_t(l) * D + d]);
    float sv[HC];
    for (int j = 0; j < HC; ++j) sv[j] = float(res[(size_t(l) * HC + j) * D + d]);
    float h = 0.0f;
    for (int i = 0; i < HC; ++i) {
      float acc = 0.0f;
      for (int j = 0; j < HC; ++j) acc = fma(cb[j * HC + i], sv[j], acc);
      const T o = T(fma(pr[i], xv, acc));
      X1_AT((size_t(l) * HC + i) * D + d) = o;
      h += cp[i] * float(o);
    }
    const T hb = T(h);
    held[s][c] = hb;
    ss += float(hb) * float(hb);
  }
  ss = metal::simd_sum(ss);
  if (lane == 0) t_s[s * (WG / 32) + sg] = ss;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
float tot = 0.0f;
for (int g = 0; g < TG / 32; ++g) tot += t_s[g];
const float inv = metal::precise::rsqrt(tot / float(D) + eps[0]);
#pragma clang loop unroll(full)
for (int s = 0; s < S; ++s) {
  #pragma clang loop unroll(full)
  for (int c = 0; c < C; ++c) {
    const int d = c * TG + s * WG + int(tid);
    if (d >= D) continue;
    h_out[size_t(l) * D + d] = w[d] * T(float(held[s][c]) * inv);
  }
}
