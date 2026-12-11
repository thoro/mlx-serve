// hc_mix.metal's sums by virtual simdgroup: threadgroup x < TG / 32 is the stock launch's simdgroup g (its threads
// t = 32 g + lane of TG), y a run of RT rows. Each simdgroup keeps the weights of MS mixes for its t in registers (fn read
// once a threadgroup) and walks the rows: every mix's chain over k = t, t + TG, ... and the row's square sum are the stock
// thread's statements, the simd sums the stock simd sums. Out: the simdgroup sums `part` [L, MIX, TG / 32] and the square
// sums `pss` [L, TG / 32]; hc_mix_sum.metal adds them over g as the stock threadgroup does.
// HC_NORM: threadgroup x = TG / 32 + r collapses row r of the run with `cpre` and rms-norms it with `w` (and `w2` into
// `h2`), hc_mix_tiled.metal's norm statements at WG threads (the stock TG threads in stripes of WG, each stock thread's
// sums in its order, the simd sums the stock simdgroups').
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int g = threadgroup_position_in_grid.x, r0 = threadgroup_position_in_grid.y * RT;
const int N = fn_shape[1], MIX = fn_shape[0], L = x_shape[0];
constexpr int G = TG / 32;

#ifdef HC_NORM
threadgroup float squares[TG / 32][1];
if (g >= G) {
  // The stock threads' stripes of WG (a multiple of 32, not always a divisor of TG: a simdgroup past the stock TG
  // threads sits out).
  constexpr int S = (TG + WG - 1) / WG, C = (D + TG - 1) / TG;
  const uint tid = thread_index_in_threadgroup;
  const int l = r0 + g - G;
  if (l >= L) return;
  T held[S][C];
  #pragma clang loop unroll(full)
  for (int stripe = 0; stripe < S; ++stripe) {
    if (stripe * WG + 32 * int(sg) >= TG) continue;
    float ss = 0.0f;
    #pragma clang loop unroll(full)
    for (int chunk = 0; chunk < C; ++chunk) {
      const int d = chunk * TG + stripe * WG + int(tid);
      if (d >= D) continue;
      float h = 0.0f;
      for (int j = 0; j < HC; ++j) h += cpre[l * HC + j] * float(x[(size_t(l) * HC + j) * D + d]);
      const T hb = T(h);
      held[stripe][chunk] = hb;
      ss += float(hb) * float(hb);
    }
    const float s = metal::simd_sum(ss);
    if (lane == 0) squares[stripe * (WG / 32) + sg][0] = s;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int gg = 0; gg < TG / 32; ++gg) tot += squares[gg][0];
  const float inv = metal::precise::rsqrt(tot / float(D) + eps[0]);
  #pragma clang loop unroll(full)
  for (int stripe = 0; stripe < S; ++stripe) {
    if (stripe * WG + 32 * int(sg) >= TG) continue;
    #pragma clang loop unroll(full)
    for (int chunk = 0; chunk < C; ++chunk) {
      const int d = chunk * TG + stripe * WG + int(tid);
      if (d >= D) continue;
      const size_t o = size_t(l) * D + d;
      const T normed = T(float(held[stripe][chunk]) * inv);
      h_out[o] = w[d] * normed;
      if (H2 != 0) h2[o] = w2[d] * normed;
    }
  }
  return;
}
#endif

const int t = g * 32 + int(lane);
const int m0 = int(sg) * MS;
float fr[MS][NI];
#pragma clang loop unroll(full)
for (int j = 0; j < MS; ++j) {
  #pragma clang loop unroll(full)
  for (int i = 0; i < NI; ++i) fr[j][i] = fn[size_t(m0 + j) * N + t + TG * i];
}
for (int l = r0; l < metal::min(r0 + RT, L); ++l) {
  float d[MS], ss = 0.0f;
  #pragma clang loop unroll(full)
  for (int j = 0; j < MS; ++j) d[j] = 0.0f;
  #pragma clang loop unroll(full)
  for (int i = 0; i < NI; ++i) {
    const float v = float(x[size_t(l) * N + t + TG * i]);
    #pragma clang loop unroll(full)
    for (int j = 0; j < MS; ++j) d[j] += v * fr[j][i];
    // The square sums are simdgroup 0's (a uniform branch).
    if (sg == 0) ss += v * v;
  }
  if constexpr (RS != 0 && (MS == 2 || MS == 4 || MS == 8)) {
    // The MS mixes' simd sums as one reduce-scatter in metal::simd_sum's own tree (xor 1, 2, 4, 8, 16: each pair and
    // each level the same operands): at xor 2^s a lane keeps the half of its sums its lane bit s names and adds the
    // partner's copy of them; the lane whose low bits name a mix ends with its sum, lanes below MS store them.
    int jm = 0;
    #pragma clang loop unroll(full)
    for (int s = 0, n = MS / 2; n >= 1; ++s, n /= 2) {
      const bool b = (lane & (1u << s)) != 0;
      #pragma clang loop unroll(full)
      for (int q = 0; q < n; ++q) {
        const float keep = b ? d[q + n] : d[q], give = b ? d[q] : d[q + n];
        d[q] = keep + metal::simd_shuffle_xor(give, 1u << s);
      }
      if (b) jm += n;
    }
    float k = d[0];
    #pragma clang loop unroll(full)
    for (uint off = MS; off < 32; off *= 2) k += metal::simd_shuffle_xor(k, off);
    if (lane < uint(MS)) part[(size_t(l) * MIX + m0 + jm) * G + g] = k;
  } else {
    #pragma clang loop unroll(full)
    for (int j = 0; j < MS; ++j) {
      const float v = metal::simd_sum(d[j]);
      if (lane == 0) part[(size_t(l) * MIX + m0 + j) * G + g] = v;
    }
  }
  if (sg == 0) {
    const float s = metal::simd_sum(ss);
    if (lane == 0) pss[size_t(l) * G + g] = s;
  }
}
