// hc_mix.metal's sums by virtual simdgroup: threadgroup x is the stock launch's simdgroup g (its threads t = 32 g + lane
// of TG), y a run of RT rows. Each simdgroup keeps the weights of MS mixes for its t in registers (fn read once a
// threadgroup) and walks the rows: every mix's chain over k = t, t + TG, ... and the row's square sum are the stock
// thread's statements, the simd sums the stock simd sums. Out: the simdgroup sums `part` [L, MIX, TG / 32] and the
// square sums `pss` [L, TG / 32]; hc_mix_sum.metal adds them over g as the stock threadgroup does.
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int g = threadgroup_position_in_grid.x, r0 = threadgroup_position_in_grid.y * RT;
const int N = fn_shape[1], MIX = fn_shape[0], L = x_shape[0];
constexpr int G = TG / 32;
const int t = g * 32 + int(lane);
const int m0 = int(sg) * MS;
float fr[MS][NI];
#pragma clang loop unroll(full)
for (int j = 0; j < MS; ++j) {
  #pragma clang loop unroll(full)
  for (int i = 0; i < NI; ++i) fr[j][i] = fn[size_t(m0 + j) * N + t + TG * i];
}
for (int rr = 0; rr < RT; ++rr) {
  const int l = r0 + rr;
  if (l >= L) break;
  float d[MS], ss = 0.0f;
  #pragma clang loop unroll(full)
  for (int j = 0; j < MS; ++j) d[j] = 0.0f;
  #pragma clang loop unroll(full)
  for (int i = 0; i < NI; ++i) {
    const float v = float(x[size_t(l) * N + t + TG * i]);
    #pragma clang loop unroll(full)
    for (int j = 0; j < MS; ++j) d[j] += v * fr[j][i];
    ss += v * v;
  }
  #pragma clang loop unroll(full)
  for (int j = 0; j < MS; ++j) {
    const float v = metal::simd_sum(d[j]);
    if (lane == 0) part[(size_t(l) * MIX + m0 + j) * G + g] = v;
  }
  const float s = metal::simd_sum(ss);
  if (sg == 0 && lane == 0) pss[size_t(l) * G + g] = s;
}
