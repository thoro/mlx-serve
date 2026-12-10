// hc_stage_tail with MC mixes a threadgroup: role 0 is the normed collapse as before; role 1 + g takes mixes g MC ..
// g MC + MC - 1 over the one expanded stream its threads hold. Each mix keeps its own lane sums, simd sums and
// simdgroup order, and the stream's square sum (the same for every mix of a row) is summed once.
if (role == 0) {
  float cp[HC];
  for (int j = 0; j < HC; ++j) cp[j] = cpre[l * HC + j];
  float ss = 0.0f;
  T hv[ND];
  #pragma clang loop unroll(full)
  for (int c = 0; c < ND; ++c) {
    float h = 0.0f;
    for (int j = 0; j < HC; ++j) h += cp[j] * v[j][c];
    hv[c] = T(h);
    ss += float(hv[c]) * float(hv[c]);
  }
  ss = metal::simd_sum(ss);
  if (lane == 0) t_a[sg] = ss;
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int g = 0; g < TG / 32; ++g) tot += t_a[g];
  const float inv = metal::precise::rsqrt(tot / float(D) + eps[0]);
  #pragma clang loop unroll(full)
  for (int c = 0; c < ND; ++c) {
    const int d = int(tid) + c * TG;
    if (d < D) h_out[size_t(l) * D + d] = w[d] * T(float(hv[c]) * inv);
  }
  return;
}
threadgroup float t_m[MC * (TG / 32)];
const int m0 = (int(role) - 1) * MC;
float dd[MC], sq = 0.0f;
#pragma clang loop unroll(full)
for (int q = 0; q < MC; ++q) dd[q] = 0.0f;
#pragma clang loop unroll(full)
for (int i = 0; i < HC; ++i)
  #pragma clang loop unroll(full)
  for (int c = 0; c < ND; ++c) {
    const int d = int(tid) + c * TG;
    const float u = v[i][c];
    #pragma clang loop unroll(full)
    for (int q = 0; q < MC; ++q) if (d < D) dd[q] += u * fn[size_t(m0 + q) * N + i * D + d];
    sq += u * u;
  }
sq = metal::simd_sum(sq);
#pragma clang loop unroll(full)
for (int q = 0; q < MC; ++q) {
  const float s = metal::simd_sum(dd[q]);
  if (lane == 0) t_m[q * (TG / 32) + sg] = s;
}
if (lane == 0) t_b[sg] = sq;
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (int(tid) < MC) {
  const int m = m0 + int(tid);
  float a = 0.0f, b = 0.0f;
  for (int g = 0; g < TG / 32; ++g) { a += t_m[int(tid) * (TG / 32) + g]; b += t_b[g]; }
  z[l * ((2 + HC) * HC) + m] = a * metal::precise::rsqrt(b / float(N) + eps[0]) * scale[m] + base[m];
}
