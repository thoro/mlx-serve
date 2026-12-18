// Each lane scores one head against four consecutive pools in the scalar kernel's channel order.
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tid = sg * 32 + lane;
const int q_pos = dims[0], P = dims[1];
threadgroup float4 qT[DH / 4 * 32];
threadgroup vec<T, 4> kp[SGS][DH];
for (uint i = tid; i < uint(32 * DH / 4); i += SGS * 32) {
    const uint h = i % 32, d4 = i / 32;
    qT[i] = float4(((const device vec<T, 4>*)q)[h * (DH / 4) + d4]);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const int p = (int(threadgroup_position_in_grid.y) * SGS + int(sg)) * PPS;
if (p >= P) return;
vec<T, 4> in[4];
for (int j = 0; j < 4; ++j) {
    const size_t off = (size_t(p + j) * KPOOL + KPOOL - 1) * (2 * DH) + DH;
    in[j] = p + j < P ? ((const device vec<T, 4>*)(cache + off))[lane] : vec<T, 4>(0);
}
for (int c = 0; c < 4; ++c)
    kp[sg][lane * 4 + c] = vec<T, 4>(in[0][c], in[1][c], in[2][c], in[3][c]);
simdgroup_barrier(mem_flags::mem_threadgroup);
float4 dot = 0.0f;
for (int d4 = 0; d4 < DH / 4; ++d4) {
    const float4 qv = qT[d4 * 32 + lane];
    #pragma unroll
    for (int i = 0; i < 4; ++i) dot = fma(float4(qv[i]), float4(kp[sg][d4 * 4 + i]), dot);
}
const float4 sc = simd_sum(w[lane] * metal::max(dot, 0.0f));
if (lane < 4 && p + int(lane) < P) {
    const int at = p + int(lane);
    out[at] = (at * KPOOL + KPOOL - 1 <= q_pos) ? sc[lane] : -FLT_MAX;
}
