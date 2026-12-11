// A tensor rank's DSpark Markov chain after its last gather (spec/markov.zig `chainShard`): threadgroup k (512 threads)
// gives step k's token (the earlier steps' from tin, the last the best of the ranks' pairs) and with CONF the confidence
// head's logit at position k, as markov_final.metal gives it.
//   gin  f32 [S, 2]: the last step's gathered (value, id) a rank
//   tin  int32 [B - 1]: steps 0..B-2's tokens (a placeholder at B = 1)
//   t1   int32 [1]: the token before step 0
//   hout H [B, D]: the last stage's collapse; emb E [vocab, R]: markov_embed; cw f32 [D + R]: the confidence head
//   toks int32 [B]; conf f32 [B] with CONF (else unwritten)
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const uint tid = thread_index_in_threadgroup, k = threadgroup_position_in_grid.y;
constexpr uint BC = uint(B), SC = uint(S), DC = uint(D), RC = uint(R);
threadgroup float smem[16];
uint tok;
if (k + 1u < BC) {
  tok = uint(tin[k]);
} else {
  float pv = -metal::numeric_limits<float>::infinity();
  tok = DSV41_MK_NONE;
  for (uint r = 0; r < SC; ++r) {
    const float v = gin[2u * r];
    const uint ix = uint(gin[2u * r + 1u]);
    if (dsv41_mk_better(v, ix, pv, tok)) {
      pv = v;
      tok = ix;
    }
  }
}
if (tid == 0) toks[k] = int(tok);
if (CONF != 0) {
  const uint prev = k == 0u ? uint(t1[0]) : uint(tin[k - 1u]);
  const device H* hr = hout + ulong(k) * DC;
  const device E* er = emb + ulong(prev) * RC;
  constexpr int NN = int(DC + RC);
  const int start = int(sg) * 1024 + int(lane) * 4;
  float4 c = 0.0f;
  for (int i = 0; i < 32; i += 4) {
    const int idx = start + i * 32;
    if (idx + 4 <= NN) {
      float4 av;
      for (int j = 0; j < 4; ++j) av[j] = idx + j < int(DC) ? static_cast<float>(hr[idx + j]) : static_cast<float>(er[idx + j - int(DC)]);
      c += av * *reinterpret_cast<const device float4*>(cw + idx);
    } else {
      for (int j = 0; j < 4; ++j) {
        const int nidx = idx + j;
        if (nidx < NN) c[j & 3] += (nidx < int(DC) ? static_cast<float>(hr[nidx]) : static_cast<float>(er[nidx - int(DC)])) * cw[nidx];
      }
    }
  }
  float sum = c[0] + c[1] + c[2] + c[3];
  sum = metal::simd_sum(sum);
  if (lane == 0) smem[sg] = sum;
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (tid < 16u) {
    sum = smem[tid];
    sum = metal::simd_sum(sum);
    if (tid == 0) conf[k] = sum + 0.0f;
  }
}
