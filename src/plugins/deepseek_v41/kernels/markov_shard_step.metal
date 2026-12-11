// Step K of a tensor rank's DSpark Markov chain (spec/markov.zig `chainShard`): row K of this rank's head logits plus the
// bigram bias of the token before it over this rank's markov_head rows, and that row's argmax as the threadgroups' bests
// (local indices). NT threadgroups of 256 threads; T the activation dtype (markov_head's), E markov_embed's.
//   lg   f32 [B, V]: this rank's head logits (V its rows)
//   emb  E [vocab, R]: markov_embed (every rank's whole); mh T [V, R]: this rank's markov_head rows
//   t1   int32 [1]: the token before step 0
//   gin  f32 [S, 2]: step K - 1's gathered (value, id) a rank (a placeholder at K = 0)
//   tin  int32 [K - 1]: steps 0..K-2's tokens (a placeholder at K <= 1)
//   pout uint32 [NT 2]: this step's (value bits, local index) pair a threadgroup
//   tout int32 [K]: steps 0..K-1's tokens (unwritten at K = 0)
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const uint tid = thread_index_in_threadgroup, tg = threadgroup_position_in_grid.x;
constexpr uint SGN = 8u;
constexpr uint NTC = uint(NT), KC = uint(K), VC = uint(V), RC = uint(R), SC = uint(S);
constexpr uint Q = VC / 4u;
constexpr uint NS = NTC * SGN;
constexpr uint NI = RC / 128u;
threadgroup float t_v[SGN];
threadgroup uint t_i[SGN];
// The token before this step: t1, or the best of the ranks' pairs (MLX's argmax over the ranks' values, the lower rank
// first: rank r's ids are below rank r + 1's, so the lower id).
uint prev;
if (KC == 0u) {
  prev = uint(t1[0]);
} else {
  float pv = -metal::numeric_limits<float>::infinity();
  prev = DSV41_MK_NONE;
  for (uint r = 0; r < SC; ++r) {
    const float v = gin[2u * r];
    const uint ix = uint(gin[2u * r + 1u]);
    if (dsv41_mk_better(v, ix, pv, prev)) {
      pv = v;
      prev = ix;
    }
  }
}
// The tokens so far ride along, so the last kernel reads them from one array.
if (KC > 0u && tg == 0u && tid < KC) tout[tid] = tid + 1u < KC ? tin[tid] : int(prev);
// The GEMV's vector, as MLX reads it: markov_embed's row cast to the activation dtype, read as float.
const device E* er = emb + ulong(prev) * RC;
float vc[NI][4];
for (uint it = 0; it < NI; ++it)
  for (uint tn = 0; tn < 4u; ++tn) vc[it][tn] = static_cast<float>(static_cast<T>(er[it * 128u + lane * 4u + tn]));
// The rows as markov_step.metal sums them (MLX's gemv_<T>_bm8_bn1_sm1_sn32_tm4_tn4 over this rank's rows: a row's sum
// does not depend on how many rows the matrix has), plus the logits row in f32, and the threadgroup's best.
const uint gs = tg * SGN + sg;
float bv = -metal::numeric_limits<float>::infinity();
uint bi = DSV41_MK_NONE;
for (uint q = gs; q < Q; q += NS) {
  const uint r0 = 4u * ((ZZ != 0 && (KC & 1u) != 0u) ? (Q - 1u - q) : q);
  const device T* mr = mh + ulong(r0) * RC;
  float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint it = 0; it < NI; ++it) {
    for (uint tm = 0; tm < 4u; ++tm) {
      T inter[4];
      for (uint tn = 0; tn < 4u; ++tn) inter[tn] = mr[tm * RC + it * 128u + lane * 4u + tn];
      for (uint tn = 0; tn < 4u; ++tn) result[tm] += inter[tn] * vc[it][tn];
    }
  }
  for (uint tm = 0; tm < 4u; ++tm)
    for (ushort sn = 16; sn >= 1; sn >>= 1) result[tm] += metal::simd_shuffle_down(result[tm], sn);
  if (lane == 0) {
    for (uint tm = 0; tm < 4u; ++tm) {
      const float v = lg[KC * VC + r0 + tm] + static_cast<float>(static_cast<T>(result[tm]));
      if (dsv41_mk_better(v, r0 + tm, bv, bi)) {
        bv = v;
        bi = r0 + tm;
      }
    }
  }
}
if (lane == 0) {
  t_v[sg] = bv;
  t_i[sg] = bi;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (sg == 0) {
  bv = lane < SGN ? t_v[lane] : -metal::numeric_limits<float>::infinity();
  bi = lane < SGN ? t_i[lane] : DSV41_MK_NONE;
  dsv41_mk_simd_best(bv, bi);
  if (lane == 0) {
    pout[2u * tg] = as_type<uint>(bv);
    pout[2u * tg + 1u] = bi;
  }
}
