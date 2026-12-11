// A tensor rank's best of one Markov step (spec/markov.zig `chainShard`), as the op chain hands it to the gather:
// (MLX's max of the row, MLX's argmax of the row cast to f32 plus LO in f32). One threadgroup of 256 threads.
//   pin  uint32 [NT 2]: the step's (value bits, local index) pair a threadgroup
//   best f32 [1, 2]: the value (a NaN as MLX's max writes it; a zero of either sign: the gather only compares it) and id
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const uint tid = thread_index_in_threadgroup;
constexpr uint NTC = uint(NT);
threadgroup float t_v[8];
threadgroup uint t_i[8];
float bv = -metal::numeric_limits<float>::infinity();
uint bi = DSV41_MK_NONE;
for (uint j = tid; j < NTC; j += 256u) {
  const float v = as_type<float>(pin[2u * j]);
  const uint ix = pin[2u * j + 1u];
  if (dsv41_mk_better(v, ix, bv, bi)) {
    bv = v;
    bi = ix;
  }
}
dsv41_mk_simd_best(bv, bi);
if (lane == 0) {
  t_v[sg] = bv;
  t_i[sg] = bi;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (sg == 0) {
  bv = lane < 8u ? t_v[lane] : -metal::numeric_limits<float>::infinity();
  bi = lane < 8u ? t_i[lane] : DSV41_MK_NONE;
  dsv41_mk_simd_best(bv, bi);
  if (lane == 0) {
    best[0] = metal::isnan(bv) ? NAN : bv;
    best[1] = static_cast<float>(bi) + static_cast<float>(LO);
  }
}
