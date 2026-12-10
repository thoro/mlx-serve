const int expert = threadgroup_position_in_grid.x;
const int lane = thread_index_in_simdgroup;
const int first = simdgroup_index_in_threadgroup * NR;
const int rows = x_shape[0], experts = w_shape[0];
threadgroup bfloat16_t gate[D];
for (int i = thread_index_in_threadgroup; i < D; i += 256)
  gate[i] = w[size_t(expert) * D + i];
threadgroup_barrier(mem_flags::mem_threadgroup);
if (first >= rows) return;

float acc[NR] = {};
for (int k = lane * 8; k < D; k += 256) {
  for (int j = 0; j < 8; ++j) {
    const float weight = float(gate[k + j]);
    for (int r = 0; r < NR; ++r)
      if (first + r < rows)
        acc[r] += float(x[size_t(first + r) * D + k + j]) * weight;
  }
}
for (int r = 0; r < NR && first + r < rows; ++r) {
  const float sum = metal::simd_sum(acc[r]);
  if (lane == 0) logits[size_t(first + r) * experts + expert] = sum;
}
