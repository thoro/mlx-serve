// dec_moe_fp4_twin_sum_apart: `dec_moe_fp4_twin_sum` where the shared expert's slot sums come in `spart` [R, N]
// (`dec_moe_fp4_twin_shared_down`): the same sum, slot TOPK last.
const uint d = thread_position_in_grid.x;
const uint r = thread_position_in_grid.y;
if (d >= uint(N)) return;
float s = 0.0f;
for (int j = 0; j < TOPK; ++j) s += parts[(r * (TOPK + 1) + j) * N + d];
s += spart[r * N + d];
const float y = float(T(s));
for (int h = 0; h < HC; ++h) {
  float a = 0.0f;
  for (int j = 0; j < HC; ++j) a = metal::fma(comb[(r * HC + j) * HC + h], float(res[(r * HC + j) * N + d]), a);
  out[(r * HC + h) * N + d] = T(metal::fma(post[r * HC + h], y, a));
}
