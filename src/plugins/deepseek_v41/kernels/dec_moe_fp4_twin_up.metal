// dec_moe_fp4_twin_up: `dec_moe_fp4_up` over up to 64 rows, expert-major. Item u * N + column: u = 0 the shared expert
// over every row, u = 1..U the plan's experts over their slots. The grid's simdgroups take the items in turn; a pass
// decodes a column's codes once for up to RG rows.
const uint lane = thread_index_in_simdgroup;
const uint R = x_shape[0];
const uint U = plan[0];
const float l = lim[0];
const uint sgs = threadgroups_per_grid.x * simdgroups_per_threadgroup;
for (uint item = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup; item < (U + 1) * uint(N); item += sgs) {
  const uint u = item / uint(N);
  const uint n = item % uint(N);
  if (u == 0) {
    for (uint r0 = 0; r0 < R; r0 += RG) dec_twin_up_shared_m<RG, K, N, TOPK, T>(sw, sscales, n, x, r0, l, out, lane, min(R - r0, uint(RG)));
    continue;
  }
  const uint s0 = plan[u], s1 = plan[u + 1];
  const size_t row = size_t(inds[plan[E + 2 + s0]]) * (2 * N) + n;
  for (uint s = s0; s < s1; s += RG) {
    const uint m = min(s1 - s, uint(RG));
    uint sl[RG];
    float wt[RG];
    for (uint i = 0; i < uint(RG); ++i) {
      sl[i] = plan[E + 2 + s + min(i, m - 1)];
      wt[i] = wts[sl[i]];
    }
    dec_twin_up_slots_m<RG, K, N, TOPK, T>(w, scales, row, x, sl, wt, l, n, out, lane, m);
  }
}
