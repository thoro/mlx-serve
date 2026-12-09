// dec_moe_fp4_twin_down: `dec_moe_fp4_down`'s slot sums over up to 64 rows, expert-major, into `parts`
// [R * (TOPK + 1), N] (f32, a row per slot of `x`). Item u * (N / (NC DC)) + column block: u = 0 the shared expert over
// every row's last slot, u = 1..U the plan's experts over their slots; a lane sums DC columns of up to RG slots a pass.
const uint lane = thread_index_in_simdgroup;
const uint R = x_shape[0];
const uint U = plan[0];
constexpr uint CB = uint(N) / uint(NC * DC);
const uint sgs = threadgroups_per_grid.x * simdgroups_per_threadgroup;
for (uint item = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup; item < (U + 1) * CB; item += sgs) {
  const uint u = item / CB;
  const uint d0 = (item % CB) * uint(NC * DC);
  uint xr[RG];
  if (u == 0) {
    for (uint r0 = 0; r0 < R; r0 += RG) {
      const uint m = min(R - r0, uint(RG));
      for (uint i = 0; i < uint(RG); ++i) xr[i] = (r0 + min(i, m - 1)) * (TOPK + 1) + TOPK;
      dec_twin_down_m<RG, DC, K, N, NC, T>(true, sw, sscales, 0, d0, x, xr, parts, lane, m);
    }
    continue;
  }
  const uint s0 = plan[u], s1 = plan[u + 1];
  const size_t row0 = size_t(inds[plan[E + 2 + s0]]) * N + d0;
  for (uint s = s0; s < s1; s += RG) {
    const uint m = min(s1 - s, uint(RG));
    for (uint i = 0; i < uint(RG); ++i) {
      const uint sl = plan[E + 2 + s + min(i, m - 1)];
      xr[i] = sl / TOPK * (TOPK + 1) + sl % TOPK;
    }
    dec_twin_down_m<RG, DC, K, N, NC, T>(false, w, scales, row0, d0, x, xr, parts, lane, m);
  }
}
