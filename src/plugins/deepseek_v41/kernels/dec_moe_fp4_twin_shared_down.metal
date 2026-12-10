// dec_moe_fp4_twin_shared_down: the shared expert's items of `dec_moe_fp4_twin_down` as their own launch over
// `dec_moe_fp4_twin_shared_up`'s rows `x` [R, K]: `parts` [R, N] (f32), a pass of RG rows an item. `after` is not read:
// it orders the launch behind the routes, beside the plan.
const uint lane = thread_index_in_simdgroup;
const uint R = x_shape[0];
constexpr uint CB = uint(N) / uint(NC * DC);
const uint sgs = threadgroups_per_grid.x * simdgroups_per_threadgroup;
for (uint item = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup; item < ((R + RG - 1) / RG) * CB; item += sgs) {
  const uint r0 = (item / CB) * RG;
  const uint m = min(R - r0, uint(RG));
  uint xr[RG];
  for (uint i = 0; i < uint(RG); ++i) xr[i] = r0 + min(i, m - 1);
  dec_twin_down_m<RG, DC, K, N, NC, T>(true, sw, sscales, 0, (item % CB) * uint(NC * DC), x, xr, parts, lane, m);
}
