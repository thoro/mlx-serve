// dec_moe_fp4_twin_shared_up: the shared expert's items of `dec_moe_fp4_twin_up` as their own launch, which needs no
// route and so runs beside the router: `out` [R, N] is slot TOPK of each row, a pass of RG rows an item.
const uint lane = thread_index_in_simdgroup;
const uint R = x_shape[0];
const float l = lim[0];
constexpr uint CB = uint(N) / uint(CS);
const uint sgs = threadgroups_per_grid.x * simdgroups_per_threadgroup;
for (uint item = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup; item < ((R + RG - 1) / RG) * CB; item += sgs) {
  const uint r0 = (item / CB) * RG;
  dec_twin_up_shared_m<RG, CS, K, N, 0, T>(sw, sscales, (item % CB) * uint(CS), x, r0, l, out, lane, min(R - r0, uint(RG)));
}
