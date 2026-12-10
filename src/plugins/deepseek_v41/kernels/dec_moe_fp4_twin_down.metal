// dec_moe_fp4_twin_down: `dec_moe_fp4_down`'s slot sums over up to 64 rows, expert-major, into `parts`
// [R * (TOPK + 1), N] (f32, a row per slot of `x`). Item u * (N / (NC DC)) + column block: u < SG the shared expert
// over every row's last slot (SPLIT: a pass of RG rows an item), then the plan's entries over their slots; a lane
// sums DC columns of up to RG slots a pass.
const uint lane = thread_index_in_simdgroup;
const uint R = x_shape[0];
const uint S = R * TOPK;
const uint V = plan[0];
// SHARED 0 (a bench's probe): the shared expert's slot is left unwritten.
const uint SG = !SHARED ? 0 : SPLIT ? (R + RG - 1) / RG : 1;
constexpr uint CB = uint(N) / uint(NC * DC);
const uint sgs = threadgroups_per_grid.x * simdgroups_per_threadgroup;
for (uint item = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup; item < (V + SG) * CB; item += sgs) {
  uint u = item / CB;
  // MIX: the shared expert's passes sit evenly among the entries, not ahead of them (unit p is shared pass p / ST
  // where ST divides p); `u` is then again a shared pass (below SG) or SG + an entry.
  if (MIX != 0 && SG != 0) {
    const uint ST = max((V + SG) / SG, 1u);
    u = (u % ST == 0 && u / ST < SG) ? u / ST : SG + u - min(SG, (u + ST - 1) / ST);
  }
  const uint d0 = (item % CB) * uint(NC * DC);
  uint xr[RG];
  if (u < SG) {
    // SWIDE: the shared pass's lanes take 2 DC columns each, the first half of its items two column blocks.
    if (SWIDE != 0 && item % CB >= CB / 2) continue;
    const uint ds = 2 * (item % CB) * uint(NC * DC);
    const uint r1 = SPLIT ? min(R, (u + 1) * RG) : R;
    for (uint r0 = u * RG; r0 < r1; r0 += RG) {
      const uint m = min(r1 - r0, uint(RG));
      for (uint i = 0; i < uint(RG); ++i) xr[i] = (r0 + min(i, m - 1)) * (TOPK + 1) + TOPK;
      if (SWIDE != 0) {
        dec_twin_down_m<RG, 2 * DC, K, N, NC, T>(true, sw, sscales, 0, ds, x, xr, parts, lane, m);
      } else {
        dec_twin_down_m<RG, DC, K, N, NC, T>(true, sw, sscales, 0, d0, x, xr, parts, lane, m);
      }
    }
    continue;
  }
  const uint s0 = plan[1 + u - SG], s1 = plan[2 + u - SG];
  const size_t row0 = size_t(inds[plan[2 + S + s0]]) * N + d0;
  for (uint s = s0; s < s1; s += RG) {
    const uint m = min(s1 - s, uint(RG));
    for (uint i = 0; i < uint(RG); ++i) {
      const uint sl = plan[2 + S + s + min(i, m - 1)];
      xr[i] = sl / TOPK * (TOPK + 1) + sl % TOPK;
    }
    dec_twin_down_m<RG, DC, K, N, NC, T>(false, w, scales, row0, d0, x, xr, parts, lane, m);
  }
}
