// dec_moe_fp4_twin_down: `dec_moe_fp4_down`'s slot sums over up to 64 rows, expert-major, into `parts`
// [R * (TOPK + 1), N] (f32, a row per slot of `x`). Item u * (N / (NC DC)) + column block: u < SG the shared expert
// over every row's last slot (SPLIT: a pass of RG rows an item), then the plan's entries over their slots; a lane
// sums DC columns of up to RG slots a pass.
const uint lane = thread_index_in_simdgroup;
const uint R = x_shape[0];
const uint S = R * TOPK;
const uint V = plan[0];
const uint SG = SPLIT ? (R + RG - 1) / RG : 1;
constexpr uint CB = uint(N) / uint(NC * DC);
const uint sgs = threadgroups_per_grid.x * simdgroups_per_threadgroup;
// STEAL: the simdgroups take the items one at a time off a counter the plan left at 0 (word 3 past its slots), so a
// grid no larger than what the GPU runs at once stays balanced; an item's words do not depend on who takes it.
uint last = ~0u;
for (uint item = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup;; item += sgs) {
  if (STEAL != 0) {
    uint got = 0;
    if (lane == 0) got = atomic_fetch_add_explicit((device atomic_uint*)(plan + 3 + 2 * S), 1u, memory_order_relaxed);
    item = simd_broadcast_first(got);
    // A counter that does not advance would hand out one item for ever: stop instead.
    if (item == last) break;
    last = item;
  }
  if (item >= (V + SG) * CB) break;
  const uint u = item / CB;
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
  // WIDE: an entry of at most WIDE slots is one pass with few sums a lane, so its lanes take 2 DC columns each: the
  // first half of its items do two column blocks, the second half none.
  if (WIDE != 0 && s1 - s0 <= uint(WIDE)) {
    constexpr int WM = WIDE > 0 ? WIDE : 1;
    const uint b = item % CB;
    if (b >= CB / 2) continue;
    const uint dw = 2 * b * uint(NC * DC);
    const uint m = s1 - s0;
    uint xw[WM];
    for (uint i = 0; i < uint(WM); ++i) {
      const uint sl = plan[2 + S + s0 + min(i, m - 1)];
      xw[i] = sl / TOPK * (TOPK + 1) + sl % TOPK;
    }
    dec_twin_down_m<WM, 2 * DC, K, N, NC, T>(false, w, scales, size_t(inds[plan[2 + S + s0]]) * N + dw, dw, x, xw, parts, lane, m);
    continue;
  }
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
