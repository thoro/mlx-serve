// dec_moe_fp4_twin_up: `dec_moe_fp4_up` over up to 64 rows, expert-major. Item u * (N / CS) + column block: u < SG the
// shared expert (SPLIT: a pass of RG rows an item, else one item over every row), then the plan's entries over their
// slots. The grid's simdgroups take the items in turn; a pass decodes CS columns' codes once for up to RG rows.
const uint lane = thread_index_in_simdgroup;
const uint R = x_shape[0];
const uint S = R * TOPK;
const uint V = plan[0];
const uint SG = SPLIT ? (R + RG - 1) / RG : 1;
const float l = lim[0];
constexpr uint CB = uint(N) / uint(CS);
const uint sgs = threadgroups_per_grid.x * simdgroups_per_threadgroup;
// STEAL: the simdgroups take the items one at a time off a counter the plan left at 0 (word 2 past its slots), so a
// grid no larger than what the GPU runs at once stays balanced; an item's words do not depend on who takes it.
uint last = ~0u;
for (uint item = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup;; item += sgs) {
  if (STEAL != 0) {
    uint got = 0;
    if (lane == 0) got = atomic_fetch_add_explicit((device atomic_uint*)(plan + 2 + 2 * S), 1u, memory_order_relaxed);
    item = simd_broadcast_first(got);
    // A counter that does not advance would hand out one item for ever: stop instead.
    if (item == last) break;
    last = item;
  }
  if (item >= (V + SG) * CB) break;
  const uint u = item / CB;
  const uint n0 = (item % CB) * uint(CS);
  if (u < SG) {
    const uint r1 = SPLIT ? min(R, (u + 1) * RG) : R;
    // SX: the shared pass reads a row's x once for its CS columns.
    for (uint r0 = u * RG; r0 < r1; r0 += RG) {
      if (SX != 0) {
        dec_twin_up_shared_x_m<RG, CS, K, N, TOPK, T>(sw, sscales, n0, x, r0, l, out, lane, min(r1 - r0, uint(RG)));
      } else {
        dec_twin_up_shared_m<RG, CS, K, N, TOPK, T>(sw, sscales, n0, x, r0, l, out, lane, min(r1 - r0, uint(RG)));
      }
    }
    continue;
  }
  const uint s0 = plan[1 + u - SG], s1 = plan[2 + u - SG];
  const size_t row = size_t(inds[plan[2 + S + s0]]) * (2 * N) + n0;
  for (uint s = s0; s < s1; s += RG) {
    const uint m = min(s1 - s, uint(RG));
    uint sl[RG];
    float wt[RG];
    for (uint i = 0; i < uint(RG); ++i) {
      sl[i] = plan[2 + S + s + min(i, m - 1)];
      wt[i] = wts[sl[i]];
    }
    dec_twin_up_slots_m<RG, CS, K, N, TOPK, T>(w, scales, row, x, sl, wt, l, n0, out, lane, m);
  }
}
