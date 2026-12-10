// dec_moe_fp4_twin_up: `dec_moe_fp4_up` over up to 64 rows, expert-major. Item u * (N / CS) + column block: u < SG the
// shared expert (SPLIT: a pass of RG rows an item, else one item over every row), then the plan's entries over their
// slots. The grid's simdgroups take the items in turn; a pass decodes CS columns' codes once for up to RG rows.
const uint lane = thread_index_in_simdgroup;
const uint R = x_shape[0];
const uint S = R * TOPK;
const uint V = plan[0];
// SHARED 0 (a bench's probe): the shared expert's slot is left unwritten.
const uint SG = !SHARED ? 0 : SPLIT ? (R + RG - 1) / RG : 1;
const float l = lim[0];
constexpr uint CB = uint(N) / uint(CS);
const uint sgs = threadgroups_per_grid.x * simdgroups_per_threadgroup;
for (uint item = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup; item < (V + SG) * CB; item += sgs) {
  uint u = item / CB;
  // MIX: the shared expert's passes sit evenly among the entries, not ahead of them (unit p is shared pass p / ST
  // where ST divides p); `u` is then again a shared pass (below SG) or SG + an entry.
  if (MIX != 0 && SG != 0) {
    const uint ST = max((V + SG) / SG, 1u);
    u = (u % ST == 0 && u / ST < SG) ? u / ST : SG + u - min(SG, (u + ST - 1) / ST);
  }
  const uint n0 = (item % CB) * uint(CS);
  if (u < SG) {
    const uint r1 = SPLIT ? min(R, (u + 1) * RG) : R;
    // SX: the shared pass reads a row's x once for its CS columns; 2: its sums take their products in turn.
    for (uint r0 = u * RG; r0 < r1; r0 += RG) {
      if (SX != 0) {
        dec_twin_up_shared_x_m<RG, CS, SX == 2, K, N, TOPK, T>(sw, sscales, n0, x, r0, l, out, lane, min(r1 - r0, uint(RG)));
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
