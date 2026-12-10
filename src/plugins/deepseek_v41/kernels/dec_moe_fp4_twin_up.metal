// dec_moe_fp4_twin_up: `dec_moe_fp4_up` over up to 64 rows, expert-major. Item u * (N / CS) + column block: u < SG the
// shared expert (SPLIT: a pass of RG rows an item, else one item over every row), then the plan's entries over their
// slots. The grid's simdgroups take the items in turn; a pass decodes CS columns' codes once for up to RG rows.
const uint lane = thread_index_in_simdgroup;
const uint R = x_shape[0];
const uint S = R * TOPK;
const uint V = plan[0];
// SHARED 0 (a bench's probe): the shared expert's slot is left unwritten. SRG: rows a shared pass (RG a routed one).
const uint SG = !SHARED ? 0 : SPLIT ? (R + SRG - 1) / SRG : 1;
const float l = lim[0];
constexpr uint CB = uint(N) / uint(CS);
const uint sgs = threadgroups_per_grid.x * simdgroups_per_threadgroup;
// SMIX 1 takes the items in runs of V + SG: a column block's SG shared passes, then the next V routed items in entry
// order, so the shared work spreads over the launch and its passes of a column block still run side by side.
const uint W = V + SG;
for (uint item = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup; item < W * CB; item += sgs) {
  const uint b = item / W, o = item % W, j = b * V + o - SG;
  const uint u = SMIX == 0 ? item / CB : o < SG ? o : SG + j / CB;
  const uint n0 = (SMIX == 0 ? item % CB : o < SG ? b : j % CB) * uint(CS);
  if (u < SG) {
    const uint r1 = SPLIT ? min(R, (u + 1) * SRG) : R;
    for (uint r0 = u * SRG; r0 < r1; r0 += SRG) dec_twin_up_shared_m<SRG, CS, K, N, TOPK, T>(sw, sscales, n0, x, r0, l, out, lane, min(r1 - r0, uint(SRG)));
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
