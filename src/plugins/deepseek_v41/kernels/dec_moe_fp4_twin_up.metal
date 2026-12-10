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
const uint G = threadgroups_per_grid.x, spt = simdgroups_per_threadgroup, tg = threadgroup_position_in_grid.x;
// FAT: F threadgroups spread over the grid take the shared expert, a simdgroup a column block and every pass of it (its
// codes read once, x shared by the threadgroup's passes); the others the routed items. Else SMIX: 0 the shared items
// first; 1 in runs of V + SG items, a column block's SG passes then V routed items; 2 the same runs with the shared
// items in their order of 0 (a pass's column blocks side by side).
const uint F = (CB + spt - 1) / spt, D = max(1u, G / F);
const bool fat = FAT != 0 && SG != 0 && G >= 4 * F;
const bool mine = fat && tg % D == D / 2 && tg / D < F;
const uint cbf = (tg / D) * spt + simdgroup_index_in_threadgroup;
const uint nf = tg > D / 2 ? min(F, (tg - D / 2 - 1) / D + 1) : 0;
// US: the routed items in US streams of equal length, a threadgroup's spt items from one stream, so items of US
// regions of the plan's entries run side by side. 1: one stream, the plan's order.
const uint RI = V * CB, L = (RI + US * spt - 1) / (US * spt) * spt;
const uint W = V + SG;
const uint first = mine ? 0 : (fat ? tg - nf : tg) * spt + simdgroup_index_in_threadgroup;
const uint stride = mine ? 1 : (fat ? G - F : G) * spt;
const uint total = mine ? (cbf < CB ? SG : 0) : fat ? US * L : SMIX == 0 ? SG * CB + US * L : W * CB;
for (uint item = first; item < total; item += stride) {
  uint u, n0;
  // The routed item ri (entry-major) of virtual routed item v.
  uint v = fat ? item : SMIX == 0 ? item - SG * CB : 0;
  if (mine) {
    u = item;
    n0 = cbf * uint(CS);
  } else if (!fat && SMIX != 0) {
    const uint b = item / W, o = item % W, j = b * V + o - SG, i = b * SG + o;
    u = o < SG ? (SMIX == 1 ? o : i / CB) : SG + j / CB;
    n0 = (o < SG ? (SMIX == 1 ? b : i % CB) : j % CB) * uint(CS);
  } else if (!fat && item < SG * CB) {
    u = item / CB;
    n0 = (item % CB) * uint(CS);
  } else {
    const uint c = v / spt, ri = (c % US) * L + (c / US) * spt + v % spt;
    if (ri >= RI) continue;
    u = SG + ri / CB;
    n0 = (ri % CB) * uint(CS);
  }
  if (u < SG) {
    const uint r1 = SPLIT ? min(R, (u + 1) * SRG) : R;
    for (uint r0 = u * SRG; r0 < r1; r0 += SRG) dec_twin_up_shared_m<SRG, CS, K, N, TOPK, T>(sw, sscales, n0, x, r0, l, out, lane, min(r1 - r0, uint(SRG)), PE != 0);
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
    dec_twin_up_slots_m<RG, CS, K, N, TOPK, T>(w, scales, row, x, sl, wt, l, n0, out, lane, m, PE != 0);
  }
}
