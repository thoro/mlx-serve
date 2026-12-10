// dec_moe_fp4_twin_down: `dec_moe_fp4_down`'s slot sums over up to 64 rows, expert-major, into `parts`
// [R * (TOPK + 1), N] (f32, a row per slot of `x`). Item u * (N / (NC DC)) + column block: u < SG the shared expert
// over every row's last slot (SPLIT: a pass of RG rows an item), then the plan's entries over their slots; a lane
// sums DC columns of up to RG slots a pass.
const uint lane = thread_index_in_simdgroup;
const uint R = x_shape[0];
const uint S = R * TOPK;
const uint V = plan[0];
// SHARED 0 (a bench's probe): the shared expert's slot is left unwritten. SRG: rows a shared pass (RG a routed one).
const uint SG = !SHARED ? 0 : SPLIT ? (R + SRG - 1) / SRG : 1;
constexpr uint CB = uint(N) / uint(NC * DC);
const uint sgs = threadgroups_per_grid.x * simdgroups_per_threadgroup;
// The items in runs of V + SG (MIX 1-4): a column block's SG shared passes, then V routed items, column block by
// column block over every entry (MIX 1, 4) or entry by entry (2, 3); MIX 0 takes every shared item first, then the
// routed ones entry by entry. The same items in every order.
// DUS (MIX 2): the routed items dealt from DUS streams of equal length, spt items at a time from each in turn, so
// items of DUS regions of the plan's entries run side by side; a run's routed part takes LR of them.
constexpr bool CBM = MIX == 1 || MIX == 4, EVEN = MIX >= 3;
const uint spt = simdgroups_per_threadgroup, RI = V * CB;
const uint LS = (RI + DUS * spt - 1) / (DUS * spt) * spt, LR = MIX == 2 ? (DUS * LS + CB - 1) / CB : V;
const uint EN = SG + LR;
for (uint item = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup; item < EN * CB; item += sgs) {
  const uint b = item / EN, o = item % EN, j = b * LR + o - SG, c = j / spt;
  const uint ri = MIX == 2 ? (c % DUS) * LS + (c / DUS) * spt + j % spt : j;
  if (MIX == 2 && o >= SG && (j >= DUS * LS || ri >= RI)) continue;
  const uint u = MIX == 0 ? item / CB : (o < SG || CBM) ? o : SG + ri / CB;
  const uint cb = MIX == 0 ? item % CB : (o < SG || CBM) ? b : ri % CB;
  const uint d0 = cb * uint(NC * DC);
  uint xr[RG];
  if (u < SG) {
    // SWIDE: the shared pass's lanes take 2 DC columns each, so half its items take two column blocks: the first
    // half (MIX 0-2) or the even ones (MIX 3, 4: spread over every run).
    if (SWIDE != 0 && (EVEN ? (cb & 1u) != 0 : cb >= CB / 2)) continue;
    const uint ds = (EVEN ? cb : 2 * cb) * uint(NC * DC);
    const uint r1 = SPLIT ? min(R, (u + 1) * SRG) : R;
    uint xs[SRG];
    for (uint r0 = u * SRG; r0 < r1; r0 += SRG) {
      const uint m = min(r1 - r0, uint(SRG));
      for (uint i = 0; i < uint(SRG); ++i) xs[i] = (r0 + min(i, m - 1)) * (TOPK + 1) + TOPK;
      if (SWIDE != 0) {
        dec_twin_down_m<SRG, 2 * DC, K, N, NC, T>(true, sw, sscales, 0, ds, x, xs, parts, lane, m);
      } else {
        dec_twin_down_m<SRG, DC, K, N, NC, T>(true, sw, sscales, 0, d0, x, xs, parts, lane, m);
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
