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
// MIX 1 takes the items column block by column block, every entry in turn (0: entry by entry): the same items.
// MIX 2 takes them in runs of V + SG: a column block's SG shared passes, then the next V routed items entry by entry.
// MIX 3 takes 2 where the plan has more than TH entries a thousand slots (spread routes), else 1. MIX 4 takes 2's runs
// with the routed items of each DB entries in turn column block by column block (an expert's passes side by side).
const uint MX = MIX == 3 ? (V * 1000u > S * uint(TH) ? 2u : 1u) : uint(MIX);
const uint EN = V + SG;
for (uint item = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup; item < EN * CB; item += sgs) {
  const uint b = item / EN, o = item % EN, j = b * V + o - SG;
  const uint blk = j / (uint(DB) * CB), bb = max(1u, min(uint(DB), V - blk * uint(DB))), rem = j - blk * uint(DB) * CB;
  const uint u = MX == 1 ? o : MX == 2 ? (o < SG ? o : SG + j / CB) : MX == 4 ? (o < SG ? o : SG + blk * uint(DB) + rem % bb) : item / CB;
  const uint cb = MX == 1 ? b : MX == 2 ? (o < SG ? b : j % CB) : MX == 4 ? (o < SG ? b : rem / bb) : item % CB;
  const uint d0 = cb * uint(NC * DC);
  uint xr[RG];
  if (u < SG) {
    // SWIDE: the shared pass's lanes take 2 DC columns each, the first half of its items two column blocks.
    if (SWIDE != 0 && cb >= CB / 2) continue;
    const uint ds = 2 * cb * uint(NC * DC);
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
