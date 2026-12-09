// dec_moe_fp4_twin_plan: a decode batch's routes (`inds` [R, TOPK], ids below E) expert-major, for the twin's passes.
// plan[0] = U, the experts the rows route to; plan[1 + v] (v = 0..U) the first slot of the v-th of them in expert
// order, then R * TOPK, zeros past it; plan[E + 2 + i] the slots (r * TOPK + j), expert by expert, each in slot order.
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint n = inds_shape[0] * TOPK;
threadgroup uint keys[NMAX];
threadgroup uint first[E];
threadgroup uint2 sums[TPG / 32];
for (uint i = tid; i < n; i += TPG) keys[i] = inds[i];
threadgroup_barrier(mem_flags::mem_threadgroup);
uint2 total = uint2(0);
for (uint base = 0; base < uint(E); base += TPG) {
  const uint e = base + tid;
  uint c = 0;
  if (e < uint(E))
    for (uint i = 0; i < n; ++i) c += uint(keys[i] == e);
  const uint2 v = uint2(c, c > 0 ? 1u : 0u);
  const uint2 pre = uint2(simd_prefix_exclusive_sum(v.x), simd_prefix_exclusive_sum(v.y));
  const uint2 tot = uint2(simd_sum(v.x), simd_sum(v.y));
  if (lane == 0) sums[sg] = tot;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint2 at = total + pre;
  for (uint j = 0; j < TPG / 32; ++j) {
    if (j < sg) at += sums[j];
    total += sums[j];
  }
  if (e < uint(E)) {
    first[e] = at.x;
    if (c > 0) plan[1 + at.y] = at.x;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (tid == 0) {
  plan[0] = total.y;
  plan[1 + total.y] = total.x;
}
for (uint v = total.y + 1 + tid; v <= uint(E); v += TPG) plan[1 + v] = 0;
for (uint i = tid; i < n; i += TPG) {
  const uint key = keys[i];
  if (key >= uint(E)) continue;
  uint pos = first[key];
  for (uint j = 0; j < i; ++j) pos += uint(keys[j] == key);
  plan[E + 2 + pos] = i;
}
// Slots an id of E or more left (never a router's).
for (uint i = total.x + tid; i < n; i += TPG) plan[E + 2 + i] = 0;
