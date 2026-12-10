// dec_moe_fp4_twin_plan: a decode batch's routes (`inds` [R, TOPK], ids below E) expert-major, for the twin's passes,
// over S = R * TOPK slots. plan[0] = V, the entries: each routed expert's slots in runs of SPAN, in expert order;
// plan[1 + v] (v = 0..V) the first slot of entry v, then S, zeros past it up to plan[1 + S]; plan[2 + S + i] the slots
// (r * TOPK + j), expert by expert, each in slot order. FAST 0: a thread an expert counts its slots; 1: a thread a slot
// ranks it among its expert's; 2: a simdgroup a slot does, a lane every 32nd key.
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint n = inds_shape[0] * TOPK;
threadgroup uint keys[NMAX];
threadgroup uint first[E];
threadgroup uint2 sums[TPG / 32];
// A slot's rank among its expert's slots; an expert's first slot leaves the expert's count (FAST).
threadgroup uint rank[NMAX];
threadgroup uint cnt[E];
if (FAST != 0)
  for (uint e = tid; e < uint(E); e += TPG) cnt[e] = 0;
for (uint i = tid; i < n; i += TPG) keys[i] = inds[i];
threadgroup_barrier(mem_flags::mem_threadgroup);
if (FAST == 1) {
  for (uint i = tid; i < n; i += TPG) {
    const uint key = keys[i];
    uint lt = 0;
    for (uint j = 0; j < i; ++j) lt += uint(keys[j] == key);
    uint all = lt;
    for (uint j = i; j < n; ++j) all += uint(keys[j] == key);
    rank[i] = lt;
    if (lt == 0 && key < uint(E)) cnt[key] = all;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
} else if (FAST == 2) {
  for (uint i = sg; i < n; i += TPG / 32) {
    const uint key = keys[i];
    uint lt = 0, ge = 0;
    for (uint j = lane; j < n; j += 32) {
      const uint eq = uint(keys[j] == key);
      lt += j < i ? eq : 0u;
      ge += j < i ? 0u : eq;
    }
    lt = simd_sum(lt);
    ge = simd_sum(ge);
    if (lane == 0) {
      rank[i] = lt;
      if (lt == 0 && key < uint(E)) cnt[key] = lt + ge;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
uint2 total = uint2(0);
for (uint base = 0; base < uint(E); base += TPG) {
  const uint e = base + tid;
  uint c = 0;
  if (e < uint(E)) {
    if (FAST != 0) {
      c = cnt[e];
    } else {
      for (uint i = 0; i < n; ++i) c += uint(keys[i] == e);
    }
  }
  const uint2 v = uint2(c, (c + SPAN - 1) / SPAN);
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
    for (uint j = 0; j < v.y; ++j) plan[1 + at.y + j] = at.x + j * SPAN;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (tid == 0) {
  plan[0] = total.y;
  plan[1 + total.y] = total.x;
  // CTR: two more words at 0, the counters the gate/up and the down take their items off.
  if (CTR != 0) {
    plan[2 + 2 * n] = 0;
    plan[3 + 2 * n] = 0;
  }
}
for (uint v = total.y + 1 + tid; v <= n; v += TPG) plan[1 + v] = 0;
for (uint i = tid; i < n; i += TPG) {
  const uint key = keys[i];
  if (key >= uint(E)) continue;
  uint pos = first[key];
  if (FAST != 0) {
    pos += rank[i];
  } else {
    for (uint j = 0; j < i; ++j) pos += uint(keys[j] == key);
  }
  plan[2 + n + pos] = i;
}
// Slots an id of E or more left (never a router's).
for (uint i = total.x + tid; i < n; i += TPG) plan[2 + n + i] = 0;
