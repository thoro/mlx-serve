// dec_moe_fp4_twin_plan: a decode batch's routes (`inds` [R, TOPK], ids below E) expert-major, for the twin's passes,
// over S = R * TOPK slots. plan[0] = V, the entries: each routed expert's slots in runs of SPAN, in expert order;
// plan[1 + v] (v = 0..V) the first slot of entry v, then S, zeros past it up to plan[1 + S]; plan[2 + S + i] the slots
// (r * TOPK + j), expert by expert, each in slot order. FAST 0: a thread an expert counts its slots; 1: a thread a slot
// ranks it among its expert's; 2: a simdgroup a slot does, a lane every 32nd key; 3: a slot's thread counts its expert
// and marks its row in the expert's bits, so a slot's place is a popcount (an expert a row routes to twice keeps the
// walk).
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint n = inds_shape[0] * TOPK;
threadgroup uint keys[NMAX];
threadgroup uint first[E];
threadgroup uint2 sums[TPG / 32];
// A slot's rank among its expert's slots; an expert's first slot leaves the expert's count (FAST 1, 2).
threadgroup uint rank[FAST == 1 || FAST == 2 ? NMAX : 1];
threadgroup uint cnt[FAST == 1 || FAST == 2 ? E : 1];
// An expert's slots and the rows that route to it (FAST 3).
constexpr uint BW = (uint(NMAX) / uint(TOPK) + 31) / 32;
threadgroup atomic_uint held[FAST == 3 ? E : 1];
threadgroup atomic_uint rbits[FAST == 3 ? E * BW : 1];
if (FAST == 1 || FAST == 2)
  for (uint e = tid; e < uint(E); e += TPG) cnt[e] = 0;
if (FAST == 3) {
  for (uint e = tid; e < uint(E); e += TPG) {
    atomic_store_explicit(&held[e], 0u, memory_order_relaxed);
    for (uint b = 0; b < BW; ++b) atomic_store_explicit(&rbits[e * BW + b], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
for (uint i = tid; i < n; i += TPG) {
  const uint key = inds[i];
  keys[i] = key;
  if (FAST == 3 && key < uint(E)) {
    const uint r = i / TOPK;
    atomic_fetch_add_explicit(&held[key], 1u, memory_order_relaxed);
    atomic_fetch_or_explicit(&rbits[key * BW + (r >> 5)], 1u << (r & 31u), memory_order_relaxed);
  }
}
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
    if (FAST == 3) {
      c = atomic_load_explicit(&held[e], memory_order_relaxed);
    } else if (FAST != 0) {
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
}
for (uint v = total.y + 1 + tid; v <= n; v += TPG) plan[1 + v] = 0;
for (uint i = tid; i < n; i += TPG) {
  const uint key = keys[i];
  if (key >= uint(E)) continue;
  uint pos = first[key];
  if (FAST == 3) {
    // The rows before this slot's that route here: its place, where each such row routes here once.
    const uint r = i / TOPK;
    uint before = 0, all = 0;
    for (uint b = 0; b < BW; ++b) {
      const uint v = atomic_load_explicit(&rbits[key * BW + b], memory_order_relaxed);
      all += popcount(v);
      before += popcount(b < (r >> 5) ? v : b == (r >> 5) ? (v & ((1u << (r & 31u)) - 1u)) : 0u);
    }
    uint j0 = 0;
    if (all == atomic_load_explicit(&held[key], memory_order_relaxed)) {
      pos += before;
      j0 = i;
    }
    for (uint j = j0; j < i; ++j) pos += uint(keys[j] == key);
  } else if (FAST != 0) {
    pos += rank[i];
  } else {
    for (uint j = 0; j < i; ++j) pos += uint(keys[j] == key);
  }
  plan[2 + n + pos] = i;
}
// Slots an id of E or more left (never a router's).
for (uint i = total.x + tid; i < n; i += TPG) plan[2 + n + i] = 0;
