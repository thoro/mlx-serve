// dec_moe_fp4_twin_plan: a decode batch's routes (`inds` [R, TOPK], ids below E) expert-major, for the twin's passes,
// over S = R * TOPK slots. plan[0] = V, the entries: each routed expert's slots in runs of SPAN, in expert order;
// plan[1 + v] (v = 0..V) the first slot of entry v, then S, zeros past it up to plan[1 + S]; plan[2 + S + i] the slots
// (r * TOPK + j), expert by expert, each in slot order. FAST: a slot's thread counts its expert and marks its row in
// the expert's bits, so a slot's place is a popcount and no thread walks every slot (an expert a row routes to twice
// keeps the walk); 0: a thread an expert walks the slots. ONE: an expert of at most ONE slots is one entry (0: none).
// EVEN: an expert's entries are near-equal (the first ones a slot larger), not runs of SPAN and a rest.
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint n = inds_shape[0] * TOPK;
threadgroup uint keys[NMAX];
threadgroup uint first[E];
threadgroup uint2 sums[TPG / 32];
// An expert's slots and the rows that route to it (FAST).
constexpr uint BW = (uint(NMAX) / uint(TOPK) + 31) / 32;
threadgroup atomic_uint held[FAST != 0 ? E : 1];
threadgroup atomic_uint rbits[FAST != 0 ? E * BW : 1];
if (FAST != 0) {
  for (uint e = tid; e < uint(E); e += TPG) {
    atomic_store_explicit(&held[e], 0u, memory_order_relaxed);
    for (uint b = 0; b < BW; ++b) atomic_store_explicit(&rbits[e * BW + b], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
for (uint i = tid; i < n; i += TPG) {
  const uint key = inds[i];
  keys[i] = key;
  if (FAST != 0 && key < uint(E)) {
    const uint r = i / TOPK;
    atomic_fetch_add_explicit(&held[key], 1u, memory_order_relaxed);
    atomic_fetch_or_explicit(&rbits[key * BW + (r >> 5)], 1u << (r & 31u), memory_order_relaxed);
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
uint2 total = uint2(0);
for (uint base = 0; base < uint(E); base += TPG) {
  const uint e = base + tid;
  uint c = 0;
  if (e < uint(E)) {
    if (FAST != 0) {
      c = atomic_load_explicit(&held[e], memory_order_relaxed);
    } else {
      for (uint i = 0; i < n; ++i) c += uint(keys[i] == e);
    }
  }
  const uint2 v = uint2(c, ONE != 0 && c <= uint(ONE) ? min(c, 1u) : (c + SPAN - 1) / SPAN);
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
    for (uint j = 0; j < v.y; ++j) plan[1 + at.y + j] = at.x + (EVEN != 0 ? j * (c / v.y) + min(j, c % v.y) : j * SPAN);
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
  if (FAST != 0) {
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
  } else {
    for (uint j = 0; j < i; ++j) pos += uint(keys[j] == key);
  }
  plan[2 + n + pos] = i;
}
// Slots an id of E or more left (never a router's).
for (uint i = total.x + tid; i < n; i += TPG) plan[2 + n + i] = 0;
