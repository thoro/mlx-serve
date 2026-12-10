// A run of RUN query rows shares the picks of its first row (the base). One threadgroup is a row l, one thread a pick:
// where the base holds the pick's key (a binary search of the base's ids; a base not in id order only finds fewer),
// `map` gets its place there, [0, K); else the pick is a miss, `map` gets K + its rank among the row's misses in pick
// order and `miss` its id at that rank. An absent pick (id < 0) is neither (map 0: its reader masks it). `miss` is -1
// past the row's misses. K = 512, a threadgroup of 512 threads.
const int K = picks_shape[1];
const int l = int(thread_position_in_grid.y);
const int i = int(thread_position_in_grid.x);
const uint sg = simdgroup_index_in_threadgroup;
threadgroup uint tot[16];
const device int* base = picks + size_t(l / RUN * RUN) * K;
const int id = picks[size_t(l) * K + i];
int lo = 0, hi = K;
#pragma clang loop unroll(full)
for (int s = 0; s < 10; ++s) {
  const int mid = (lo + hi) >> 1;
  const bool go = lo < hi;
  const bool right = go && base[metal::min(mid, K - 1)] < id;
  lo = right ? mid + 1 : lo;
  hi = (go && !right) ? mid : hi;
}
const bool found = id >= 0 && lo < K && base[metal::min(lo, K - 1)] == id;
const uint missed = (id >= 0 && !found) ? 1u : 0u;
const uint before = metal::simd_prefix_exclusive_sum(missed);
const uint mine = metal::simd_sum(missed);
if (thread_index_in_simdgroup == 0u) tot[sg] = mine;
threadgroup_barrier(mem_flags::mem_threadgroup);
uint off = 0u, n = 0u;
#pragma clang loop unroll(full)
for (uint g = 0u; g < 16u; ++g) {
  const uint t = tot[g];
  off += g < sg ? t : 0u;
  n += t;
}
const uint rank = off + before;
map[size_t(l) * K + i] = found ? lo : (missed != 0u ? int(K + rank) : 0);
if (missed != 0u) miss[size_t(l) * K + rank] = id;
if (uint(i) >= n) miss[size_t(l) * K + i] = -1;
