// The numbers of prefill_route_scan from one group of 1024 threads: a SIMD group takes E / 32 experts, a lane every 32nd block of ids.
constexpr uint SLICE = E / 32, FOURS = SLICE / 4;
threadgroup uint before[32];
const uint lane = thread_index_in_simdgroup, slice = simdgroup_index_in_threadgroup;
const uint nb = uint(counts_shape[0]) / E;
uint4 run[FOURS];
#pragma clang loop unroll(full)
for (uint i = 0; i < FOURS; ++i) run[i] = uint4(0);
for (uint b = lane; b < nb; b += 32) {
  const device packed_uint4* row = (const device packed_uint4*)(counts + b * E + slice * SLICE);
#pragma clang loop unroll(full)
  for (uint i = 0; i < FOURS; ++i) run[i] += uint4(row[i]);
}
// From each expert's total to what lies before it in the slice.
uint all = 0;
#pragma clang loop unroll(full)
for (uint i = 0; i < FOURS; ++i) {
  const uint4 total = simd_sum(run[i]);
  run[i] = all + uint4(0, total.x, total.x + total.y, total.x + total.y + total.z);
  all = run[i].w + total.w;
}
if (lane == 0) before[slice] = all;
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint base = simd_sum(lane < slice ? before[lane] : 0u);
#pragma clang loop unroll(full)
for (uint i = 0; i < FOURS; ++i) run[i] += base;
for (uint first = 0; first < nb; first += 32) {
  const uint b = first + lane;
  const bool live = b < nb;
  const uint at = b * E + slice * SLICE;
#pragma clang loop unroll(full)
  for (uint i = 0; i < FOURS; ++i) {
    const uint4 n = live ? uint4(((const device packed_uint4*)(counts + at))[i]) : uint4(0);
    const uint4 here = run[i] + simd_prefix_exclusive_sum(n);
    if (live) ((device packed_uint4*)(offsets + at))[i] = here;
    run[i] = simd_broadcast(here + n, 31);
  }
}
