threadgroup bfloat eight[2 * RPS];
const uint sg = thread_position_in_threadgroup.y;
if (lane < uint(RPS)) eight[sg * RPS + lane] = bfloat(acc[lane]);
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (thread_index_in_threadgroup != 0) return;
for (int j = 0; j < 2 * RPS; j += 2) mlxserve_ring_put(y + row0 + j, eight[j], eight[j + 1]);
mlxserve_ring(y_fence_ring, y_fence_ring_value, threadgroups_per_grid.y);
