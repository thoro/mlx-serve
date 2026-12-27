threadgroup T four[4];
const float v = simd_sum(acc[0]);
if (lane == 0) four[n & 3] = T(v);
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (thread_index_in_threadgroup != 0) return;
const uint at = threadgroup_position_in_grid.y * 4;
mlxserve_ring_put(y + at, four[0], four[1]);
mlxserve_ring_put(y + at + 2, four[2], four[3]);
mlxserve_ring(y_fence_ring, y_fence_ring_value, threadgroups_per_grid.y);
