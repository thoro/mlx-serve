// A kernel that hands its values to the CPU, or takes them from it, inside its own launch (patches/mlx-metal-fence-inside.patch).
// MLX gives it `Y_fence_ring` or `X_fence_wait` and a value; 0: nothing crosses, and MLX orders the launches as ever. The fences
// and the coherent words are those of MLX's fence.metal. Metal promises the order between the groups; that the CPU sees the
// words in it is observed, there as here.
#pragma METAL internals : enable
#ifndef __METAL_MEMORY_SCOPE_SYSTEM__
#define __METAL_MEMORY_SCOPE_SYSTEM__ 3
#endif
#ifndef MLXSERVE_FENCE_INSIDE
#define MLXSERVE_FENCE_INSIDE
inline void mlxserve_fence_system() {
  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, static_cast<metal::thread_scope>(__METAL_MEMORY_SCOPE_SYSTEM__));
}
// Two neighbours of 2 bytes, the first at an even place: whole words, past the caches. Every value that crosses goes this way.
template <typename T>
inline void mlxserve_ring_put(device T* y, T a, T b) {
  *(volatile coherent(system) device uint*)y = as_type<uint>(metal::vec<T, 2>(a, b));
}
// One thread of each of the launch's `groups` groups, behind all of its group's puts: the last to come writes the value.
inline void mlxserve_ring(device uint* ring, uint value, uint groups) {
  if (value == 0) return;
  mlxserve_fence_system();
  device metal::atomic_uint* count = (device metal::atomic_uint*)(ring + 64);
  if (metal::atomic_fetch_add_explicit(count, 1u, metal::memory_order_relaxed) + 1u != groups) return;
  metal::atomic_store_explicit(count, 0u, metal::memory_order_relaxed);
  mlxserve_fence_system();
  *(volatile coherent(system) device uint*)ring = value;
  mlxserve_fence_system();
}
// One thread a group, then `threadgroup_barrier(mem_device)` and `mlxserve_fence_system()` in every thread. Without a limit, as
// MLX's own wait: a limit would let wrong values through where the link stands still.
inline void mlxserve_wait(const device uint* wait, uint value) {
  if (value == 0) return;
  do mlxserve_fence_system();
  while (*(const volatile coherent(system) device uint*)wait < value);
  // Behind the look that saw the value: what the CPU wrote before it comes first for the whole group, not for this thread alone.
  mlxserve_fence_system();
}
// Element `i` behind the wait, past the caches: nothing of the launch may read `x` in any other way.
template <typename T>
inline T mlxserve_wait_get(const device T* x, uint i) {
  return as_type<metal::vec<T, 2>>(((const volatile coherent(system) device uint*)x)[i >> 1])[i & 1u];
}
#endif
#pragma METAL internals : disable
