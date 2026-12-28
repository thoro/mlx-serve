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
// A wait of over 1,024 looks, by one thread a group: the most looks in `late[128]`. The first group of a launch to end behind 10 ms, at
// 0.41 us a look, counts the launch in `late[129]`, behind 100 in `late[130]` and 500 in `late[131]`; `wait[64]` holds the last one's value.
inline void mlxserve_waited(device uint* wait, uint value, device uint* late, uint looks) {
  device metal::atomic_uint* longest = (device metal::atomic_uint*)(late + 128);
  metal::atomic_fetch_max_explicit(longest, looks, metal::memory_order_relaxed);
  if (looks < 24400u) return;
  if (metal::atomic_fetch_max_explicit((device metal::atomic_uint*)(wait + 64), value, metal::memory_order_relaxed) >= value) return;
  metal::atomic_fetch_add_explicit(longest + 1, 1u, metal::memory_order_relaxed);
  if (looks >= 244000u) metal::atomic_fetch_add_explicit(longest + 2, 1u, metal::memory_order_relaxed);
  if (looks >= 1220000u) metal::atomic_fetch_add_explicit(longest + 3, 1u, metal::memory_order_relaxed);
}
// One thread a group, then `threadgroup_barrier(mem_device)` and `mlxserve_fence_system()` in every thread. After `late[64]` looks
// (0: never) it gives up and says so in `late[0]`, for good: all other waits end then too, their values are void, and the CPU, which
// looks there before it sends or reads anything, stops. So it does when the host's beat, `late[65]`, stays the same for `late[66]`
// looks: this process is stopped (0: nobody beats). All these words are looked at only in every 1,024th look at a value not there.
inline void mlxserve_wait(device uint* wait, uint value, device uint* late) {
  if (value == 0) return;
  volatile coherent(system) device uint* late_words = (volatile coherent(system) device uint*)late;
  uint n = 1, beat = 0, since = 0;
  for (;; ++n) {
    mlxserve_fence_system();
    if (*(const volatile coherent(system) device uint*)wait >= value) break;
    if ((n & 1023u) != 0) continue;
    if (late_words[0] != 0) return;
    const uint now = late_words[65];
    if (now == 0 || now != beat) beat = now, since = n;
    const uint limit = late_words[64];
    const bool stopped = n - since >= late_words[66] && now != 0;
    if (!stopped && (limit == 0 || n < limit)) continue;
    late_words[0] = stopped ? 3 : 1;
    break;
  }
  // Behind the look that saw the value: what the CPU wrote before it comes first for the whole group, not for this thread alone.
  mlxserve_fence_system();
  if (n > 1024u) mlxserve_waited(wait, value, late, n);
}
// Element `i` behind the wait, past the caches: nothing of the launch may read `x` in any other way.
template <typename T>
inline T mlxserve_wait_get(const device T* x, uint i) {
  return as_type<metal::vec<T, 2>>(((const volatile coherent(system) device uint*)x)[i >> 1])[i & 1u];
}
#endif
#pragma METAL internals : disable
