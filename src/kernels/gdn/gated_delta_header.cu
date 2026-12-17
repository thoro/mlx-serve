template <int Parts>
__device__ __forceinline__ float gdn_warp_sum(const float (&partial)[Parts]) {
  float v = partial[0];
  if constexpr (Parts == 2) v += partial[1];
  for (int o = 16 / Parts; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
  return v;
}
