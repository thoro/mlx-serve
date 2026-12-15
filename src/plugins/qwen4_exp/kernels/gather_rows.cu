// Each routed assignment selects a complete 2048-wide token row.
const auto* src = x + rows[blockIdx.x] * 2048;
auto* dst = out + static_cast<long>(blockIdx.x) * 2048;
if ((reinterpret_cast<uintptr_t>(src) & 15) == 0) {
  reinterpret_cast<uint4*>(dst)[threadIdx.x] = reinterpret_cast<const uint4*>(src)[threadIdx.x];
} else {
  #pragma unroll
  for (int i = threadIdx.x; i < 2048; i += 256) dst[i] = src[i];
}
