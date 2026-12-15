// Keep MLX gemv's accumulation order while sharing the weight loads across verify rows.
using namespace mlx::core::cu;
const int n = w_shape[0], k = w_shape[1], first = blockIdx.y * ROWS;
const int m = x_shape[0] * (x_ndim == 3 ? x_shape[1] : 1) - first;
const int col = (blockIdx.x * 256 + threadIdx.x) / TPR;
const int lane = threadIdx.x % TPR;
float acc[ROWS] = {};
if (col < n) {
  const uint4* wp = reinterpret_cast<const uint4*>(w) + col * (k / 8);
  row_dot_lane<kRowDotDense, ROWS>(wp, nullptr, x + first * k, k, m, k / 8, lane, TPR, acc);
}
#pragma unroll
for (int r = 0; r < ROWS; ++r) {
  for (int d = min(TPR, 32) / 2; d; d >>= 1)
    acc[r] += __shfl_xor_sync(0xffffffff, acc[r], d);
}
if constexpr (TPR > 32) {
  __shared__ float part[ROWS][8];
  const int warp = threadIdx.x / 32;
  if (lane % 32 == 0) {
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) part[r][warp] = acc[r];
  }
  __syncthreads();
  if (lane == 0) {
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      acc[r] = 0;
      for (int i = 0; i < TPR / 32; ++i) acc[r] += part[r][warp + i];
    }
  }
}
if (lane == 0 && col < n) {
  #pragma unroll
  for (int r = 0; r < ROWS; ++r)
    if (r < m) out[(first + r) * n + col] = static_cast<T>(acc[r]);
}
