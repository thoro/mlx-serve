// Match the single-row GEMV warp split while reusing each load across slots.
using namespace mlx::core::cu;
const int lane = threadIdx.x & 31;
const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
const int start = blockIdx.y * ROWS;
const int rows = min(ROWS, x_shape[0] - start);
const uint4* wp = reinterpret_cast<const uint4*>(w + (long)n * K);
float acc[ROWS] = {};
row_dot_lane<kRowDotDense, ROWS>(wp, nullptr, x + start * K, K, rows, K / 8, lane, 32, acc);
#pragma unroll
for (int r = 0; r < ROWS; ++r) {
  for (int off = 16; off > 0; off /= 2)
    acc[r] += __shfl_xor_sync(0xffffffff, acc[r], off);
  if (lane == 0 && r < rows) y[(start + r) * N + n] = static_cast<T>(acc[r]);
}
