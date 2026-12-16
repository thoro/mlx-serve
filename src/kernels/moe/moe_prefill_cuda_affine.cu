// The sorted expert GEMM over an affine bank: y [R, N] = x rows of expert e against its N weight rows of BITS-bit
// codes (w [E, N, K * BITS / 32] u32, one little-endian bit stream a row), scales s and biases z [E, N, K / GS].
// Grid (256 * N / 128, E, splits) as the fp bank's kernel; the tile is `msv_expert_tile`'s affine arm.
extern __shared__ __align__(128) uint8_t smem[];
__shared__ int range[2];
const uint32_t e = blockIdx.y;
// Dense projections share one bank across all rows.
if constexpr (!DENSE) msv_expert_range(inds, inds_shape[0], e, range);
const int begin = DENSE ? 0 : range[0], end = DENSE ? x_shape[0] : range[1];
// The exact path uses MLX's 8-bit mat-vec order. One warp reuses each dequantized vector
// across four rows of the expert, with eight f32 sums per lane and per row.
if constexpr (MATVEC) {
  namespace cg = cooperative_groups;
  auto warp = cg::tiled_partition<32>(cg::this_thread_block());
  const int lane = warp.thread_rank();
  const int col = blockIdx.x * 8 + threadIdx.x / 32;
  const long row = (long)e * N + col;
  for (int r = begin + blockIdx.z * 4; r < end; r += gridDim.z * 4) {
    float sums[4][8] = {};
    #pragma unroll 1
    for (int k = lane * 8; k < K; k += 256) {
      const uint2 codes = *reinterpret_cast<const uint2*>(w + (row * K + k) / 4);
      const long g = row * (K / GS) + k / GS;
      const float scale = float(s[g]), bias = float(z[g]);
      float weights[8];
      #pragma unroll
      for (int j = 0; j < 8; ++j)
        weights[j] = float(__float2bfloat16_rn(float(reinterpret_cast<const uint8_t*>(&codes)[j]) * scale + bias));
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const long a = r + i < end ? r + i : r;
        const uint4 values = *reinterpret_cast<const uint4*>(x + a * K + k);
        #pragma unroll
        for (int j = 0; j < 8; ++j)
          sums[i][j] = __fmaf_rn(float(reinterpret_cast<const T*>(&values)[j]), weights[j], sums[i][j]);
      }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float sum = 0;
      #pragma unroll
      for (int j = 0; j < 8; ++j) sum = __fadd_rn(sum, sums[i][j]);
      const float v = cg::reduce(warp, sum, cg::plus<float>());
      if (lane == 0 && r + i < end) y[(long)(r + i) * N + col] = __float2bfloat16_rn(v);
    }
  }
  return;
}
const long n0 = (long)e * N + blockIdx.x * 128;
// Discarded columns read the first valid row of the tile.
auto row = [&](int r) { return N % 128 != 0 && blockIdx.x * 128 + r >= N ? 0 : r; };
const uint8_t* wb = reinterpret_cast<const uint8_t*>(w) + n0 * (K * BITS / 8);
for (int r0 = begin + (int)blockIdx.z * 64; r0 < end; r0 += (int)gridDim.z * 64) {
  const int mv = end - r0 < 64 ? end - r0 : 64;
  float acc[2][4][4];
  msv_expert_tile<4, K, BDEP, STG, T, BITS, GS, VEC>(smem, nullptr, mv,
      [&](int row) { return x + (long)(MAPPED ? rows[r0 + row] : r0 + row) * K; },
      [&](int r) { return wb + (long)row(r) * (K * BITS / 8); },
      [&](int r) { return msv_affine_row<S>{s + (n0 + row(r)) * (K / GS), z + (n0 + row(r)) * (K / GS)}; }, acc);
  msv_tile_store<(N % 128 != 0)>(y, acc, r0, mv, N, blockIdx.x * 128);
}
