// One warp per output column. Keep MLX qmv's eight independent sums per lane
// and its reduction tree, sharing the unpacked weights across decode rows.
const int k = x_shape[x_ndim - 1], n = w_shape[0];
const int m = x_shape[0] * (x_ndim == 3 ? x_shape[1] : 1);
const int shift = scales_shape[1] * 64 == k ? 6 : 7;
const int lane = threadIdx.x % 32;
const int col = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
const int first = blockIdx.y * ROWS;
if (col >= n) return;
float wide[ROWS][8] = {};
__nv_bfloat162 narrow[ROWS][4] = {};
for (int t = 8 * lane; t < k; t += 256) {
  const int idx = col * k + t;
  unsigned long long packed;
  if constexpr (BITS == 8) {
    packed = reinterpret_cast<const unsigned long long*>(w)[idx / 8];
  } else {
    const auto* p = reinterpret_cast<const unsigned short*>(w) + (idx / 8) * 3;
    packed = p[0] | ((unsigned long long)p[1] << 16) | ((unsigned long long)p[2] << 32);
  }
  const auto sc = __bfloat162bfloat162(scales[idx >> shift]);
  const auto bi = __bfloat162bfloat162(biases[idx >> shift]);
  __nv_bfloat162 dq[4];
  constexpr int mask = (1 << BITS) - 1;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const auto pair = __floats2bfloat162_rn(float((packed >> (2*i*BITS)) & mask),
                                            float((packed >> ((2*i+1)*BITS)) & mask));
    dq[i] = __hfma2(pair, sc, bi);
  }
  #pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    const uint4 xv = reinterpret_cast<const uint4*>(x)[(min(first + r, m - 1) * k + t) / 8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const auto v = reinterpret_cast<const __nv_bfloat162*>(&xv)[i];
      if constexpr (BITS == 8) {
        const float2 a = __bfloat1622float2(v), b = __bfloat1622float2(dq[i]);
        wide[r][2*i] += a.x * b.x;
        wide[r][2*i+1] += a.y * b.y;
      } else {
        narrow[r][i] = __hfma2(v, dq[i], narrow[r][i]);
      }
    }
  }
}
#pragma unroll
for (int r = 0; r < ROWS; ++r) {
  float sum = 0;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    if constexpr (BITS == 8) sum += wide[r][i];
    else sum += float(reinterpret_cast<__nv_bfloat16*>(narrow[r])[i]);
  }
  #pragma unroll
  for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, d);
  if (lane == 0 && first + r < m) out[(first + r) * n + col] = __float2bfloat16(sum);
}
