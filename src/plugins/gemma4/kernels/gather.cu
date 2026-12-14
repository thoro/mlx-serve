// Gate and up share a launch at decode, with one input row per top-8 group.
#if PAIRED
if (blockIdx.z) {
  w = w2; sc = sc2; bi = bi2; out = out2;
}
#endif
const auto warp = cg::tiled_partition<32>(cg::this_thread_block());
const int n = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * COLS;
const int start = blockIdx.y * ROWS;
const int end = min(start + ROWS, inds_shape[0]);
using Pair = __nv_bfloat162;
for (int r = start; r < end;) {
  const int expert = inds[r];
  int run = 1;
  while (r + run < end && inds[r + run] == expert) ++run;
  const int row = expert * N + n;
  Pair sums[COLS][ROWS][8];
#pragma unroll
  for (int c = 0; c < COLS; ++c) {
#pragma unroll
    for (int j = 0; j < ROWS; ++j) {
#pragma unroll
      for (int p = 0; p < 8; ++p) sums[c][j][p] = __float2bfloat162_rn(0.f);
    }
  }
  // Limit register pressure for the long projection.
#pragma unroll (ROWS == 1 ? 6 : K == 704 ? 2 : 1)
  for (int base = 0; base < K; base += 512) {
    const int k = base + 16 * warp.thread_rank();
    // MLX gather_qmv keeps 16 bf16 sums per lane and reduces them in order in float.
    if (k < K) {
      Pair xv[ROWS][8];
#pragma unroll
      for (int j = 0; j < ROWS; ++j) {
        const auto* xp = reinterpret_cast<const Pair*>(x + (PAIRED ? r / 8 : min(r + j, end - 1)) * K + k);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const auto v = unsafe_load_vector<4>(xp, i);
#pragma unroll
          for (int p = 0; p < 4; ++p) xv[j][4 * i + p] = v[p];
        }
      }
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        const int offset = (row + c) * K + k;
        const auto words = load_vector<2>(w, offset / 16);
        const auto s = __bfloat162bfloat162(sc[offset / 64]);
        const auto b = __bfloat162bfloat162(bi[offset / 64]);
#pragma unroll
        for (int p = 0; p < 8; ++p) {
          const unsigned int v = (words[p / 4] >> (8 * (p % 4))) & 255u;
          // At bf16 exponent 7 the mantissa encodes integer steps from 128.
          const unsigned int bits = 0x43004300u | ((v | (v << 12)) & 0x000f000fu);
          const auto codes = __hsub2(*reinterpret_cast<const Pair*>(&bits), __float2bfloat162_rn(128.f));
          const auto dq = __hfma2(codes, s, b);
#pragma unroll
          for (int j = 0; j < ROWS; ++j) sums[c][j][p] = __hfma2(xv[j][p], dq, sums[c][j][p]);
        }
      }
    }
  }
#pragma unroll
  for (int j = 0; j < ROWS; ++j) {
    if (j < run) {
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        float sum = 0.f;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
          sum += __low2float(sums[c][j][p]);
          sum += __high2float(sums[c][j][p]);
        }
        sum = cg::reduce(warp, sum, cg::plus<float>{});
        if (warp.thread_rank() == 0) out[(r + j) * N + n + c] = __float2bfloat16(sum);
      }
    }
  }
  r += run;
}
