// A CTA projects 128 tokens onto the same 32 columns of all four streams.
// Hold the four logits until the mix so the 8192-wide intermediate stays on chip.
using namespace mlx::core::cu;
constexpr int ST = 3, K = 256, H = 2048;
__shared__ __align__(16) T tile[ST][256][32];
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
// At long widths keep adjacent blocks on the same 128 activation rows.
const bool long_prompt = act_shape[1] >= 2048;
const int block = blockIdx.x + gridDim.x * blockIdx.y;
const int m = (long_prompt ? block / 64 : blockIdx.x) * 128;
const int n = (long_prompt ? block % 64 : blockIdx.y) * 32;
const auto* weights = reinterpret_cast<const T*>(w);
auto load = [&](int t) {
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = i * 64 + tid / 4, c = tid % 4;
    const bool ok = row >= 128 || m + row < act_shape[1];
    const T* src = row < 128 ? act + (ok ? m + row : 0) * K : weights + ((row - 128) / 32 * H + n + (row & 31)) * K;
    src += t * 32 + c * 8;
    T* dst = &tile[t % ST][row][(c ^ (row & 3)) * 8];
    if ((reinterpret_cast<uintptr_t>(src) & 15) == 0) {
      msv_cp16(msv_smem(dst), src, ok);
    } else {
      #pragma unroll
      for (int j = 0; j < 8; ++j) dst[j] = ok ? src[j] : T{};
    }
  }
};
#pragma unroll
for (int t = 0; t < ST - 1; ++t) { load(t); msv_commit(); }
float acc[2][4][2][4] = {};
#pragma unroll
for (int t = 0; t < K / 32; ++t) {
  msv_wait<ST - 2>();
  __syncthreads();
  if (t + ST - 1 < K / 32) load(t + ST - 1);
  msv_commit();
  #pragma unroll
  for (int k = 0; k < 2; ++k) {
    auto fragment = [&](int base, uint32_t* r) {
      const int row = base + (lane & 15), c = (2 * k + lane / 16) ^ (row & 3);
      msv_ldsm4(msv_smem(&tile[t % ST][row][8 * c]), r[0], r[1], r[2], r[3]);
    };
    uint32_t a[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i) fragment((warp / 2) * 32 + 16 * i, a[i]);
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
      uint32_t b[4];
      fragment(128 + h * 32 + (warp % 2) * 16, b);
      #pragma unroll
      for (int i = 0; i < 2; ++i) {
        msv_mma(acc[i][h][0], a[i], b[0], b[2]);
        msv_mma(acc[i][h][1], a[i], b[1], b[3]);
      }
    }
  }
}
// Match cuBLAS's BF16 store and hc_prefill_cuda_mix's BF16 rounding at every add.
#pragma unroll
for (int i = 0; i < 2; ++i) {
  #pragma unroll
  for (int j = 0; j < 2; ++j) {
    #pragma unroll
    for (int u = 0; u < 4; u += 2) {
      const int token = m + (warp / 2) * 32 + i * 16 + (u / 2) * 8 + lane / 4;
      const int col = n + (warp % 2) * 16 + j * 8 + (lane % 4) * 2;
      if (token >= act_shape[1]) continue;
      T sum[2] = {T(0.f), T(0.f)};
      #pragma unroll
      for (int h = 0; h < 4; ++h) {
        const T* ptr = normed + (token * 4 + h) * H + col;
        const __nv_bfloat162 v = (reinterpret_cast<uintptr_t>(ptr) & 3) == 0
            ? *reinterpret_cast<const __nv_bfloat162*>(ptr)
            : __halves2bfloat162(ptr[0], ptr[1]);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
          const T gate = Sigmoid{}(static_cast<T>(acc[i][h][j][u + p]));
          const T prod = Multiply{}(gate, p == 0 ? v.x : v.y);
          sum[p] = static_cast<T>(static_cast<float>(sum[p]) + static_cast<float>(prod));
        }
      }
      *reinterpret_cast<__nv_bfloat162*>(out + token * H + col) =
          __halves2bfloat162(Multiply{}(sum[0], T(0.25f)), Multiply{}(sum[1], T(0.25f)));
    }
  }
}
