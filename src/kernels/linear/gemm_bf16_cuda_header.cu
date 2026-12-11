// gemm_bf16_cuda_header.cu: BF16 GEMM y[M,N] = x[M,K] . W[N,K]^T for sm_121a (GB10), mma.sync m16n8k16, FP32 accumulate.
// Self-contained (cuda_bf16.h only): the same text compiles under nvcc and under MLX's NVRTC custom kernels.
//
// Layout: x [M, lda] and W [N, ldw] row-major, K-contiguous ("TN", as nn.Linear); y [M, ldy]. Row strides are in
// elements, multiples of 8 (padded strides such as K + 64 avoid DRAM aliasing). N % BN == 0, K % BK == 0; M is free
// (rows past M are zero-filled on load and not stored).
// Pipeline: cp.async 16 B multistage (STAGES), XOR-swizzled smem (conflict-free ldmatrix), BK = 32 or 64.
// Raster: RASTER 0 walks groups of GROUP_N column tiles (a weight panel stays in L2 while x streams); RASTER 1 walks
// groups of GROUP_N row tiles across all N (a block of x stays in L2 with an evict_last policy, weights stream).
// Epilogues:
//   EPI 0: y = bf16(acc).
//   EPI 1 (SwiGLU): W holds gate and up rows interleaved in blocks of 8 (rows 16i..16i+7 = gate 8i..8i+7,
//          rows 16i+8..16i+15 = up 8i..8i+7). y is [M, N/2] = silu(gate) * up with MLX's unfused roundings
//          (gate, up -> bf16; s = Sigmoid(g) as MLX rounds it; t = bf16(g * s); y = bf16(t * u)). `res` is then
//          a [65536] bf16 table, MLX's sigmoid of every bf16 bit pattern (mlx-serve's sigmoidTableFor).
//   EPI 3 (SwiGLU, PyTorch's order): as EPI 1 but y = bf16(bf16(silu_f32(g)) * u), silu_f32(g) = g / (1 + expf(-g)),
//          looked up in `res`, a [65536] bf16 table of that silu for every bf16 pattern (gemm_bf16_cuda_silu_table.cu).
//   EPI 5 (qkv + q/k RMS norm + RoPE): see QkRope; y is unused.
#pragma once
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

namespace bf16g {

__device__ __forceinline__ unsigned smem_u32(const void *p) {
  return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(unsigned dst, const void *src, bool pred) {
  int sz = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(sz));
}
// cp.async with an L2 cache policy (createpolicy): keeps one operand resident while the other streams.
__device__ __forceinline__ void cp_async16_hint(unsigned dst, const void *src, bool pred, unsigned long long pol) {
  int sz = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global.L2::cache_hint.L2::128B [%0], [%1], 16, %2, %3;\n" ::"r"(dst), "l"(src), "r"(sz),
               "l"(pol));
}
__device__ __forceinline__ unsigned long long policy_evict_last() {
  unsigned long long p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ unsigned long long policy_evict_first() {
  unsigned long long p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void ldsm_x4(unsigned addr, unsigned &r0, unsigned &r1, unsigned &r2, unsigned &r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float *c, const unsigned *a, const unsigned *b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}


__device__ __forceinline__ float bf16r(float v) { return __bfloat162float(__float2bfloat16(v)); }

// Byte offset of 16 B chunk `c` of row `r` inside a [rows x BK] bf16 tile, XOR swizzled so that ldmatrix's
// 8 rows x 16 B hit 8 distinct bank groups. BK = 32: 64 B rows (4 chunks); BK = 64: 128 B rows (8 chunks).
template <int BK> __device__ __forceinline__ unsigned swz(int r, int c) {
  if (BK == 32) return r * 64 + ((c ^ ((r >> 1) & 3)) << 4);
  return r * 128 + ((c ^ (r & 7)) << 4);
}

// EPI 5 (qkv + q/k RMS norm + RoPE): the tile's 128 columns are one head of a joined q|k|v projection (HQ q heads,
// HK k heads, HK v heads, D = 128). q and k heads are RMS-normed (w * bf16(x * rsqrt(mean(x^2) + eps))) and roped
// (non-traditional, position = row % S, theta = pos * scale * exp2(-(i / 64) * log2(base))); v is copied. Outputs are
// three [rows, heads * 128] arrays. The arithmetic follows MLX's rms_norm_small and rope kernels (see the epilogue).
struct QkRope {
  const __nv_bfloat16 *qw = nullptr, *kw = nullptr;  // [128] norm weights
  const float *prm = nullptr;                          // [eps, log2(base), scale]
  const float2 *cs = nullptr;                          // [S][64] (cos, sin) of theta(pos, i), MLX's rope arithmetic
  int S = 1, HQ = 32, HK = 8;
  __nv_bfloat16 *q = nullptr, *k = nullptr, *v = nullptr;
};

// The layout the host cannot see before eval (MLX hands a kernel its inputs' real strides): x's rows collapse into one
// row stride, both operands have a unit inner stride, row strides % 8 == 0 and 16-byte aligned starts. Every in-tree
// producer gives one; `lda` gets x's row stride. False: the caller fills its outputs with NaN (`fill_nan`).
template <typename SH, typename ST, typename WT>
__device__ __forceinline__ bool rows_ok(const void *x, const SH &shape, const ST &strides, int ndim, const void *w,
                                        const WT &w_strides, int &lda) {
  bool ok = strides[ndim - 1] == 1 && strides[ndim - 2] % 8 == 0 && w_strides[1] == 1 && w_strides[0] % 8 == 0 &&
            ((reinterpret_cast<size_t>(x) | reinterpret_cast<size_t>(w)) & 15) == 0;
  for (int i = 0; i + 2 < ndim; i++)
    if (shape[i] != 1 && strides[i] != (long long)shape[i + 1] * strides[i + 1]) ok = false;
  lda = (int)strides[ndim - 2];
  return ok;
}

// y[0..n) = NaN: a layout the kernel cannot read gives that forward visibly invalid rows, not wrong values, and not a
// device fault that would end the process's GPU context.
__device__ __forceinline__ void fill_nan(__nv_bfloat16 *y, long long n) {
  const long long step = (long long)gridDim.x * blockDim.x;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += step)
    y[i] = __float2bfloat16(__int_as_float(0x7fc00000));
}

// BM x BN x BK CTA tile, WARPS_M x WARPS_N warps.
template <int BM, int BN, int WARPS_M, int WARPS_N, int STAGES, int GROUP_N, int EPI, int BK = 32, int RASTER = 0>
__device__ __forceinline__ void gemm_tn(const __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ w,
                                        __nv_bfloat16 *__restrict__ y, int M, int N, int K, int lda, int ldw,
                                        int ldy, int tile, unsigned char *smem,
                                        const __nv_bfloat16 *__restrict__ res = nullptr, QkRope qr = QkRope()) {
  static_assert(BK == 32 || BK == 64, "BK");
  static_assert(EPI != 5 || BN == 128, "EPI 5 needs one 128-column head per tile");
  constexpr int CH = BK / 8, KK = BK / 16;  // 16 B chunks per row, k16 steps per stage
  constexpr int NT = WARPS_M * WARPS_N * 32;
  constexpr int WM = BM / WARPS_M, WN = BN / WARPS_N;
  constexpr int FM = WM / 16, FN = WN / 8;
  static_assert(FN % 2 == 0, "WN must be a multiple of 16");
  constexpr int A_BYTES = BM * BK * 2, B_BYTES = BN * BK * 2, STAGE_BYTES = A_BYTES + B_BYTES;
  constexpr int A_CH = BM * CH / NT, B_CH = BN * CH / NT;  // 16 B chunks per thread per stage
  static_assert(BM * CH % NT == 0 && BN * CH % NT == 0, "chunk split");

  // Raster. RASTER 0: groups of GROUP_N column tiles, M fastest inside a group (a weight panel stays in L2 while x
  // streams). RASTER 1: groups of GROUP_N row tiles, M fastest inside a group, all N per group: a block of x rows stays
  // in L2 (loaded evict_last) while every weight tile streams through once per block (evict_first).
  const int tiles_m = (M + BM - 1) / BM, tiles_n = N / BN;
  int tm, tn;
  if (RASTER == 0) {
    int per_group = GROUP_N * tiles_m;
    int g = tile / per_group, r = tile % per_group;
    int gn = min(GROUP_N, tiles_n - g * GROUP_N);
    tm = r / gn;
    tn = g * GROUP_N + r % gn;
  } else {
    int per_group = GROUP_N * tiles_n;
    int g = tile / per_group, r = tile % per_group;
    int gm = min(GROUP_N, tiles_m - g * GROUP_N);
    tm = g * GROUP_N + r % gm;
    tn = r / gm;
  }
  const int m0 = tm * BM, n0 = tn * BN;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp / WARPS_N, wn = warp % WARPS_N;
  const unsigned sbase = smem_u32(smem);

  // Per-thread load slots (fixed across k tiles).
  const __nv_bfloat16 *a_src[A_CH];
  unsigned a_dst[A_CH];
  bool a_ok[A_CH];
#pragma unroll
  for (int i = 0; i < A_CH; i++) {
    int id = tid + i * NT, row = id / CH, ch = id % CH;
    int gr = m0 + row;
    a_ok[i] = gr < M;
    a_src[i] = x + (size_t)(a_ok[i] ? gr : 0) * lda + ch * 8;
    a_dst[i] = swz<BK>(row, ch);
  }
  const __nv_bfloat16 *b_src[B_CH];
  unsigned b_dst[B_CH];
#pragma unroll
  for (int i = 0; i < B_CH; i++) {
    int id = tid + i * NT, row = id / CH, ch = id % CH;
    b_src[i] = w + (size_t)(n0 + row) * ldw + ch * 8;
    b_dst[i] = A_BYTES + swz<BK>(row, ch);
  }

  const int KT = K / BK;
  unsigned long long pol_a = 0, pol_b = 0;
  if (RASTER == 1) {
    pol_a = policy_evict_last();
    pol_b = policy_evict_first();
  }
  auto load_stage = [&](int kt, int slot) {
    if (kt < KT) {
      unsigned s = sbase + slot * STAGE_BYTES;
      int ko = kt * BK;
      if (RASTER == 0) {
#pragma unroll
        for (int i = 0; i < A_CH; i++) cp_async16(s + a_dst[i], a_src[i] + ko, a_ok[i]);
#pragma unroll
        for (int i = 0; i < B_CH; i++) cp_async16(s + b_dst[i], b_src[i] + ko, true);
      } else {
#pragma unroll
        for (int i = 0; i < A_CH; i++) cp_async16_hint(s + a_dst[i], a_src[i] + ko, a_ok[i], pol_a);
#pragma unroll
        for (int i = 0; i < B_CH; i++) cp_async16_hint(s + b_dst[i], b_src[i] + ko, true, pol_b);
      }
    }
    cp_commit();
  };

  // ldmatrix lane addressing (row within the fragment, chunk half).
  // A (x4): lane -> row lane%16, chunk 2kk + lane/16.
  // B (x4, two n8 frags): lane -> n (lane%8) + (lane/16)*8, chunk 2kk + (lane/8)%2.
  const int a_row = wm * WM + (lane & 15), a_hi = lane >> 4;
  const int b_row = wn * WN + (lane & 7) + ((lane >> 4) << 3), b_hi = (lane >> 3) & 1;

  float acc[FM][FN][4];
#pragma unroll
  for (int i = 0; i < FM; i++)
#pragma unroll
    for (int j = 0; j < FN; j++)
#pragma unroll
      for (int q = 0; q < 4; q++) acc[i][j][q] = 0.f;

  unsigned af[2][FM][4], bfr[2][FN][2];
  auto load_frags = [&](int buf, int slot, int kk) {
    unsigned s = sbase + slot * STAGE_BYTES;
#pragma unroll
    for (int i = 0; i < FM; i++)
      ldsm_x4(s + swz<BK>(a_row + i * 16, 2 * kk + a_hi), af[buf][i][0], af[buf][i][1], af[buf][i][2], af[buf][i][3]);
#pragma unroll
    for (int j = 0; j < FN; j += 2)
      ldsm_x4(s + A_BYTES + swz<BK>(b_row + j * 8, 2 * kk + b_hi), bfr[buf][j][0], bfr[buf][j][1], bfr[buf][j + 1][0],
              bfr[buf][j + 1][1]);
  };

#pragma unroll
  for (int s = 0; s < STAGES - 1; s++) load_stage(s, s);
  cp_wait<STAGES - 2>();
  __syncthreads();
  load_frags(0, 0, 0);
  int rslot = 0, wslot = STAGES - 1;

  for (int kt = 0; kt < KT; kt++) {
#pragma unroll
    for (int kk = 0; kk < KK; kk++) {
      if (kk == KK - 1) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        rslot = (rslot + 1 == STAGES) ? 0 : rslot + 1;
      }
      load_frags((kk + 1) & 1, rslot, (kk + 1) % KK);
      if (kk == 0) {
        load_stage(kt + STAGES - 1, wslot);
        wslot = (wslot + 1 == STAGES) ? 0 : wslot + 1;
      }
#pragma unroll
      for (int i = 0; i < FM; i++)
#pragma unroll
        for (int j = 0; j < FN; j++) mma_bf16(acc[i][j], af[kk & 1][i], bfr[kk & 1][j]);
    }
  }
  cp_wait<0>();

  // Epilogue, staged through shared memory (free now): fragments -> bf16 tile in smem (rows padded by 16 B, so the
  // fragment writes are conflict-free), then 16 B coalesced stores.
  // Fragment c0,c1 at (row lane/4, cols 2*(lane%4)+{0,1}); c2,c3 at row + 8.
  __syncthreads();
  constexpr bool SWI = EPI == 1 || EPI == 3;
  constexpr int OUT_N = SWI ? BN / 2 : BN;   // output columns of this tile
  constexpr int SROW = OUT_N * 2 + 16;            // staged row pitch in bytes
  static_assert(BM * SROW <= STAGES * STAGE_BYTES, "staged tile must fit the pipeline buffers");
  const int er = lane >> 2, ec = (lane & 3) * 2;
#pragma unroll
  for (int i = 0; i < FM; i++) {
    int lrow = wm * WM + i * 16 + er;
    if (!SWI) {
#pragma unroll
      for (int j = 0; j < FN; j++) {
        int lcol = wn * WN + j * 8 + ec;
        *reinterpret_cast<__nv_bfloat162 *>(smem + lrow * SROW + lcol * 2) = __floats2bfloat162_rn(acc[i][j][0], acc[i][j][1]);
        *reinterpret_cast<__nv_bfloat162 *>(smem + (lrow + 8) * SROW + lcol * 2) =
            __floats2bfloat162_rn(acc[i][j][2], acc[i][j][3]);
      }
    } else {
#pragma unroll
      for (int j = 0; j < FN; j += 2) {
        int lcol = (wn * WN) / 2 + (j / 2) * 8 + ec;
        float o[4];
#pragma unroll
        for (int q = 0; q < 4; q++) {
          // MLX's chain on the bf16 gate/up outputs: s = Sigmoid(g) (looked up in `res`, MLX's own sigmoid of every
          // bf16 pattern, so its rounding is reproduced exactly), t = bf16(g * s), y = bf16(t * u).
          __nv_bfloat16 g16 = __float2bfloat16(acc[i][j][q]);
          float gt = __bfloat162float(g16), up = bf16r(acc[i][j + 1][q]);
          if (EPI == 3) {  // PyTorch's act_fn(gate) * up: silu in f32, rounded once (looked up: res = bf16 silu table)
            o[q] = __bfloat162float(res[__bfloat16_as_ushort(g16)]) * up;
          } else {
            float sg = __bfloat162float(res[__bfloat16_as_ushort(g16)]);
            o[q] = bf16r(gt * sg) * up;
          }
        }
        *reinterpret_cast<__nv_bfloat162 *>(smem + lrow * SROW + lcol * 2) = __floats2bfloat162_rn(o[0], o[1]);
        *reinterpret_cast<__nv_bfloat162 *>(smem + (lrow + 8) * SROW + lcol * 2) = __floats2bfloat162_rn(o[2], o[3]);
      }
    }
  }
  __syncthreads();
  if (EPI == 5) {
    // q/k RMS norm + RoPE with MLX's own arithmetic (rms_norm.cu, rope.cu @266a9bd0). rms_norm_small<bf16, 64, 1,
    // unaligned, 8> on a 128-wide row: 16 lanes hold 8 elements each and sum their squares in order; MLX's block
    // reduce adds lanes 16..31 and a second warp as exact zeros, so a 16-lane cg::reduce is the same sum; then
    // rsqrt(sum / 128 + eps), out = w * bf16(x * inv) in bf16. rope (non-traditional, offset 0) on the normed bf16
    // values with (cos, sin) of theta from the qr.cs table (built with MLX's rope expressions). Two rows per warp.
    constexpr int D = 128;
    const int hh = n0 / D;
    const int heads = hh < qr.HQ ? qr.HQ : qr.HK;
    const int head = hh < qr.HQ ? hh : (hh < qr.HQ + qr.HK ? hh - qr.HQ : hh - qr.HQ - qr.HK);
    __nv_bfloat16 *dst = hh < qr.HQ ? qr.q : (hh < qr.HQ + qr.HK ? qr.k : qr.v);
    const __nv_bfloat16 *nw = hh < qr.HQ ? qr.qw : qr.kw;
    const bool is_v = hh >= qr.HQ + qr.HK;
    auto tile16 = cooperative_groups::tiled_partition<16>(cooperative_groups::this_thread_block());
    const float eps = qr.prm[0];
    const int sub = lane >> 4, l16 = lane & 15;
    uint4 wv = reinterpret_cast<const uint4 *>(nw)[l16];
    const __nv_bfloat16 *wb = reinterpret_cast<const __nv_bfloat16 *>(&wv);
    for (int lrow = warp * 2 + sub; lrow < BM; lrow += NT / 16) {
      const int grow = m0 + lrow;
      const bool live = grow < M;
      const uint4 raw = reinterpret_cast<const uint4 *>(smem + lrow * SROW)[l16];
      __nv_bfloat16 *out = dst + ((size_t)(live ? grow : 0) * heads + head) * D;
      if (is_v) {
        if (live) reinterpret_cast<uint4 *>(out)[l16] = raw;
        continue;
      }
      const __nv_bfloat16 *xb = reinterpret_cast<const __nv_bfloat16 *>(&raw);
      float normalizer = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float t = __bfloat162float(xb[j]);
        normalizer += t * t;
      }
      normalizer = cooperative_groups::reduce(tile16, normalizer, cooperative_groups::plus<float>());
      normalizer = rsqrtf(__fadd_rn(__fdiv_rn(normalizer, (float)D), eps));  // MLX divides by a runtime size: no FMA
      float n[8], pn[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float y = __bfloat162float(xb[j]) * normalizer;
        n[j] = __bfloat162float(wb[j] * __float2bfloat16(y));
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) pn[j] = __shfl_xor_sync(0xffffffff, n[j], 8);  // partner i +- 64: 8 lanes away
      if (!live) continue;
      const bool first = l16 < 8;
      const float2 *c2 = qr.cs + (size_t)(grow % qr.S) * (D / 2) + (l16 & 7) * 8;
      uint4 o;
      __nv_bfloat16 *ob = reinterpret_cast<__nv_bfloat16 *>(&o);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float2 c = c2[j];
        const float costheta = c.x, sintheta = c.y;
        float x1 = first ? n[j] : pn[j];
        float x2 = first ? pn[j] : n[j];
        // MLX's rx1 = x1 cos - x2 sin, rx2 = x1 sin + x2 cos as nvcc contracts them in rope_impl (SASS of the
        // MLX-shaped reference): the sin product rounded, the cos product fused. Spelled out so no heuristic can differ.
        float rx1 = __fmaf_rn(x1, costheta, -__fmul_rn(x2, sintheta));
        float rx2 = __fmaf_rn(x2, costheta, __fmul_rn(x1, sintheta));
        ob[j] = __float2bfloat16(first ? rx1 : rx2);
      }
      reinterpret_cast<uint4 *>(out)[l16] = o;
    }
    return;
  }
  constexpr int CPR = OUT_N / 8;  // 16 B chunks per output row
  const int col0 = SWI ? n0 / 2 : n0;
#pragma unroll 4
  for (int c = tid; c < BM * CPR; c += NT) {
    int lrow = c / CPR, ch = c % CPR, grow = m0 + lrow;
    if (grow >= M) continue;
    uint4 v = *reinterpret_cast<const uint4 *>(smem + lrow * SROW + ch * 16);
    *reinterpret_cast<uint4 *>(y + (size_t)grow * ldy + col0 + ch * 8) = v;
  }
}

}  // namespace bf16g
