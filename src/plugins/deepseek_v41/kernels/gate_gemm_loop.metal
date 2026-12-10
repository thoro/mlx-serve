// MLX steel's gemm_loop (mlx/backend/metal/kernels/steel/gemm/gemm_nax.h, MLX 0.32.3; turboexl3's pg2 copy,
// kernels/pg2/gemm_loop.metal) verbatim but for its name (f3_gemm_loop) and A's and B's memory types (TA, TB): the A and
// B tiles in the MMA's type T, each element static_cast to T as it loads (NAXFrag::load), SK 32, the 16 x 32 x 16 MMA,
// k in MLX's order.
#ifdef DSV41_GEMM_MEMFED
#include <metal_tensor>
template <typename X, typename Y>
struct f3_same {
  STEEL_CONST bool value = false;
};
template <typename X>
struct f3_same<X, X> {
  STEEL_CONST bool value = true;
};
// One 32-deep K sub-step of 16 rows by 32 weight rows with the unit reading both operands from device memory itself.
// It runs the K steps the two 16-deep fragment calls run, in their order, so the words are the same.
template <typename F, typename TA, typename TB>
METAL_FUNC void f3_mma_mem(thread F& c0, thread F& c1, const device TA* a, const int lda, const device TB* b, const int ldb) {
  using ext_t = metal::dextents<int, 2>;
  using str_t = metal::array<int, 2>;
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  metal::tensor<device TA, ext_t, metal::tensor_inline> a_t((device TA*)a, ext_t(32, 16), str_t{1, lda});
  metal::tensor<device TB, ext_t, metal::tensor_inline> b_t((device TB*)b, ext_t(32, 32), str_t{1, ldb});
  auto a0 = a_t.template slice<32, 16>(0, 0);
  auto b0 = b_t.template slice<32, 32>(0, 0);
  auto c = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < 8; i++) { c[i] = c0[i]; c[8 + i] = c1[i]; }
  op.run(a0, b0, c);
#if DSV41_GEMM_MEMFED == 2
  // A test's planted control: the destination's halves swapped.
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < 8; i++) { c1[i] = c[i]; c0[i] = c[8 + i]; }
#else
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < 8; i++) { c0[i] = c[i]; c1[i] = c[8 + i]; }
#endif
}
#endif

#ifdef DSV41_GEMM_STAGED
#include <metal_tensor>
// One 32-deep K sub-step of 16 rows by 32 weight rows: the unit reads the activations from device memory and the
// weight rows from the threadgroup's staged tile itself. The K steps two 16-deep fragment calls run, in their order.
template <typename F, typename T>
METAL_FUNC void f3_mma_staged(thread F& c0, thread F& c1, const device T* a, const int lda, const threadgroup T* b, const int ldb) {
  using ext_t = metal::dextents<int, 2>;
  using str_t = metal::array<int, 2>;
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  metal::tensor<device T, ext_t, metal::tensor_inline> a_t((device T*)a, ext_t(32, 16), str_t{1, lda});
  metal::tensor<threadgroup T, ext_t, metal::tensor_inline> b_t((threadgroup T*)b, ext_t(32, 32), str_t{1, ldb});
  auto a0 = a_t.template slice<32, 16>(0, 0);
  auto b0 = b_t.template slice<32, 32>(0, 0);
  auto c = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < 8; i++) { c[i] = c0[i]; c[8 + i] = c1[i]; }
  op.run(a0, b0, c);
#if DSV41_GEMM_STAGED == 2
  // A test's planted control: the destination's halves swapped.
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < 8; i++) { c1[i] = c[i]; c0[i] = c[8 + i]; }
#else
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < 8; i++) { c0[i] = c[i]; c1[i] = c[8 + i]; }
#endif
}

// A launch aligned to its tile in M, N and K: the threadgroup's BN weight rows by BK columns are staged in threadgroup
// memory (rows BK + 16 bytes apart) between two barriers, or with DSV41_GEMM_STAGED_DB double-buffered behind one
// barrier a step; each simdgroup's 16-row fragments then run f3_mma_staged. Every output still sums K from 0 upward in
// 16-deep steps into one f32 accumulator: MLX's loop's words. A is the simdgroup's first row, Bt the threadgroup's
// first weight row, Ws (1 or 2) x BN x (BK + 16 / sizeof(T)) elements, NT the threadgroup's threads.
template <typename T, short SM, short SN, int BN, int BK, int NT>
METAL_FUNC NAXTile<float, SM / 16, SN / 16> f3_gemm_staged(
    const device T* A,
    const device T* Bt,
    const int lda,
    const int ldb,
    const int K,
    const short tn,
    const uint lid,
    threadgroup T* Ws) {
  constexpr short TM = SM / 16;
  constexpr short TN = SN / 16;
  constexpr int V = 16 / sizeof(T);
  constexpr int BKP = BK + V;
  constexpr int PER = BN * BK / V / NT;
  static_assert(TN % 2 == 0 && BK % 32 == 0 && PER >= 1 && PER * V * NT == BN * BK, "whole 16-byte loads a thread");
  NAXTile<float, TM, TN> Dtile;
  Dtile.clear();
  const threadgroup T* wsg = Ws + tn * BKP;
#ifdef DSV41_GEMM_STAGED_DB
  constexpr int kTile = BN * BKP;
  uint4 rg[PER];
  STEEL_PRAGMA_UNROLL
  for (int p = 0; p < PER; p++) {
    const int i = int(lid) + p * NT;
    rg[p] = *(const device uint4*)(Bt + size_t(i / (BK / V)) * ldb + (i % (BK / V)) * V);
    *(threadgroup uint4*)(Ws + (i / (BK / V)) * BKP + (i % (BK / V)) * V) = rg[p];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int nk = K / BK;
  for (int kb = 0; kb < nk; kb++) {
    const bool more = kb + 1 < nk;
    if (more) {
      STEEL_PRAGMA_UNROLL
      for (int p = 0; p < PER; p++) {
        const int i = int(lid) + p * NT;
        rg[p] = *(const device uint4*)(Bt + size_t(i / (BK / V)) * ldb + (kb + 1) * BK + (i % (BK / V)) * V);
      }
    }
    const threadgroup T* wb = wsg + (kb & 1) * kTile;
    STEEL_PRAGMA_NO_UNROLL
    for (int kk = 0; kk < BK; kk += 32) {
      STEEL_PRAGMA_UNROLL
      for (short m = 0; m < TM; m++) {
        STEEL_PRAGMA_UNROLL
        for (short n = 0; n < TN; n += 2) {
          f3_mma_staged(Dtile.frag_at(m, n), Dtile.frag_at(m, n + 1), A + m * 16 * lda + kb * BK + kk, lda, wb + n * 16 * BKP + kk, BKP);
        }
      }
    }
    if (more) {
      STEEL_PRAGMA_UNROLL
      for (int p = 0; p < PER; p++) {
        const int i = int(lid) + p * NT;
        *(threadgroup uint4*)(Ws + ((kb + 1) & 1) * kTile + (i / (BK / V)) * BKP + (i % (BK / V)) * V) = rg[p];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#else
  for (int k0 = 0; k0 < K; k0 += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    STEEL_PRAGMA_UNROLL
    for (int p = 0; p < PER; p++) {
      const int i = int(lid) + p * NT;
      *(threadgroup uint4*)(Ws + (i / (BK / V)) * BKP + (i % (BK / V)) * V) =
          *(const device uint4*)(Bt + size_t(i / (BK / V)) * ldb + k0 + (i % (BK / V)) * V);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    STEEL_PRAGMA_NO_UNROLL
    for (int kk = 0; kk < BK; kk += 32) {
      STEEL_PRAGMA_UNROLL
      for (short m = 0; m < TM; m++) {
        STEEL_PRAGMA_UNROLL
        for (short n = 0; n < TN; n += 2) {
          f3_mma_staged(Dtile.frag_at(m, n), Dtile.frag_at(m, n + 1), A + m * 16 * lda + k0 + kk, lda, wsg + n * 16 * BKP + kk, BKP);
        }
      }
    }
  }
#endif
  return Dtile;
}

template <typename X, typename Y>
struct f3_staged_same {
  STEEL_CONST bool value = false;
};
template <typename X>
struct f3_staged_same<X, X> {
  STEEL_CONST bool value = true;
};

// The staged build's threadgroup memory: one or two weight tiles.
#ifdef DSV41_GEMM_STAGED_DB
#define F3_STAGED_TILES 2
#else
#define F3_STAGED_TILES 1
#endif
#endif

template <
    typename T,
    typename TA,
    typename TB,
    short SM,
    short SN,
    short SK,
    short BK,
    bool transpose_a,
    bool transpose_b,
    bool kAlignedM,
    bool kAlignedN,
    bool kAlignedK,
    typename AccumType = float>
auto f3_gemm_loop(
    const device TA* A,
    const device TB* B,
    int lda,
    int ldb,
    int K,
    int gemm_k_iterations_aligned,
    const short sgp_sm,
    const short sgp_sn) {
  constexpr short TM = SM / 16;
  constexpr short TN = SN / 16;
  constexpr short TK = SK / 16;

  constexpr int RA = transpose_a ? TK : TM;
  constexpr int CA = transpose_a ? TM : TK;

  constexpr int RB = transpose_b ? TN : TK;
  constexpr int CB = transpose_b ? TK : TN;

  NAXTile<AccumType, TM, TN> Dtile;
  Dtile.clear();

  const bool has_output = sgp_sm > 0 && sgp_sn > 0;

  int gemm_k_iterations_ = gemm_k_iterations_aligned;

  STEEL_PRAGMA_NO_UNROLL
  for (int kk0 = 0; kk0 < gemm_k_iterations_; kk0++) {
    threadgroup_barrier(mem_flags::mem_none);
    if constexpr (!kAlignedM || !kAlignedN) {
      if (!has_output)
        continue;
    }

    STEEL_PRAGMA_NO_UNROLL
    for (int kk1 = 0; kk1 < BK; kk1 += SK) {
#ifdef DSV41_GEMM_MEMFED
      // Full tiles of operands already in the MMA's type: no fragment is loaded.
      if constexpr (kAlignedM && kAlignedN && !transpose_a && transpose_b && SK == 32 && TN % 2 == 0 &&
                    f3_same<TA, T>::value && f3_same<TB, T>::value) {
        STEEL_PRAGMA_UNROLL
        for (short m = 0; m < TM; m++) {
          STEEL_PRAGMA_UNROLL
          for (short n = 0; n < TN; n += 2) {
            f3_mma_mem(Dtile.frag_at(m, n), Dtile.frag_at(m, n + 1), A + kk1 + m * 16 * lda, lda, B + kk1 + n * 16 * ldb, ldb);
          }
        }
        continue;
      }
#endif
      NAXTile<T, RA, CA> Atile;
      NAXTile<T, RB, CB> Btile;
      const int k = kk1;

      volatile int compiler_barrier;

      const int A_offset = transpose_a ? k * lda : k;
      const int B_offset = transpose_b ? k : k * ldb;

      if constexpr (kAlignedM) {
        Atile.load(A + A_offset, lda);
      } else {
        const short rmax = transpose_a ? SK : sgp_sm;
        const short cmax = transpose_a ? sgp_sm : SK;
        Atile.load_safe(A + A_offset, lda, short2(cmax, rmax));
      }

      if constexpr (kAlignedN) {
        Btile.load(B + B_offset, ldb);
      } else {
        const short rmax = transpose_b ? sgp_sn : SK;
        const short cmax = transpose_b ? SK : sgp_sn;
        Btile.load_safe(B + B_offset, ldb, short2(cmax, rmax));
      }

      tile_matmad_nax(
          Dtile,
          Atile,
          metal::bool_constant<transpose_a>{},
          Btile,
          metal::bool_constant<transpose_b>{});

      (void)compiler_barrier;
    }

    A += transpose_a ? (BK * lda) : BK;
    B += transpose_b ? BK : (BK * ldb);
  }

  if constexpr (!kAlignedK) {
    simdgroup_barrier(mem_flags::mem_none);
    if constexpr (!kAlignedM || !kAlignedN) {
      if (!has_output)
        return Dtile;
    }

    const short rem_bk = K - gemm_k_iterations_ * BK;

    STEEL_PRAGMA_NO_UNROLL
    for (int kk1 = 0; kk1 < rem_bk; kk1 += SK) {
      NAXTile<T, RA, CA> Atile;
      NAXTile<T, RB, CB> Btile;

      const int k = kk1;
      const short psk = max(0, rem_bk - k);

      const short2 Aklims =
          transpose_a ? short2(sgp_sm, psk) : short2(psk, sgp_sm);
      const short2 Bklims =
          transpose_b ? short2(psk, sgp_sn) : short2(sgp_sn, psk);

      const int A_offset = transpose_a ? k * lda : k;
      const int B_offset = transpose_b ? k : k * ldb;

      Atile.load_safe(A + A_offset, lda, Aklims);
      Btile.load_safe(B + B_offset, ldb, Bklims);

      tile_matmad_nax(
          Dtile,
          Atile,
          metal::bool_constant<transpose_a>{},
          Btile,
          metal::bool_constant<transpose_b>{});
    }
  }

  return Dtile;
}
