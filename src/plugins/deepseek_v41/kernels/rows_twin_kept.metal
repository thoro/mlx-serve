// rows_twin_kept (decode/rows_twin.zig): rows_twin_nax.metal's statements with their free axes dealt another way. The
// header names the deal: DSV41_KEPT_SG simdgroups a threadgroup (8, 4, 2 or 1), each running 8 / SG of the kernel's eight
// K partials one after the other; DSV41_KEPT_NT 16-row tiles, each with its own destination tensor for a whole
// partial; DSV41_KEPT_SHORT the short dequant; DSV41_KEPT_PAIRS the threadgroup's first two tiles in one 32 x 32 x 16
// op, whose operands are the two tiles' operands back to back and whose words are the 16-row op's (a third tile, if
// dealt, keeps its 16-row op); DSV41_KEPT_BARE a one-tile threadgroup's op outside the tile guard. An output's words do
// not move: each partial takes its K steps in the kernel's order, and the partials are summed first to last
// (simdgroup 0's running sum, then the staged ones in order). PLANT 1 takes the partials last to first: the bit
// test's control. DSV41_KEPT_AFFINE reads an affine weight (GS, BITS) with rows_twin_affine.metal's statements.
using Frag = BaseNAXFrag;
using Wtype = bfloat;
#if DSV41_KEPT_AFFINE
constexpr int group_size = GS;
constexpr int bits = BITS;
constexpr uint mask = (1 << bits) - 1;
#else
constexpr int group_size = 32;
#endif
constexpr int WK = 8;
constexpr int BN = 32;
constexpr int BK = 128;
constexpr short TK = BK / 16;
constexpr short TN = BN / 16;
constexpr int SG = DSV41_KEPT_SG;
constexpr int TILES = DSV41_KEPT_NT;
constexpr int PPG = WK / SG;
#if DSV41_KEPT_NT == 1
#define DSV41_KEPT_TILES(X) X(0)
#elif DSV41_KEPT_NT == 2
#define DSV41_KEPT_TILES(X) X(0) X(1)
#elif DSV41_KEPT_NT == 3
#define DSV41_KEPT_TILES(X) X(0) X(1) X(2)
#else
#define DSV41_KEPT_TILES(X) X(0) X(1) X(2) X(3)
#endif

const int K = int(x_shape[1]);
const int M = int(x_shape[0]);
const int N = int(w_shape[0]);
const uint3 tid = threadgroup_position_in_grid;
const uint simd_gid = simdgroup_index_in_threadgroup;

const short2 coord = Frag::get_coord();
const short fm = coord.y;
const int k_lane = 8 * coord.x;
const int row_scales = K / group_size;

const int y_col = int(tid.x) * BN;
const int m0 = int(tid.y) * 16 * TILES;
#if DSV41_KEPT_AFFINE
const int row_words = K / 32 * bits;
const device uint32_t* wl = w + (y_col + fm) * static_cast<int64_t>(row_words) + k_lane / 32 * bits;
const device T* sl = scales + (y_col + fm) * static_cast<int64_t>(row_scales);
const device T* bl = biases + (y_col + fm) * static_cast<int64_t>(row_scales);
#else
const device uint8_t* wl = (const device uint8_t*)w + (y_col + fm) * static_cast<int64_t>(K) + k_lane;
const device uint8_t* sl = scales + (y_col + fm) * static_cast<int64_t>(row_scales) + k_lane / group_size;
#endif
const device T* xl = x + (m0 + fm) * static_cast<int64_t>(K) + k_lane;

// BaseNAXFrag::mma's op and operand layout (a 16-row A fragment, two 16-column B fragments transposed).
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
auto ct_a = op.template get_left_input_cooperative_tensor<T, Wtype, float>();
auto ct_b = op.template get_right_input_cooperative_tensor<T, Wtype, float>();
#if DSV41_KEPT_PAIRS
// Both tiles an op: lane rows fm + 8 q (q < 4) of A, the first tile's 16 C elements then the second's.
constexpr auto desc2 = mpp::tensor_ops::matmul2d_descriptor(32, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc2, metal::execution_simdgroup> op2;
auto a2 = op2.template get_left_input_cooperative_tensor<T, Wtype, float>();
auto b2 = op2.template get_right_input_cooperative_tensor<T, Wtype, float>();
auto d2 = op2.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a2)>, metal::remove_addrspace_t<decltype(b2)>, float>();
#if DSV41_KEPT_NT == 3
auto c2 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
#endif
#else
#define DSV41_KEPT_DST(t) auto c##t = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
DSV41_KEPT_TILES(DSV41_KEPT_DST)
#undef DSV41_KEPT_DST
#endif

// Simdgroup 0's running sum of the partials, a tile; the others stage theirs.
NAXTile<float, 1, TN> Dtile[TILES];
threadgroup float Ps[SG == 1 ? 1 : (SG == 8 ? (WK - 1) : (WK - PPG) * TILES) * 16 * BN];

// A one-tile threadgroup always has rows: the guard is dead there, and its one op measured faster outside it (two or
// more ops a step measured faster inside theirs).
#if DSV41_KEPT_BARE
#define DSV41_KEPT_LIVE(t)
#else
#define DSV41_KEPT_LIVE(t) if (m0 + 16 * t < M)
#endif

// Tile t's fragment: its rows of x against the K step's weights, into its tensor.
#define DSV41_KEPT_STEP(t) \
  DSV41_KEPT_LIVE(t) { \
    STEEL_PRAGMA_UNROLL \
    for (short r = 0; r < 2; r++) { \
      const int row = m0 + 16 * t + 8 * r + fm; \
      vec<T, 4> v = vec<T, 4>(0); \
      if (row < M) { \
        v = *(const device vec<T, 4>*)(xl + (16 * t + 8 * r) * static_cast<int64_t>(K) + k + 4 * f); \
      } \
      STEEL_PRAGMA_UNROLL \
      for (short j = 0; j < 4; j++) { \
        ct_a[4 * r + j] = v[j]; \
      } \
    } \
    op.run(ct_a, ct_b, c##t); \
  }

// Tile t's finished partial q: simdgroup 0 starts or extends its sum, another stages it (all eight keep theirs for
// `dsv41_rows_store` where a simdgroup runs one partial).
#define DSV41_KEPT_TAKE(t) \
  { \
    NAXTile<float, 1, TN> P; \
    STEEL_PRAGMA_UNROLL \
    for (short i = 0; i < 8; i++) { \
      P.val_frags[0][i] = c##t[i]; \
      P.val_frags[1][i] = c##t[8 + i]; \
    } \
    if (SG == 8 || (simd_gid == 0 && pp == 0)) { \
      Dtile[t] = P; \
    } else if (simd_gid == 0) { \
      STEEL_PRAGMA_UNROLL \
      for (short j = 0; j < TN; j++) { \
        Dtile[t].val_frags[j] += P.val_frags[j]; \
      } \
    } else { \
      P.template store<float, BN, 1>(Ps + ((q - PPG) * TILES + t) * 16 * BN); \
    } \
  }

#define DSV41_KEPT_CLEAR(t) \
  STEEL_PRAGMA_UNROLL \
  for (short i = 0; i < 16; i++) { \
    c##t[i] = 0.0f; \
  }

for (int pp = 0; pp < PPG; pp++) {
  const int q = int(simd_gid) * PPG + pp;
  const int p = PLANT ? WK - 1 - q : q;
#if DSV41_KEPT_PAIRS
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < 32; i++) {
    d2[i] = 0.0f;
  }
#if DSV41_KEPT_NT == 3
  DSV41_KEPT_CLEAR(2)
#endif
#else
  DSV41_KEPT_TILES(DSV41_KEPT_CLEAR)
#endif
  for (int k = p * BK; k < K; k += WK * BK) {
#if DSV41_KEPT_AFFINE
    const int g = (k + k_lane) / group_size;
    uint ws[TN][2][bits];
    float ss[TN][2];
    float bs[TN][2];
    STEEL_PRAGMA_UNROLL
    for (short n = 0; n < TN; n++) {
      STEEL_PRAGMA_UNROLL
      for (short r = 0; r < 2; r++) {
        const int row = 16 * n + 8 * r;
        const device uint32_t* wt = wl + row * static_cast<int64_t>(row_words) + k / 32 * bits;
        if constexpr (bits % 4 == 0) {
          STEEL_PRAGMA_UNROLL
          for (short l = 0; l < bits; l += 4) {
            const uint4 v = *(const device uint4*)(wt + l);
            ws[n][r][l] = v.x;
            ws[n][r][l + 1] = v.y;
            ws[n][r][l + 2] = v.z;
            ws[n][r][l + 3] = v.w;
          }
        } else {
          STEEL_PRAGMA_UNROLL
          for (short l = 0; l < bits; l++) {
            ws[n][r][l] = wt[l];
          }
        }
        const int64_t sg = row * static_cast<int64_t>(row_scales) + g;
        ss[n][r] = float(sl[sg]);
        bs[n][r] = float(bl[sg]);
      }
    }
#else
    uint4 ws[TN][2][2];
    uint8_t ss[TN][2];
    STEEL_PRAGMA_UNROLL
    for (short n = 0; n < TN; n++) {
      STEEL_PRAGMA_UNROLL
      for (short r = 0; r < 2; r++) {
        const int row = 16 * n + 8 * r;
        const device uint8_t* wt = wl + row * static_cast<int64_t>(K) + k;
        ws[n][r][0] = *(const device uint4*)(wt);
        ws[n][r][1] = *(const device uint4*)(wt + 16);
        ss[n][r] = sl[row * static_cast<int64_t>(row_scales) + k / group_size];
      }
    }
#endif

    STEEL_PRAGMA_UNROLL
    for (short f = 0; f < TK; f++) {
      STEEL_PRAGMA_UNROLL
      for (short n = 0; n < TN; n++) {
        STEEL_PRAGMA_UNROLL
        for (short r = 0; r < 2; r++) {
#if DSV41_KEPT_AFFINE
          // Values 4 f to 4 f + 3 of the thread's 32, which can span two words.
          const short bit = 4 * f * bits;
          const short word = bit / 32;
          const short shift = bit % 32;
          uint q = ws[n][r][word] >> shift;
          if (shift + 4 * bits > 32) {
            q |= ws[n][r][word + 1] << (32 - shift);
          }
          vec<Wtype, 4> v;
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < 4; j++) {
            v[j] = static_cast<Wtype>(ss[n][r] * float((q >> (bits * j)) & mask) + bs[n][r]);
          }
#elif DSV41_KEPT_SHORT
          const vec<Wtype, 4> v = dsv41_rows_fp8_x4_short(ws[n][r][f / 4][f % 4], ss[n][r]);
#else
          const vec<Wtype, 4> v = dsv41_rows_fp8_x4<Wtype>(ws[n][r][f / 4][f % 4], ss[n][r]);
#endif
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < 4; j++) {
#if DSV41_KEPT_PAIRS
            b2[8 * n + 4 * r + j] = v[j];
#if DSV41_KEPT_NT == 3
            ct_b[8 * n + 4 * r + j] = v[j];
#endif
#else
            ct_b[8 * n + 4 * r + j] = v[j];
#endif
          }
        }
      }
#if DSV41_KEPT_PAIRS
      // The guard always holds (a launched threadgroup has rows); without it the op measured 1.6x slower.
      if (m0 < M) {
        STEEL_PRAGMA_UNROLL
        for (short r = 0; r < 4; r++) {
          const int row = m0 + 8 * r + fm;
          vec<T, 4> v = vec<T, 4>(0);
          if (row < M) {
            v = *(const device vec<T, 4>*)(xl + (8 * r) * static_cast<int64_t>(K) + k + 4 * f);
          }
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < 4; j++) {
            a2[4 * r + j] = v[j];
          }
        }
        op2.run(a2, b2, d2);
      }
#if DSV41_KEPT_NT == 3
      DSV41_KEPT_STEP(2)
#endif
#else
      DSV41_KEPT_TILES(DSV41_KEPT_STEP)
#endif
    }
  }
#if DSV41_KEPT_PAIRS
  float c0[16], c1[16];
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < 16; i++) {
    c0[i] = d2[i];
    c1[i] = d2[16 + i];
  }
#endif
  DSV41_KEPT_TILES(DSV41_KEPT_TAKE)
}
#undef DSV41_KEPT_STEP
#undef DSV41_KEPT_LIVE
#undef DSV41_KEPT_TAKE
#undef DSV41_KEPT_CLEAR
#undef DSV41_KEPT_TILES

if (SG == 8) {
  STEEL_PRAGMA_UNROLL
  for (short t = 0; t < TILES; t++) {
    if (m0 + 16 * t < M) {
      dsv41_rows_store(Dtile[t], Ps, y + y_col, m0 + 16 * t, M, N, simd_gid);
    }
  }
} else {
  if (SG > 1) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (simd_gid == 0) {
    STEEL_PRAGMA_UNROLL
    for (short t = 0; t < TILES; t++) {
      if (m0 + 16 * t < M) {
        if (SG > 1) {
          for (int s = 0; s < WK - PPG; s++) {
            NAXTile<float, 1, TN> P;
            P.template load<float, BN, 1>(Ps + (s * TILES + t) * 16 * BN);
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < TN; j++) {
              Dtile[t].val_frags[j] += P.val_frags[j];
            }
          }
        }
        const int r0 = m0 + 16 * t;
        Dtile[t].store_rows(y + y_col + r0 * static_cast<int64_t>(N), N, short(M - r0));
      }
    }
  }
}
#undef DSV41_KEPT_SG
#undef DSV41_KEPT_NT
#undef DSV41_KEPT_SHORT
#undef DSV41_KEPT_PAIRS
#undef DSV41_KEPT_BARE
#undef DSV41_KEPT_AFFINE
