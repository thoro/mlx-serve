// rows_twin_affine_kept (decode/rows_twin.zig): rows_twin_affine.metal's statements with each tile's accumulator kept
// in the matrix op's destination tensor over the K walk (no copy in and out a fragment), as rows_twin_kept.metal does
// for mxfp8. The header names the tiles (DSV41_KEPT_NT): a lane holds exactly its tiles' tensors.
using Frag = BaseNAXFrag;
constexpr int group_size = GS;
constexpr int bits = BITS;
constexpr int WK = 8;
constexpr int BN = 32;
constexpr int BK = 128;
constexpr short TK = BK / 16;
constexpr short TN = BN / 16;
constexpr short words = bits;
constexpr uint mask = (1 << bits) - 1;
constexpr int TILES = DSV41_KEPT_NT;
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
const int row_words = K / 32 * bits;
const int row_groups = K / group_size;

const int y_col = int(tid.x) * BN;
const int m0 = int(tid.y) * 16 * TILES;
const device uint32_t* wl = w + (y_col + fm) * static_cast<int64_t>(row_words) + k_lane / 32 * bits;
const device T* sl = scales + (y_col + fm) * static_cast<int64_t>(row_groups);
const device T* bl = biases + (y_col + fm) * static_cast<int64_t>(row_groups);
const device T* xl = x + (m0 + fm) * static_cast<int64_t>(K) + k_lane;

// BaseNAXFrag::mma's op and operand layout (a 16-row A fragment, two 16-column B fragments transposed).
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
auto ct_a = op.template get_left_input_cooperative_tensor<T, T, float>();
auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
#define DSV41_KEPT_DST(t) \
  auto c##t = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>(); \
  STEEL_PRAGMA_UNROLL \
  for (short i = 0; i < 16; i++) { \
    c##t[i] = 0.0f; \
  }
DSV41_KEPT_TILES(DSV41_KEPT_DST)
#undef DSV41_KEPT_DST

// Tile t's fragment: its rows of x against the K step's weights, into its tensor.
#define DSV41_KEPT_STEP(t) \
  if (m0 + 16 * t < M) { \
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

for (int k = int(simd_gid) * BK; k < K; k += WK * BK) {
  const int g = (k + k_lane) / group_size;
  uint ws[TN][2][words];
  float ss[TN][2];
  float bs[TN][2];
  STEEL_PRAGMA_UNROLL
  for (short n = 0; n < TN; n++) {
    STEEL_PRAGMA_UNROLL
    for (short r = 0; r < 2; r++) {
      const int row = 16 * n + 8 * r;
      const device uint32_t* wt = wl + row * static_cast<int64_t>(row_words) + k / 32 * bits;
      if constexpr (words % 4 == 0) {
        STEEL_PRAGMA_UNROLL
        for (short l = 0; l < words; l += 4) {
          const uint4 v = *(const device uint4*)(wt + l);
          ws[n][r][l] = v.x;
          ws[n][r][l + 1] = v.y;
          ws[n][r][l + 2] = v.z;
          ws[n][r][l + 3] = v.w;
        }
      } else {
        STEEL_PRAGMA_UNROLL
        for (short l = 0; l < words; l++) {
          ws[n][r][l] = wt[l];
        }
      }
      const int64_t sg = row * static_cast<int64_t>(row_groups) + g;
      ss[n][r] = float(sl[sg]);
      bs[n][r] = float(bl[sg]);
    }
  }

  STEEL_PRAGMA_UNROLL
  for (short f = 0; f < TK; f++) {
    // Values 4 f to 4 f + 3 of the thread's 32, which can span two words
    const short bit = 4 * f * bits;
    const short word = bit / 32;
    const short shift = bit % 32;
    STEEL_PRAGMA_UNROLL
    for (short n = 0; n < TN; n++) {
      STEEL_PRAGMA_UNROLL
      for (short r = 0; r < 2; r++) {
        uint q = ws[n][r][word] >> shift;
        if (shift + 4 * bits > 32) {
          q |= ws[n][r][word + 1] << (32 - shift);
        }
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; j++) {
          ct_b[8 * n + 4 * r + j] = static_cast<T>(ss[n][r] * float((q >> (bits * j)) & mask) + bs[n][r]);
        }
      }
    }
    DSV41_KEPT_TILES(DSV41_KEPT_STEP)
  }
}
#undef DSV41_KEPT_STEP

threadgroup float Ps[(WK - 1) * 16 * BN];
#define DSV41_KEPT_STORE(t) \
  if (m0 + 16 * t < M) { \
    NAXTile<float, 1, TN> D; \
    STEEL_PRAGMA_UNROLL \
    for (short i = 0; i < 8; i++) { \
      D.val_frags[0][i] = c##t[i]; \
      D.val_frags[1][i] = c##t[8 + i]; \
    } \
    dsv41_rows_store(D, Ps, y + y_col, m0 + 16 * t, M, N, simd_gid); \
  }
DSV41_KEPT_TILES(DSV41_KEPT_STORE)
#undef DSV41_KEPT_STORE
#undef DSV41_KEPT_TILES
#undef DSV41_KEPT_NT
