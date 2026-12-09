// rows_twin_affine (decode/rows_twin.zig): MLX's affine_qmv_nax<T, GS, BITS, 8, 32> (quantized_nax.h, MLX 266a9bd0),
// the affine kernel MLX runs 6 to 16 rows on, over TILES 16-row tiles of x a threadgroup, as rows_twin_nax.metal does
// for mxfp8: a K step's words, scales and biases read once, each tile the kernel's statements on its own rows.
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

NAXTile<float, 1, TN> Dtile[TILES];
STEEL_PRAGMA_UNROLL
for (short t = 0; t < TILES; t++) {
  Dtile[t].clear();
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
    typename Frag::template dtype_frag_t<T> b[TN];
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
          b[n][4 * r + j] = static_cast<T>(ss[n][r] * float((q >> (bits * j)) & mask) + bs[n][r]);
        }
      }
    }
    STEEL_PRAGMA_UNROLL
    for (short t = 0; t < TILES; t++) {
      if (m0 + 16 * t < M) {
        typename Frag::template dtype_frag_t<T> a;
        STEEL_PRAGMA_UNROLL
        for (short r = 0; r < 2; r++) {
          const int row = m0 + 16 * t + 8 * r + fm;
          vec<T, 4> v = vec<T, 4>(0);
          if (row < M) {
            v = *(const device vec<T, 4>*)(xl + (16 * t + 8 * r) * static_cast<int64_t>(K) + k + 4 * f);
          }
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < 4; j++) {
            a[4 * r + j] = v[j];
          }
        }
        STEEL_PRAGMA_UNROLL
        for (short n = 0; n < TN; n += 2) {
          Frag::mma(Dtile[t].frag_at(0, n), Dtile[t].frag_at(0, n + 1), a, metal::bool_constant<false>{}, b[n], b[n + 1], metal::bool_constant<true>{});
        }
      }
    }
  }
}

threadgroup float Ps[(WK - 1) * 16 * BN];
STEEL_PRAGMA_UNROLL
for (short t = 0; t < TILES; t++) {
  if (m0 + 16 * t < M) {
    dsv41_rows_store(Dtile[t], Ps, y + y_col, m0 + 16 * t, M, N, simd_gid);
  }
}
