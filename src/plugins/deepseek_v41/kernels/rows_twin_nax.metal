// rows_twin_nax (decode/rows_twin.zig): MLX's fp_qmv_nax<T, 32, 8, 8, 32> (fp_quantized_nax.h, MLX 266a9bd0), the
// mxfp8 kernel MLX runs 6 to 16 rows on, over TILES 16-row tiles of x a threadgroup (tile t: rows m0 + 16 t ..). A
// K step's codes and scales are read and dequantized once; each tile runs the kernel's fragment statements on its
// own rows into its own accumulator, and its simdgroups' partials are summed in the kernel's order (`dsv41_rows_store`).
using Frag = BaseNAXFrag;
using Wtype = bfloat;
constexpr int group_size = 32;
constexpr int bits = 8;
constexpr int WK = 8;
constexpr int BN = 32;
constexpr int BK = 128;
constexpr short TK = BK / 16;
constexpr short TN = BN / 16;
constexpr int pack_factor = 8 / bits;
constexpr short loads = bits / 4;

const int K = int(x_shape[1]);
const int M = int(x_shape[0]);
const int N = int(w_shape[0]);
const uint3 tid = threadgroup_position_in_grid;
const uint simd_gid = simdgroup_index_in_threadgroup;

const short2 coord = Frag::get_coord();
const short fm = coord.y;
const int k_lane = 8 * coord.x;
const int row_bytes = K / pack_factor;
const int row_scales = K / group_size;

const int y_col = int(tid.x) * BN;
const int m0 = int(tid.y) * 16 * TILES;
const device uint8_t* wl = (const device uint8_t*)w + (y_col + fm) * static_cast<int64_t>(row_bytes) + k_lane / pack_factor;
const device uint8_t* sl = scales + (y_col + fm) * static_cast<int64_t>(row_scales) + k_lane / group_size;
const device T* xl = x + (m0 + fm) * static_cast<int64_t>(K) + k_lane;

NAXTile<float, 1, TN> Dtile[TILES];
STEEL_PRAGMA_UNROLL
for (short t = 0; t < TILES; t++) {
  Dtile[t].clear();
}

for (int k = int(simd_gid) * BK; k < K; k += WK * BK) {
  uint4 ws[TN][2][loads];
  uint8_t ss[TN][2];
  STEEL_PRAGMA_UNROLL
  for (short n = 0; n < TN; n++) {
    STEEL_PRAGMA_UNROLL
    for (short r = 0; r < 2; r++) {
      const int row = 16 * n + 8 * r;
      const device uint8_t* wt = wl + row * static_cast<int64_t>(row_bytes) + k / pack_factor;
      const device uint8_t* st = sl + row * static_cast<int64_t>(row_scales) + k / group_size;
      STEEL_PRAGMA_UNROLL
      for (short l = 0; l < loads; l++) {
        ws[n][r][l] = *(const device uint4*)(wt + 16 * l);
      }
      ss[n][r] = *st;
    }
  }

  STEEL_PRAGMA_UNROLL
  for (short f = 0; f < TK; f++) {
    typename Frag::template dtype_frag_t<Wtype> b[TN];
    STEEL_PRAGMA_UNROLL
    for (short n = 0; n < TN; n++) {
      STEEL_PRAGMA_UNROLL
      for (short r = 0; r < 2; r++) {
        const vec<Wtype, 4> v = dsv41_rows_fp8_x4<Wtype>(ws[n][r][f / 4][f % 4], ss[n][r]);
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; j++) {
          b[n][4 * r + j] = v[j];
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
