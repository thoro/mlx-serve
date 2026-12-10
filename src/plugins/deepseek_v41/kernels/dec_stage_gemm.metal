// Every state's product of a batched DSpark draft's stage attention in one launch (decode/stage_attn.zig): state g's
// a_g [MS, K_g] by its b_g, with the statements of MLX's NAX GEMM kernels (steel/gemm/kernels/steel_gemm_fused_nax.h
// `gemm` and steel_gemm_splitk_nax.h `gemm_splitk_nax`, MLX 266a9bd0) on that state's own M, N and K: the tile a
// simdgroup holds, the limits of its safe loads and stores and f3_gemm_loop's 32-wide k steps are those of MLX's call
// on the state alone, so each output is that call's word. a is never transposed.
//   a    TA [*, LDA]: state g's rows from row tab[4g]
//   b    TB [*, LDB]: state g's rows from row tab[4g + 1]; with TRB a row is an output column ([N_g, K], MLX's nt),
//        without it a row is a k ([K_g, N], MLX's nn)
//   tab  int [G, 4]: a's first row, b's first row, N_g, K_g
//   meta int [8]: G, MS, NW (y's columns), LDA, LDB
//   y    float [P, G MS, NW]: partition p of state g's product at [p, g MS + i, j]. P > 1 is MLX's split K: partition
//        p sums k in [p KP, (p + 1) KP), and MLX's accumulate kernel adds the partitions. With PAD every element at a
//        column from N_g up is -inf.
const int G = meta[0];
const int MS = meta[1];
const int NW = meta[2];
const int lda = meta[3];
const int ldb = meta[4];
const int ldd = NW;
const int tiles_n = (NW + BN - 1) / BN;
const int tiles_m = (MS + BM - 1) / BM;
const uint3 tid = threadgroup_position_in_grid;
const uint simd_group_id = simdgroup_index_in_threadgroup;
const int tid_x = int(tid.x);
const int tid_y = int(tid.y) % tiles_m;
const int g = (int(tid.y) / tiles_m) % G;
const int part = int(tid.y) / (tiles_m * G);
// Exit early if out of bounds
if (tiles_n <= tid_x || P <= part) {
  return;
}
const int M = MS;
const int N = tab[4 * g + 2];
const int k_start = KP * part;
const int K = (P > 1) ? min(int(KP), tab[4 * g + 3] - k_start) : tab[4 * g + 3];
const device TA* A = a + size_t(tab[4 * g]) * size_t(lda);
const device TB* B = b + size_t(tab[4 * g + 1]) * size_t(ldb);
device float* D = y + (size_t(part) * size_t(G) + size_t(g)) * size_t(MS) * size_t(ldd);
// Prepare threadgroup memory
threadgroup_barrier(mem_flags::mem_none);
// Find block in A, B, D
const int c_row = tid_y * BM;
const int c_col = tid_x * BN;
const size_t c_row_long = size_t(c_row);
const size_t c_col_long = size_t(c_col);
const size_t k_start_long = size_t(k_start);
A += k_start_long + c_row_long * lda;
B += (TRB != 0) ? (k_start_long + c_col_long * ldb) : (c_col_long + k_start_long * ldb);
D += c_row_long * ldd + c_col_long;
constexpr short SM = BM / WM;
constexpr short SN = BN / WN;
constexpr short SK = 32;
constexpr short TM = SM / 16;
constexpr short TN = SN / 16;
const short tm = SM * (simd_group_id / WN);
const short tn = SN * (simd_group_id % WN);
const int sgp_sm_int = min(int(SM), M - (c_row + tm));
const short sgp_sm = short(sgp_sm_int);
const bool is_unaligned_sm = (sgp_sm != SM);
const int sgp_sn_int = min(int(SN), N - (c_col + tn));
const short sgp_sn = short(sgp_sn_int);
const bool is_unaligned_sn = (sgp_sn != SN);
A += tm * lda;
B += (TRB != 0) ? (tn * ldb) : tn;
D += tm * ldd + tn;
NAXTile<float, TM, TN> Dtile;
const int k_iters = K / BK;
const bool k_aligned = (K % BK) == 0;
dispatch_bool(k_aligned, [&](auto kAlignedK) {
  dispatch_bool(!is_unaligned_sm, [&](auto kAlignedM) {
    dispatch_bool(!is_unaligned_sn, [&](auto kAlignedN) {
      Dtile = f3_gemm_loop<
          float,
          TA,
          TB,
          SM,
          SN,
          SK,
          BK,
          false,
          (TRB != 0),
          kAlignedM.value,
          kAlignedN.value,
          kAlignedK.value,
          float>(
          A,
          B,
          lda,
          ldb,
          K,
          k_iters,
          sgp_sm,
          sgp_sn);
      if ((kAlignedM.value || sgp_sm > 0) &&
          (kAlignedN.value || sgp_sn > 0)) {
        if constexpr (kAlignedM && kAlignedN) {
          Dtile.store(D, int(ldd));
        } else {
          Dtile.store_safe(D, int(ldd), short2(sgp_sn, sgp_sm));
        }
      }
    });
  });
});
// The pad: this simdgroup's columns from N_g up, a lane a column.
if (PAD != 0) {
  const int lane = int(thread_index_in_simdgroup);
  for (int c = lane; c < int(SN); c += 32) {
    const int col = c_col + int(tn) + c;
    if (col < N || col >= NW) continue;
    for (int r = 0; r < int(SM) && c_row + int(tm) + r < M; ++r) {
      D[r * ldd + c] = -metal::numeric_limits<float>::infinity();
    }
  }
}
