    // A full piece's grouped wo_a (prompt/woa_piece.zig) as one launch of MLX's fused NAX GEMM body
    // (gate_gemm_nt.metal's statements at transpose_a false, transpose_b true, M, N and K aligned to the tile):
    // part p's grouped heads x_p [G, RS, K] by group g's weight w [G, N, K], stored at y [P RS, G N], row p RS + r,
    // columns g N + j: the rows regroupRows joins from the per-span matmuls. Threadgroup z is the group; with GY 1 the
    // group is the slow part of threadgroup y, so a group's tiles run together (GY 2: a test's planted control, the
    // next group's weight). P (meta[0]) of the eight inputs are read; the launch binds the rest to the last part.
    const device T* parts[8] = {x0, x1, x2, x3, x4, x5, x6, x7};
    const int P = int(meta[0]);
    const int G_ = int(w_shape[0]);
    const int N = int(w_shape[1]);
    const int K = int(w_shape[2]);
    const int RS = int(x0_shape[1]);
    const int lda = K;
    const int ldb = K;
    const int ldd = G_ * N;
    const int tiles_n = N / BN;
    const int tiles_m = P * RS / BM;
    const int swizzle_log = SWZ;
    const int gemm_k_iterations_aligned = K / BK;
    const uint3 tid = threadgroup_position_in_grid;
    const uint simd_group_id = simdgroup_index_in_threadgroup;
    // Find block
    const int rows_y = (tiles_m + (1 << swizzle_log) - 1) >> swizzle_log;
    const int tid_y = ((GY != 0 ? int(tid.y) % rows_y : int(tid.y)) << swizzle_log) +
        ((tid.x) & ((1 << swizzle_log) - 1));
    const int tid_x = (tid.x) >> swizzle_log;
    // Exit early if out of bounds
    if (tiles_n <= tid_x || tiles_m <= tid_y) {
      return;
    }
    const int g = GY == 0 ? int(tid.z) : GY == 1 ? int(tid.y) / rows_y : (int(tid.y) / rows_y + 1) % G_;
    // Prepare threadgroup memory
    threadgroup_barrier(mem_flags::mem_none);
    // Find block in A, B, D: the part holding the tile's rows (BM divides RS), the group's weight rows.
    const int c_row = tid_y * BM;
    const int c_col = tid_x * BN;
    const int part = c_row / RS;
    const device T* A = parts[part] + (size_t(g) * size_t(RS) + size_t(c_row - part * RS)) * size_t(lda);
    const device T* B = w + (size_t(g) * size_t(N) + size_t(c_col)) * size_t(ldb);
    device T* D = y + size_t(c_row) * size_t(ldd) + size_t(g) * size_t(N) + size_t(c_col);
    constexpr short SM = BM / WM;
    constexpr short SN = BN / WN;
    constexpr short SK = 32;
    constexpr short TM = SM / 16;
    constexpr short TN = SN / 16;
    const short tm = SM * (simd_group_id / WN);
    const short tn = SN * (simd_group_id % WN);
    A += tm * lda;
    D += tm * ldd + tn;
#ifdef DSV41_GEMM_STAGED
    // A weight tile that fits is staged (f3_gemm_staged): the same words.
    constexpr int f3_ws_n = F3_STAGED_TILES * BN * (BK + 16 / sizeof(T));
    constexpr bool f3_staged = SN % 32 == 0 && f3_ws_n * sizeof(T) <= 32768;
    threadgroup T f3_ws[f3_staged ? f3_ws_n : 1];
    if constexpr (f3_staged) {
      NAXTile<float, TM, TN> St = f3_gemm_staged<T, SM, SN, BN, BK, WM * WN * 32>(A, B, lda, ldb, K, tn, thread_index_in_threadgroup, f3_ws);
      St.store(D, int(ldd));
      return;
    }
#endif
    B += tn * ldb;
    NAXTile<float, TM, TN> Dtile = f3_gemm_loop<
        T,
        T,
        T,
        SM,
        SN,
        SK,
        BK,
        false,
        true,
        true,
        true,
        true,
        float>(
        A,
        B,
        lda,
        ldb,
        K,
        gemm_k_iterations_aligned,
        SM,
        SN);
    Dtile.store(D, int(ldd));
