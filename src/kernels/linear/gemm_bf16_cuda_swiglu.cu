  // y = silu(gate) * up from an 8-row interleaved gate_up weight, [.., N_ / 2]. EPI_ 1: MLX's chain bit for bit, with
  // sig = MLX's sigmoid of every bf16 bit pattern ([65536]); EPI_ 3: PyTorch's order (silu in f32, one rounding).
  int M = 1;
  for (int i = 0; i < x_ndim - 1; i++) M *= x_shape[i];
  int lda;
  if (!bf16g::rows_ok(x, x_shape, x_strides, x_ndim, w, w_strides, lda)) {
    bf16g::fill_nan(y, (long long)M * (N_ / 2));
    return;
  }
  int ldw = (int)w_strides[0];
  extern __shared__ __align__(128) unsigned char g_smem[];
  bf16g::gemm_tn<BM_, BN_, WARPS_M_, WARPS_N_, STAGES_, GROUP_N_, EPI_, 32, RASTER_>(
      x, w, y, M, N_, K_, lda, ldw, N_ / 2, blockIdx.x, g_smem, sig);
