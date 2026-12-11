  // q, k, v = the joined q|k|v projection of x [B, S, K] with q and k RMS-normed per head and roped, v copied: MLX's
  // rope arithmetic, the norm summed in its own order (see the header's EPI 5). w [N_, K_] with N_ = (HQ_ + 2 HK_) * 128;
  // qw, kw [128]; prm = [eps, log2(base), scale]; cs [S, 64, 2] = (cos, sin) from gemm_bf16_cuda_rope_cs.cu.
  // Outputs [B, S, heads, 128]; positions are row % S (offset 0).
  int M = 1;
  for (int i = 0; i < x_ndim - 1; i++) M *= x_shape[i];
  int lda;
  const bool norms_ok = qw_strides[0] == 1 && kw_strides[0] == 1 &&
                        ((reinterpret_cast<size_t>(qw) | reinterpret_cast<size_t>(kw)) & 15) == 0;
  if (!norms_ok || !bf16g::rows_ok(x, x_shape, x_strides, x_ndim, w, w_strides, lda)) {
    bf16g::fill_nan(q, (long long)M * HQ_ * 128);
    bf16g::fill_nan(k, (long long)M * HK_ * 128);
    bf16g::fill_nan(v, (long long)M * HK_ * 128);
    return;
  }
  int ldw = (int)w_strides[0];
  bf16g::QkRope qr;
  qr.qw = qw;
  qr.kw = kw;
  qr.prm = prm;
  qr.cs = reinterpret_cast<const float2 *>(cs);
  qr.S = x_shape[x_ndim - 2];
  qr.HQ = HQ_;
  qr.HK = HK_;
  qr.q = q;
  qr.k = k;
  qr.v = v;
  extern __shared__ __align__(128) unsigned char g_smem[];
  bf16g::gemm_tn<BM_, BN_, WARPS_M_, WARPS_N_, STAGES_, GROUP_N_, 5, 32, RASTER_>(
      x, w, q, M, N_, K_, lda, ldw, N_, blockIdx.x, g_smem, nullptr, qr);
