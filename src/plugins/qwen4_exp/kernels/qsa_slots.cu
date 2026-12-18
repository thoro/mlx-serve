// MLX supplies the shape and element strides of each evaluated view, including padded heads.
#define MSV_QSA_SLOTS
const T *k = k0, *v = v0;
auto k_strides = k0_strides;
auto v_strides = v0_strides;
int kL = k0_shape[2];
#define SLOT(I, K, V, KS, VS, SH) case I: k = K; v = V; k_strides = KS; v_strides = VS; kL = SH[2]; break
switch (blockIdx.z) {
  SLOT(1, k1, v1, k1_strides, v1_strides, k1_shape);
  SLOT(2, k2, v2, k2_strides, v2_strides, k2_shape);
  SLOT(3, k3, v3, k3_strides, v3_strides, k3_shape);
  SLOT(4, k4, v4, k4_strides, v4_strides, k4_shape);
  SLOT(5, k5, v5, k5_strides, v5_strides, k5_shape);
  SLOT(6, k6, v6, k6_strides, v6_strides, k6_shape);
  SLOT(7, k7, v7, k7_strides, v7_strides, k7_shape);
  SLOT(8, k8, v8, k8_strides, v8_strides, k8_shape);
  SLOT(9, k9, v9, k9_strides, v9_strides, k9_shape);
  SLOT(10, k10, v10, k10_strides, v10_strides, k10_shape);
  SLOT(11, k11, v11, k11_strides, v11_strides, k11_shape);
  SLOT(12, k12, v12, k12_strides, v12_strides, k12_shape);
  SLOT(13, k13, v13, k13_strides, v13_strides, k13_shape);
  SLOT(14, k14, v14, k14_strides, v14_strides, k14_shape);
  SLOT(15, k15, v15, k15_strides, v15_strides, k15_shape);
  SLOT(16, k16, v16, k16_strides, v16_strides, k16_shape);
  SLOT(17, k17, v17, k17_strides, v17_strides, k17_shape);
  SLOT(18, k18, v18, k18_strides, v18_strides, k18_shape);
  SLOT(19, k19, v19, k19_strides, v19_strides, k19_shape);
  SLOT(20, k20, v20, k20_strides, v20_strides, k20_shape);
  SLOT(21, k21, v21, k21_strides, v21_strides, k21_shape);
  SLOT(22, k22, v22, k22_strides, v22_strides, k22_shape);
  SLOT(23, k23, v23, k23_strides, v23_strides, k23_shape);
  SLOT(24, k24, v24, k24_strides, v24_strides, k24_shape);
  SLOT(25, k25, v25, k25_strides, v25_strides, k25_shape);
  SLOT(26, k26, v26, k26_strides, v26_strides, k26_shape);
  SLOT(27, k27, v27, k27_strides, v27_strides, k27_shape);
  SLOT(28, k28, v28, k28_strides, v28_strides, k28_shape);
  SLOT(29, k29, v29, k29_strides, v29_strides, k29_shape);
  SLOT(30, k30, v30, k30_strides, v30_strides, k30_shape);
  SLOT(31, k31, v31, k31_strides, v31_strides, k31_shape);
}
#undef SLOT
