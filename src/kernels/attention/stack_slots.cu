// MLX passes shapes and element strides by value. Select one view per block.
const auto slot = blockIdx.z, head = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
auto val = __float2bfloat16(0.f);
#define READ_SLOT(I, X, SH, ST) \
  case I: \
    if (t < SH[2]) val = X[head * ST[1] + t * ST[2] + d * ST[3]]; \
    break
switch (slot) {
  READ_SLOT(0, x0, x0_shape, x0_strides);
  READ_SLOT(1, x1, x1_shape, x1_strides);
  READ_SLOT(2, x2, x2_shape, x2_strides);
  READ_SLOT(3, x3, x3_shape, x3_strides);
  READ_SLOT(4, x4, x4_shape, x4_strides);
  READ_SLOT(5, x5, x5_shape, x5_strides);
  READ_SLOT(6, x6, x6_shape, x6_strides);
  READ_SLOT(7, x7, x7_shape, x7_strides);
  READ_SLOT(8, x8, x8_shape, x8_strides);
  READ_SLOT(9, x9, x9_shape, x9_strides);
  READ_SLOT(10, x10, x10_shape, x10_strides);
  READ_SLOT(11, x11, x11_shape, x11_strides);
  READ_SLOT(12, x12, x12_shape, x12_strides);
  READ_SLOT(13, x13, x13_shape, x13_strides);
  READ_SLOT(14, x14, x14_shape, x14_strides);
  READ_SLOT(15, x15, x15_shape, x15_strides);
  READ_SLOT(16, x16, x16_shape, x16_strides);
  READ_SLOT(17, x17, x17_shape, x17_strides);
  READ_SLOT(18, x18, x18_shape, x18_strides);
  READ_SLOT(19, x19, x19_shape, x19_strides);
  READ_SLOT(20, x20, x20_shape, x20_strides);
  READ_SLOT(21, x21, x21_shape, x21_strides);
  READ_SLOT(22, x22, x22_shape, x22_strides);
  READ_SLOT(23, x23, x23_shape, x23_strides);
  READ_SLOT(24, x24, x24_shape, x24_strides);
  READ_SLOT(25, x25, x25_shape, x25_strides);
  READ_SLOT(26, x26, x26_shape, x26_strides);
  READ_SLOT(27, x27, x27_shape, x27_strides);
  READ_SLOT(28, x28, x28_shape, x28_strides);
  READ_SLOT(29, x29, x29_shape, x29_strides);
  READ_SLOT(30, x30, x30_shape, x30_strides);
  READ_SLOT(31, x31, x31_shape, x31_strides);
}
#undef READ_SLOT
out[((slot * gridDim.x + head) * gridDim.y + t) * blockDim.x + d] = val;
