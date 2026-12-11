  // PyTorch's bf16 silu of every bf16 bit pattern: bf16(g / (1 + expf(-g))) in f32 (one rounding), for the GEMM's
  // PyTorch-order SwiGLU epilogue. `x` (a host scalar) is only there because a custom kernel needs an input.
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= 65536) return;
  float g = __bfloat162float(__ushort_as_bfloat16((unsigned short)i));
  silu[i] = __float2bfloat16(g / (1.f + expf(-g)));
