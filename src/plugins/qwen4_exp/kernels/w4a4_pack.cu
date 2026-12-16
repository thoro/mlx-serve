// One thread per 16 values. A row multiplier keeps the largest block in E4M3 range.
constexpr int STRIDE = K / 8 + K / 64 + 4;
const int t = threadIdx.x;
const auto* src = reinterpret_cast<const uint4*>(x + (long)blockIdx.x * K + t * 16);
const uint4 pair[2] = {src[0], src[1]};
uint32_t* dst = out + (long)blockIdx.x * STRIDE;
float v[16], peak = 0;
#pragma unroll
for (int i = 0; i < 8; ++i) {
    const auto f = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(pair)[i]);
    v[2*i] = f.x;
    v[2*i+1] = f.y;
    peak = fmaxf(peak, fmaxf(fabsf(f.x), fabsf(f.y)));
}
float top = peak;
#pragma unroll
for (int d = 16; d; d >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffff, top, d));
__shared__ float maxima[4];
if ((t & 31) == 0) maxima[t >> 5] = top;
__syncthreads();
#pragma unroll
for (int i = 0; i < K / 512; ++i) top = fmaxf(top, maxima[i]);
const float global = top > 0 ? top / 2688.f : 1.f;
const __nv_fp8_e4m3 block(peak / (6.f * global));
reinterpret_cast<uint8_t*>(dst + K / 8)[t] = block.__x;
if (t == 0) dst[K / 8 + K / 64] = __float_as_uint(global);
const float inv = block.__x ? 1.f / (static_cast<float>(block) * global) : 0.f;
uint2 q;
#pragma unroll
for (int j = 0; j < 2; ++j) {
    const float* p = v + 8*j;
    uint32_t word;
    asm("{ .reg .b8 a,b,c,d;\n"
        "cvt.rn.satfinite.e2m1x2.f32 a,%2,%1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b,%4,%3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 c,%6,%5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 d,%8,%7;\n"
        "mov.b32 %0,{a,b,c,d}; }"
        : "=r"(word) : "f"(p[0]*inv), "f"(p[1]*inv), "f"(p[2]*inv), "f"(p[3]*inv),
          "f"(p[4]*inv), "f"(p[5]*inv), "f"(p[6]*inv), "f"(p[7]*inv));
    if (j == 0) q.x = word; else q.y = word;
}
reinterpret_cast<uint2*>(dst)[t] = q;
