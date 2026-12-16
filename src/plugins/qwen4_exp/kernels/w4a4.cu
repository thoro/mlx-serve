using namespace mlx::core::cu;
constexpr int BM = 64, BN = GU ? 64 : 128, STEP = 128;
constexpr int STRIDE = K / 8 + K / 64 + 4;
constexpr int HEIGHT = BM + 128;
__shared__ __align__(128) uint32_t buffers[2][HEIGHT * 18];
__shared__ int range[2];
const int t = threadIdx.x, lane = t & 31;
const int wm = (t / 32) * 16;
// Keep the row splits of an expert adjacent so they can share the weight tiles in L2.
const int group = blockIdx.z * gridDim.y + blockIdx.y;
const int split = group % gridDim.z;
const int e = group / gridDim.z, col = blockIdx.x * BN;
msv_expert_range(ids, ids_shape[0], e, range);
const int end = range[1];
const long base = (long)e * N + col;
auto address = [](int r, int u) { return r * 16 + (u ^ ((r & 1) * 8)); };
for (int start = range[0] + split * BM; start < end; start += gridDim.z * BM) {
    auto input = [&](int row) {
        const int i = start + row < end ? start + row : start;
        return p + (long)(GU ? rows[i] : i) * STRIDE;
    };
    auto stage = [&](int chunk) {
        uint32_t* dst = buffers[chunk & 1];
        const int r = t / 4, u = (t & 3) * 4;
        #pragma unroll
        for (int j = 0; j < BM; j += 32) {
            const uint32_t* a = input(r + j);
            msv_cp16(msv_smem(dst + address(r + j, u)), a + chunk * 16 + u, true);
        }
        if (t < BM) {
            const auto* scales = input(t) + K / 8 + chunk * 2;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::
                "r"(msv_smem(dst + HEIGHT * 16 + t * 2)), "l"(scales));
        }
        #pragma unroll
        for (int j = 0; j < 128; j += 32) {
            const int b = j + r;
            const auto* src = (GU && b >= BN ? up : w) + (base + b % BN) * (K / 8);
            msv_cp16(msv_smem(dst + address(BM + b, u)), src + chunk * 16 + u, true);
        }
        const auto* scales = (GU && t >= BN ? us : sc) + (base + t % BN) * (K / 16);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::
            "r"(msv_smem(dst + HEIGHT * 16 + (BM + t) * 2)), "l"(scales + chunk * 8));
        msv_commit();
    };
    stage(0);
    float acc[16][4] = {};
    #pragma unroll 1
    for (int chunk = 0; chunk < K / STEP; ++chunk) {
        if (chunk + 1 < K / STEP) {
            stage(chunk + 1);
            msv_wait<1>();
        } else msv_wait<0>();
        __syncthreads();
        const uint32_t* tile = buffers[chunk & 1];
        const uint32_t* sf = tile + HEIGHT * 16;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int off = h * 8 + (lane / 16) * 4;
            uint32_t a[4];
            msv_ldsm4(msv_smem(tile + address(wm + lane % 16, off)), a[0], a[1], a[2], a[3]);
            // Selector zero reads A rows r and r+8 from lanes 0 and 1 of each quad, and B from lane 0.
            const uint32_t sa = sf[(wm + lane / 4 + (lane & 1) * 8) * 2 + h];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = BM + j * 16;
                uint32_t b[4];
                msv_ldsm4(msv_smem(tile + address(r + lane % 16, off)), b[0], b[1], b[2], b[3]);
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint32_t sb = sf[(r + i * 8 + lane / 4) * 2 + h];
                    float* c = acc[j * 2 + i];
                    asm volatile(
                        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%12,%12},{%11},{%12,%12};"
                        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[i]), "r"(b[2+i]),
                          "r"(sa), "r"(sb), "h"((uint16_t)0));
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = wm + lane / 4 + h * 8;
        if (start + r < end) {
            const float scale = __uint_as_float(input(r)[K / 8 + K / 64]);
            #pragma unroll
            for (int j = 0; j < (GU ? 8 : 16); ++j) {
                __nv_bfloat162 pair;
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    T v = __float2bfloat16_rn(acc[j][h * 2 + i] * scale);
                    if (GU) {
                        v = Multiply{}(v, gs[e]);
                        const T u = __float2bfloat16_rn(acc[j+8][h * 2 + i] * scale);
                        v = Multiply{}(Multiply{}(v, Sigmoid{}(v)), u);
                    }
                    if (i) pair.y = v; else pair.x = v;
                }
                const int c = col + j * 8 + (lane & 3) * 2;
                *reinterpret_cast<__nv_bfloat162*>(out + (long)(start + r) * N + c) = pair;
            }
        }
    }
}
