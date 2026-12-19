#include <cooperative_groups/reduce.h>
namespace mlx::core::cu {
using Q4T = __nv_bfloat16;

// MLX gather_qmv maintains sixteen separate BF16 accumulators per lane,
// then sums them in float before the warp reduction.
template <int K>
__device__ __forceinline__ Q4T q4_dot(const Q4T* x, const uint32_t* w, const Q4T* sc, const Q4T* bi, int row) {
    namespace cg = cooperative_groups;
    const auto warp = cg::tiled_partition<32>(cg::this_thread_block());
    using Pair = __nv_bfloat162;
    Pair sums[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) sums[p] = __float2bfloat162_rn(0.f);
#pragma unroll
    for (int base = 0; base < K; base += 512) {
        const int k = base + 16 * warp.thread_rank();
        const int offset = row * K + k;
        const auto words = load_vector<2>(w, offset / 16);
        const auto s = __bfloat162bfloat162(sc[offset / 64]);
        const auto b = __bfloat162bfloat162(bi[offset / 64]);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const auto v = load_vector<4>(reinterpret_cast<const Pair*>(x + k), i);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned byte = (words[i] >> (8 * j)) & 255u;
                // Two nibbles become exact BF16 integers by biasing both exponents to 7.
                const unsigned bits = 0x43004300u | ((byte | (byte << 12)) & 0x000f000fu);
                const auto codes = __hsub2(*reinterpret_cast<const Pair*>(&bits), __float2bfloat162_rn(128.f));
                const auto dq = __hfma2(codes, s, b);
                sums[i * 4 + j] = __hfma2(v[j], dq, sums[i * 4 + j]);
            }
        }
    }
    float sum = 0.f;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        sum += __low2float(sums[p]);
        sum += __high2float(sums[p]);
    }
    return __float2bfloat16(cg::reduce(warp, sum, cg::plus<float>{}));
}
}
