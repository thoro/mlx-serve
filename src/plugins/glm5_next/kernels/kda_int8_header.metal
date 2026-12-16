#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

template <int M>
inline void kda_block(const device uint* xp, const device uint* wp, int K, int live, thread float* c) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        M, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    using ext = metal::dextents<int, 2>;
    using operand = tensor<device int8_t, ext, tensor_inline>;
    const metal::array<int, 2> strides{1, K};
    operand a((device int8_t*)xp, ext(128, live), strides);
    operand b((device int8_t*)wp, ext(128, 32), strides);
    auto ak = a.template slice<128, M>(0, 0);
    auto bk = b.template slice<128, 32>(0, 0);
    auto d = op.template get_destination_cooperative_tensor<decltype(ak), decltype(bk), int32_t>();
    #pragma unroll
    for (short i = 0; i < M; ++i) d[i] = 0;
    op.run(ak, bk, d);
    #pragma unroll
    for (short i = 0; i < M; ++i) c[i] = float(d[i]);
}
#define kernel kernel, max_total_threads_per_threadgroup(128)
