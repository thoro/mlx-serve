// Codes are row-major. The F32 scale plane follows the last row.
constexpr uint height = WEIGHT ? 128 : 1;
constexpr uint step = WEIGHT ? 8 : 1;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint b = threadgroup_position_in_grid.x, r = threadgroup_position_in_grid.y;
const uint K = x_shape[1];
const uint start = (r * height + sg) * K + b * 128 + lane * 4;
uint peak = 0;
#pragma unroll
for (uint j = 0; j < height; j += step) {
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        peak = max(peak, as_type<uint>(float(x[start + j * K + i])) & 0x7fffffffu);
}
peak = simd_max(peak);
threadgroup uint maxima[8];
if constexpr (WEIGHT) {
    if (lane == 0) maxima[sg] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak = simd_max(maxima[lane & 7]);
}
const bool bad = peak >= 0x7f800000u;
const float a = bad ? 0.0f : max(as_type<float>(peak), 1e-30f);
const float inv = bad ? 0.0f : 127.0f / a;
if (lane == 0 && sg == 0)
    y[x_shape[0] * K / 4 + r * (K / 128) + b] = bad ? 0x7fc00000u : as_type<uint>(a / 127.0f);
#pragma unroll
for (uint j = 0; j < height; j += step) {
    const uint off = start + j * K;
    char4 codes = 0;
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        if (!bad) codes[i] = char(rint(float(x[off + i]) * inv));
    y[off / 4] = as_type<uint>(codes);
}
