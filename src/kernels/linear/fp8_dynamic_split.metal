#pragma clang fp contract(off) reassociate(off)
// A group owns 32 columns of one expert. Adjacent SIMD groups compute gate and up for the same rows.
constexpr uint BANKS = LIMIT ? 2 : 1, RT = STAGED ? 2 : 1;
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const uint bank = sg % BANKS, part = sg / BANKS;
const uint tile = threadgroup_position_in_grid.z, base = threadgroup_position_in_grid.y * 32;
const uint blocks = x_shape[1] / 33, K = blocks * 128, n = TILED ? w_shape[1] * 32 : w_shape[ROUTES ? 1 : 0];
uint expert = 0, start = tile * 32 * RT, end = x_shape[0];
if constexpr (ROUTES != 0) {
    uint hi = w_shape[0];
    if (tile >= uint(tiles[hi])) return;
    while (expert + 1 < hi) {
        const uint mid = (expert + hi) / 2;
        if (uint(tiles[mid]) <= tile) expert = mid;
        else hi = mid;
    }
    start = offs[expert] + (tile - tiles[expert]) * 32 * RT;
    end = offs[expert + 1];
}
start += part * 32;
const uint live = start < end ? min(32u, end - start) : 0u;
const size_t first = size_t(expert) * n + base;
const uint fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
const uint fn = (((lane >> 2) & 2) | (lane & 1)) * 4;
const device uint* scales = x + size_t(x_shape[0]) * blocks * 32;
uint row[4], slot[4];
#pragma unroll
for (uint h = 0; h < 4; ++h) {
    row[h] = min(start + fm + 8 * h, end - 1);
    slot[h] = ROUTES && !LIMIT ? order[row[h]] : row[h];
}
constexpr uint WT = 32 * 128;
alignas(128) threadgroup uchar ws[STAGED ? BANKS * WT : 1];
threadgroup float ups[LIMIT ? RT * 32 * 32 : 1];
float acc[32] = {};
for (uint b = 0; b < blocks; ++b) {
    const size_t wi = first * K + size_t(b) * (TILED ? 4096 : 128);
    if constexpr (STAGED) {
        // Even a completely idle row tile copies weights and participates in both barriers.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint q = 0; q < BANKS; ++q) {
            const device uchar* src = (q ? up : w) + wi;
            for (uint j = sg * 32 + lane; j < WT / 16; j += RT * BANKS * 32)
                ((threadgroup uint4*)(ws + q * WT))[j] = *(const device uint4*)(src + size_t(j / 8) * K + (j % 8) * 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!live) continue;
    float sx[4];
    #pragma unroll
    for (uint h = 0; h < 4; ++h) sx[h] = as_type<float>(scales[row[h] * blocks + b]);
    const device uchar* xp = (const device uchar*)x + size_t(start) * K + b * 128;
    float c[32] = {};
    if constexpr (STAGED) {
        threadgroup uchar* wp = ws + bank * WT;
        if (live > 16) fp8_dot<32, threadgroup metal::metal_fp8_e4m3_format>(xp, wp, K, 128, live, c);
        else fp8_dot<16, threadgroup metal::metal_fp8_e4m3_format>(xp, wp, K, 128, live, c);
    } else {
        const device uchar* wp = (bank ? up : w) + wi;
        if (live > 16) fp8_block<32>(xp, wp, K, TILED ? 128 : K, live, c);
        else fp8_block<16>(xp, wp, K, TILED ? 128 : K, live, c);
    }
    const size_t si = first / 128 * blocks + b;
    const float sw = bank ? us[si] : sc[si];
    #pragma unroll
    for (uint i = 0; i < 32; ++i) {
        const float s = sx[i / 16 * 2 + (i % 8) / 4];
        acc[i] += PLANT ? (c[i] * sw) * s : (c[i] * s) * sw;
    }
}
const uint at = (part * 32 + lane) * 32;
if constexpr (LIMIT != 0) {
    if (bank && live) {
        #pragma unroll
        for (uint i = 0; i < 32; ++i) ups[at + i] = acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (!live || bank) return;
#pragma unroll
for (uint i = 0; i < 32; ++i) {
    const uint h = i / 16 * 2 + (i % 8) / 4;
    if (fm + 8 * h >= live) continue;
    float v = acc[i];
    if constexpr (LIMIT != 0) v = fp8_swiglu(v, ups[at + i], LIMIT);
    y[size_t(slot[h]) * n + base + (i / 8) % 2 * 16 + fn + i % 4] = T(v);
}
#undef kernel
