#pragma clang fp contract(off) reassociate(off)
const uint lane = thread_index_in_simdgroup;
const uint tile = thread_position_in_grid.z, base = thread_position_in_grid.y * 32;
const uint blocks = x_shape[1] / 33, K = blocks * 128, n = w_shape[ROUTES ? 1 : 0];
uint expert = 0, start = tile * 32, end = x_shape[0];
if constexpr (ROUTES != 0) {
    uint hi = w_shape[0];
    if (tile >= uint(tiles[hi])) return;
    while (expert + 1 < hi) {
        const uint mid = (expert + hi) / 2;
        if (uint(tiles[mid]) <= tile) expert = mid;
        else hi = mid;
    }
    start = offs[expert] + (tile - tiles[expert]) * 32;
    end = offs[expert + 1];
}
if (start >= end) return;
const uint live = min(32u, end - start);
const size_t first = size_t(expert) * n + base;
const uint fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
const uint fn = (((lane >> 2) & 2) | (lane & 1)) * 4;
const device uint* scales = x + size_t(x_shape[0]) * blocks * 32;
uint row[4], slot[4];
#pragma unroll
for (uint h = 0; h < 4; ++h) {
    row[h] = start + min(fm + 8 * h, live - 1);
    slot[h] = ROUTES && !LIMIT ? order[row[h]] : row[h];
}
float acc[LIMIT ? 2 : 1][32] = {};
for (uint b = 0; b < blocks; ++b) {
    float sx[4];
    #pragma unroll
    for (uint h = 0; h < 4; ++h) sx[h] = as_type<float>(scales[row[h] * blocks + b]);
    const size_t si = first / 128 * blocks + b, wi = first * K + b * 128;
    const device uchar* xp = (const device uchar*)x + size_t(start) * K + b * 128;
    #pragma unroll
    for (uint g = 0; g < (LIMIT ? 2 : 1); ++g) {
        const device uchar* wp = (g ? up : w) + wi;
        float c[32] = {};
        if (live > 16) fp8_block<32>(xp, wp, K, live, c);
        else fp8_block<16>(xp, wp, K, live, c);
        const float sw = g ? us[si] : sc[si];
        // MPP destination order is row half, column half, then two rows of four columns.
        #pragma unroll
        for (uint i = 0; i < 32; ++i) {
            const float s = sx[i / 16 * 2 + (i % 8) / 4];
            acc[g][i] += PLANT ? (c[i] * sw) * s : (c[i] * s) * sw;
        }
    }
}
#pragma unroll
for (uint i = 0; i < 32; ++i) {
    const uint h = i / 16 * 2 + (i % 8) / 4;
    if (fm + 8 * h >= live) continue;
    float v = acc[0][i];
    if constexpr (LIMIT != 0) {
        const float u = acc[1][i];
        const float gate = min(float(bfloat16_t(v)), float(LIMIT));
        const float val = clamp(float(bfloat16_t(u)), -float(LIMIT), float(LIMIT));
        const float silu = float(bfloat16_t(gate / (1.0f + metal::precise::exp(-gate))));
        const bool bad = ((as_type<uint>(v) & 0x7fffffffu) > 0x7f800000u) ||
                         ((as_type<uint>(u) & 0x7fffffffu) > 0x7f800000u);
        v = bad ? as_type<float>(0x7fc00000u) : silu * val;
    }
    y[size_t(slot[h]) * n + base + (i / 8) % 2 * 16 + fn + i % 4] = T(v);
}
#undef kernel
