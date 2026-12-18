#pragma clang fp contract(off) reassociate(off)
const uint lane = thread_index_in_simdgroup;
const uint start = thread_position_in_grid.z * 32, base = thread_position_in_grid.y * 32;
const uint rows = x_shape[0], blocks = x_shape[1] / 33, K = blocks * 128, n = w_shape[0] * 128;
const uint live = min(32u, rows - start);
const uint fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
const uint fn = (((lane >> 2) & 2) | (lane & 1)) * 4;
const device uint* xs = x + rows * (K / 4);
const device uint* ws = w + n * (K / 4);
float acc[32] = {};
for (uint b = 0; b < blocks; ++b) {
    const device uint* xp = x + start * (K / 4) + b * 32;
    const device uint* wp = w + base * (K / 4) + b * 32;
    float c[32] = {};
    if (live > 16) kda_block<32>(xp, wp, K, live, c);
    else kda_block<16>(xp, wp, K, live, c);
    const float sw = as_type<float>(ws[base / 128 * blocks + b]);
    float sx[4];
    #pragma unroll
    for (uint h = 0; h < 4; ++h)
        sx[h] = as_type<float>(xs[(start + min(fm + 8 * h, live - 1)) * blocks + b]);
    #pragma unroll
    for (uint i = 0; i < 32; ++i)
        acc[i] += (c[i] * sx[i / 16 * 2 + (i % 8) / 4]) * sw;
}
#pragma unroll
for (uint i = 0; i < 32; ++i) {
    const uint row = start + fm + 8 * (i / 16 * 2 + (i % 8) / 4);
    if (row < rows)
        y[row * n + base + (i / 8) % 2 * 16 + fn + i % 4] = bfloat16_t(acc[i]);
}
#undef kernel
