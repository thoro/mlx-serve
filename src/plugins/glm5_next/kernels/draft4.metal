// MLX qmv_fast (quantized.h, see NOTICE). Reuse two packed words per lane
// across input rows, keeping the scale and bias outside each 16-value dot.
const uint lane = thread_index_in_simdgroup;
const uint first = threadgroup_position_in_grid.y * 8 + simdgroup_index_in_threadgroup * 4;
const uint start = threadgroup_position_in_grid.z * R;
const uint rows = x_shape[0], k = x_shape[1], n = w_shape[0];
const device ushort4* words = reinterpret_cast<const device ushort4*>(w);
float acc[R][4] = {};
for (uint col = lane * 16; col < k; col += 512) {
    ushort4 codes[4];
    float scale[4], bias[4];
    for (uint j = 0; j < 4; ++j) {
        const size_t at = size_t(first + j) * k + col;
        codes[j] = words[at / 16];
        scale[j] = float(scales[at / 64]);
        bias[j] = float(biases[at / 64]);
    }
    for (uint r = 0; r < R; ++r) {
        if (start + r >= rows) break;
        float v[16];
        const float sum = glm_load_vector<bfloat, 16, 4>(x + (start + r) * k + col, v);
        for (uint j = 0; j < 4; ++j) {
            float dot = 0;
            for (uint i = 0; i < 4; ++i) {
                const ushort q = codes[j][i];
                dot += (v[4*i] * (q & 0x000f) + v[4*i+1] * (q & 0x00f0) +
                        v[4*i+2] * (q & 0x0f00) + v[4*i+3] * (q & 0xf000));
            }
            acc[r][j] += scale[j] * dot + sum * bias[j];
        }
    }
}
for (uint r = 0; r < R; ++r) {
    if (start + r >= rows) break;
    for (uint j = 0; j < 4; ++j) {
        const float value = simd_sum(acc[r][j]);
        if (lane == 0) out[(start + r) * n + first + j] = bfloat(value);
    }
}
