// The low nine bits name a candidate. Only the leading two carry vote mass.
const uint lane = thread_index_in_simdgroup, row = threadgroup_position_in_grid.y;
const uint E = logits_shape[1];
float keys[12];
for (uint j = 0; j < 12; ++j) {
    const uint e = lane + 32 * j;
    keys[j] = e < E ? hot_score(logits[row * E + e]) + bias[e] : -INFINITY;
}
uint id = 0;
float sum = 0.0f, score = 0.0f;
for (uint k = 0; k < 16; ++k) {
    const uint pick = hot_pop(keys, lane);
    const float s = k < 6 && pick < E ? hot_score(logits[row * E + pick]) : 0.0f;
    sum += s;
    if (lane == k) { id = pick; score = s; }
}
if (lane < 16) {
    const float share = score / (sum + 1e-20f);
    const uint v = lane < 2 ? uint(metal::max(1.0f, metal::rint(share * 4096.0f))) : 0;
    candidates[row * 16 + lane] = (v << 9) | id;
}
