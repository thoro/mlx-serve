const uint lane = thread_index_in_simdgroup, row = threadgroup_position_in_grid.y;
const uint E = logits_shape[1];
uint picks[6], n = 0;
for (uint i = 0; i < 16 && n < 6; ++i) {
    const uint e = candidates[row * 16 + i] & 511;
    if (e < E && (votes[e] & 1)) picks[n++] = e;
}
if (n < 6) {
    float keys[12];
    for (uint j = 0; j < 12; ++j) {
        const uint e = lane + 32 * j;
        bool use = e < E && (votes[e] & 1);
        for (uint k = 0; k < n; ++k) if (picks[k] == e) use = false;
        keys[j] = use ? hot_score(logits[row * E + e]) + bias[e] : -INFINITY;
    }
    while (n < 6) picks[n++] = hot_pop(keys, lane);
}
if (lane == 0) {
    float raw[6], sum = 0.0f;
    for (uint k = 0; k < 6; ++k) {
        raw[k] = picks[k] < E ? hot_score(logits[row * E + picks[k]]) : NAN;
        sum += raw[k];
    }
    for (uint k = 0; k < 6; ++k) {
        idx[row * 6 + k] = picks[k] < E ? picks[k] : 0;
        wts[row * 6 + k] = raw[k] / (sum + 1e-20f) * scal[0];
    }
}
