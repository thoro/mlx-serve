// Same sqrt-softplus as route.metal. The correction bias only orders the picks.
inline float hot_score(float z) {
    if ((as_type<uint>(z) & 0x7fffffffu) >= 0x7f800000u) return 0.0f;
    const float y = metal::exp(-metal::abs(z));
    const float lp = y < 1e-4f ? y * (1.0f - y * (0.5f - y / 3.0f)) : metal::log(1.0f + y);
    return metal::sqrt(metal::max(z, 0.0f) + lp);
}

// The 32 lanes own interleaved experts. Remove the winner from its owner's list.
inline uint hot_pop(thread float *keys, uint lane) {
    float best = -INFINITY;
    uint id = 384;
    for (uint j = 0; j < 12; ++j) {
        if (keys[j] > best) {
            best = keys[j];
            id = j * 32 + lane;
        }
    }
    const float peak = metal::simd_max(best);
    const uint pick = metal::simd_min(best == peak ? id : 384u);
    if (pick == id && id < 384) keys[id / 32] = -INFINITY;
    return pick;
}
