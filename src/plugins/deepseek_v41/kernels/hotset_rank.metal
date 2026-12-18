// One threadgroup. Each expert has a single writer, including experts with no votes.
const uint t = thread_position_in_threadgroup.x;
const uint E = params[0], keep = params[1];
threadgroup uint mass[384];
for (uint e = t; e < E; e += 128) {
    uint n = 0;
    for (int r = 0; r < candidates_shape[0]; ++r) {
        const uint a = candidates[r * 16], b = candidates[r * 16 + 1];
        if ((a & 511) == e) n += a >> 9;
        if ((b & 511) == e) n += b >> 9;
    }
    mass[e] = n;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
for (uint e = t; e < E; e += 128) {
    uint rank = 0;
    for (uint i = 0; i < E; ++i)
        rank += uint(mass[i] > mass[e] || (mass[i] == mass[e] && i < e));
    votes[e] = (mass[e] << 1) | uint(rank < keep);
}
