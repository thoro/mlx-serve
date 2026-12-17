const uint tid = thread_position_in_threadgroup.x;
const uint lane = tid % 32;
const uint sg = tid / 32;
const int q_pos = dims[0];
// Both stages compact in input order. Padding in the short last span sorts below -FLT_MAX.
#ifdef GLM_LOCAL
const int P = 4096;
const int start = int(threadgroup_position_in_grid.x) * P;
#define GLM_SCORE(i) (start + (i) < dims[1] ? msv_score_key(scores[start + (i)]) : 0u)
#elif defined(GLM_FINAL)
const int P = dims[2];
#define GLM_SCORE(i) (cand[i] >= 0 ? msv_score_key(scores[cand[i]]) : 0u)
#else
const int P = dims[1];
#define GLM_SCORE(i) msv_score_key(scores[i])
#endif
threadgroup atomic_uint hist[256];
threadgroup uint st[3];
threadgroup uint part_g[32];
threadgroup uint part_e[32];
if (tid == 0) { st[0] = 0u; st[1] = 0u; st[2] = uint(SEL_K); }
for (int pass = 0; pass < 4; ++pass) {
    const uint shift = uint(24 - 8 * pass);
    if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint prefix = st[0];
    const uint pmask = st[1];
    for (int i = int(tid); i < P; i += 1024) {
        const uint k = GLM_SCORE(i);
        if ((k & pmask) == prefix) atomic_fetch_add_explicit(&hist[(k >> shift) & 255u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef GLM_SERIAL_SCAN
    if (tid == 0) {
        const uint need = st[2];
        uint cum = 0u;
        int bin = 255;
        for (; bin > 0; --bin) {
            const uint c = atomic_load_explicit(&hist[bin], memory_order_relaxed);
            if (cum + c >= need) break;
            cum += c;
        }
        st[2] = need - cum;
        st[0] = prefix | (uint(bin) << shift);
        st[1] = pmask | (255u << shift);
    }
#else
    // Snapshot the rank before any group can publish the next pass.
    const uint rank = st[2];
    const uint bin = 255u - tid;
    const uint c = tid < 256 ? atomic_load_explicit(&hist[bin], memory_order_relaxed) : 0u;
    uint pre = simd_prefix_exclusive_sum(c);
    if (lane == 31 && sg < 8) part_g[sg] = pre + c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256) {
#ifndef GLM_OMIT_TOTALS
        for (uint q = 0; q < sg; ++q) pre += part_g[q];
#endif
        if (pre < rank && pre + c >= rank) {
            st[2] = rank - pre;
            st[0] = prefix | (bin << shift);
            st[1] = pmask | (255u << shift);
        }
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
const uint thr = st[0];
const uint need = st[2];
const int seg = (P + 1023) / 1024;
const int s0 = int(tid) * seg;
const int s1 = metal::min(s0 + seg, P);
uint g = 0u, e = 0u;
for (int i = s0; i < s1; ++i) {
    const uint k = GLM_SCORE(i);
    g += k > thr ? 1u : 0u;
    e += k == thr ? 1u : 0u;
}
const uint pg = simd_prefix_exclusive_sum(g);
const uint pe = simd_prefix_exclusive_sum(e);
if (lane == 31) { part_g[sg] = pg + g; part_e[sg] = pe + e; }
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0) {
    const uint a = part_g[lane];
    const uint c = part_e[lane];
    part_g[lane] = simd_prefix_exclusive_sum(a);
    part_e[lane] = simd_prefix_exclusive_sum(c);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
uint er = part_e[sg] + pe;
uint pos = part_g[sg] + pg + metal::min(er, need);
for (int i = s0; i < s1; ++i) {
    const uint k = GLM_SCORE(i);
    bool take = k > thr;
    if (k == thr) { take = er < need; ++er; }
    if (take) {
#ifdef GLM_OMIT_TOTALS
        if (pos >= SEL_K) break;
#endif
#ifdef GLM_LOCAL
        out[threadgroup_position_in_grid.x * SEL_K + pos] = start + i < dims[1] ? start + i : -1;
#else
#ifdef GLM_FINAL
        const int id = cand[i];
#else
        const int id = i;
#endif
        const bool valid = id >= 0 && (id + 1) * KPOOL - 1 <= q_pos;
        for (int c = 0; c < KPOOL; ++c) out[int(pos) * KPOOL + c] = valid ? id * KPOOL + c : -1;
#endif
        ++pos;
    }
}
#undef GLM_SCORE
#ifndef GLM_LOCAL
for (int col = SEL_K * KPOOL + int(tid); col < OUT_W; col += 1024) {
    int v = -1;
    if (col >= TOPK_W && col < TOPK_W + TAIL_W) {
        const int t = col - TOPK_W;
        const int tail_count = (q_pos + 1) % KPOOL;
        if (t < tail_count) v = q_pos + 1 - tail_count + t;
    }
    out[col] = v;
}
#endif
