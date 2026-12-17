const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sg * 32 + lane;
constexpr int K = HC * D;
constexpr int MIX = (2 + HC) * HC;
constexpr int KS = K / SG;
const int rows = params;
const short qid = short(lane / 4);
const short mr = (qid & 4) + short((lane / 2) % 4);
const short mc = (qid & 2) * 2 + short(lane % 2) * 2;
threadgroup float part[SG][8][MIX];
threadgroup float ssp[SG][32];
threadgroup float rowss[8];
#ifdef GLM5_ONE
threadgroup float mx[8][MIX];
threadgroup float pre[8][HC];
#endif
#if COUNTER
threadgroup uint job;
for (;;) {
    if (tid == 0) job = atomic_fetch_add_explicit((device atomic_uint*)counter, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tg = job;
    if (int(tg) * 8 >= rows) break;
#else
const uint tg = threadgroup_position_in_grid.x;
#endif
const int r = int(tg) * 8 + mr;
const bool rv = r < rows;
#ifdef GLM5_EXPAND
const size_t rr = rv ? r : 0;
const int stm = int(sg) * KS / D;
const device T* rrow = res + rr * K;
const device X* brow = x + rr * D;
const float pr = post[rr * HC + stm];
float cw[HC];
for (int j = 0; j < HC; ++j) cw[j] = comb[(rr * HC + j) * HC + stm];
#else
const device T* xrow = stream + (size_t)(rv ? r : 0) * K;
#endif
simdgroup_matrix<float, 8, 8> a, b;
simdgroup_matrix<float, 8, 8> c[MIX / 8];
for (int t = 0; t < MIX / 8; ++t) c[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
float ss = 0.0f;
for (int k0 = int(sg) * KS; k0 < int(sg + 1) * KS; k0 += 8) {
#ifdef GLM5_EXPAND
    const int d = k0 - stm * D + mc;
    float2 e = 0.0f;
    #pragma unroll
    for (int j = 0; j < HC; ++j)
        e = fma(float2(cw[j]), float2(*(const device vec<T, 2>*)(rrow + j * D + d)), e);
    const float2 xv = float2(vec<T, 2>(*(const device vec<X, 2>*)(brow + d)));
    const float2 full = fma(float2(pr), xv, e);
    const vec<T, 2> rounded = vec<T, 2>(full);
    if (rv) *(device vec<T, 2>*)(stream + rr * K + k0 + mc) = rounded;
    const float2 av = rv ? (PLANT ? full : float2(rounded)) : float2(0.0f);
#else
    const float2 av = rv ? float2(float(xrow[k0 + mc]), float(xrow[k0 + mc + 1])) : float2(0.0f);
#endif
    ss = fma(av.x, av.x, fma(av.y, av.y, ss));
    reinterpret_cast<thread float2&>(a.thread_elements()) = av;
    const auto wcol = fn + (size_t)mc * K + k0 + mr;
    for (int t = 0; t < MIX / 8; ++t) {
        reinterpret_cast<thread float2&>(b.thread_elements()) = float2(float(wcol[t * 8 * K]), float(wcol[(t * 8 + 1) * K]));
        simdgroup_multiply_accumulate(c[t], a, b, c[t]);
    }
}
for (int t = 0; t < MIX / 8; ++t) {
    const float2 cv = reinterpret_cast<thread float2&>(c[t].thread_elements());
    part[sg][mr][t * 8 + mc] = cv.x;
    part[sg][mr][t * 8 + mc + 1] = cv.y;
}
ssp[sg][lane] = ss;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid < 8) {
    float acc = 0.0f;
    if constexpr (PAIR) {
        // Four lanes per matrix row in ascending lane order.
        const uint l = ((tid & 4) << 2) + ((tid & 3) << 1);
        for (uint g = 0; g < SG; ++g) {
            acc += ssp[g][l];
            acc += ssp[g][l + 1];
            acc += ssp[g][l + 8];
            acc += ssp[g][l + 9];
        }
        rowss[tid] = metal::precise::rsqrt(acc / float(K) + eps[0]);
    } else {
        for (uint g = 0; g < SG; ++g)
            for (uint l = 0; l < 32; ++l) {
                const short q = short(l / 4);
                if ((q & 4) + short((l / 2) % 4) == short(tid)) acc += ssp[g][l];
            }
        rowss[tid] = acc;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid < 8 * MIX) {
    const int row = int(tid) / MIX;
    const int col = int(tid) % MIX;
    const int gr = int(tg) * 8 + row;
    if (gr < rows) {
        float acc = 0.0f;
        for (uint g = 0; g < SG; ++g) acc += part[g][row][col];
#ifdef GLM5_ONE
        mx[row][col] = acc * rowss[row];
#else
        mixes[(size_t)gr * MIX + col] = acc * (PAIR ? rowss[row] : metal::precise::rsqrt(rowss[row] / float(K) + eps[0]));
#endif
    }
}
#ifdef GLM5_ONE
// Each SIMD group now reads a whole row, including stream words written by other groups.
threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
const int gr = int(tg) * 8 + int(sg);
if (gr < rows) {
    msv_hc_gates<HC, ITERS>((const threadgroup float*)mx[sg], base, scale[0], scale[1], scale[2],
                           float(EPS_INT * 1e-9), lane, pre[sg], post_o + gr * HC, comb_o + gr * HC * HC);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const float4 p = float4(pre[sg][0], pre[sg][1], pre[sg][2], pre[sg][3]);
    using T4 = vec<T, 4>;
    const device T4* xs = (const device T4*)(stream + (size_t)gr * K);
    constexpr int N = D / 128;
    T4 v[N];
    float sums[32] = {};
    // MLX rms_single_row: one partial per 32 four-element loads, then 32 partials.
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        const int i = j * 32 + int(lane);
        const float4 x0 = float4(xs[i]), x1 = float4(xs[D / 4 + i]);
        const float4 x2 = float4(xs[2 * (D / 4) + i]), x3 = float4(xs[3 * (D / 4) + i]);
        v[j] = T4(fma(float4(p.x), x0, fma(float4(p.y), x1, fma(float4(p.z), x2, float4(p.w) * x3))));
        float sum = 0.0f;
        for (int k = 0; k < 4; ++k) {
            const float a = float(v[j][k]);
            sum += a * a;
        }
        sums[j] = simd_sum(sum);
    }
    const float inv = metal::precise::rsqrt(simd_sum(sums[lane]) / uint(D) + eps[0]);
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        const int i = j * 32 + int(lane);
        const T4 w = ((const device T4*)nw)[i];
        T4 out;
        for (int k = 0; k < 4; ++k) out[k] = w[k] * T(float(v[j][k]) * inv);
        ((device T4*)(normed + (size_t)gr * D))[i] = out;
    }
}
#if COUNTER
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
#endif
#endif
