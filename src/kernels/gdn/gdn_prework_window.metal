// One SIMD group walks one head. Only its first window reads the prior chunk.
constexpr uint RB = 16;
const uint lane = thread_index_in_simdgroup;
const uint lh = thread_position_in_grid.z, r0 = thread_position_in_grid.y * RB;
const uint channel = lh * 128 + lane * 4;
const bool q = lh < HK, k = lh >= HK && lh < 2 * HK;
const uint head = q ? lh : (k ? lh - HK : lh - 2 * HK);
const device vec<T, 4>* old = (const device vec<T, 4>*)(conv_state + channel);
const device vec<T, 4>* cur = (const device vec<T, 4>*)(qkv + channel);
const uint stride = C / 4;
vec<T, 4> a = r0 == 0 ? old[0] : cur[(r0 - 3) * stride];
vec<T, 4> b = r0 == 0 ? old[stride] : cur[(r0 - 2) * stride];
vec<T, 4> c = r0 == 0 ? old[2 * stride] : cur[(r0 - 1) * stride];
float4 w[4];
for (uint i = 0; i < 4; ++i)
    w[i] = float4(*(const device vec<T, 4>*)(conv_w + 4 * (channel + i)));
#pragma unroll
for (uint j = 0; j < RB; ++j) {
    const uint r = r0 + j;
    if (r >= uint(seq)) break;
    const vec<T, 4> d = cur[r * stride];
    vec<T, 4> out;
    float ss = 0;
    for (uint i = 0; i < 4; ++i) {
        float acc = 0;
        acc += float(a[i]) * w[i].x;
        acc += float(b[i]) * w[i].y;
        acc += float(c[i]) * w[i].z;
        acc += float(d[i]) * w[i].w;
        const T x = T(acc);
        const T y = x * sigtab[as_type<ushort>(x)];
        out[i] = y;
        ss += float(y) * float(y);
    }
    a = b;
    b = PLANT ? d : c;
    c = d;
    const uint dest = (r * uint(q || k ? HK : HV) + head) * 128 + 4 * lane;
    if (q || k) {
        const float inv = metal::precise::rsqrt(simd_sum(ss) / 128.0f + qk_eps);
        for (uint i = 0; i < 4; ++i) {
            const T rms = T(1) * T(float(out[i]) * inv);
            out[i] = (q ? q_scale : k_scale) * rms;
        }
    } else if (lane == 0) {
        const uint p = r * HV + head;
        beta_out[p] = sigtab[as_type<ushort>(b_in[p])];
    }
    device T* dst = q ? q_out : (k ? k_out : v_out);
    *(device vec<T, 4>*)(dst + dest) = out;
    if (r + 3 >= uint(seq))
        *(device vec<T, 4>*)(conv_out + (r + 3 - uint(seq)) * C + channel) = d;
}
