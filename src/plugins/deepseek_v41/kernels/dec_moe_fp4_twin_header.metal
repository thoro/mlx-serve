// dec_moe_fp4_twin: the decode MoE's two launches traversed expert-major, so a call of up to 64 rows reads each routed
// expert of its union once. A pass decodes an expert's codes once for up to RG of its rows and runs, for each row, the
// statements `dec_moe_fp4_up` / `dec_moe_fp4_down` run for it: the same products, summed in the same order.
// The helpers take only the banks, x and the outputs as device pointers; a pass's slots and weights come in thread
// arrays, since MLX binds an input of fewer than 8 elements (one row's routes) in `constant`.

// The eight e2m1 codes of word `a` (code i in bits 4i..4i+3) as `dec_fp4_pair` decodes them, codes i and i + 4 a shift.
inline void dec_fp4_word(uint a, thread float (&v)[8]) {
#if defined(DEC_FP4_BITS)
  // The same halves from bit fields, which cost less than a mask or an or here: a code's three low bits at 9, its
  // sign at 15 (DEC_FP4_BITS 1: the sign inserted; 2: added as the sign bit times 2^15).
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint m = extract_bits(a, uint(4 * i), 3u) << 9;
    const uint sg = extract_bits(a, uint(4 * i + 3), 1u);
#if DEC_FP4_BITS == 1
    v[i] = float(as_type<half>(ushort(insert_bits(m, sg, 15u, 1u))));
#else
    v[i] = float(as_type<half>(ushort(sg * 32768u + m)));
#endif
  }
#else
  const float2 p0 = float2(as_type<half2>(((a << 9) & 0x0E000E00u) | ((a << 12) & 0x80008000u)));
  const float2 p1 = float2(as_type<half2>(((a << 5) & 0x0E000E00u) | ((a << 8) & 0x80008000u)));
  const float2 p2 = float2(as_type<half2>(((a << 1) & 0x0E000E00u) | ((a << 4) & 0x80008000u)));
  const float2 p3 = float2(as_type<half2>(((a >> 3) & 0x0E000E00u) | (a & 0x80008000u)));
  v[0] = p0.x;
  v[1] = p1.x;
  v[2] = p2.x;
  v[3] = p3.x;
  v[4] = p0.y;
  v[5] = p1.y;
  v[6] = p2.y;
  v[7] = p3.y;
#endif
}

// `dec_fp4_up_routed` for the M rows `xr` of x and the CS output columns from `row` (bank row row + j gate,
// acc[m][2j]; row + j + N up, acc[m][2j + 1]): a row's x is read once for every column, each word decoded once.
template <int M, int CS, int K, int N, typename T>
inline void dec_twin_up_routed(const device uint32_t* w, const device uint8_t* sc, size_t row, const device T* x, thread const uint* xr, uint lane, thread float (*acc)[2 * CS]) {
  constexpr uint KW = K / 8, KG = K / 32, UPL = K / 1024;
  const device uint4* wq = (const device uint4*)(w + row * KW) + lane;
  const device uint8_t* sq = sc + row * KG + lane;
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int r = 0; r < 2 * CS; ++r) acc[m][r] = 0.0f;
#pragma unroll
  for (uint k = 0; k < UPL; ++k) {
    // Bank row of accumulator r: column r / 2, gate (r even) or up.
    uint4 q[2 * CS];
    float f[2 * CS];
#pragma unroll
    for (int r = 0; r < 2 * CS; ++r) {
      const uint at = uint(r / 2) + uint(r % 2) * uint(N);
      q[r] = wq[at * (KW / 4) + 32 * k];
      f[r] = dec_fp4_scale(uint(sq[at * KG + 32 * k]));
    }
    float d[M][2 * CS];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int r = 0; r < 2 * CS; ++r) d[m][r] = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      float xf[M][8];
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4 xq = ((const device uint4*)(x + size_t(xr[m]) * K))[(32 * k + lane) * 4 + c];
        xf[m][0] = dec_up_bf(xq.x, 0);
        xf[m][1] = dec_up_bf(xq.x, 1);
        xf[m][2] = dec_up_bf(xq.y, 0);
        xf[m][3] = dec_up_bf(xq.y, 1);
        xf[m][4] = dec_up_bf(xq.z, 0);
        xf[m][5] = dec_up_bf(xq.z, 1);
        xf[m][6] = dec_up_bf(xq.w, 0);
        xf[m][7] = dec_up_bf(xq.w, 1);
      }
#pragma unroll
      for (int r = 0; r < 2 * CS; ++r) {
        float wv[8];
        dec_fp4_word(q[r][c], wv);
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
          for (int i = 0; i < 8; ++i) d[m][r] = fma(xf[m][i], wv[i], d[m][r]);
      }
    }
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int r = 0; r < 2 * CS; ++r) acc[m][r] = fma(f[r], d[m][r], acc[m][r]);
  }
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int r = 0; r < 2 * CS; ++r) acc[m][r] = simd_sum(acc[m][r]);
}

// Output columns n0 .. n0 + CS - 1 of the M routed slots `slots` (slot s = row s / TOPK, pick s % TOPK, weight `wt`)
// through the expert whose gate row for column n0 is `row`.
template <int M, int CS, int K, int N, int TOPK, typename T>
inline void dec_twin_up_slots(const device uint32_t* w, const device uint8_t* sc, size_t row, const device T* x, thread const uint* slots, thread const float* wt, float lim, uint n0, device T* out, uint lane) {
  uint xr[M];
#pragma unroll
  for (int m = 0; m < M; ++m) xr[m] = slots[m] / TOPK;
  float acc[M][2 * CS];
  dec_twin_up_routed<M, CS, K, N, T>(w, sc, row, x, xr, lane, acc);
  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int j = 0; j < CS; ++j) out[(xr[m] * (TOPK + 1) + slots[m] % TOPK) * N + n0 + j] = dec_up_act<T>(acc[m][2 * j], acc[m][2 * j + 1], lim, wt[m]);
  }
}

// Output columns n0 .. n0 + CS - 1 of the shared expert's slot of rows r0 .. r0 + M - 1, a column at a time.
template <int M, int CS, int K, int N, int TOPK, typename T>
inline void dec_twin_up_shared(const device uint32_t* sw, const device uint8_t* ss, uint n0, const device T* x, uint r0, float lim, device T* out, uint lane) {
#pragma unroll
  for (int j = 0; j < CS; ++j) {
    float acc[M][2];
    dec_up_shared<M, K, N, T>(sw, ss, n0 + j, x + size_t(r0) * K, lane, acc);
    if (lane == 0) {
#pragma unroll
      for (int m = 0; m < M; ++m) out[((r0 + m) * (TOPK + 1) + TOPK) * N + n0 + j] = dec_up_act<T>(acc[m][0], acc[m][1], lim, 1.0f);
    }
  }
}

// `dec_twin_up_shared` with the M rows' x read once for the CS columns and a unit's codes loaded as two uint4
// (acc[m][2j] the gate, acc[m][2j + 1] the up of column n0 + j): `dec_up_shared`'s products in its order. IL: the
// sums take their products in turn (a product of every sum, then the next), each sum in its own order.
template <int M, int CS, int IL, int K, int N, int TOPK, typename T>
inline void dec_twin_up_shared_x(const device uint32_t* sw, const device uint8_t* ss, uint n0, const device T* x, uint r0, float lim, device T* out, uint lane) {
  constexpr uint KWS = K / 4, KGS = K / 32, UPL = K / 1024;
  float acc[M][2 * CS];
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int r = 0; r < 2 * CS; ++r) acc[m][r] = 0.0f;
#pragma unroll
  for (uint k = 0; k < UPL; ++k) {
    uint4 q[2 * CS][2];
    float f[2 * CS];
#pragma unroll
    for (int r = 0; r < 2 * CS; ++r) {
      const uint row = n0 + uint(r / 2) + uint(r % 2) * uint(N);
      const device uint4* p = (const device uint4*)(sw + row * KWS + lane * 8 + k * 256);
      q[r][0] = p[0];
      q[r][1] = p[1];
      const uint e = uint(ss[row * KGS + lane + 32 * k]);
      f[r] = as_type<float>(e == 0u ? 0x400000u : (e << 23)) * 256.0f;
    }
    float d[M][2 * CS];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int r = 0; r < 2 * CS; ++r) d[m][r] = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {  // eight inputs: words 2c and 2c + 1
      float xf[M][8];
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4 xq = ((const device uint4*)(x + size_t(r0 + m) * K))[(32 * k + lane) * 4 + c];
        xf[m][0] = dec_up_bf(xq.x, 0);
        xf[m][1] = dec_up_bf(xq.x, 1);
        xf[m][2] = dec_up_bf(xq.y, 0);
        xf[m][3] = dec_up_bf(xq.y, 1);
        xf[m][4] = dec_up_bf(xq.z, 0);
        xf[m][5] = dec_up_bf(xq.z, 1);
        xf[m][6] = dec_up_bf(xq.w, 0);
        xf[m][7] = dec_up_bf(xq.w, 1);
      }
      if (IL != 0) {
        float4 a[2 * CS], b[2 * CS];
#pragma unroll
        for (int r = 0; r < 2 * CS; ++r) {
          a[r] = dec_up_e4m3x4(q[r][c / 2][2 * (c % 2)]);
          b[r] = dec_up_e4m3x4(q[r][c / 2][2 * (c % 2) + 1]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
          for (int m = 0; m < M; ++m)
#pragma unroll
            for (int r = 0; r < 2 * CS; ++r) d[m][r] = fma(xf[m][i], a[r][i], d[m][r]);
#pragma unroll
          for (int m = 0; m < M; ++m)
#pragma unroll
            for (int r = 0; r < 2 * CS; ++r) d[m][r] = fma(xf[m][4 + i], b[r][i], d[m][r]);
        }
      } else {
#pragma unroll
        for (int r = 0; r < 2 * CS; ++r) {
          const float4 a = dec_up_e4m3x4(q[r][c / 2][2 * (c % 2)]);
          const float4 b = dec_up_e4m3x4(q[r][c / 2][2 * (c % 2) + 1]);
#pragma unroll
          for (int m = 0; m < M; ++m) {
            float dd = d[m][r];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              dd = fma(xf[m][i], a[i], dd);
              dd = fma(xf[m][4 + i], b[i], dd);
            }
            d[m][r] = dd;
          }
        }
      }
    }
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int r = 0; r < 2 * CS; ++r) acc[m][r] = fma(f[r], d[m][r], acc[m][r]);
  }
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int r = 0; r < 2 * CS; ++r) acc[m][r] = simd_sum(acc[m][r]);
  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int j = 0; j < CS; ++j) out[((r0 + m) * (TOPK + 1) + TOPK) * N + n0 + j] = dec_up_act<T>(acc[m][2 * j], acc[m][2 * j + 1], lim, 1.0f);
  }
}

template <int M, int CS, int IL, int K, int N, int TOPK, typename T>
inline void dec_twin_up_shared_x_m(const device uint32_t* sw, const device uint8_t* ss, uint n0, const device T* x, uint r0, float lim, device T* out, uint lane, uint m) {
  if (m == uint(M)) {
    dec_twin_up_shared_x<M, CS, IL, K, N, TOPK, T>(sw, ss, n0, x, r0, lim, out, lane);
  } else if constexpr (M > 1) {
    dec_twin_up_shared_x_m<M - 1, CS, IL, K, N, TOPK, T>(sw, ss, n0, x, r0, lim, out, lane, m);
  }
}

// The two up passes for a runtime count m (1..M): one instantiation a count, so a pass computes no row it drops.
template <int M, int CS, int K, int N, int TOPK, typename T>
inline void dec_twin_up_slots_m(const device uint32_t* w, const device uint8_t* sc, size_t row, const device T* x, thread const uint* slots, thread const float* wt, float lim, uint n0, device T* out, uint lane, uint m) {
  if (m == uint(M)) {
    dec_twin_up_slots<M, CS, K, N, TOPK, T>(w, sc, row, x, slots, wt, lim, n0, out, lane);
  } else if constexpr (M > 1) {
    dec_twin_up_slots_m<M - 1, CS, K, N, TOPK, T>(w, sc, row, x, slots, wt, lim, n0, out, lane, m);
  }
}

template <int M, int CS, int K, int N, int TOPK, typename T>
inline void dec_twin_up_shared_m(const device uint32_t* sw, const device uint8_t* ss, uint n0, const device T* x, uint r0, float lim, device T* out, uint lane, uint m) {
  if (m == uint(M)) {
    dec_twin_up_shared<M, CS, K, N, TOPK, T>(sw, ss, n0, x, r0, lim, out, lane);
  } else if constexpr (M > 1) {
    dec_twin_up_shared_m<M - 1, CS, K, N, TOPK, T>(sw, ss, n0, x, r0, lim, out, lane, m);
  }
}

// `dec_fp4_down_routed` for the M slots `xr` of x and the DC bank rows row0 + c + NC q (q < DC) a lane sums, then the
// launch's lane sums (`dec_moe_fp4_down`): lanes below NC hold column c + NC q of each slot.
template <int M, int DC, int K, int NC, typename T>
inline void dec_twin_down_routed(const device uint32_t* w, const device uint8_t* sc, size_t row0, const device T* x, thread const uint* xr, uint lane, thread float (*acc)[DC]) {
  constexpr uint NU = K / 32, STEP = 32 / NC;
  const uint c = lane % NC;
  const device uint4* wp[DC];
  const device uint8_t* sp[DC];
#pragma unroll
  for (int q = 0; q < DC; ++q) {
    const size_t row = row0 + c + NC * q;
    wp[q] = (const device uint4*)(w + row * (K / 8));
    sp[q] = sc + row * (K / 32);
  }
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int q = 0; q < DC; ++q) acc[m][q] = 0.0f;
  for (uint u = lane / NC; u < NU; u += STEP) {
    uint4 qv[DC];
    float f[DC];
#pragma unroll
    for (int q = 0; q < DC; ++q) {
      qv[q] = wp[q][u];
      f[q] = dec_fp4_scale(uint(sp[q][u]));
    }
    float d[M][DC];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int q = 0; q < DC; ++q) d[m][q] = 0.0f;
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
      float wv[DC][8];
#pragma unroll
      for (int q = 0; q < DC; ++q) dec_fp4_word(qv[q][cc], wv[q]);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4 xq = ((const device uint4*)(x + size_t(xr[m]) * K))[u * 4 + cc];
        const float xf[8] = {dec_up_bf(xq.x, 0), dec_up_bf(xq.x, 1), dec_up_bf(xq.y, 0), dec_up_bf(xq.y, 1), dec_up_bf(xq.z, 0), dec_up_bf(xq.z, 1), dec_up_bf(xq.w, 0), dec_up_bf(xq.w, 1)};
#pragma unroll
        for (int q = 0; q < DC; ++q)
#pragma unroll
          for (int i = 0; i < 8; ++i) d[m][q] = fma(xf[i], wv[q][i], d[m][q]);
      }
    }
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int q = 0; q < DC; ++q) acc[m][q] = fma(f[q], d[m][q], acc[m][q]);
  }
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int q = 0; q < DC; ++q)
#pragma unroll
      for (uint o = 16; o >= uint(NC); o >>= 1) acc[m][q] += simd_shuffle_xor(acc[m][q], o);
}

// `dec_fp4_down_shared` likewise: the shared expert's down rows d0 + c + NC q (mxfp8) against the M slots `xr`.
template <int M, int DC, int K, int NC, typename T>
inline void dec_twin_down_shared(const device uint32_t* sw, const device uint8_t* ss, uint d0, const device T* x, thread const uint* xr, uint lane, thread float (*acc)[DC]) {
  constexpr uint NU = K / 32, STEP = 32 / NC;
  const uint c = lane % NC;
  const device uint4* wp[DC];
  const device uint8_t* sp[DC];
#pragma unroll
  for (int q = 0; q < DC; ++q) {
    const size_t row = d0 + c + NC * q;
    wp[q] = (const device uint4*)(sw + row * (K / 4));
    sp[q] = ss + row * (K / 32);
  }
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int q = 0; q < DC; ++q) acc[m][q] = 0.0f;
  for (uint u = lane / NC; u < NU; u += STEP) {
    uint qs[DC][8];
    float f[DC];
#pragma unroll
    for (int q = 0; q < DC; ++q) {
      const uint4 q0 = wp[q][2 * u], q1 = wp[q][2 * u + 1];
      qs[q][0] = q0.x;
      qs[q][1] = q0.y;
      qs[q][2] = q0.z;
      qs[q][3] = q0.w;
      qs[q][4] = q1.x;
      qs[q][5] = q1.y;
      qs[q][6] = q1.z;
      qs[q][7] = q1.w;
      const uint e = uint(sp[q][u]);
      f[q] = as_type<float>(e == 0u ? 0x400000u : (e << 23)) * 256.0f;
    }
    float d[M][DC];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int q = 0; q < DC; ++q) d[m][q] = 0.0f;
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
      float4 a[DC], b[DC];
#pragma unroll
      for (int q = 0; q < DC; ++q) {
        a[q] = dec_up_e4m3x4(qs[q][2 * cc]);
        b[q] = dec_up_e4m3x4(qs[q][2 * cc + 1]);
      }
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4 xq = ((const device uint4*)(x + size_t(xr[m]) * K))[u * 4 + cc];
        const float xf[8] = {dec_up_bf(xq.x, 0), dec_up_bf(xq.x, 1), dec_up_bf(xq.y, 0), dec_up_bf(xq.y, 1), dec_up_bf(xq.z, 0), dec_up_bf(xq.z, 1), dec_up_bf(xq.w, 0), dec_up_bf(xq.w, 1)};
#pragma unroll
        for (int q = 0; q < DC; ++q) {
          float dd = d[m][q];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            dd = fma(xf[i], a[q][i], dd);
            dd = fma(xf[4 + i], b[q][i], dd);
          }
          d[m][q] = dd;
        }
      }
    }
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int q = 0; q < DC; ++q) acc[m][q] = fma(f[q], d[m][q], acc[m][q]);
  }
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int q = 0; q < DC; ++q)
#pragma unroll
      for (uint o = 16; o >= uint(NC); o >>= 1) acc[m][q] += simd_shuffle_xor(acc[m][q], o);
}

// The down passes over M part rows `xr` (each an x row: slot r (TOPK + 1) + j), shared or through the expert at row0,
// each slot's DC x NC columns from d0 written by the lanes below NC.
template <int M, int DC, int K, int N, int NC, typename T>
inline void dec_twin_down_pass(bool shared, const device uint32_t* w, const device uint8_t* sc, size_t row0, uint d0, const device T* x, thread const uint* xr, device float* parts, uint lane) {
  float acc[M][DC];
  if (shared) {
    dec_twin_down_shared<M, DC, K, NC, T>(w, sc, d0, x, xr, lane, acc);
  } else {
    dec_twin_down_routed<M, DC, K, NC, T>(w, sc, row0, x, xr, lane, acc);
  }
  if (lane < uint(NC)) {
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int q = 0; q < DC; ++q) parts[size_t(xr[m]) * N + d0 + lane + NC * q] = acc[m][q];
  }
}

// The down pass for a runtime count m (1..M) of the part rows `xr`: the shared expert's, or the routed one's at row0.
template <int M, int DC, int K, int N, int NC, typename T>
inline void dec_twin_down_m(bool shared, const device uint32_t* w, const device uint8_t* sc, size_t row0, uint d0, const device T* x, thread const uint* xr, device float* parts, uint lane, uint m) {
  if (m == uint(M)) {
    dec_twin_down_pass<M, DC, K, N, NC, T>(shared, w, sc, row0, d0, x, xr, parts, lane);
  } else if constexpr (M > 1) {
    dec_twin_down_m<M - 1, DC, K, N, NC, T>(shared, w, sc, row0, d0, x, xr, parts, lane, m);
  }
}
