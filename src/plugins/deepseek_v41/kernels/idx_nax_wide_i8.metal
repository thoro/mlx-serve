constexpr int KN = 32, KSTR = 128, R_PER_SG = 3, RB = 8 * R_PER_SG;
const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
const ushort lane = thread_index_in_simdgroup;
const int L = q_shape[0], nb = keys_shape[0];
// A threadgroup takes 24 slots of its block of six threadgroups (144 rows), and the block's refused rows take the
// block's first slots: coded and refused rows stand apart, so a threadgroup runs one matrix unit and stages one kind
// of key tile. A row's scores go to the row's own place.
constexpr int OB = 6;
const int ty = int(threadgroup_position_in_grid.y);
const int l0 = ty * RB;
const int s_max = metal::min(l0 + RB - 1, L - 1);
const int it_n = meta[2];
const int tile0 = int(threadgroup_position_in_grid.x) * (it_n * KN);
// The threadgroup's rows are any of its block's, so the bound is what the launch's last row sees.
const int max_seen = (meta[0] + L) / meta[1];
// Past the bound every threadgroup of these tiles only fills, so each fills the rows at its own place.
if (tile0 >= max_seen) {
  const int end = metal::min(nb, tile0 + it_n * KN);
  for (int s = l0; s <= s_max; ++s)
    for (int n = tile0 + int(tid); n < end; n += 256) scores[size_t(s) * nb + n] = -INFINITY;
  return;
}

// The block's order, the same in each of its threadgroups. Lane i of simdgroup g looks at row b0 + 32 g + i, coded
// when none of its 32 exponents is -128. The row's slot is its count among the rows of its kind before it, the
// refused rows first.
const int b0 = (ty / OB) * (OB * RB);
const int bn = metal::min(OB * RB, L - b0);
const int at_row = int(sg) * 32 + int(lane);
threadgroup uchar tg_row[OB * RB];
threadgroup uint tg_kind[8][2];
{
  uint refused = 0u, coded = 0u;
  if (at_row < bn) {
    const device uint4* e4 = (const device uint4*)(qe + size_t(b0 + at_row) * 32);
    // A byte is 0x80 where the word with that bit flipped has a zero byte.
    const uint4 a = e4[0] ^ uint4(0x80808080u), b = e4[1] ^ uint4(0x80808080u);
    const uint4 z = ((a - uint4(0x01010101u)) & ~a & uint4(0x80808080u)) |
                    ((b - uint4(0x01010101u)) & ~b & uint4(0x80808080u));
    refused = uint(metal::any(z != uint4(0u)));
    coded = 1u - refused;
  }
  const uint at_refused = metal::simd_prefix_exclusive_sum(refused);
  const uint at_coded = metal::simd_prefix_exclusive_sum(coded);
  const uint n_refused = metal::simd_sum(refused), n_coded = metal::simd_sum(coded);
  if (lane == 0) {
    tg_kind[sg][0] = n_refused;
    tg_kind[sg][1] = n_coded;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  uint refused_before = 0u, coded_before = 0u, refused_all = 0u;
  #pragma clang loop unroll(full)
  for (uint g = 0u; g < 8u; ++g) {
    refused_all += tg_kind[g][0];
    if (g < sg) {
      refused_before += tg_kind[g][0];
      coded_before += tg_kind[g][1];
    }
  }
  if (refused != 0u) tg_row[refused_before + at_refused] = uchar(at_row);
  if (coded != 0u) tg_row[refused_all + coded_before + at_coded] = uchar(at_row);
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
}

const ushort qid = lane >> 2;
const short fm = short((qid & 4u) | ((lane >> 1) & 3u));
const short fn = short(((qid & 2u) | (lane & 1u)) * 4u);
// After the head sum's halvings (lane bit 1, then 2, then 4) a lane holds one key of the tile: u = bit 1,
// j = 2 * bit 2 + bit 4.
const bool hb1 = (lane & 2u) != 0u, hb2 = (lane & 4u) != 0u, hb4 = (lane & 16u) != 0u;
const int key_lane = (hb1 ? 16 : 0) + int(fn) + (hb2 ? 2 : 0) + (hb4 ? 1 : 0);
const float sc = wsc[0];
auto pow2 = [](int e) { return as_type<float>(uint(e + 127) << 23); };
int lr[R_PER_SG], seen[R_PER_SG];
float w0[R_PER_SG], w1[R_PER_SG], w2[R_PER_SG], w3[R_PER_SG];
// sq holds four query units, or four unit-scaled weights in the factored build.
bool r8[R_PER_SG];
float sq[R_PER_SG][4];
#ifdef IDX_SPLIT7
// Which 16-head half holds the row's split heads (1 low, 2 high; 0 none): one 16-row call of their `q8lo` codes a tile
// starts the row's destination. A row with both halves split takes the bf16 arm, as a refused row.
uint split[R_PER_SG];
#endif
uint mix = 0u;
#pragma clang loop unroll(full)
for (int rr = 0; rr < R_PER_SG; ++rr) {
  const int slot = l0 - b0 + int(sg) + rr * 8;
  lr[rr] = L;
  if (slot < bn) lr[rr] = b0 + int(tg_row[slot]);
  r8[rr] = false;
#ifdef IDX_SPLIT7
  split[rr] = 0u;
#endif
  #pragma clang loop unroll(full)
  for (int h = 0; h < 4; ++h) sq[rr][h] = 0.0f;
  if (lr[rr] < L) {
    seen[rr] = (meta[0] + lr[rr] + 1) / meta[1];
    const size_t wb = size_t(lr[rr]) * 32;
    w0[rr] = float(w[wb + fm]) * sc;
    w1[rr] = float(w[wb + fm + 8]) * sc;
    w2[rr] = float(w[wb + fm + 16]) * sc;
    w3[rr] = float(w[wb + fm + 24]) * sc;
    int e[4];
    uint coded = 1u;
#ifdef IDX_SPLIT7
    uint split_lo = 0u, split_hi = 0u;
#endif
    #pragma clang loop unroll(full)
    for (int h = 0; h < 4; ++h) {
      e[h] = int(qe[wb + fm + 8 * h]);
#ifdef IDX_SPLIT7
      // The lane's heads fm and fm + 8 are the low half, fm + 16 and fm + 24 the high half.
      if (e[h] >= IDX_SPLIT_FIRST) {
        e[h] -= IDX_SPLIT_BIAS;
        if (h < 2) split_lo = 1u; else split_hi = 1u;
      }
#endif
      coded &= uint(e[h] != -128);
    }
#ifdef IDX_UNIT_WEIGHT_EXP
    const float weights[4] = {w0[rr], w1[rr], w2[rr], w3[rr]};
    #pragma clang loop unroll(full)
    for (int h = 0; h < 4; ++h) {
      const uint mag = as_type<uint>(weights[h]) & 0x7fffffffu;
      const int ex = int(mag >> 23) - 127 + e[h];
      coded &= uint(mag == 0u || (ex >= -IDX_UNIT_WEIGHT_EXP && ex <= IDX_UNIT_WEIGHT_EXP));
    }
#endif
#ifdef IDX_SPLIT7
    split[rr] = (metal::simd_max(split_lo) != 0u ? 1u : 0u) | (metal::simd_max(split_hi) != 0u ? 2u : 0u);
    if (split[rr] == 3u) {
      coded = 0u;
      split[rr] = 0u;
    }
#endif
    r8[rr] = metal::simd_min(coded) != 0u;
    if (r8[rr]) {
      #pragma clang loop unroll(full)
#ifdef IDX_UNIT_WEIGHT_EXP
      for (int h = 0; h < 4; ++h) sq[rr][h] = weights[h] * pow2(e[h]);
#else
      for (int h = 0; h < 4; ++h) sq[rr][h] = pow2(e[h]);
#endif
    }
    mix |= r8[rr] ? 1u : 2u;
  } else {
    seen[rr] = 0;
    w0[rr] = 0.0f;
    w1[rr] = 0.0f;
    w2[rr] = 0.0f;
    w3[rr] = 0.0f;
  }
}
// Whether any of the threadgroup's rows runs int8 (bit 0) or bf16 (bit 1): which key tiles it stages.
threadgroup uint tg_mix[8];
if (lane == 0) tg_mix[sg] = mix;
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
uint all_mix = 0u;
#pragma clang loop unroll(full)
for (int g = 0; g < 8; ++g) all_mix |= tg_mix[g];
const bool rows8 = (all_mix & 1u) != 0u, rows16 = (all_mix & 2u) != 0u;

using ext_t = metal::dextents<int, 2>;
using str_t = metal::array<int, 2>;
constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
    32, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk8_op;
#ifdef IDX_SPLIT7
constexpr auto lo_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<lo_desc, metal::execution_simdgroup> lo8_op;
constexpr auto acc_desc = mpp::tensor_ops::matmul2d_descriptor(
    32, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<acc_desc, metal::execution_simdgroup> acc8_op;
#endif

alignas(16) threadgroup bfloat kt[2][KN * KSTR];
alignas(16) threadgroup int8_t kt8[2][KN * KSTR];
const int k_local = int(tid) >> 3;
const int c_sub = int(tid) & 7;
auto load_raw = [&](int n0, thread uint4& v0, thread uint4& v1) {
  const int kn = n0 + k_local;
  if (kn < nb) {
    const device uint4* kp = (const device uint4*)(keys + size_t(kn) * KSTR + c_sub * 16);
    v0 = kp[0];
    v1 = kp[1];
  } else {
    v0 = uint4(0u);
    v1 = uint4(0u);
  }
};
auto store_kt = [&](int buf, uint4 v0, uint4 v1) {
  threadgroup uint4* dst = (threadgroup uint4*)(kt[buf] + k_local * KSTR + c_sub * 16);
  dst[0] = v0;
  dst[1] = v1;
};
auto load8 = [&](int n0, thread uint4& v) {
  const int kn = n0 + k_local;
  if (kn < nb) v = *(const device uint4*)(k8 + size_t(kn) * KSTR + c_sub * 16);
  else v = uint4(0u);
};
auto store8 = [&](int buf, uint4 v) {
  *(threadgroup uint4*)(kt8[buf] + k_local * KSTR + c_sub * 16) = v;
};
#ifdef IDX_UNIT_WEIGHT_EXP
int output_exp[2];
#else
int ek[2][8];
#endif
bool t8[2] = {false, false};
auto tile_units = [&](int n0, int buf, thread uint& coded) {
#ifdef IDX_UNIT_WEIGHT_EXP
  // After the head sum each lane owns one key. All 32 lanes vote on the tile.
  const int n = n0 + key_lane;
  output_exp[buf] = n < nb ? int(ke[n]) : 0;
  coded = uint(output_exp[buf] != -128);
#else
  coded = 1u;
  // A tile inside the keys needs no bound a key.
  if (n0 + KN <= nb) {
    #pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
      ek[buf][i] = int(ke[n0 + (i >> 2) * 16 + int(fn) + (i & 3)]);
      coded &= uint(ek[buf][i] != -128);
    }
    return;
  }
  #pragma clang loop unroll(full)
  for (int i = 0; i < 8; ++i) {
    const int n = n0 + (i >> 2) * 16 + int(fn) + (i & 3);
    ek[buf][i] = n < nb ? int(ke[n]) : 0;
    coded &= uint(ek[buf][i] != -128);
  }
#endif
};

uint4 nv0 = uint4(0u), nv1 = uint4(0u), n8 = uint4(0u);
uint tile_coded = 0u;
if (tile0 < nb) {
  tile_units(tile0, 0, tile_coded);
  t8[0] = metal::simd_min(tile_coded) != 0u;
  if (t8[0] && rows8) {
    load8(tile0, n8);
    store8(0, n8);
  }
  if (!t8[0] || rows16) {
    load_raw(tile0, nv0, nv1);
    store_kt(0, nv0, nv1);
  }
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

for (int it = 0; it < it_n; ++it) {
  const int n0 = tile0 + it * KN;
  if (n0 >= nb) break;
  if (n0 >= max_seen) {
    const int end = metal::min(nb, tile0 + it_n * KN);
    for (int s = l0; s <= s_max; ++s)
      for (int n = n0 + int(tid); n < end; n += 256) scores[size_t(s) * nb + n] = -INFINITY;
    break;
  }
  const int buf = it & 1;
  const bool has_next = (it + 1 < it_n) && (n0 + KN < nb) && (n0 + KN < max_seen);
  bool next8 = false, next16 = false;
  if (has_next) {
    tile_units(n0 + KN, buf ^ 1, tile_coded);
    t8[buf ^ 1] = metal::simd_min(tile_coded) != 0u;
    next8 = t8[buf ^ 1] && rows8;
    next16 = !t8[buf ^ 1] || rows16;
    if (next8) load8(n0 + KN, n8);
    if (next16) load_raw(n0 + KN, nv0, nv1);
  }
  const bool tile8 = t8[buf];
  // Read only by the int8 arm, which runs only where every key of the tile is coded.
#ifdef IDX_UNIT_WEIGHT_EXP
  const float output_unit = pow2(tile8 ? output_exp[buf] : 0);
#else
  float sk[8];
  #pragma clang loop unroll(full)
  for (int i = 0; i < 8; ++i) sk[i] = pow2(ek[buf][i]);
#endif
  tensor<threadgroup bfloat, ext_t, metal::tensor_inline> kt_t(kt[buf], ext_t(128, 32), str_t{1, KSTR});
  auto k0 = kt_t.template slice<128, 32>(0, 0);
  tensor<threadgroup int8_t, ext_t, metal::tensor_inline> kt8_t(kt8[buf], ext_t(128, 32), str_t{1, KSTR});
  auto k80 = kt8_t.template slice<128, 32>(0, 0);
  #pragma clang loop unroll(full)
  for (int rr = 0; rr < R_PER_SG; ++rr) {
    const int l = lr[rr];
    if (l < L) {
      if (n0 >= seen[rr]) {
        const int n = n0 + int(lane);
        if (n < nb) scores[size_t(l) * nb + n] = -INFINITY;
      } else {
        // The 32 dots of the lane: head fm + 8 * (bit 2 | bit 4 << 1) of element i, key (bit 3) * 16 + fn + (i & 3).
        float d[32];
        if (tile8 && r8[rr]) {
          tensor<device int8_t, ext_t, metal::tensor_inline> q8_t(
              (device int8_t*)(q8 + size_t(l) * 32 * 128), ext_t(128, 32), str_t{1, 128});
          auto q80 = q8_t.template slice<128, 32>(0, 0);
#ifdef IDX_SPLIT7
          if (split[rr] != 0u) {
            // A split head's codes are a here and b in `q8lo` (c = a + b): the 16-row call of the half's b codes lands
            // on the elements the 32-row call keeps for that half (elements 0-15 rows 0-15, 16-31 rows 16-31), and
            // the 32-row call adds the a codes' products to it. Whole numbers under 2^22: the same c . k.
            tensor<device int8_t, ext_t, metal::tensor_inline> lo_t(
                (device int8_t*)(q8lo + size_t(l) * 32 * 128 + (split[rr] == 2u ? 16 * 128 : 0)), ext_t(128, 16), str_t{1, 128});
            auto lo0 = lo_t.template slice<128, 16>(0, 0);
            auto cl = lo8_op.template get_destination_cooperative_tensor<decltype(lo0), decltype(k80), int32_t>();
            lo8_op.run(lo0, k80, cl);
            auto cs = acc8_op.template get_destination_cooperative_tensor<decltype(q80), decltype(k80), int32_t>();
#ifdef IDX_SPLIT7_PLANT
            const uint lo_half = 3u - split[rr];
#else
            const uint lo_half = split[rr];
#endif
            if (lo_half == 1u) {
              #pragma clang loop unroll(full)
              for (int i = 0; i < 16; ++i) {
                cs[i] = cl[i];
                cs[16 + i] = 0;
              }
            } else {
              #pragma clang loop unroll(full)
              for (int i = 0; i < 16; ++i) {
                cs[i] = 0;
                cs[16 + i] = cl[i];
              }
            }
            acc8_op.run(q80, k80, cs);
            #pragma clang loop unroll(full)
            for (int i = 0; i < 32; ++i) d[i] = float(cs[i]);
          } else {
            auto ci = qk8_op.template get_destination_cooperative_tensor<decltype(q80), decltype(k80), int32_t>();
            qk8_op.run(q80, k80, ci);
            #pragma clang loop unroll(full)
            for (int i = 0; i < 32; ++i) d[i] = float(ci[i]);
          }
#else
          auto ci = qk8_op.template get_destination_cooperative_tensor<decltype(q80), decltype(k80), int32_t>();
          qk8_op.run(q80, k80, ci);
          // The sum is a whole number under 2^21, so the conversion and both scales are exact.
          #pragma clang loop unroll(full)
#ifdef IDX_UNIT_WEIGHT_EXP
          for (int i = 0; i < 32; ++i) d[i] = float(ci[i]);
#else
          for (int i = 0; i < 32; ++i)
            d[i] = float(ci[i]) * sq[rr][((i >> 2) & 1) | ((i >> 4) << 1)] * sk[((i >> 3) & 1) * 4 + (i & 3)];
#endif
#endif
        } else {
          tensor<device bfloat, ext_t, metal::tensor_inline> qt_t(
              (device bfloat*)(q + size_t(l) * 32 * 128), ext_t(128, 32), str_t{1, 128});
          auto q0 = qt_t.template slice<128, 32>(0, 0);
          auto c = qk_op.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
          qk_op.run(q0, k0, c);
          #pragma clang loop unroll(full)
          for (int i = 0; i < 32; ++i) d[i] = c[i];
        }
        // The lane's eight products (the wide scorer's relu, weight and in-lane sum), then the sum over its fm group by
        // halves: each step adds the two values the wide scorer's butterfly adds (lane bit 1, then 2, then 4), keeping
        // the keys whose bit is the lane's. The same additions in the same tree, so the same word; a lane stores one.
#ifdef IDX_UNIT_WEIGHT_EXP
#define IDX_WEIGHT(h) ((tile8 && r8[rr]) ? sq[rr][h] : w##h[rr])
#else
#define IDX_WEIGHT(h) w##h[rr]
#endif
        float a[2][4];
        #pragma clang loop unroll(full)
        for (int u = 0; u < 2; ++u) {
          #pragma clang loop unroll(full)
          for (int j = 0; j < 4; ++j) {
            const float d0 = d[u * 8 + j];
            const float d1 = d[u * 8 + 4 + j];
            const float d2 = d[16 + u * 8 + j];
            const float d3 = d[16 + u * 8 + 4 + j];
            a[u][j] = ((d0 < 0.0f) ? 0.0f : d0) * IDX_WEIGHT(0)
                    + ((d1 < 0.0f) ? 0.0f : d1) * IDX_WEIGHT(1)
                    + ((d2 < 0.0f) ? 0.0f : d2) * IDX_WEIGHT(2)
                    + ((d3 < 0.0f) ? 0.0f : d3) * IDX_WEIGHT(3);
          }
        }
#undef IDX_WEIGHT
        float s1[4], s2[2];
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
          const float keep = hb1 ? a[1][j] : a[0][j], give = hb1 ? a[0][j] : a[1][j];
          s1[j] = keep + metal::simd_shuffle_xor(give, ushort(2));
        }
        #pragma clang loop unroll(full)
        for (int t = 0; t < 2; ++t) {
          const float keep = hb2 ? s1[2 + t] : s1[t], give = hb2 ? s1[t] : s1[2 + t];
          s2[t] = keep + metal::simd_shuffle_xor(give, ushort(4));
        }
        const float keep = hb4 ? s2[1] : s2[0], give = hb4 ? s2[0] : s2[1];
#ifdef IDX_UNIT_WEIGHT_EXP
        // Every nonzero partial stays normal with or without the key unit. Each rounding commutes with the shift.
        const float sum = keep + metal::simd_shuffle_xor(give, ushort(16));
        const float sv = (tile8 && r8[rr]) ? sum * output_unit : sum;
#else
        const float sv = keep + metal::simd_shuffle_xor(give, ushort(16));
#endif
        const int n = n0 + key_lane;
        if (n < nb) scores[size_t(l) * nb + n] = n < seen[rr] ? sv : -INFINITY;
      }
    }
  }
  if (has_next) {
    if (next8) store8(buf ^ 1, n8);
    if (next16) store_kt(buf ^ 1, nv0, nv1);
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
}
