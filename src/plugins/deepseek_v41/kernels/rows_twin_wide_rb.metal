// rows_twin_wide_rb (decode/rows_twin.zig): rows_twin_wide_kept.metal's statements a row (its dot order over a group,
// its scale product, its shuffle ladder over the K lanes) with a group's words outermost: a lane decodes one word of
// each of its RB output rows, reads each vector's 4 x values once for all RB, and keeps each (row, vector) pair's
// group sum in its own register, so every pair's chain is the kept kernel's. NV vectors and RB rows a lane are
// template ints; the header names the simdgroups (DSV41_WIDE_SG) and the words a step of the unrolled loop
// (DSV41_WIDE_JU: a fully unrolled loop hoists a group's every x read and spills).
constexpr int group_size = 32;
constexpr int k_lanes = 16;
constexpr int num_simdgroups = DSV41_WIDE_SG;
constexpr int rows_per_simdgroup = 2 * RB;
constexpr int pack_factor = 4;
constexpr int nf4 = group_size / 4;

const int B = int(w_shape[0]);
const int out_vec_size = int(w_shape[1]);
const int in_vec_size = int(w_shape[2]) * pack_factor;
const int M = int(x_shape[0]);
const uint3 tid = threadgroup_position_in_grid;
const uint simd_gid = simdgroup_index_in_threadgroup;
const uint simd_lid = thread_index_in_simdgroup;
const int bi = int(tid.z);

const short k_lane = simd_lid % k_lanes;
const short sg_row = simd_lid / k_lanes;
const int vec0 = int(tid.x) * NV;

const int in_vec_size_g = in_vec_size / group_size;
int out_row[RB];
const device uint8_t* wrow[RB];
const device uint8_t* srow[RB];
_Pragma("clang loop unroll(full)")
for (int rb = 0; rb < RB; rb++) {
  out_row[rb] = (int(tid.y) * num_simdgroups + int(simd_gid)) * rows_per_simdgroup + 2 * rb + sg_row;
  const int w_row = metal::min(out_row[rb], out_vec_size - 1);
  wrow[rb] = (const device uint8_t*)w + (bi * static_cast<int64_t>(out_vec_size) + w_row) * in_vec_size;
  srow[rb] = scales + (bi * static_cast<int64_t>(out_vec_size) + w_row) * in_vec_size_g;
}

// Vector v of the threadgroup: row min(vec0 + v, M - 1) of x, as the kernel clamps it.
const bool whole = vec0 + NV <= M;
const int row0 = metal::min(vec0, M - 1);
const int64_t x_stride = static_cast<int64_t>(B) * in_vec_size;
const device T* xb = x + row0 * x_stride + bi * static_cast<int64_t>(in_vec_size);

float result[RB][NV];
_Pragma("clang loop unroll(full)")
for (int rb = 0; rb < RB; rb++) {
  _Pragma("clang loop unroll(full)")
  for (int v = 0; v < NV; v++) {
    result[rb][v] = 0;
  }
}

for (int g = k_lane; g < in_vec_size_g; g += k_lanes) {
  const int k0 = g * group_size;
  float acc[RB][NV];
  _Pragma("clang loop unroll(full)")
  for (int rb = 0; rb < RB; rb++) {
    _Pragma("clang loop unroll(full)")
    for (int v = 0; v < NV; v++) {
      acc[rb][v] = 0;
    }
  }
#if DSV41_WIDE_JU == 1
  _Pragma("clang loop unroll(disable)")
#elif DSV41_WIDE_JU == 2
  _Pragma("clang loop unroll_count(2)")
#else
  _Pragma("clang loop unroll(full)")
#endif
  for (int j = 0; j < nf4; j++) {
    float4 w4[RB];
    _Pragma("clang loop unroll(full)")
    for (int rb = 0; rb < RB; rb++) {
      w4[rb] = dsv41_qmv_e4m3_x4(((const device uint*)(wrow[rb] + k0))[j]);
    }
    _Pragma("clang loop unroll(full)")
    for (int v = 0; v < NV; v++) {
      const int dv = whole ? v : metal::min(vec0 + v, M - 1) - row0;
      const float4 xj = float4(*(const device vec<T, 4>*)(xb + dv * x_stride + k0 + 4 * j));
      _Pragma("clang loop unroll(full)")
      for (int rb = 0; rb < RB; rb++) {
        acc[rb][v] += dot(w4[rb], xj);
      }
    }
  }
  _Pragma("clang loop unroll(full)")
  for (int rb = 0; rb < RB; rb++) {
    const float s = dsv41_qmv_e8m0(srow[rb][g]);
    _Pragma("clang loop unroll(full)")
    for (int v = 0; v < NV; v++) {
      result[rb][v] += s * acc[rb][v];
    }
  }
}

// Each vector's partial over its k_lanes, the kernel's shuffle ladder.
_Pragma("clang loop unroll(full)")
for (int rb = 0; rb < RB; rb++) {
  _Pragma("clang loop unroll(full)")
  for (int v = 0; v < NV; v++) {
    result[rb][v] += simd_shuffle_down(result[rb][v], 8);
    result[rb][v] += simd_shuffle_down(result[rb][v], 4);
    result[rb][v] += simd_shuffle_down(result[rb][v], 2);
    result[rb][v] += simd_shuffle_down(result[rb][v], 1);
  }
}

if (k_lane == 0) {
  _Pragma("clang loop unroll(full)")
  for (int rb = 0; rb < RB; rb++) {
    if (out_row[rb] < out_vec_size) {
      for (int v = 0; v < NV; v++) {
        if (vec0 + v < M) {
          y[(vec0 + v) * static_cast<int64_t>(B) * out_vec_size + bi * static_cast<int64_t>(out_vec_size) + out_row[rb]] = static_cast<T>(result[rb][v]);
        }
      }
    }
  }
}
#undef DSV41_WIDE_SG
#undef DSV41_WIDE_JU
