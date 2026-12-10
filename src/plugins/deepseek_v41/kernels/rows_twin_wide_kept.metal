// rows_twin_wide_kept (decode/rows_twin.zig): rows_twin_wide.metal's statements a row (its dot order over a group, its
// scale product, its shuffle ladder over the K lanes), dealt another way: DSV41_WIDE_SG simdgroups a threadgroup (the
// header names it), NV vectors, one x pointer and a stride where the threadgroup's vectors are all rows of x (the
// kernel's clamped pointers at the tail), and a group's codes decoded a word at a time (`dsv41_qmv_e4m3_x4`, the
// same floats).
constexpr int group_size = 32;
constexpr int k_lanes = 16;
constexpr int num_simdgroups = DSV41_WIDE_SG;
constexpr int results_per_simdgroup = 32 / k_lanes;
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
const int out_row = int(tid.y) * (results_per_simdgroup * num_simdgroups) + results_per_simdgroup * int(simd_gid) + sg_row;
const int w_row = metal::min(out_row, out_vec_size - 1);
const device uint8_t* wrow = (const device uint8_t*)w + (bi * static_cast<int64_t>(out_vec_size) + w_row) * in_vec_size;
const device uint8_t* srow = scales + (bi * static_cast<int64_t>(out_vec_size) + w_row) * in_vec_size_g;

// Vector v of the threadgroup: row min(vec0 + v, M - 1) of x, as the kernel clamps it.
const bool whole = vec0 + NV <= M;
const int row0 = metal::min(vec0, M - 1);
const int64_t x_stride = static_cast<int64_t>(B) * in_vec_size;
const device T* xb = x + row0 * x_stride + bi * static_cast<int64_t>(in_vec_size);

float result[NV];
_Pragma("clang loop unroll(full)")
for (int v = 0; v < NV; v++) {
  result[v] = 0;
}

for (int g = k_lane; g < in_vec_size_g; g += k_lanes) {
  const int k0 = g * group_size;
  const float s = dsv41_qmv_e8m0(srow[g]);
  float4 w4[nf4];
  const device uint* wg = (const device uint*)(wrow + k0);
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < nf4; i++) {
    w4[i] = dsv41_qmv_e4m3_x4(wg[i]);
  }
  _Pragma("clang loop unroll(full)")
  for (int v = 0; v < NV; v++) {
    const int dv = whole ? v : metal::min(vec0 + v, M - 1) - row0;
    const device vec<T, 4>* xv4 = (const device vec<T, 4>*)(xb + dv * x_stride + k0);
    float acc = 0;
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < nf4; j++) {
      const float4 xj = float4(xv4[j]);
      acc += dot(w4[j], xj);
    }
    result[v] += s * acc;
  }
}

// Each vector's partial over its k_lanes, the kernel's shuffle ladder.
_Pragma("clang loop unroll(full)")
for (int v = 0; v < NV; v++) {
  result[v] += simd_shuffle_down(result[v], 8);
  result[v] += simd_shuffle_down(result[v], 4);
  result[v] += simd_shuffle_down(result[v], 2);
  result[v] += simd_shuffle_down(result[v], 1);
}

if (k_lane == 0 && out_row < out_vec_size) {
  for (int v = 0; v < NV; v++) {
    if (vec0 + v < M) {
      y[(vec0 + v) * static_cast<int64_t>(B) * out_vec_size + bi * static_cast<int64_t>(out_vec_size) + out_row] = static_cast<T>(result[v]);
    }
  }
}
#undef DSV41_WIDE_SG
