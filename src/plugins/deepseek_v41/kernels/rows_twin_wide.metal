// rows_twin_wide (decode/rows_twin.zig): MLX's batched fp_qmv_wide<T, 32, 8, vecs_per_tg, 16> (fp_quantized.h,
// MLX 266a9bd0), the kernel MLX runs a grouped mxfp8 projection's 2 to 17 rows on (attn_out's wo_a), with NV input
// vectors a threadgroup and RB blocks of its 4 output rows. x is `[M, B * K]` (group b of row v at v * B * K + b * K)
// and y `[M, B * N]`, the layout the groups' outputs are joined in. A lane dequantizes a group of each block's rows
// once and runs, for every vector, the kernel's statements for that row: its dot order over the group, its scale
// product, its shuffle ladder over the K lanes. WH holds the dequantized group in half: every e4m3 value is exact in
// half, so each dot reads the floats the kernel's float4 holds, in half the registers (for RB 4).
constexpr int group_size = 32;
constexpr int k_lanes = 16;
constexpr int num_simdgroups = 2;
constexpr int results_per_simdgroup = 32 / k_lanes;
constexpr int pack_factor = 4;
constexpr int bytes_per_pack = 4;
constexpr int nf4 = group_size / 4;
using WS = metal::conditional_t<WH != 0, half, float>;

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

const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
const int in_vec_size_g = in_vec_size / group_size;
const device uint8_t* wb = (const device uint8_t*)w + bi * static_cast<int64_t>(out_vec_size) * in_vec_size_w;
const device uint8_t* sb = scales + bi * static_cast<int64_t>(out_vec_size) * in_vec_size_g;

int out_row[RB];
const device uint8_t* wrow[RB];
const device uint8_t* srow[RB];
_Pragma("clang loop unroll(full)")
for (int rb = 0; rb < RB; rb++) {
  out_row[rb] = (int(tid.y) * RB + rb) * (results_per_simdgroup * num_simdgroups) + results_per_simdgroup * int(simd_gid) + sg_row;
  const int row = metal::min(out_row[rb], out_vec_size - 1);
  wrow[rb] = wb + row * static_cast<int64_t>(in_vec_size_w);
  srow[rb] = sb + row * static_cast<int64_t>(in_vec_size_g);
}

// One device pointer per streamed vector, clamped as the kernel's.
const device T* xv[NV];
_Pragma("clang loop unroll(full)")
for (int v = 0; v < NV; v++) {
  xv[v] = x + metal::min(vec0 + v, M - 1) * static_cast<int64_t>(B) * in_vec_size + bi * static_cast<int64_t>(in_vec_size);
}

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
  float s[RB];
  vec<WS, 4> w4[RB][nf4];
  _Pragma("clang loop unroll(full)")
  for (int rb = 0; rb < RB; rb++) {
    s[rb] = dsv41_qmv_e8m0(srow[rb][g]);
    const device uint8_t* wg = wrow[rb] + k0 * bytes_per_pack / pack_factor;
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < nf4; i++) {
      w4[rb][i] = vec<WS, 4>(WS(dsv41_qmv_e4m3(wg[4 * i])), WS(dsv41_qmv_e4m3(wg[4 * i + 1])), WS(dsv41_qmv_e4m3(wg[4 * i + 2])), WS(dsv41_qmv_e4m3(wg[4 * i + 3])));
    }
  }
  _Pragma("clang loop unroll(full)")
  for (int v = 0; v < NV; v++) {
    const device vec<T, 4>* xv4 = (const device vec<T, 4>*)(xv[v] + k0);
    float acc[RB];
    _Pragma("clang loop unroll(full)")
    for (int rb = 0; rb < RB; rb++) {
      acc[rb] = 0;
    }
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < nf4; j++) {
      const float4 xj = float4(xv4[j]);
      _Pragma("clang loop unroll(full)")
      for (int rb = 0; rb < RB; rb++) {
        acc[rb] += dot(float4(w4[rb][j]), xj);
      }
    }
    _Pragma("clang loop unroll(full)")
    for (int rb = 0; rb < RB; rb++) {
      result[rb][v] += s[rb] * acc[rb];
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
