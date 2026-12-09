// rows_twin (decode/rows_twin.zig): MLX's few-row quantized matmul kernels (MLX 266a9bd0) over a batched call's rows,
// each row's statements the kernel's at 16 rows or fewer, the weights read once a threadgroup. Needs the steel NAX
// headers and qmv_twin_header.metal's fp8 readers before it.

// fp_quantized_nax.h's dequantize_fp_x4<Wtype, 32, 8>: four e4m3 codes of `q` (the first lowest) at e8m0 scale `s`.
template <typename Wtype>
inline vec<Wtype, 4> dsv41_rows_fp8_x4(uint q, uint8_t s) {
  const uint lo = (q & 0x000000ff) | ((q & 0x0000ff00) << 8);
  const uint hi = ((q >> 16) & 0x000000ff) | ((q >> 8) & 0x00ff0000);
  const half2 a = as_type<half2>(((lo & 0x00800080) << 8) | ((lo & 0x007f007f) << 7));
  const half2 b = as_type<half2>(((hi & 0x00800080) << 8) | ((hi & 0x007f007f) << 7));
  const float scale = dsv41_qmv_e8m0(s) * 256.0f;
  return vec<Wtype, 4>(Wtype(float(a.x) * scale), Wtype(float(a.y) * scale), Wtype(float(b.x) * scale), Wtype(float(b.y) * scale));
}

// One 16-row tile's partials of every simdgroup summed into simdgroup 0's in fp_qmv_nax's order, then its rows
// [r0, M) stored: the kernels' epilogue for tile `D`, `Ps` the threadgroup's scratch.
template <typename Tile, typename T>
inline void dsv41_rows_store(thread Tile& D, threadgroup float* Ps, device T* y, int r0, int M, int N, uint simd_gid) {
  constexpr int WK = 8;
  constexpr int BN = 32;
  if (simd_gid > 0) {
    D.template store<float, BN, 1>(Ps + (simd_gid - 1) * 16 * BN);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid == 0) {
    for (int i = 0; i < WK - 1; i++) {
      Tile P;
      P.template load<float, BN, 1>(Ps + i * 16 * BN);
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < Tile::kNumFrags; j++) {
        D.val_frags[j] += P.val_frags[j];
      }
    }
    D.store_rows(y + r0 * static_cast<int64_t>(N), N, short(M - r0));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
