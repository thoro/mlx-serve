// rows_twin_kept.metal's short dequant (decode/rows_twin.zig, DSV41_KEPT_SHORT): `dsv41_rows_fp8_x4`'s four words from
// two float2 products, each bf16 taken as its float's upper half (the product holds four significant bits). The
// `dequant pairs` test runs every code and scale byte in each of a word's four places through both.
inline vec<bfloat, 4> dsv41_rows_fp8_x4_short(uint q, uint8_t s) {
  const float scale = dsv41_qmv_e8m0(s) * 256.0f;
  const float2 lo = float2(as_type<half2>(((q << 7) & 0x3F803F80u) | ((q << 8) & 0x80008000u))) * scale;
  const float2 hi = float2(as_type<half2>(((q >> 1) & 0x3F803F80u) | (q & 0x80008000u))) * scale;
  const uint p01 = (as_type<uint>(lo.x) >> 16) | (as_type<uint>(hi.x) & 0xFFFF0000u);
  const uint p23 = (as_type<uint>(lo.y) >> 16) | (as_type<uint>(hi.y) & 0xFFFF0000u);
  return as_type<vec<bfloat, 4>>(uint2(p01, p23));
}
