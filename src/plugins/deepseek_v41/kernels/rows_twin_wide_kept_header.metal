// rows_twin_wide_kept.metal's decode (decode/rows_twin.zig): `dsv41_qmv_e4m3` of a word's four codes at once, the
// first lowest: each code's bits placed in a half, scaled in half and widened, two at a time. The `wide codes` test
// runs every code in each of a word's four places through both.
inline float4 dsv41_qmv_e4m3_x4(uint q) {
  const uint lo = (q & 0x000000ff) | ((q & 0x0000ff00) << 8);
  const uint hi = ((q >> 16) & 0x000000ff) | ((q >> 8) & 0x00ff0000);
  const uint lv = lo & 0x007f007f;
  const uint hv = hi & 0x007f007f;
  const half2 a = as_type<half2>(((lo & 0x00800080) << 8) | (lv << 7) | ((((lv + 0x00010001) >> 7) & 0x00010001) << 14));
  const half2 b = as_type<half2>(((hi & 0x00800080) << 8) | (hv << 7) | ((((hv + 0x00010001) >> 7) & 0x00010001) << 14));
  return float4(float2(a * half(256.0)), float2(b * half(256.0)));
}
