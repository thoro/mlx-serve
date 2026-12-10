// rows_twin_wide_rb.metal's word decode: `dsv41_qmv_e4m3_x4`'s floats from half the masks. Codes 0 and 2 go to one
// half2 and codes 1 and 3 to another, each code's seven bits at 7..13 (16 on), its sign at 15, and the NaN code's
// bit 14 from the carry its seven set bits make; scaled in half and widened. The `wide codes` test runs every code in
// each place of a word through it and the byte decode.
inline float4 dsv41_qmv_e4m3_x4b(uint q) {
  const uint a7 = (q << 7) & 0x3F803F80u;
  const uint b7 = (q >> 1) & 0x3F803F80u;
  const uint a = a7 | ((q << 8) & 0x80008000u) | ((a7 + 0x00800080u) & 0x40004000u);
  const uint b = b7 | (q & 0x80008000u) | ((b7 + 0x00800080u) & 0x40004000u);
  const float2 fa = float2(as_type<half2>(a) * half(256.0));
  const float2 fb = float2(as_type<half2>(b) * half(256.0));
  return float4(fa.x, fb.x, fa.y, fb.y);
}
