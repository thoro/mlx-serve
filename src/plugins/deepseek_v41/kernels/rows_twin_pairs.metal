// rows_twin_pairs (decode/rows_twin.zig, a test's launch): thread i runs code i & 255 at scale byte (i >> 8) & 255 in
// place (i >> 16) & 3 of a word whose other bytes are filler i >> 18, through `dsv41_rows_fp8_x4`, the short dequant,
// and the short one at the next scale byte (the control): y `[threads, 3]` uint16.
const uint i = thread_position_in_grid.x;
const uint c = i & 255u;
const uint s = (i >> 8) & 255u;
const uint place = (i >> 16) & 3u;
const uint fi = i >> 18;
const uint fill = fi == 0u ? 0x00000000u : (fi == 1u ? 0xFFFFFFFFu : x[0]);
const uint q = (fill & ~(0xFFu << (8u * place))) | (c << (8u * place));
const vec<bfloat, 4> a = dsv41_rows_fp8_x4<bfloat>(q, uint8_t(s));
const vec<bfloat, 4> b = dsv41_rows_fp8_x4_short(q, uint8_t(s));
const vec<bfloat, 4> o = dsv41_rows_fp8_x4_short(q, uint8_t(s ^ 1u));
y[3 * i] = as_type<ushort>(a[place]);
y[3 * i + 1] = as_type<ushort>(b[place]);
y[3 * i + 2] = as_type<ushort>(o[place]);
