// rows_twin_codes (decode/rows_twin.zig, a test's launch): thread i runs code i & 255 in place (i >> 8) & 3 of a word
// whose other bytes are filler i >> 10, through `dsv41_qmv_e4m3`, `dsv41_qmv_e4m3_x4` and `dsv41_qmv_e4m3_x4b`:
// y `[threads, 3]` uint32, the three floats' bits.
const uint i = thread_position_in_grid.x;
const uint c = i & 255u;
const uint place = (i >> 8) & 3u;
const uint fi = i >> 10;
const uint fill = fi == 0u ? 0x00000000u : (fi == 1u ? 0xFFFFFFFFu : x[0]);
const uint q = (fill & ~(0xFFu << (8u * place))) | (c << (8u * place));
y[3 * i] = as_type<uint>(dsv41_qmv_e4m3(uint8_t(c)));
y[3 * i + 1] = as_type<uint>(dsv41_qmv_e4m3_x4(q)[place]);
y[3 * i + 2] = as_type<uint>(dsv41_qmv_e4m3_x4b(q)[place]);
