// Rows of up to 17 sources joined into one array (decode/stage_attn.zig): output row r is row map[2r + 1] of source
// map[2r], each row meta[0] elements. A copy, so every element keeps its bits. A thread an element.
//   x0..x16 T [*, C]: the sources (a slot no row names may repeat another)
//   map  int [R, 2]: each output row's source and row
//   meta int [1]: C
const int C = meta[0];
const int c = int(thread_position_in_grid.x);
const uint r = thread_position_in_grid.y;
if (c >= C) return;
const size_t at = size_t(map[2 * r + 1]) * size_t(C) + size_t(c);
T v;
switch (map[2 * r]) {
  case 0: v = x0[at]; break;
  case 1: v = x1[at]; break;
  case 2: v = x2[at]; break;
  case 3: v = x3[at]; break;
  case 4: v = x4[at]; break;
  case 5: v = x5[at]; break;
  case 6: v = x6[at]; break;
  case 7: v = x7[at]; break;
  case 8: v = x8[at]; break;
  case 9: v = x9[at]; break;
  case 10: v = x10[at]; break;
  case 11: v = x11[at]; break;
  case 12: v = x12[at]; break;
  case 13: v = x13[at]; break;
  case 14: v = x14[at]; break;
  case 15: v = x15[at]; break;
  default: v = x16[at]; break;
}
out[size_t(r) * size_t(C) + size_t(c)] = v;
