  // XS [rows, K / GS]: each group of a row of X summed as lane_qmm_row_sum_g does, its halves front to back, then low + high.
  const device bfloat* x = X + size_t(thread_position_in_grid.y) * K + size_t(thread_position_in_grid.x) * GS;
  float low = 0.0f, high = 0.0f;
  for (int i = 0; i < GS / 2; i++) low += float(x[i]);
  for (int i = 0; i < GS / 2; i++) high += float(x[GS / 2 + i]);
  XS[size_t(thread_position_in_grid.y) * (K / GS) + thread_position_in_grid.x] = low + high;
