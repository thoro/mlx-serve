// A batched DSpark draft's stage softmax over its joined logits in one launch (decode/stage_attn.zig): what MLX's max,
// maximum (the sink), subtract, exp, sum, exp and add make of each row, each statement MLX's on that row
// (kernels/reduction/ops.h `Max` and `Sum`, binary_ops.h `Maximum`, unary_ops.h `Exp`, reduction/reduce_row.h).
//   l    float [RH, W]: the scaled logits, a pad -inf
//   sink [H]: a head's sink logit (row r is head r % H)
//   meta int [8]: W, H
//   p    float [RH, W]: exp(l - m), m the larger of the row's max and its sink (NaN where the row holds one)
//   den  float [RH]: the row's sum of p as MLX's `sum` adds it, plus exp(sink - m)
// A 32-thread group a row; thread t holds elements 4 t .. 4 t + 3 of every 128, as a thread of MLX's row reduce does for a
// row of 65 to 512 elements (`row_reduce_simple`, 32 threads). SMALL: a row of at most 64, which MLX adds one element
// after the other (`row_reduce_small`).
const int W = meta[0];
const int H = meta[1];
// The thread's place in its 32-thread group, as MLX's reduce reads it (`lid.x`).
const uint lane = thread_position_in_threadgroup.x;
const uint row = thread_position_in_grid.y;
const device float* lr = l + size_t(row) * size_t(W);
device float* pr = p + size_t(row) * size_t(W);
// MLX's Max: NaN where any element is one, else the largest.
float mx = -metal::numeric_limits<float>::infinity();
float has_nan = 0.0f;
for (int j = int(lane) * 4; j < W; j += 128) {
  for (int i = 0; i < 4 && j + i < W; ++i) {
    const float v = lr[j + i];
    if (metal::isnan(v)) has_nan = 1.0f;
    mx = (v > mx) ? v : mx;
  }
}
has_nan = metal::simd_max(has_nan);
mx = metal::simd_max(mx);
if (has_nan != 0.0f) mx = metal::numeric_limits<float>::quiet_NaN();
// MLX's Maximum of the max (first) and the sink.
const float sk = float(sink[row % uint(H)]);
const float m = metal::isnan(mx) ? mx : ((mx > sk) ? mx : sk);
float tot = 0.0f;
for (int j = int(lane) * 4; j < W; j += 128) {
  for (int i = 0; i < 4 && j + i < W; ++i) {
    const float e = metal::precise::exp(lr[j + i] - m);
    pr[j + i] = e;
    tot = e + tot;
  }
}
float s = 0.0f;
if (SMALL != 0) {
  if (lane == 0u) {
    for (int j = 0; j < W; ++j) s = metal::precise::exp(lr[j] - m) + s;
  }
} else {
  s = metal::simd_sum(tot);
}
if (lane == 0u) den[row] = s + metal::precise::exp(sk - m);
