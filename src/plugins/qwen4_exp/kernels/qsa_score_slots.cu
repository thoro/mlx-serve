const float* dots[] = {POOL0, POOL1, POOL2, POOL3, POOL4, POOL5,
                       POOL6, POOL7, POOL8, POOL9, POOL10, POOL11};
const int slot = blockIdx.z, cols = meta[0], count = meta[slot + 1];
const int i = blockIdx.x * blockDim.x + threadIdx.x;
if (i >= cols) return;
float sum = -INFINITY;
if (i < count) {
  const float* p = dots[slot] + i;
  const float a = fmaxf(p[0], 0.f), b = fmaxf(p[count], 0.f);
  const float c = fmaxf(p[2 * count], 0.f), d = fmaxf(p[3 * count], 0.f);
  // MLX col_reduce_small accumulates sequentially on aligned rows, otherwise a warp reduces.
  sum = count % 4 == 0 ? ((a + b) + c) + d : (a + c) + (b + d);
}
out[slot * cols + i] = sum;
