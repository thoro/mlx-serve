// MLX argpartition returns a permutation. Its last K entries are distinct,
// so each complete block has at most one writer.
const int row = blockIdx.x, n = picks_shape[1], blocks = picks_shape[2];
const int complete = (row + 1) / maskRatio;
__shared__ unsigned char selected[maskMaxBlocks];
for (int b = threadIdx.x; b < complete; b += blockDim.x) selected[b] = 0;
__syncthreads();
for (int i = threadIdx.x; i < maskTopK; i += blockDim.x) {
    const unsigned b = picks[(row + 1) * blocks - maskTopK + i];
    if (b < complete) selected[b] = 1;
}
__syncthreads();
for (int col = threadIdx.x; col < n; col += blockDim.x) {
    const bool visible = col <= row && (col / maskRatio >= complete || selected[col / maskRatio]);
    out[row * n + col] = T(visible ? 0.0f : -INFINITY);
}
