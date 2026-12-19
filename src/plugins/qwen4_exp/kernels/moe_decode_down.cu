// Eight warps cover the selected experts for four output columns.
const int rank = threadIdx.x / 32;
const int pair = blockIdx.y * 8 + rank;
const int col = blockIdx.x * 4;
const int row = inds[pair] * 2048 + col;
__shared__ Q4T partial[8][4];
#pragma unroll
for (int j = 0; j < 4; ++j) {
    const Q4T d = q4_dot<512>(act + pair * 512, dw, ds, db, row + j);
    if ((threadIdx.x & 31) == 0) partial[rank][j] = Q4T(float(d) * float(scores[pair]));
}
__syncthreads();
if (threadIdx.x < 4) {
    Q4T sum = Q4T(0.f);
#pragma unroll
    for (int k = 0; k < 8; ++k) sum = Q4T(float(sum) + float(partial[k][threadIdx.x]));
    const int i = blockIdx.y * 2048 + col + threadIdx.x;
    if (SHARED) {
        const Q4T sig = sigtab[__bfloat16_as_ushort(logit[blockIdx.y])];
        const Q4T gated = Q4T(float(sig) * float(sd[i]));
        sum = Q4T(float(sum) + float(gated));
    }
    out[i] = sum;
}
