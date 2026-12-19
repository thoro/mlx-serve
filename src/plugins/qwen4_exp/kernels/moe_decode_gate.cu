const int pair = blockIdx.y;
const int col = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
const int row = inds[pair] * 512 + col;
const auto* input = x + (pair / 8) * 2048;
const Q4T g = q4_dot<2048>(input, gw, gs, gb, row);
const Q4T u = q4_dot<2048>(input, uw, us, ub, row);
if ((threadIdx.x & 31) == 0) {
    const Q4T silu = g * sigtab[__bfloat16_as_ushort(g)];
    out[pair * 512 + col] = silu * u;
}
