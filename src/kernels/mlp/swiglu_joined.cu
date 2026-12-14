// silu(gate) * up for `both` = [..., gate | up], the CUDA twin of swiglu_joined.metal: the sigmoid
// comes from the table MLX's own op chain filled, so the result is bit-equal to that chain.
const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
if (blockIdx.x + 1 == gridDim.x) {
    unsigned n = F;
    for (int d = 0; d < both_ndim - 1; ++d) n *= both_shape[d];
    if (i >= n) return;
}
const unsigned r = i / (unsigned)F, c = i % (unsigned)F;
const T g = both[r * (unsigned)(2 * F) + c];
const T sig = sigtab[*(const unsigned short *)&g];
const T act = g * sig;
y[i] = act * both[r * (unsigned)(2 * F) + (unsigned)F + c];
