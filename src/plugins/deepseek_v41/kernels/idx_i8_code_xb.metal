// After `idx_i8_code.metal`: the vectors themselves as bf16.
#pragma clang loop unroll(full)
for (int j = 0; j < 4; ++j) xb[at + j] = bfloat(f[j]);
