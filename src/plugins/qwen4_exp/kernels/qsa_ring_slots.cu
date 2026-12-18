const __nv_bfloat16* rings[] = {R0, R1, R2, R3, R4_in, R5, R6, R7, R8, R9, R10, R11,
                                R12, R13, R14, R15, R16, R17, R18, R19, R20, R21, R22, R23};
const int slot = blockIdx.x;
const uint4* ring = (const uint4*)rings[slot];
const uint4* key = (const uint4*)KNEW + slot * 16;
for (int i = threadIdx.x; i < 32 * 16; i += blockDim.x)
  ((uint4*)out)[slot * 32 * 16 + i] = i < 31 * 16 ? ring[i + 16] : key[i - 31 * 16];
