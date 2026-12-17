// A warp expands one selected token, copying both KV vectors. The incomplete block follows all picks.
const int j = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
const int length = KB * RATIO + kL % RATIO;
if (j >= length) return;
const int slot = blockIdx.z, head = blockIdx.y, lane = threadIdx.x % 32;
const int full = kL / RATIO;
const int pick = j < KB * RATIO ? blocks[slot * KB + j / RATIO] : full;
const bool valid = j >= KB * RATIO || (unsigned)pick < (unsigned)full;
const int pos = (valid ? pick * RATIO : 0) + j % RATIO;
const long out = ((long)slot * CAP + j) * gridDim.y + head;
const T* kp = k + head * k_strides[1] + pos * k_strides[2];
const T* vp = v + head * v_strides[1] + pos * v_strides[2];
if (k_strides[3] == 1 && v_strides[3] == 1) {
  ((uint4*)keys)[out * 32 + lane] = ((const uint4*)kp)[lane];
  ((uint4*)values)[out * 32 + lane] = ((const uint4*)vp)[lane];
} else {
  for (int d = lane; d < 256; d += 32) {
    keys[out * 256 + d] = kp[d * k_strides[3]];
    values[out * 256 + d] = vp[d * v_strides[3]];
  }
}
if (!lane && !head) mask[slot * CAP + j] = static_cast<T>(valid ? 0.f : -INFINITY);
