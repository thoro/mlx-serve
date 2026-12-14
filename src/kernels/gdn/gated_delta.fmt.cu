const int n = blockIdx.z * blockDim.z + threadIdx.z;
const int b_idx = n / Hv;
const int hv_idx = n % Hv;
const int hk_idx = hv_idx / (Hv / Hk);
constexpr int parts = RPW == 8 ? 2 : 1;
constexpr int lanes = 32 / parts, rows = RPW / parts;
constexpr int width = Dk / 32, n_per_t = width * parts;
const int T = T_arr[0];
// Pair the columns of lanes i and i+16 locally, retaining both original dot products.
const int dk_idx = threadIdx.x % lanes;
auto col = [&](int i) {{ return (dk_idx + (i / width) * lanes) * width + i % width; }};
const int dv0 = (blockIdx.y * blockDim.y + threadIdx.y) * RPW + (threadIdx.x / lanes) * rows;
auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;
auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
auto y_ = y + b_idx * T * Hv * Dv + hv_idx * Dv;
auto i_state = state_in + (n * Dv + dv0) * Dk;
auto o_state = state_out + (n * Dv + dv0) * Dk;
float state[rows][n_per_t];
for (int r = 0; r < rows; ++r)
  for (int i = 0; i < n_per_t; ++i) state[r][i] = static_cast<float>(i_state[r * Dk + col(i)]);
{s}
auto beta_ = beta + b_idx * T * Hv;
float kn[n_per_t], qn[n_per_t], gn[{s}], vn[rows], bn;
auto load = [&](int tt) {{
  for (int i = 0; i < n_per_t; ++i) {{
    const int s_idx = col(i);
    kn[i] = static_cast<float>(k_[(long)tt * Hk * Dk + s_idx]);
    qn[i] = static_cast<float>(q_[(long)tt * Hk * Dk + s_idx]);
    {s}
  }}
  for (int r = 0; r < rows; ++r) vn[r] = static_cast<float>(v_[(long)tt * Hv * Dv + dv0 + r]);
  bn = static_cast<float>(beta_[(long)tt * Hv + hv_idx]);
}};
if (T > 0) load(0);
for (int t = 0; t < T; ++t) {{
  float kc[n_per_t], qc[n_per_t], gc[{s}], vc[rows];
  for (int i = 0; i < n_per_t; ++i) {{ kc[i] = kn[i]; qc[i] = qn[i]; }}
  for (int i = 0; i < {s}; ++i) gc[i] = gn[i];
  for (int r = 0; r < rows; ++r) vc[r] = vn[r];
  const float bc = bn;
  if (t + 1 < T) load(t + 1);
  for (int r = 0; r < rows; ++r) {{
    float kv_mem[parts] = {{}};
    for (int i = 0; i < n_per_t; ++i) {{
      state[r][i] = state[r][i] * {s};
      kv_mem[i / width] += state[r][i] * kc[i];
    }}
    const float delta = (vc[r] - gdn_warp_sum(kv_mem)) * bc;
    float out[parts] = {{}};
    for (int i = 0; i < n_per_t; ++i) {{
      state[r][i] = state[r][i] + kc[i] * delta;
      out[i / width] += state[r][i] * qc[i];
    }}
    const float sum = gdn_warp_sum(out);
    if (dk_idx == 0) y_[(long)t * Hv * Dv + dv0 + r] = static_cast<OutT>(sum);
  }}
{s}}}
for (int r = 0; r < rows; ++r)
  for (int i = 0; i < n_per_t; ++i) o_state[r * Dk + col(i)] = static_cast<StT>(state[r][i]);
