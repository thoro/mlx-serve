// hc_mix.metal's last statements over hc_mix_part.metal's simdgroup sums: thread (j, l) adds row l's mix j and square
// sums over g in order from 0, as the stock threadgroup adds its simdgroups' partials, and writes the mix. A test's
// planted control (HC_MIX_G_PLANT) adds them from the last g.
const int j = thread_position_in_grid.x, l = thread_position_in_grid.y;
const int MIX = part_shape[1], L = part_shape[0];
constexpr int G = TG / 32;
if (j >= MIX || l >= L) return;
float a = 0.0f, b = 0.0f;
#ifdef HC_MIX_G_PLANT
for (int g = G - 1; g >= 0; --g) { a += part[(size_t(l) * MIX + j) * G + g]; b += pss[size_t(l) * G + g]; }
#else
for (int g = 0; g < G; ++g) { a += part[(size_t(l) * MIX + j) * G + g]; b += pss[size_t(l) * G + g]; }
#endif
z[l * MIX + j] = a * metal::precise::rsqrt(b / float(N) + eps[0]) * scale[j] + base[j];
