#!/usr/bin/env bash
# On GB10 compare all prebuilt affine tiles to a JIT-only libmlx from the same pin.
# Usage: tests/test_cuda_qmm_aot.sh /path/to/reference/lib/mlx [lib/mlx]
set -euo pipefail
ref=${1:?pass the reference MLX prefix}
stage=${2:-lib/mlx}
work=$(mktemp -d)
trap 'rm -r "$work"' EXIT
cat >"$work/qmm.cpp" <<'CPP'
#include "mlx/mlx.h"
#include <cstdio>
#include <random>
using namespace mlx::core;

int main() {
  const auto& d = gpu::device_info();
  if (std::get<size_t>(d.at("compute_capability_major")) != 12 ||
      std::get<size_t>(d.at("compute_capability_minor")) != 1) return 77;

  std::mt19937 rng(17);
  auto matrix = [&](int m, int k) {
    std::vector<float> data(m * k);
    for (float& x : data) x = int(rng() % 1025) / 512.f - 1.f;
    return array(data.begin(), {m, k}, bfloat16);
  };
  for (int n : {2112, 2816}) {
    for (int bits : {4, 8}) {
      if (n == 2112 && bits == 8) continue;
      int k = n == 2112 ? 704 : 2112;
      auto q = quantize(matrix(n, k), 64, bits);
      for (int m : {9, 23, 55, 2048}) {
        auto y = quantized_matmul(matrix(m, k), q[0], q[1], q[2], true, 64, bits);
        y.eval();
        std::fwrite(y.data<bfloat16_t>(), 1, y.nbytes(), stdout);
      }
    }
  }
}
CPP
"${CXX:-c++}" -std=c++20 -I"$stage/include" "$work/qmm.cpp" -L"$stage/lib" -lmlx -o "$work/qmm"
run() { LD_LIBRARY_PATH="$1/lib:${LD_LIBRARY_PATH:-}" "$work/qmm"; }
run "$ref" >"$work/jit" || { rc=$?; [[ $rc == 77 ]] && { echo 'SKIP (requires GB10)'; exit 0; }; exit "$rc"; }
MLX_PTX_CACHE_DIR="$work/ptx" run "$stage" >"$work/aot"
cmp "$work/jit" "$work/aot"
if compgen -G "$work/ptx/qmm_*.ptx" >/dev/null; then
    echo "Unexpected CUDA quantized matmul compilation" >&2
    exit 1
fi
echo "PASS: prebuilt CUDA matmuls match the JIT"
