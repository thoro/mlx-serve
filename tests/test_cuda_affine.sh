#!/usr/bin/env bash
# Compare GB10 affine projections byte for byte with the previous MLX stage.
set -euo pipefail
ref=${1:?pass the reference lib/mlx directory}
stage=${2:-lib/mlx}
work=$(mktemp -d)
trap 'rm -r "$work"' EXIT
cat >"$work/affine.cpp" <<'CPP'
#include "mlx/mlx.h"
#include <cstdio>
#include <random>
using namespace mlx::core;

int main() {
  const auto& d = gpu::device_info();
  if (std::get<size_t>(d.at("compute_capability_major")) != 12 ||
      std::get<size_t>(d.at("compute_capability_minor")) != 1) return 77;

  std::mt19937 rng(27);
  auto matrix = [&](int m, int k, int offset = 0) {
    std::vector<float> data(m * k + offset);
    for (float& x : data) x = (int(rng() % 8193) - 4096) / 4096.f;
    auto a = array(data.begin(), {int(data.size())}, bfloat16);
    return reshape(slice(a, {offset}, {int(data.size())}), {m, k});
  };
  for (int k : {5120, 17408, 1088}) {
    auto q = quantize(matrix(513, k), 64, 4);
    auto storage = concatenate({zeros({1}, uint32), flatten(q[0])});
    auto shifted = reshape(slice(storage, {1}, {int(storage.size())}), q[0].shape());
    for (int m = 1; m <= 6; ++m) {
      // Include contiguous slices starting one 32-bit word past the allocation.
      for (int view : {0, 1, 2}) {
        auto x = matrix(m, k, view == 1 ? 2 : 0);
        auto y = quantized_matmul(x, view == 2 ? shifted : q[0], q[1], q[2], true, 64, 4);
        y.eval();
        if (std::fwrite(y.data<bfloat16_t>(), 1, y.nbytes(), stdout) != y.nbytes()) return 1;
      }
    }
  }
  for (int k : {5120, 17408}) {
    auto q = quantize(matrix(5120, k), 64, 4);
    for (int m : {223, 224, 256, 320, 384, 448, 475, 511, 512, 2011, 2048, 4096}) {
      auto y = quantized_matmul(matrix(m, k), q[0], q[1], q[2], true, 64, 4);
      y.eval();
      if (std::fwrite(y.data<bfloat16_t>(), 1, y.nbytes(), stdout) != y.nbytes()) return 1;
    }
  }
}
CPP
"${CXX:-c++}" -std=c++20 -I"$stage/include" "$work/affine.cpp" -L"$stage/lib" -lmlx -o "$work/affine"
run() { LD_LIBRARY_PATH="$1/lib:${LD_LIBRARY_PATH:-}" "$work/affine"; }
run "$ref" >"$work/ref" || { rc=$?; [[ $rc == 77 ]] && { echo 'SKIP (requires GB10)'; exit 0; }; exit "$rc"; }
run "$stage" >"$work/new"
cmp "$work/ref" "$work/new"
echo "PASS GB10 affine qmv and qmm match the reference"
