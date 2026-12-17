#!/usr/bin/env bash
# Check the actual CUDA encoder split on GB10, including explicit MLX overrides.
set -euo pipefail
cd "$(dirname "$0")/.."
prefix=${1:-lib/mlx}
cuda=${CUDA_HOME:-/usr/local/cuda}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

"${CXX:-c++}" -std=c++20 -DNDEBUG -I"$prefix/include" -Ilib/mlx-src -I"$cuda/include" \
    -I.work-mlx-linux-cuda/mlx-build/_deps/fmt-src/include \
    -x c++ - -o "$tmp/limits" -L"$prefix/lib" -L"$cuda/lib64" -lmlx -lcudart <<'CPP'
#include <mlx/mlx.h>
#include <mlx/backend/cuda/device.h>
#include <cstdio>
#include <cstdlib>

extern "C" bool mlx_cuda_set_small_graphs(bool) __attribute__((weak));

int main() {
    using namespace mlx::core;
    auto& enc = cu::get_command_encoder(default_stream(Device::gpu));
    auto& dev = enc.device();
    if (dev.compute_capability_major() != 12 || dev.compute_capability_minor() != 1) {
        std::puts("SKIP: requires sm_121");
        return 0;
    }
    auto input = zeros({1 << 20}, uint8);
    eval(input);
    enc.synchronize();
    cudaGraph_t child;
    cudaGraphNode_t node;
    if (cudaGraphCreate(&child, 0) || cudaGraphAddEmptyNode(&node, child, nullptr, 0)) return 1;
    auto check = [&](int expected_ops, int expected_mb) {
        int ops = 0, mb = 0;
        while (!enc.needs_commit() && ops < 1024) {
            enc.add_graph_node(child, "empty", false);
            ++ops;
        }
        enc.commit();
        while (!enc.needs_commit() && mb < 2048) {
            enc.set_input_array(input);
            ++mb;
        }
        enc.add_graph_node(child, "empty", false);
        enc.commit();
        std::printf("first commit at %d ops or %d MiB\n", ops, mb);
        return ops == expected_ops + 1 && mb == expected_mb + 1;
    };
    auto small = [](bool on) { return mlx_cuda_set_small_graphs && mlx_cuda_set_small_graphs(on); };
    const bool custom_ops = std::getenv("MLX_MAX_OPS_PER_BUFFER");
    const bool custom_mb = std::getenv("MLX_MAX_MB_PER_BUFFER");
    int ops = custom_ops ? 7 : 40, mb = custom_mb ? 13 : 128;
    if (!check(ops, mb)) return 1;
    bool was = small(true);
    if (!check(custom_ops ? ops : 20, custom_mb ? mb : 25)) return 1;
    if (was || !small(was) || !check(ops, mb)) return 1;
    cudaGraphDestroy(child);
}
CPP
export LD_LIBRARY_PATH="$prefix/lib:$cuda/lib64:${LD_LIBRARY_PATH:-}"
unset MLX_MAX_OPS_PER_BUFFER MLX_MAX_MB_PER_BUFFER MLX_USE_CUDA_GRAPHS
"$tmp/limits"
MLX_MAX_OPS_PER_BUFFER=7 "$tmp/limits"
MLX_MAX_MB_PER_BUFFER=13 "$tmp/limits"
MLX_MAX_OPS_PER_BUFFER=7 MLX_MAX_MB_PER_BUFFER=13 "$tmp/limits"
