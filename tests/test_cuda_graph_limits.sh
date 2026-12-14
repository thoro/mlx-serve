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

int main(int argc, char**) {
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
    int ops = 0, mb = 0;
    while (!enc.needs_commit() && ops < 1024) {
        enc.add_graph_node(child, "empty", false);
        ++ops;
    }
    enc.commit();
    cudaGraphDestroy(child);
    while (!enc.needs_commit() && mb < 2048) {
        enc.set_input_array(input);
        ++mb;
    }
    std::printf("first commit at %d ops or %d MiB\n", ops, mb);
    return argc == 1 ? ops != 41 || mb != 129 : ops != 8 || mb != 14;
}
CPP
export LD_LIBRARY_PATH="$prefix/lib:$cuda/lib64:${LD_LIBRARY_PATH:-}"
unset MLX_MAX_OPS_PER_BUFFER MLX_MAX_MB_PER_BUFFER MLX_USE_CUDA_GRAPHS
"$tmp/limits"
MLX_MAX_OPS_PER_BUFFER=7 MLX_MAX_MB_PER_BUFFER=13 "$tmp/limits" override
