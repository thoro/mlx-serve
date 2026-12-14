#!/usr/bin/env bash
# Each parity test varies the row count at two dtypes. Only dtype needs a new module at a fixed width.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PWD/.zig-toolchain:$PATH"
cache=$(mktemp -d)
trap 'rm -rf "$cache"' EXIT
export MLX_PTX_CACHE_DIR="$cache"
zig build test -Dtest-filter="fused SwiGLU is bit-identical" "$@"
zig build test -Dtest-filter="joined swiglu is bit-identical to the slice" "$@"

shopt -s nullglob
all=("$cache"/custom_kernel_mlxserve_swiglu_*.ptx)
joined=("$cache"/custom_kernel_mlxserve_swiglu_joined_*.ptx)
echo "CUDA SwiGLU compiled $((${#all[@]} - ${#joined[@]})) separate, ${#joined[@]} joined"
[[ ${#all[@]} == 4 && ${#joined[@]} == 2 ]]
