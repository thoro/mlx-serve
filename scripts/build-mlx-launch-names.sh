#!/usr/bin/env bash
# Build a sibling set of runtime libraries for Metal System Trace. Start
# from a normal stage so the trace can reuse its exact mlx-c and metallib.
set -euo pipefail
out=${1:?usage: build-mlx-launch-names.sh NEW_LIB_DIRECTORY}
root=$(cd "$(dirname "$0")/.." && pwd)
stage="$root/lib/mlx"
[ ! -e "$out" ] || { echo "Output already exists: $out" >&2; exit 1; }
for file in .version lib/libmlx.dylib lib/libmlxc.dylib lib/mlx.metallib; do
  [ -f "$stage/$file" ] || { echo "Run scripts/build-mlx.sh first" >&2; exit 1; }
done
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# Keep the patch list, CMake caches and both patched checkouts private.
mkdir "$tmp"/{lib,scripts}
cp "$root/scripts"/build-mlx{.sh,-patches.txt} "$tmp/scripts/"
cp -R "$root/patches" "$tmp/"
for name in mlx-src mlxc-src; do
  git clone -q --no-checkout "$root/lib/$name" "$tmp/lib/$name"
  git -C "$tmp/lib/$name" checkout -q --detach "$(git -C "$root/lib/$name" rev-parse HEAD)"
done
patch_sha=$(cd "$tmp" && awk 'NF && $1 !~ /^#/ {print $2}' scripts/build-mlx-patches.txt | xargs cat | shasum | cut -c1-12)
echo 'lib/mlx-src patches/metal-launch-names.patch' >> "$tmp/scripts/build-mlx-patches.txt"

# The CMake option also changes shader flags. Only enable the C++ hooks.
CXXFLAGS="${CXXFLAGS:-} -DMLX_METAL_DEBUG" bash "$tmp/scripts/build-mlx.sh"
trace="$tmp/lib/mlx"
if [ "$(sed "s/ patch=[^ ]*/ patch=$patch_sha/" "$trace/.version")" != "$(cat "$stage/.version")" ]; then
  echo "MLX pins, patches or deployment target differ from the normal stage" >&2
  exit 1
fi
mkdir "$out"
cp "$trace/lib/libmlx.dylib" "$stage/lib/libmlxc.dylib" "$stage/lib/mlx.metallib" "$out/"
