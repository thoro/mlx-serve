#!/usr/bin/env bash
# With no argument check the ordinary stage. Pass the trace library directory to check names.
set -euo pipefail
if [ "$(uname -s)" != Darwin ]; then
  echo "SKIP: Metal requires macOS"
  exit 0
fi
lib=""
if [ "$#" -gt 0 ]; then lib="$(cd "$1" && pwd)"; fi
cd "$(dirname "$0")/.."
lib=${lib:-"$PWD/lib/mlx/lib"}
[ -f "$lib/libmlx.dylib" ] || { echo "Missing libmlx.dylib in $lib" >&2; exit 1; }
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

cat > "$tmp/labels.cpp" <<'CPP'
#include <iostream>
#include "mlx/backend/metal/device.h"
#include "mlx/fast.h"
#include "mlx/ops.h"
#include "mlx/transforms.h"

namespace mx = mlx::core;

int main(int argc, char**) {
  if (!mx::device_count(mx::Device::gpu) ||
      !std::get<std::string>(mx::device_info(mx::Device::gpu).at("architecture")).starts_with("applegpu")) {
    std::cout << "SKIP: requires a physical Apple GPU\n";
    return 0;
  }
  auto stream = mx::default_stream(mx::Device::gpu);
  auto& enc = mx::metal::get_command_encoder(stream);
  auto read_label = [&](const mx::array& output) {
    // eval finalizes the stream and replaces the encoder's current buffer.
    auto buffer = NS::RetainPtr(enc.get_command_buffer());
    mx::eval(output);
    auto label = buffer->label();
    return std::string(label ? label->utf8String() : "");
  };

  mx::array x({1.f, 2.f});
  auto sum = mx::add(x, x, stream);
  auto op = read_label(sum);
  auto kernel = mx::fast::metal_kernel("label_probe", {"x"}, {"out"}, "out[0] = x[0];");
  auto y = kernel({sum}, {{1}}, {mx::float32}, {1, 1, 1}, {1, 1, 1}, {}, {}, false, stream);
  auto custom = read_label(y.at(0));
  std::cout << "op=[" << op << "] kernel=[" << custom << "]\n";
  const bool trace = argc > 1;
  return (op.find("Add") != std::string::npos) != trace ||
         (custom.find("label_probe") != std::string::npos) != trace ||
         custom.find("CustomKernel") != std::string::npos || y[0].item<float>() != 2.f;
}
CPP
xcrun clang++ -std=c++20 -O2 -DNDEBUG -D_METAL_ -DACCELERATE_NEW_LAPACK \
  -mmacosx-version-min=26.2 -Ilib/mlx/include -Ilib/mlx/include/metal_cpp \
  "$tmp/labels.cpp" -L"$lib" -Wl,-rpath,"$lib" -lmlx -framework Foundation -framework Metal -o "$tmp/labels"
MLX_MAX_OPS_PER_BUFFER=1 "$tmp/labels" "$@"
