#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
z=${ZAYA_ROOT:-../snapdragon-x2-zaya-diffusion}
c++ -O2 -std=c++17 -I"$z/local/llama/ggml/include" npu/worker.cpp \
    -L"$z/build/bin" -lggml -lggml-base -o build/htp-worker
src=diffuse-cpp/src/diffuse-graph.cpp
if ! grep -q 'dense(' "$src"; then
    git -C diffuse-cpp diff --exit-code HEAD -- src/diffuse-graph.cpp
    sed -i '1a #include "../../npu/bridge.h"' "$src"
    sed -E -i 's/ggml_mul_mat\(ctx, (layer\.[a-z_]+), +([a-z_]+)\)/dense(ctx, \1, \2, il)/g; s/ggml_mul_mat\(ctx, model.output, cur\)/dense(ctx, model.output, cur, 32)/g' "$src"
fi
[[ $(grep -c "dense(ctx" "$src") == 24 ]]
cmake --build build --target diffuse-cli -j2
