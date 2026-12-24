#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(git -C diffuse-cpp rev-parse HEAD) == 1d2bd6a2e6907c257742c174064e1e4f17f2bb70 ]] || { echo "Unexpected diffuse-cpp version" >&2; exit 1; }
python3 x2/generate.py
c++ -O3 -fopenmp -std=c++17 -Ix2 -Idiffuse-cpp/{include,src,ggml/include} x2/fast.cpp build/x2-model.cpp \
    -Lbuild/ggml/src -lggml -lggml-cpu -lggml-base -Wl,-rpath,'$ORIGIN/ggml/src' -o build/fast.tmp
mv build/fast.tmp build/fast
if [[ ${1:-} != --cpu ]]; then
    z=${ZAYA_ROOT:-../snapdragon-x2-zaya-diffusion}
    [[ $(git -C "$z/local/llama" rev-parse HEAD) == 2aefca1ff323eda6bf667344c5b63e90704ae706 ]] || { echo "Unexpected ZAYA runtime version" >&2; exit 1; }
    g=$z/local/llama/ggml
    h=$g/src/ggml-hexagon
    c++ -std=c++17 -O2 -I"$g/include" -I"$g/src" -I"$h" -I"$h/htp" -L"$z/build/bin" \
        x2/worker.cpp -lggml -lggml-base -ldl -o build/fast-worker.tmp
    mv build/fast-worker.tmp build/fast-worker
fi
