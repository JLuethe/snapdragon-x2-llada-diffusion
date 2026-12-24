#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(git -C diffuse-cpp rev-parse HEAD) == 1d2bd6a2e6907c257742c174064e1e4f17f2bb70 ]] || { echo "Unexpected diffuse-cpp version" >&2; exit 1; }
python3 x2/generate.py
host=(-O2 -std=c++17 -Ix2 -Idiffuse-cpp/{include,src,ggml/include} x2/session.cpp build/x2-model.cpp diffuse-cpp/src/diffuse-sampler.cpp)
libs=(-Lbuild/ggml/src -lggml -lggml-cpu -lggml-base -Wl,-rpath,'$ORIGIN/ggml/src')
c++ "${host[@]}" diffuse-cpp/src/diffuse-graph.cpp "${libs[@]}" -o build/session
z=${ZAYA_ROOT:-../snapdragon-x2-zaya-diffusion}
[[ ${1:-} != --cpu ]] || exit 0
[[ $(git -C "$z/local/llama" rev-parse HEAD) == 2aefca1ff323eda6bf667344c5b63e90704ae706 ]] || { echo "Unexpected ZAYA runtime version" >&2; exit 1; }
g=$z/local/llama/ggml
h=$g/src/ggml-hexagon
flags=(-std=c++17 -O2 -I"$g/include" -I"$g/src" -I"$h" -I"$h/htp" -L"$z/build/bin")
c++ "${flags[@]}" x2/pack.cpp "$h/htp-repack.cpp" -lggml-base -pthread -o build/x2-pack
c++ "${flags[@]}" x2/worker.cpp -lggml -lggml-base -ldl -o build/x2-worker
c++ "${host[@]}" build/x2-graph.cpp "${libs[@]}" -o build/x2-session
