#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
./x2/build-fast.sh "${1:-}"
host=(-O2 -std=c++17 -Ix2 -Idiffuse-cpp/{include,src,ggml/include} x2/session.cpp build/x2-model.cpp diffuse-cpp/src/diffuse-sampler.cpp)
libs=(-Lbuild/ggml/src -lggml -lggml-cpu -lggml-base -Wl,-rpath,'$ORIGIN/ggml/src')
c++ "${host[@]}" diffuse-cpp/src/diffuse-graph.cpp "${libs[@]}" -o build/session
z=${ZAYA_ROOT:-../snapdragon-x2-zaya-diffusion}
[[ ${1:-} != --cpu ]] || exit 0
g=$z/local/llama/ggml
h=$g/src/ggml-hexagon
flags=(-std=c++17 -O2 -I"$g/include" -I"$g/src" -I"$h" -I"$h/htp" -L"$z/build/bin")
c++ "${flags[@]}" x2/pack.cpp "$h/htp-repack.cpp" -lggml-base -pthread -o build/x2-pack
cp build/fast-worker build/x2-worker.tmp
mv build/x2-worker.tmp build/x2-worker
c++ "${host[@]}" build/x2-graph.cpp "${libs[@]}" -o build/x2-session
