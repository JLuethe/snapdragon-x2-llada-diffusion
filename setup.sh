#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p models tokenizer local
rev=1d2bd6a2e6907c257742c174064e1e4f17f2bb70
if [[ ! -d diffuse-cpp ]]; then
    git clone https://github.com/iafiscal1212/diffuse-cpp.git
    git -C diffuse-cpp checkout --detach "$rev"
fi
[[ $(git -C diffuse-cpp rev-parse HEAD) == "$rev" ]]
git -C diffuse-cpp submodule update --init --recursive
uv venv --allow-existing --python 3.12
uv pip install --python .venv/bin/python tokenizers==0.22.2
for f in tokenizer.json tokenizer_config.json; do
    curl -fsSL --retry 3 -o "tokenizer/$f" "https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct/resolve/08b83a6feb34df1a6011b80c3c00c7563e963b07/$f"
done
file=llada-8b-q4km.gguf
if [[ ! -f models/$file || $(stat -c%s "models/$file") -lt 5465720256 ]]; then
    curl -fsSL --retry 5 -C - -o "models/$file" "https://huggingface.co/diffuse-cpp/LLaDA-8B-Instruct-GGUF/resolve/f80c9ca008bc4de577abe02790cb323e431702fe/$file"
fi
sha256sum -c results/SHA256SUMS
cmake -S diffuse-cpp -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target diffuse-cli -j4
./x2/build.sh --cpu
