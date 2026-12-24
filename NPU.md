# Hexagon v81 on ARM64 Linux

The prepared A16 can run a single request with `./run-llada --npu "What is the capital of France?" -n 16 -s 4`. Run one process at a time on external power. Four threads use CPUs 0–3 on the UX3607OA when the current affinity allows it. Higher thread counts bypass this pinning. The eight-thread test on cores 6–13 tripped the 75°C lab guard. The standalone launcher does not monitor temperature.

## Build on another prepared X2

1. Run `./setup.sh` here. Keep [ZAYA](https://github.com/JLuethe/snapdragon-x2-zaya-diffusion/tree/0f22313d420b0a05a65bb62c107e5d86bfdbe696) and [Dory](https://github.com/JLuethe/X2-NVIDIA-Nemotron-Labs-Dory2.0/tree/51438824449c07af3f544c969dce0889f049c987) in sibling checkouts. Override their paths with `ZAYA_ROOT` and `FASTRPC_LIB` (directory containing libcdsprpc.so).
2. Use the [ZAYA Hexagon setup](https://github.com/JLuethe/snapdragon-x2-zaya-diffusion/blob/0f22313d420b0a05a65bb62c107e5d86bfdbe696/HEXAGON.md) for its pinned host build, matching v81 DSP library, Qualcomm SDK and compatible FastRPC library. Run `scripts/npu/plugins.sh` in ZAYA to build its single-attempt standard plugin. Only the runtime is needed from those projects. Skip their model downloads. Verify CDSP and render node access.
3. Run `./npu/build.sh` here. It inserts callbacks in the local pinned diffuse-cpp graph, rebuilds it, and links a standalone HTP worker against ZAYA's GGML. Rebuild after changing either checkout. The SDK and generated libraries stay local.

## Execution and verification

The CPU owns tokenization, embeddings, normalization, rotary position encoding, attention scores and value mixing, activations, residual connections and diffusion sampling. Hexagon runs Q, K, V, attention output, feed-forward gate, up and down matrices in every block, plus the output head. The runner uses the original Q4_K_M file. The device backend repacks Q4_K and Q6_K weights in memory.

The two GGML versions run in separate processes. A private Unix socket carries weights once per request and activations at every projection. The worker invokes HTP0 directly and rejects unsupported operations. An early one-buffer-per-matrix trial crashed the DSP worker at dispatch 64. The current layout groups weights in 192 MiB arenas with a separate larger allocation for the head and reuses activation storage. The worker caps weight buffers at 48 to leave room under the backend's 64-map limit.

Use a fresh directory for each benchmark. On this A16 the [HexEngine guard](https://github.com/JLuethe/snapdragon-x2-hexengine-lab/blob/main/scripts/guard.py) checks power, temperature, memory and storage.

```bash
python3 ../snapdragon-x2-hexengine-lab/scripts/guard.py --monitor-memory \
  --stop-c 75 --growth-gib 1 --seconds 600 -- taskset -c 0-3 \
  python3 benchmark.py local/comparison
python3 benchmark.py local/comparison --replay
```

The checker requires one positive-cycle event per matrix between each pair of step boundaries. A repeated event in another step cannot replace a missing event. The report compares visible answers separately from complete ID streams and gives the first differing slot using zero-based indexing. Detailed logs include device addresses and stay local. The JSON records process wall time including model loading, computation and teardown, excluding tokenizer initialization. Peak child RSS is the maximum individual child high-water mark and excludes a full accounting of shared device memory.
