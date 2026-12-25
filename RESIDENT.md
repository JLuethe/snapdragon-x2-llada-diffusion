# Resident LLaDA on the Zenbook A16

Run from the project directory. The terminal keeps a single model and Hexagon session alive. The first question loads weights. Each later turn starts with fresh masked positions. Use `/reset` to clear history without reloading and `/quit` or Ctrl-D to release memory. Nothing listens on the network.

```bash
# Conversation with a larger answer budget
./chat --layout htp -n 32 -s 16 --entropy 0.3

# Repeatable short requests without history
./chat --layout htp --independent -n 16 -s 4

# CPU only or the original hybrid path
./chat
./chat --npu
```

The standard layout accepts 512 total positions. Packed layouts accept 128 including the prompt, history, chat markers and output. The launcher asks for a reset when history outgrows the available space. Generation has no wall-clock timeout in interactive use. Use the capped check below for a short experiment.

## Cold and warm results

Each pair used the same independent question about the capital of France, 16 output slots, four linear steps and four host threads on CPUs 0–3. The timer starts after tokenization and stops when the complete ID stream arrives. Cold here means a new process. It includes startup but excludes teardown. The OS file cache was not flushed. Each row is one pair, so timings can vary on another launch.

| Runner | Profile | First request | Second request |
|---|---|---:|---:|
| Original hybrid session | Off | 8.879 s | 1.970 s |
| Packed HTP | Off | 2.853 s | 1.041 s |
| Packed HTP after rebuild | Off | 2.889 s | 1.112 s |
| Packed HTP | On | 5.665 s | 1.082 s |
| Packed mixed | On | 7.792 s | 1.044 s |
| Packed HTP with flash attention | On | 2.993 s | 1.144 s |

All six pairs matched all 16 saved CPU IDs. The unprofiled packed pairs met the initial 5 s cold, 2.5 s warm and 350 ms step targets. Warm step medians were 260 and 268 ms including sampling. Initial packed startup across these tests ranged from 2.85 to 7.79 s. Profiling, paging and system load can all affect startup. The timing differences between the profiled runs do not isolate a single cause. [Saved results](results/x2.json) include IDs and per-step times.

The reference resident run used the original CPU loader. Two subsequent CPU-only checks with that loader hit the memory pressure guard. The final resident CPU build uses a read-only GGUF mapping. It matched the 16 saved IDs in a single 10.98 s guarded request. The one-shot runner retains the original loader.

## Adaptive decoding

The x2 session exposes diffuse-cpp's entropy exit scheduler. The default threshold of zero keeps the fixed schedule. With `--entropy 0.3`, the sampler can reveal additional low-entropy positions on each pass. A smaller step count alone does not guarantee a useful answer.

With 16 slots, up to 16 passes, independent prompts and standard HTP weights, all three ID sequences matched the stored references. Only the first turn paid startup cost.

| Prompt | Passes used | Time | Answer |
|---|---:|---:|---|
| Capital of France | 2 | 4.91 s | The capital of France is Paris. |
| 7 plus 5 | 1 | 0.29 s | 12 |
| Python expression for squaring x | 15 | 4.92 s | `x * x` |

In a separate conversation, asking which country the city was in produced repeated words with 16 slots, including on the fixed schedule. With 32 slots and up to 16 adaptive steps the answer was “Paris is in France.” That follow-up took 7.24 seconds. The small sample cannot establish general quality.

## Build and convert

1. Use `./setup.sh` for CPU and follow [the Hexagon setup](NPU.md) for the sibling ZAYA and Dory libraries and `./npu/build.sh`. The new build uses the same pinned GGML and v81 runtime.
2. Run `./x2/build.sh`. It creates a separate packed executable from the pinned sources under build/. This keeps the original one-shot runner available.
3. Download a [published pack](https://huggingface.co/Jpluethe/LLaDA-8B-Instruct-Snapdragon-X2-HTP) with `./fetch-model htp` or `./fetch-model mixed`. To convert locally instead, run `./pack-x2 htp` or `./pack-x2 mixed`. Each operation needs about 5 GB of additional free disk space. Keep the original model for CPU embeddings, normalization and metadata. Regenerate the caches if the source or tile ABI changes.

| Local file under models/ | Bytes | Purpose |
|---|---:|---|
| llada-8b-q4km.gguf | 5,465,720,256 | Unmodified Q4_K_M reference |
| LLaDA-8B-X2-HTP.v81 | 4,890,845,184 | Pinned HTP tile packing |
| LLaDA-8B-X2-HTP-Mixed.v81 | 4,920,205,312 | Q8_0 query and key in blocks 0 and 31, other matrices unchanged |

The .v81 files are local projection caches, not standalone GGUF models. The mixed experiment requantizes four already quantized matrices. It cannot recover the original training precision. The converter uses the backend's tile packer, which rounds some scale values when it expands them to FP16. Runtime checks validate the index, sizes, names and shapes. The downloader checks the [published pack hashes](results/X2-SHA256SUMS) before installation. GitHub hosts the source and manifests. Hugging Face hosts the weights.

## What changed

- The worker reads prepacked tiles into 25 FastRPC weight buffers at startup. A single 72 MiB FastRPC activation buffer is mapped into both processes via a passed file descriptor. The socket carries control messages and offsets. CPU graph tensors are still copied into and out of this shared buffer, and weights still need one upload per launch.
- The worker caches 97 graphs at one sequence width. Changing the width replaces those graphs without reloading the weights. Each transformer block uses a grouped Q/K/V projection, an attention output projection and a feed-forward graph with fused gate, up and SwiGLU. The last graph produces vocabulary logits. Both independent four-step requests together produced 97 builds and 679 hits.
- The CPU handles rotary embeddings, normalization, residuals, sampling and ordinary bidirectional attention. The experimental `--flash` path puts unmasked attention on Hexagon with FP16 keys and values. It added 256 timed device attention operations in eight passes. Its warm result was slower on this prompt, so it stays opt-in.

## Reproduce a short trace

Use external power and the X2 guard on the prepared laptop. This example caps a pair of independent turns at 14 seconds plus one second for termination. Keep raw logs private. Use a new output directory on each run.

```bash
out=$(mktemp -d)
printf '%s\n' 'What is the capital of France?' 'What is the capital of France?' |
  python3 ../snapdragon-x2-hexengine-lab/scripts/guard.py --monitor-memory \
    --stop-c 75 --growth-gib 1 --seconds 16 -- taskset -c 0-3 \
    timeout -k 1 14 ./chat --layout htp --profile --json --independent -s 4 \
    >"$out/answers.jsonl" 2>"$out/trace.log"
cat "$out/answers.jsonl"
python3 x2/evidence.py "$out/trace.log" --steps 8
```

For a flash test add `--flash` to both commands. The verifier expands fused operations by tensor name, requires positive cycles and checks all 225 projections in each step. It rejects runtime repacking. Use `python3 -m unittest` for offline checks.
