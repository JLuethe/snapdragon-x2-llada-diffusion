# LLaDA-8B-Instruct on Snapdragon X2

[Improvement backlog](TASKS.md)

Run a masked diffusion language model locally on the ASUS Zenbook A16, tested with a Snapdragon X2 Elite Extreme, 48 GB of shared memory and ARM64 Linux. Choose CPU inference or a hybrid CPU and Hexagon v81 runner. Both use the same [Q4_K_M GGUF](https://huggingface.co/diffuse-cpp/LLaDA-8B-Instruct-GGUF).

## Download or restore weights

Both custom Hexagon v81 packs are on [Hugging Face](https://huggingface.co/Jpluethe/LLaDA-8B-Instruct-Snapdragon-X2-HTP). For a new machine, follow the [runtime build guide](RESIDENT.md#build-and-convert). On an already built installation, restore the recommended configuration with these commands.

```bash
./fetch-model htp
./chat --layout htp --fast
```

| Restore command | Files | Total disk space |
|---|---|---:|
| `./fetch-model cpu` | Original Q4_K_M GGUF | 5.47 GB |
| `./fetch-model htp` | GGUF and standard v81 pack | 10.36 GB |
| `./fetch-model mixed` | GGUF and experimental mixed v81 pack | 10.39 GB |

The runner needs the GGUF even on the NPU. The packs share that file. The downloader verifies SHA-256 hashes at pinned revisions and reuses existing files. To run mixed weights, use `./chat --layout mixed`.

## Experimental fast chat

Run `./chat --layout htp --fast` after [building and packing](RESIDENT.md#build-and-convert). The [block decoder](FAST.md) answered a warm Paris prompt in 0.56–0.57 seconds. It can stop too early and failed short counting tests. Use the original mode below for comparison.

## Resident X2 chat

The prepared Zenbook can keep all 225 projections on Hexagon between prompts. For a fresh checkout, follow the [build and packing guide](RESIDENT.md#build-and-convert) first.

```bash
./chat --layout htp -n 32 -s 16 --entropy 0.3
```

Use `/reset` for a new topic or `/quit` to release the model. The [resident tests](RESIDENT.md) used two identical independent Paris prompts, 16 slots and four fixed steps. With the standard packed layout, two unprofiled checks took **2.85–2.89 seconds on first use** and **1.04–1.11 seconds on reuse**. These short checks do not predict latency for a longer conversation.

## Short checks

```bash
./run-llada --check --npu
python3 benchmark.py --quick npu
```

The first command checks file presence, model size and device permissions without running inference. The second runs one four-step Paris request with a 14-second timeout and one second for forced termination. It uses GNU timeout and never retries. Substitute `cpu` for `npu` in the second command to test CPU alone. The timeout applies only to quick checks.

The [first capped NPU result](results/quick.json) took 9.72 seconds after tokenization. The first forward pass took 6.73 seconds and the median of the three later passes was 539 ms. All 16 IDs matched the [saved CPU result](results/bench.json). The worker reused a host buffer, requiring three staging allocations across 225 matrices. A single observation cannot establish a speedup.

## Try it

On the prepared Zenbook, run one command at a time with external power connected.

```bash
./run-llada "What is the capital of France?" -n 16 -s 4
./run-llada --npu "What is the capital of France?" -n 16 -s 4
./run-llada --npu "What is 7 plus 5? Answer with just the number." -n 16 -s 8
```

For a fresh CPU installation, install Git, CMake, a C++17 compiler with OpenMP, curl and uv. Allow about 8 GB of disk space. Run `./setup.sh` to download and verify the 5.47 GB model and tokenizer and build the pinned runtime. For the NPU, follow the [Hexagon build and test guide](NPU.md). The optional backend requires compatible device firmware, FastRPC and host and DSP libraries.

The runner handles a single turn. By default it starts with 16 masked output positions and takes 16 steps. Increase `-n` for longer replies. Set `-s` to the same number for one position per step, or decrease it to fill several positions at once. Faster schedules can change the answer. The launcher caps input plus output at 512 positions and output at 256. The experimental `--cache` option was disabled for the reported runs.

## What ran on Hexagon

The NPU ran seven learned matrix projections in every transformer block and the final vocabulary projection. CPU code handled the rest of the graph and the diffusion loop. [Three profiled requests](results/bench.json) recorded **4,500 positive-cycle HTP0 operations**, covering all 225 matrices on each of 20 passes.

| Prompt | Steps | CPU | CPU + Hexagon | All 16 IDs matched |
| --- | ---: | ---: | ---: | --- |
| Capital of France | 4 | 11.51 s | 10.74 s | Yes |
| 7 plus 5 | 8 | 41.78 s | 13.52 s | Yes |
| Square x in Python | 8 | 41.77 s | 12.50 s | No |

Each time covers one process invocation after tokenization, including model startup and teardown. Both paths used four CPU threads on cores 0–3. The hybrid path included profiling. The first hybrid pass took 6.86–7.87 seconds as it loaded the projections. Subsequent passes took 0.49–0.66 seconds. These are single observations on short prompts. A fixed number of slots can include padding, so slot throughput overstates useful output.

Both paths answered Paris and 12 correctly. At eight steps the CPU emitted an invalid double exponent operator. Hexagon returned valid `x * x` inside a Markdown fence despite a request for just the expression. Exact token agreement and answer quality are separate checks.

### Retest with one position per step

With [16 steps on the same coding prompt](results/code-16.json), **both returned exactly `x * x`** and matched all 16 output IDs. CPU took 82.96 seconds and hybrid took 16.96 seconds. This separate test used the worker's call counter with detailed profiling off. It recorded 3,600 projections across 225 matrices. The default schedule uses this setting for 16 slots.

```bash
prompt="Complete this Python expression to square x. Reply only with the expression."
./run-llada "$prompt" --json
./run-llada "$prompt" --json --npu
```

## Inspect and reproduce

- `--json` emits the answer, all output IDs, visible token count and wall time. The displayed answer stops at the first turn or text end marker.
- `--npu --profile` writes detailed HTP0 counters to standard error. Keep raw profiles local.
- `python3 -m unittest` checks event validation. The [benchmark instructions](NPU.md#execution-and-verification) cover reruns and log replay.

This independent port uses [diffuse-cpp](https://github.com/iafiscal1212/diffuse-cpp) and the [official LLaDA tokenizer and template](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct). The [ZAYA](https://github.com/JLuethe/snapdragon-x2-zaya-diffusion) and [Dory](https://github.com/JLuethe/X2-NVIDIA-Nemotron-Labs-Dory2.0) projects provide the X2 runtime dependencies. Original files here are MIT licensed. Third-party software, model weights and tokenizer files retain their own terms.
