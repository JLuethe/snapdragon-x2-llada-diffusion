# Experimental block decoding on Snapdragon X2

After [setup and packing](RESIDENT.md#build-and-convert), start a new session with one of these commands. Existing installations can rebuild with `./x2/build-fast.sh` or `./x2/build-fast.sh --cpu` for CPU only. The compiler needs OpenMP support.

```bash
./chat --layout htp --fast
./chat --fast
```

The first command uses packed Hexagon v81 projections with CPU attention. The second runs on CPU. Use `/reset` to clear history and `/quit` to exit. Omit `--fast` for the original decoder. The fast path accepts up to 128 positions including the templated prompt and reserved answer slots. Flash attention is unsupported.

## Controls

| Option | Default | Effect |
|---|---:|---|
| `-n` | 32 | Total answer slots |
| `--block` | 16 or fewer if slots are limited | Add this many masked positions at a time |
| `-s` | Block width | Maximum passes **per block** |
| `--refresh` | 4 | Recompute all rows at steps 0, 4, 8 and so on within each block. Use 1 for full recomputation or 0 for only the initial full pass. |
| `--confidence` | 0.93 | Accept additional predictions at or above this probability. Set to 1 to disable this rule. |
| `--entropy` | 0.3 | Also accept predictions at or below this entropy in nats |

Every step accepts at least a quota of the remaining predictions so the block finishes on time. An EOS or end-of-turn token bounds the answer. The decoder first fills any earlier gaps, then skips the remaining blocks. This detects model stop markers only. The model can stop prematurely.

Each layer keeps rotated keys and transposed values for one request. Between full passes, only unresolved rows and rows with changed token IDs go through the transformer. The vocabulary projection scores only unresolved positions before the first committed stop. LLaDA uses bidirectional attention, so cached rows can become stale as neighbors change. Full refresh limits this approximation. Even with refresh set to 1, block boundaries and early commitments can change the output.

Projection inputs and outputs, including logits, use direct views of the shared FastRPC buffer. This removes explicit staging copies at the worker boundary. CPU normalization, attention intermediates, KV writes and any internal device transfers still cost memory bandwidth. The worker caches graphs for four transformer widths and keeps separate vocabulary graphs by width.

## Short checks

[Saved timings and traces](results/fast.json) cover two profiled HTP sessions with independent prompts, default fast settings and resident weights. The first ran while another idle chat was open. The second ran after it closed. Each session verified 225 device projections per pass across 18 passes. Cold includes model startup within chat. Warm excludes startup.

| Prompt | Passes | First session | Second session | Output |
|---|---:|---:|---:|---|
| France capital, cold | 2 | 2.61 s | 2.56 s | The capital of France is Paris. |
| Same prompt, warm | 2 | 0.57 s | 0.56 s | The capital of France is Paris. |
| 7 plus 5 | 1 | 0.37 s | 0.49 s | 12 |
| Square x in Python | 13 | 3.77 s | 3.80 s | `x ** 2` |

All four stopped within the first block. The Python case reused 294 of 559 transformer rows. CPU cold Paris took 4.50 s and matched the HTP IDs. A full-refresh HTP Paris check also matched and reused zero rows. The [earlier adaptive check](RESIDENT.md) took 4.92 s for Python and 0.29 s for arithmetic. Different schedules and profiling make these illustrative timings. They do not isolate the speedup from caching.

**Quality limits.** With eight positions, entropy 0.5 and confidence 0.85 the Python response contained only `x` in a code fence. Counting to ten with eight positions and four steps returned an empty response. Counting to twenty with 16 positions and six steps returned `1,2,3,4,...,5,200.`. A one-position CPU block also returned an immediate stop for Paris. Keep 16 as a starting point. Multi-block behavior has a deterministic offline test. Longer answer quality on hardware remains unverified.

Run `python3 -m unittest` for offline checks. Add `--independent --json` to a chat command for per-step context, active, scored and revealed row counts. Add `--profile --verbose` on HTP to capture device events on stderr. An earlier profiling attempt hit the memory pressure guard. Avoid concurrent sessions on memory-constrained machines.
