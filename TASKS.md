# LLaDA on X2 improvement backlog

Start with offline tests and saved profiles. When hardware is needed, use one short foreground request at a time. For this pass the time budget is 15 seconds per request. Do not queue a sweep.

The [short NPU check](results/quick.json) verified 900 timed projections and matched all 16 saved CPU IDs. The first difference on the older eight-step code case was slot 3 (zero-based), before either answer ended. The [resident session and packed runtime](RESIDENT.md) now bypass socket transfers of the weights and reuse graphs. Separate upload and file paging measurements are still open.

## Experimental fast decoder

- [x] Add smaller output blocks and stop after filling gaps before EOS or EOT.
- [x] Cache KV between steps and recompute changed and unresolved rows with periodic refresh.
- [x] Add confidence and entropy thresholds and score only pending positions.
- [x] Bind projection activations directly to shared FastRPC memory.
- [ ] Investigate premature stops and incorrect counting in the [short checks](FAST.md).
- [ ] Compare multi-block answers with full recomputation on hardware.

## P0 · Make quick checks dependable

- [x] Add a single-command check for the Paris prompt with a wall-clock limit.
- [x] Report the first forward pass separately from subsequent passes.
- [x] Validate each of the 225 projections inside each diffusion step.
- [x] Reject a missing event even if a later step repeats that matrix.
- [x] Reject zero-cycle events and truncated logs.
- [x] Reject incomplete ID streams, residual masks and out-of-range IDs.
- [x] Compare the visible answer and the complete ID sequence separately.
- [x] Check the model size before starting the NPU worker.
- [x] Check NPU library paths and device permissions without opening a session.
- [x] Turn missing dependencies into actionable terminal messages.
- [x] Add tests that run without the model, SDK or NPU.
- [x] Replay saved profiles before requesting device time.

## P1 · Reduce startup and transfer costs

- [x] Reuse the host staging allocation across transformer weights.
- [x] Avoid zero-filling each weight before the socket overwrites it.
- [x] Account for weight bytes and staging allocations in the worker summary.
- [ ] Time GGUF load, weight transfer and device repacking separately.
- [x] Check the direct GGUF offsets against every tensor name and shape offline.
- [x] Prototype read-only weight mapping in the worker to avoid a socket copy.
- [ ] Compare one mapped projection against a saved CPU reference.
- [x] Cache immutable graph metadata for repeated activation shapes.
- [ ] Evaluate shared activation buffers with a synthetic round trip.
- [ ] Compute the exact number of HTP mappings before allocation.
- [ ] Estimate peak shared memory without counting shared pages twice.

## P2 · Correctness and answer quality

- [x] Locate the first differing ID in the saved coding comparison.
- [x] Separate differences after EOS from visible differences.
- [ ] Verify the single-turn prompt against the official template.
- [x] Test whitespace, emoji and multiline prompts offline.
- [x] Validate both end markers and output without a marker.
- [ ] Distinguish invalid syntax from extra Markdown on the coding prompt.
- [ ] Check arithmetic using parsed numbers and explicit expected answers.
- [ ] Compare selected CPU and HTP logits at the first divergent step.
- [x] Compare cache and uncached active positions using a tiny fixture.
- [ ] Check odd and even sequence widths for ARM kernel selection.
- [ ] Verify the worker rejects unsupported tensor shapes before upload.

## P3 · Everyday usability and reproducibility

- [x] Provide a concise hardware readiness report.
- [ ] Confirm timeout cleanup leaves no orphan process.
- [x] Show only useful progress and errors during interactive use.
- [x] Add a JSON schema version to new comparison reports.
- [ ] Separate answer tokens from padding in rate calculations.
- [x] Record runtime and model revisions in the report.
- [x] Record the CPU affinity and temperature guard used by each probe.
- [ ] Check that interrupted downloads resume safely.
- [ ] Replace the source rewrite with a version-checked patch.
- [ ] Check the clean build path without downloading the model again.
- [ ] Create a tiny offline CI job for the parser and launcher.
- [x] Keep private traces and large binaries out of published commits.
