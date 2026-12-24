"""Compare full diffusion outputs and check positive-cycle Hexagon events."""
from collections import Counter
import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile
from statistics import median
from checks import visible_length

CASES = {
    "france": ("What is the capital of France?", 4),
    "math": ("What is 7 plus 5? Answer with just the number.", 8),
    "code": ("Complete this Python expression to square x. Reply only with the expression.", 8),
}
ROLES = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"]
NAMES = {f"blk.{i}.{role}.weight" for i in range(32) for role in ROLES} | {"output.weight"}


def read_case(prefix, prompt, steps, npu):
    data = json.loads(prefix.with_suffix(".out").read_text())
    log = prefix.with_suffix(".log").read_text()
    if (data["prompt"], data["n"], data["s"], data["t"], data["npu"], data["cache"]) != (
            prompt, 16, steps, 4, npu, False):
        raise ValueError(f"Wrong settings in {prefix}")
    if visible_length(data["ids"], 16) != data["visible_tokens"]:
        raise ValueError(f"Wrong visible length in {prefix}")
    timings = []
    counts = Counter()
    expected = Counter(NAMES) if npu else Counter()
    step = Counter()
    for line in log.splitlines():
        if "HTP0 profile-op MUL_MAT|" in line:
            event = re.search(r"HTP0 profile-op MUL_MAT\|([^ ]+) .*?cycles ([1-9]\d*) ", line)
            if not event:
                raise ValueError(f"Malformed or untimed projection in {prefix}")
            step[event[1]] += 1
        timing = re.search(r"fwd=(\d+(?:\.\d+)?)ms", line)
        if timing:
            if step != expected:
                raise ValueError(f"Device event mismatch in {prefix} step {len(timings)+1}")
            timings.append(float(timing[1]))
            counts.update(step)
            step.clear()
    if len(timings) != steps or step:
        raise ValueError(f"Incomplete generation in {prefix}")
    result = {k: data[k] for k in ("answer", "ids", "visible_tokens", "wall_s", "peak_child_kib")}
    result.update(forward_ms=timings, timed_calls=sum(counts.values()), distinct_matrices=len(counts))
    result.update(first_forward_ms=timings[0],
                  later_median_ms=median(timings[1:]) if len(timings) > 1 else None)
    return result


def compare(cpu, htp):
    first = next((i for i, pair in enumerate(zip(cpu["ids"], htp["ids"])) if pair[0] != pair[1]), None)
    return dict(all_ids_match=first is None, answer_matches=cpu["answer"] == htp["answer"],
                first_different_slot=first)


def quick(npu):
    prompt, steps = CASES["france"]
    flags = ["--npu", "--profile"] if npu else []
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "probe"
        with prefix.with_suffix(".out").open("x") as out, prefix.with_suffix(".log").open("x") as log:
            proc = subprocess.run(["timeout", "-k", "1s", "14s", "./run-llada", prompt,
                                   "-n", "16", "-s", str(steps), "--json", *flags], stdout=out, stderr=log)
        log_text = prefix.with_suffix(".log").read_text()
        if proc.returncode in (124, 137):
            raise SystemExit("Short check timed out. No retry.")
        if proc.returncode:
            raise SystemExit(log_text[-800:])
        result = read_case(prefix, prompt, steps, npu)
        result.update(backend="htp" if npu else "cpu", schema_version=1)
        if npu:
            for key in ("weight_bytes", "staging_allocations", "weight_buffers"):
                match = re.search(key + r"=(\d+)", log_text)
                if match:
                    result[key] = int(match[1])
        print(json.dumps(result, indent=2))
        if not re.search(r"\bParis\b", result["answer"], re.I):
            raise SystemExit("Expected Paris in the answer")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("--quick", choices=["cpu", "npu"], help="one capped Paris request")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.quick:
        if args.replay or args.directory:
            parser.error("--quick takes no directory or --replay")
        return quick(args.quick == "npu")
    if not args.directory:
        parser.error("choose --quick cpu, --quick npu or a results directory")
    if not args.replay:
        args.directory.mkdir(parents=True, exist_ok=False)
    results = []
    for key, (prompt, steps) in CASES.items():
        row = dict(schema_version=1, prompt=prompt, steps=steps, slots=16, threads=4)
        for mode in ("cpu", "htp"):
            prefix = args.directory / f"{mode}-{key}"
            flags = ["--npu", "--profile"] if mode == "htp" else []
            if not args.replay:
                with prefix.with_suffix(".out").open("x") as out, prefix.with_suffix(".log").open("x") as log:
                    subprocess.run(["./run-llada", prompt, "-n", "16", "-s", str(steps),
                                    "--json", *flags], stdout=out, stderr=log, check=True)
            row[mode] = read_case(prefix, prompt, steps, mode == "htp")
        row.update(compare(row["cpu"], row["htp"]))
        results.append(row)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
