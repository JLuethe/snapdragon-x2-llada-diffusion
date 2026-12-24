"""Compare full diffusion outputs and check positive-cycle Hexagon events."""
from collections import Counter
import argparse
import json
from pathlib import Path
import re
import subprocess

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
    timings = [float(x) for x in re.findall(r"fwd=([0-9.]+)ms", log)]
    if len(timings) != steps or len(data["ids"]) != 16:
        raise ValueError(f"Incomplete generation in {prefix}")
    events = re.findall(r"HTP0 profile-op MUL_MAT\|([^ ]+) .*?cycles ([1-9]\d*) ", log)
    counts = Counter(name for name, cycles in events)
    if counts != (Counter({name: steps for name in NAMES}) if npu else Counter()):
        raise ValueError(f"Device event count mismatch in {prefix}")
    result = {k: data[k] for k in ("answer", "ids", "visible_tokens", "wall_s", "peak_child_kib")}
    result.update(forward_ms=timings, timed_calls=len(events), distinct_matrices=len(counts))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if not args.replay:
        args.directory.mkdir(parents=True, exist_ok=False)
    results = []
    for key, (prompt, steps) in CASES.items():
        row = dict(prompt=prompt, steps=steps, slots=16, threads=4)
        for mode in ("cpu", "htp"):
            prefix = args.directory / f"{mode}-{key}"
            flags = ["--npu", "--profile"] if mode == "htp" else []
            if not args.replay:
                with prefix.with_suffix(".out").open("x") as out, prefix.with_suffix(".log").open("x") as log:
                    subprocess.run(["./run-llada", prompt, "-n", "16", "-s", str(steps),
                                    "--json", *flags], stdout=out, stderr=log, check=True)
            row[mode] = read_case(prefix, prompt, steps, mode == "htp")
        row["all_ids_match"] = row["cpu"]["ids"] == row["htp"]["ids"]
        results.append(row)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
