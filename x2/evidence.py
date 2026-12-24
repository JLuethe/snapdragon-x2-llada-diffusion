"""Validate packed v81 projection groups per diffusion step from a private profile."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import NAMES


def verify(log, expected_steps, flash=False):
    counts, current = Counter(), Counter()
    steps = attention = 0
    for line in log.splitlines():
        if "rt-repack " in line:
            raise ValueError("unexpected runtime weight repacking")
        if "HTP0 profile-op " in line:
            kind, operands, *_ = line.split("HTP0 profile-op ", 1)[1].split("|")
            if kind == "OPBATCH":
                continue
            if not re.search(r"cycles [1-9]\d* ", line):
                raise ValueError("missing positive cycle count")
            if kind == "FLASH_ATTN_EXT":
                attention += 1
            else:
                names = re.findall(r"[\w.]+\.weight", operands)
                if len(names) != {"MUL_MAT": 1, "MUL_MAT_NX": 3, "MUL_MAT_NX_SWIGLU": 2}.get(kind):
                    raise ValueError(f"unexpected device event {kind}")
                current.update(names)
            counts[kind] += 1
        if "fwd=" in line:
            if current != Counter(NAMES) or attention != (32 if flash else 0):
                raise ValueError(f"incomplete device step {steps+1}")
            current.clear()
            attention = 0
            steps += 1
    if steps != expected_steps or current or attention or not steps:
        raise ValueError("wrong number of completed steps")
    return dict(steps=steps, timed_ops=dict(counts), projections=steps*225)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--flash", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify(args.log.read_text(), args.steps, args.flash), indent=2))
