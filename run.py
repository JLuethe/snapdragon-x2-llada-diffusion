import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import time
from tokenizers import Tokenizer

parser = argparse.ArgumentParser(description="One local LLaDA-8B-Instruct turn")
parser.add_argument("prompt")
parser.add_argument("-n", type=int, default=16, help="output slots")
parser.add_argument("-s", type=int, help="diffusion steps (default one per slot, up to 16)")
parser.add_argument("-t", type=int, default=4, help="CPU threads")
parser.add_argument("--json", action="store_true")
parser.add_argument("--cache", action="store_true", help="experimental inter-step cache")
parser.add_argument("--npu", action="store_true")
parser.add_argument("--profile", action="store_true", help="log detailed NPU timing counters on stderr")
a = parser.parse_args()
if a.s is None:
    a.s = min(16, a.n)
if a.profile and not a.npu:
    parser.error("--profile requires --npu")
if not 1 <= a.s <= a.n <= 256 or not 1 <= a.t <= 64:
    parser.error("require 1 <= steps <= slots <= 256 and 1–64 threads")
model = Path("/proc/device-tree/model")
if model.exists() and b"UX3607OA" in model.read_bytes() and a.t <= 4:
    cores = os.sched_getaffinity(0) & {0, 1, 2, 3}
    if len(cores) >= a.t:
        os.sched_setaffinity(0, cores)
tok = Tokenizer.from_file("tokenizer/tokenizer.json")
text = ("<|startoftext|><|start_header_id|>user<|end_header_id|>\n\n"
        + a.prompt.strip() + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
ids = tok.encode(text, add_special_tokens=False).ids
if len(ids) + a.n > 512:
    parser.error("short prompt runner limited to 512 total positions")
cmd = ["build/diffuse-cli", "-m", "models/llada-8b-q4km.gguf",
       "--tokens", ",".join(map(str, ids)), "-n", str(a.n), "-s", str(a.s),
       "-t", str(a.t), "--schedule", "linear"]
if not a.cache:
    cmd.append("--no-cache")
os.environ.pop("LLADA_NPU", None)
os.environ.pop("LLADA_FD", None)
start = time.monotonic()
if a.npu:
    from npu.launch import hybrid
    proc = hybrid(cmd, a.profile)
else:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, check=True)
elapsed = time.monotonic() - start
raw = list(map(int, proc.stdout.strip().split(",")))
if len(raw) != a.n or 126336 in raw:
    raise RuntimeError("incomplete generation")
stop = next((i for i, v in enumerate(raw) if v in (126081, 126348)), len(raw))
answer = tok.decode(raw[:stop], skip_special_tokens=False)
record = dict(vars(a), answer=answer, ids=raw, visible_tokens=stop,
              wall_s=round(elapsed, 3), peak_child_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
print(json.dumps(record, ensure_ascii=False) if a.json else answer)
