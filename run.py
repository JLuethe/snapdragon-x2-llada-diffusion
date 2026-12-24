import argparse
import json
import os
import resource
import subprocess
import time
from tokenizers import Tokenizer

parser = argparse.ArgumentParser(description="One local LLaDA-8B-Instruct turn")
parser.add_argument("prompt")
parser.add_argument("-n", type=int, default=32, help="output slots")
parser.add_argument("-s", type=int, default=32, help="diffusion steps")
parser.add_argument("-t", type=int, default=4, help="CPU threads")
parser.add_argument("--json", action="store_true")
parser.add_argument("--cache", action="store_true", help="experimental inter-step cache")
parser.add_argument("--npu", action="store_true")
a = parser.parse_args()
if not 1 <= a.s <= a.n <= 256 or not 1 <= a.t <= 64:
    parser.error("require 1 <= steps <= slots <= 256 and 1–64 threads")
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
if a.npu:
    os.environ["LLADA_NPU"] = "1"
start = time.monotonic()
proc = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, check=True)
elapsed = time.monotonic() - start
raw = list(map(int, proc.stdout.strip().split(",")))
if len(raw) != a.n:
    raise RuntimeError("incomplete generation")
stop = next((i for i, v in enumerate(raw) if v in (126081, 126348)), len(raw))
answer = tok.decode(raw[:stop], skip_special_tokens=False)
record = dict(vars(a), answer=answer, ids=raw, visible_tokens=stop,
              wall_s=round(elapsed, 3), peak_child_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
print(json.dumps(record, ensure_ascii=False) if a.json else answer)
