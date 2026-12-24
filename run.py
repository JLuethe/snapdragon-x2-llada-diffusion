import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import time
from tokenizers import Tokenizer
from checks import check_files, visible_length, MODEL, TOKENIZER

parser = argparse.ArgumentParser(description="One local LLaDA-8B-Instruct turn")
parser.add_argument("prompt", nargs="?")
parser.add_argument("--check", action="store_true", help="check local files and permissions without inference")
parser.add_argument("-n", type=int, default=16, help="output slots")
parser.add_argument("-s", type=int, help="diffusion steps (default one per slot, up to 16)")
parser.add_argument("-t", type=int, default=4, help="CPU threads")
parser.add_argument("--json", action="store_true")
parser.add_argument("--cache", action="store_true", help="experimental inter-step cache")
parser.add_argument("--npu", action="store_true")
parser.add_argument("--profile", action="store_true", help="log detailed NPU timing counters on stderr")
a = parser.parse_args()
if not a.check and not (a.prompt or "").strip():
    parser.error("provide a nonempty prompt or --check")
if a.check and a.prompt is not None:
    parser.error("--check takes no prompt")
if a.s is None:
    a.s = min(16, a.n)
if a.profile and not a.npu:
    parser.error("--profile requires --npu")
if not 1 <= a.s <= a.n <= 256 or not 1 <= a.t <= 64:
    parser.error("require 1 <= steps <= slots <= 256 and 1–64 threads")
try:
    check_files()
    if a.npu:
        from npu.launch import check_npu
        check_npu()
except (OSError, ValueError) as error:
    parser.error(str(error))
if a.check:
    report = {"model_bytes": MODEL.stat().st_size, "tokenizer_present": True,
              "npu_files_and_access_checked": a.npu, "inference_run": False}
    print(json.dumps(report) if a.json else
          "Model size and tokenizer path OK." + (" NPU files and permissions OK." if a.npu else "")
          + " No inference run.")
    raise SystemExit(0)
model = Path("/proc/device-tree/model")
if model.exists() and b"UX3607OA" in model.read_bytes() and a.t <= 4:
    cores = os.sched_getaffinity(0) & {0, 1, 2, 3}
    if len(cores) >= a.t:
        os.sched_setaffinity(0, cores)
tok = Tokenizer.from_file(str(TOKENIZER))
text = ("<|startoftext|><|start_header_id|>user<|end_header_id|>\n\n"
        + a.prompt.strip() + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
ids = tok.encode(text, add_special_tokens=False).ids
if len(ids) + a.n > 512:
    parser.error("short prompt runner limited to 512 total positions")
cmd = ["build/diffuse-cli", "-m", str(MODEL),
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
stop = visible_length(raw, a.n)
answer = tok.decode(raw[:stop], skip_special_tokens=False)
record = dict(vars(a), answer=answer, ids=raw, visible_tokens=stop,
              wall_s=round(elapsed, 3), peak_child_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
print(json.dumps(record, ensure_ascii=False) if a.json else answer)
