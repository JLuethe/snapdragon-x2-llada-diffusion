import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import socket
import subprocess as sp
import sys
import time

from checks import check_files, MODEL, TOKENIZER, visible_length
from npu.launch import device_environment


def render(turns, question):
    text = "<|startoftext|>"
    for role, content in [*turns, ("user", question.strip())]:
        text += f"<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>"
    return text + "<|start_header_id|>assistant<|end_header_id|>\n\n"


def close_process(p):
    if p.stdin:
        try:
            p.stdin.close()
        except BrokenPipeError:
            pass
    try:
        status = p.wait(timeout=5)
    except sp.TimeoutExpired:
        p.kill()
        p.wait()
        raise RuntimeError("Session shutdown timed out")
    if status and not sys.exc_info()[0]:
        raise RuntimeError(f"{p.args[0]} exited with {status}")


def launch(stack, args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLADA_")}
    if args.fast:
        env["LLADA_FAST"] = "1"
    stderr = None if args.verbose else sp.DEVNULL
    fds = ()
    if args.npu:
        device, plugin = device_environment(args.profile)
        if args.flash:
            env["LLADA_FLASH"] = "1"
        worker_exe = "build/x2-worker" if args.layout else "build/htp-worker"
        if args.fast:
            worker_exe = "build/fast-worker"
        if args.layout:
            env["LLADA_PACKED"] = args.layout
        cpu, htp = socket.socketpair()
        with cpu, htp:
            cmd = [worker_exe, plugin, str(htp.fileno())]
            if args.layout:
                cmd.append(args.layout)
            worker = sp.Popen(cmd,
                              env=device, pass_fds=(htp.fileno(),), stdout=sp.DEVNULL, stderr=stderr)
            stack.callback(close_process, worker)
            htp.close()
            fds = (cpu.fileno(),)
            env.update(LLADA_NPU="33", LLADA_FD=str(cpu.fileno()))
            proc = start_cpu(env, fds, stderr)
    else:
        proc = start_cpu(env, fds, stderr)
    stack.callback(close_process, proc)
    return proc


def start_cpu(env, fds, stderr):
    exe = "build/x2-session" if "LLADA_PACKED" in env else "build/session"
    if "LLADA_FAST" in env:
        exe = "build/fast"
    return sp.Popen([exe, MODEL, "4"], pass_fds=fds, env=env, stdin=sp.PIPE,
                    stdout=sp.PIPE, stderr=stderr, text=True, bufsize=1)


def main():
    from tokenizers import Tokenizer
    ap = argparse.ArgumentParser(description="Resident LLaDA terminal chat. /reset clears history, /quit exits.")
    ap.add_argument("--npu", action="store_true")
    ap.add_argument("--flash", action="store_true", help="experimental unmasked Hexagon attention")
    ap.add_argument("--layout", choices=["htp", "mixed"], help="select local packed Hexagon weights")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--independent", action="store_true", help="keep weights but omit history")
    ap.add_argument("-n", type=int, help="output slots (default 32 in fast mode, otherwise 16)")
    ap.add_argument("-s", type=int, help="maximum steps (per block with --fast)")
    ap.add_argument("--entropy", type=float, help="experimental early unmasking threshold")
    ap.add_argument("--fast", action="store_true", help="experimental block diffusion with selective KV reuse")
    ap.add_argument("--block", type=int, help="positions per block (default 16 with --fast)")
    ap.add_argument("--refresh", type=int, help="full pass every N steps, 1 disables KV reuse")
    ap.add_argument("--confidence", type=float, help="also reveal tokens above this probability (1 disables)")
    a = ap.parse_args()
    if a.n is None:
        a.n = 32 if a.fast else 16
    if not a.fast and any(v is not None for v in (a.block, a.refresh, a.confidence)):
        ap.error("--block, --refresh and --confidence require --fast")
    if a.fast:
        if a.flash or (a.npu or a.profile) and not a.layout:
            ap.error("use --fast on CPU or with --layout htp/mixed, without --flash")
        if not Path("build/fast").is_file() or (a.layout and not Path("build/fast-worker").is_file()):
            ap.error("Run ./x2/build-fast.sh first")
        if a.block is None:
            a.block = min(16, a.n)
        if a.s is None:
            a.s = a.block
        if a.refresh is None:
            a.refresh = 4
        if a.confidence is None:
            a.confidence = 0.93
        if not 1 <= a.s <= a.block <= a.n or not 0 <= a.refresh <= 128 or not 0 < a.confidence <= 1:
            ap.error("require 1 <= steps <= block <= slots, 0 <= refresh <= 128, confidence in (0,1]")
        if a.entropy is None:
            a.entropy = 0.3
    if a.entropy is None:
        a.entropy = 0
    a.s = min(16, a.n) if a.s is None else a.s
    if not 1 <= a.s <= a.n <= 256 or not 0 <= a.entropy <= 5:
        ap.error("require 1 <= steps <= slots <= 256 and entropy in [0,5]")
    if a.profile:
        a.verbose = a.npu = True
    if a.flash and not a.layout:
        ap.error("--flash requires a packed layout")
    if a.layout:
        a.npu = True
        a.layout = Path("models") / ("LLaDA-8B-X2-HTP" + ("-Mixed" if a.layout == "mixed" else "") + ".v81")
        if not a.layout.is_file():
            ap.error(f"Missing {a.layout}. Run ./fetch-model for the selected layout.")
    limit = 128 if a.layout or a.fast else 512
    if a.n >= limit:
        ap.error(f"output slots must leave room for a prompt within {limit} positions")
    check_files()
    cores = os.sched_getaffinity(0) & {0, 1, 2, 3}
    if cores:
        os.sched_setaffinity(0, cores)
    tok = Tokenizer.from_file(str(TOKENIZER))
    turns = []
    tty = sys.stdin.isatty()
    if tty:
        print(f"Resident LLaDA · {limit} positions · /reset clears history · /quit releases weights",
              file=sys.stderr)
    with ExitStack() as stack:
        proc = None
        while True:
            try:
                question = input("You > " if tty else "").strip()
            except EOFError:
                break
            if question == "/quit":
                break
            if question == "/reset":
                turns.clear()
                continue
            if not question:
                continue
            ids = tok.encode(render(turns, question), add_special_tokens=False).ids
            if len(ids)+a.n > limit or 126336 in ids:
                print(f"Invalid prompt or over {limit} total positions. Shorten it or use /reset.", file=sys.stderr)
                if not tty:
                    return 2
                continue
            cold = proc is None
            start = time.monotonic()
            if cold:
                if tty:
                    print("Loading model…", file=sys.stderr)
                proc = launch(stack, a)
            settings = [a.block, a.confidence, a.refresh] if a.fast else []
            print(a.n, a.s, a.entropy, *settings, *ids, file=proc.stdin, flush=True)
            times, sep, tokens = proc.stdout.readline().partition("|")
            if not sep:
                raise RuntimeError("Model stopped. Rerun with --verbose for native diagnostics.")
            elapsed = time.monotonic()-start
            raw = list(map(int, tokens.split()))
            detail = {}
            if a.fast:
                trace = [entry.split(":") for entry in times.split()]
                steps = [float(row[0]) for row in trace]
                stats = [dict(zip(("context","active","scored","revealed"),map(int,row[1:]), strict=True))
                         for row in trace]
                if not raw or len(raw)>a.n or (len(raw)<a.n and raw[-1] not in (126081,126348)):
                    raise ValueError("truncated block output")
                visible = visible_length(raw, len(raw))
                detail = dict(block=a.block, slots=a.n, trace=stats,
                              reused_rows=sum(r["context"]-r["active"] for r in stats),
                              blocks=len({r["context"] for r in stats}),
                              stopped=visible<len(raw), entropy=a.entropy, confidence=a.confidence,
                              refresh=a.refresh, visible_tps=round(visible/elapsed, 2))
            else:
                steps = list(map(float, times.split()))
                visible = visible_length(raw, a.n)
            answer = tok.decode(raw[:visible], skip_special_tokens=False)
            if not a.independent:
                turns.extend([("user", question), ("assistant", answer)])
            record = dict(cold=cold, answer=answer, ids=raw, visible_tokens=visible, prompt_tokens=len(ids),
                          wall_s=round(elapsed, 4), steps_ms=steps, steps=len(steps), **detail)
            print(json.dumps(record, ensure_ascii=False) if a.json else answer, flush=True)
            if tty and not a.json:
                print(f"{elapsed:.2f} s · {len(steps)} steps · {visible} visible tokens", file=sys.stderr)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, RuntimeError, ValueError) as error:
        sys.exit(str(error))
