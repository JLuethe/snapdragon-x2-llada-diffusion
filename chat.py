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
    stderr = None if args.verbose else sp.DEVNULL
    fds = ()
    if args.npu:
        device, plugin = device_environment(args.profile)
        if args.flash:
            env["LLADA_FLASH"] = "1"
        worker_exe = "build/x2-worker" if args.layout else "build/htp-worker"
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
    return sp.Popen(["build/x2-session" if "LLADA_PACKED" in env else "build/session", MODEL, "4"], pass_fds=fds, env=env, stdin=sp.PIPE,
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
    ap.add_argument("-n", type=int, default=16, help="output slots")
    ap.add_argument("-s", type=int, help="maximum steps")
    ap.add_argument("--entropy", type=float, default=0, help="experimental early unmasking threshold")
    a = ap.parse_args()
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
            ap.error(f"Missing {a.layout}. Run ./pack-x2 for the selected layout.")
    limit = 128 if a.layout else 512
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
            print(a.n, a.s, a.entropy, *ids, file=proc.stdin, flush=True)
            times, sep, tokens = proc.stdout.readline().partition("|")
            if not sep:
                raise RuntimeError("Model stopped. Rerun with --verbose for native diagnostics.")
            elapsed = time.monotonic()-start
            raw = list(map(int, tokens.split()))
            steps = list(map(float, times.split()))
            visible = visible_length(raw, a.n)
            answer = tok.decode(raw[:visible], skip_special_tokens=False)
            if not a.independent:
                turns.extend([("user", question), ("assistant", answer)])
            record = dict(cold=cold, answer=answer, ids=raw, visible_tokens=visible, prompt_tokens=len(ids),
                          wall_s=round(elapsed, 4), steps_ms=steps, steps=len(steps))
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
