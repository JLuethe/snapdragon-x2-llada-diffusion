import os
from pathlib import Path
import socket
import subprocess


def check_npu():
    for device in ("/dev/fastrpc-cdsp", "/dev/dri/renderD128"):
        if not os.access(device, os.R_OK | os.W_OK):
            raise PermissionError(f"Need read and write access to {device}")
    z = Path(os.getenv('ZAYA_ROOT', '../snapdragon-x2-zaya-diffusion')).resolve()
    rpc = Path(os.getenv('FASTRPC_LIB', '../X2-NVIDIA-Nemotron-Labs-Dory2.0/.local/v04/rpc-lib')).resolve()
    dsp = z/'local/hexagon/dsp'
    plugin = z/'local/npu/safe/standard/libggml-hexagon.so'
    for file in (plugin, rpc/'libcdsprpc.so', dsp/'libggml-htp-v81.so', Path('build/htp-worker')):
        if not file.is_file():
            raise FileNotFoundError(f"Missing {file}. See NPU.md and run ./npu/build.sh.")
    if not os.access("build/htp-worker", os.X_OK):
        raise PermissionError("Rebuild the executable with ./npu/build.sh")
    return z, rpc, dsp, plugin


def device_environment(profile):
    z, rpc, dsp, plugin = check_npu()
    env = dict(HOME=os.environ['HOME'], PATH=os.environ['PATH'], ADSP_LIBRARY_PATH=str(dsp),
               LD_LIBRARY_PATH=f"{z}/local/npu/lib:{dsp}:{rpc}:{z}/build/bin",
               GGML_HEXAGON_HOSTBUF="0", GGML_HEXAGON_OPLOWER="0", GGML_HEXAGON_MM_SELECT="2",
               GGML_HEXAGON_VERBOSE=str(int(profile)), GGML_HEXAGON_PROFILE=str(int(profile)), ZAYA_STRICT="1")
    return env, plugin


def hybrid(cmd, profile):
    env, plugin = device_environment(profile)
    cpu, htp = socket.socketpair()
    with cpu, htp, subprocess.Popen(
        ["build/htp-worker", plugin, str(htp.fileno())],
        pass_fds=(htp.fileno(),), env=env, stdout=subprocess.DEVNULL
    ) as worker:
        htp.close()
        try:
            proc = subprocess.run(cmd, pass_fds=(cpu.fileno(),),
                                  env=dict(os.environ, LLADA_NPU="33", LLADA_FD=str(cpu.fileno())),
                                  stdout=subprocess.PIPE, text=True)
        finally:
            cpu.close()
        status = worker.wait(timeout=30)
        if status:
            raise RuntimeError(f"Hexagon worker failed ({status})")
        proc.check_returncode()
        return proc
