"""Persistent MINERVA llama-server for OpenCode.

The model is picked by MINERVA_MODEL (default: Qwen4-35B-A3B Q4_K_M), so
switching models is a config change, not a code edit.

Three serve modes, each measured on this box:

  interactive  ctx 32k    q8_0  ncmoe 30  b4096/ub2048
               prefill 419 t/s (11.6k-token prompt), TTFT 1.3-2.9 s with
               the prefix cached, decode 12-17 t/s
  session      ctx 128k   q8_0  ncmoe 30  b1024/ub512
               a long session without swap
  archive      ctx 1M     q4_0  cmoe      b256/ub128
               the native window; the card only fits it when every expert
               layer sits in host RAM

Host guard: the engine is not started when the box cannot carry it. A
second 22 GB model next to a resident one is what froze this machine.
"""
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, "C:/Work/Minerva")

from minerva import gguf, planner, sysinfo  # noqa: E402

MODEL = os.environ.get(
    "MINERVA_MODEL", r"C:\Work\gguf\Qwen4-35B-A3B-Q4_K_M.gguf")
BIN = r"C:\Work\llama.cpp\build-vulkan\bin\llama-server.exe"
PORT = int(os.environ.get("MINERVA_PORT", "8082"))
COMMIT_CAP_MB = int(os.environ.get("MINERVA_COMMIT_CAP", "22500"))
# RSS ceiling for the long-lived server, and the floor the OS may keep
# warm. A pinned working set (min == max) froze a 32 GB box together with
# a 22 GB model load: the pages could not be reclaimed. A quarter of the
# ceiling stays resident, the rest is reclaimable.
WS_TARGET_MB = int(os.environ.get("MINERVA_WS_TARGET", "14000"))
IDLE_CPU_S = 0.25
TRIM_COOLDOWN_S = 15.0

MODES = {
    # measured on the real file (Qwen4-35B-A3B Q4_K_M, 8 GB card, desktop
    # holding 3.6 GB): all experts on the host + the big prefill batch is
    # the best point on a shared card - prefill 99.9 t/s on a 3.2k prompt,
    # decode 9.0 t/s, and it starts even when VRAM is partly taken.
    # Leaving 7 expert layers on the GPU (ncmoe 33) costs prefill (72 t/s
    # at ub 1024) without buying decode speed back.
    "interactive": {"ctx": 32768, "kv": "q8_0", "ncmoe": 40,
                    "batch": 4096, "ubatch": 2048, "threads": 8, "tb": 16},
    "session": {"ctx": 131072, "kv": "q8_0", "ncmoe": 40,
                "batch": 2048, "ubatch": 1024, "threads": 8, "tb": 16},
    "archive": {"ctx": 1048576, "kv": "q4_0", "ncmoe": 40,
                "batch": 256, "ubatch": 128, "threads": 8, "tb": 16,
                "host_kv": True},
}
# measured: MTP (--spec-type draft-mtp) is 10% SLOWER here (10.0 vs 11.1
# t/s decode), so it stays off; archive mode only loads with the cache in
# host RAM (device KV misses the last 576 MB) - 1M + q4_0 host KV measured
# at commit 11.9 GB, RSS 15.4 GB, working.

# The provider writes the wanted mode here. A running server watches the
# file and exits when the mode changes; the provider's fetch then fails,
# it respawns the server, and the new mode takes over.
MODE_FILE = Path(os.environ.get(
    "MINERVA_MODE_FILE", "C:/Work/gigachat-native-provider/mode.txt"))
PID_FILE = Path(os.environ.get(
    "MINERVA_PID_FILE", "C:/Work/gigachat-native-provider/server.pid"))


def wanted_mode() -> str:
    """The mode the provider asked for, if it asked for one."""
    try:
        return MODE_FILE.read_text(encoding="utf-8").strip()
    except Exception:
        return ""


MODE = (wanted_mode() or os.environ.get("MINERVA_MODE", "interactive")).lower()
PRESET = MODES.get(MODE, MODES["interactive"])
CTX = int(os.environ.get("MINERVA_CTX", str(PRESET["ctx"])))
N_CPU_MOE = int(os.environ.get("MINERVA_NCMOE", str(PRESET["ncmoe"])))
KV_CODEC = os.environ.get("MINERVA_KV", PRESET["kv"])
THREADS = int(os.environ.get("MINERVA_THREADS", str(PRESET["threads"])))
THREADS_BATCH = int(os.environ.get("MINERVA_TB", str(PRESET["tb"])))
BATCH = int(os.environ.get("MINERVA_BATCH", str(PRESET["batch"])))
UBATCH = int(os.environ.get("MINERVA_UBATCH", str(PRESET["ubatch"])))
# lazy-mode keeps a per-layer embedding table on disk and reads it on
# demand: Qwen4's PLE table is 14.1 GB of the 36 GB file and only 16 rows
# are read per token. "auto" is the engine default; explicit is safer.
LAZY = os.environ.get("MINERVA_LAZY", "auto")
ALIAS = os.environ.get("MINERVA_ALIAS", "qwen4")
LOG = Path(os.environ.get(
    "MINERVA_LOG", "C:/Work/gigachat-native-provider/minerva-serve.log"))


def log(message: str) -> None:
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {message}\n")


if not Path(MODEL).is_file():
    log(f"model missing: {MODEL}")
    print(f"minerva_serve: model not found: {MODEL}", flush=True)
    raise SystemExit(2)

info = gguf.analyze(MODEL)
# Host guard: never start the engine when the box cannot carry it. The
# fraction is the measured resident share, not the file size: Qwen4 is a
# 34.3 GB file that sits at 16.8 GB RSS (measured, ncmoe 30) because the
# 12.7 GB n-gram table streams from disk and untouched expert pages never
# become resident.
FRACTION = float(os.environ.get("MINERVA_RESIDENT_FRACTION", "0.55"))
GUARD_MB = int(os.environ.get("MINERVA_GUARD_MB", "2500"))
NEED_MB = int(info["size_mb"] * FRACTION) + GUARD_MB
AVAIL_MB = int(sysinfo.memory_mb()["available_mb"])
if AVAIL_MB < NEED_MB:
    log(f"refusing to start: needs ~{NEED_MB}MB free, {AVAIL_MB}MB available")
    print(f"minerva_serve: not enough RAM (need ~{NEED_MB}MB, "
          f"{AVAIL_MB}MB free) - not starting", flush=True)
    raise SystemExit(3)

# read the engine's own cache geometry once: exact for MLA/QSA stacks and
# for the layers that carry a recurrent state instead of a cache
geometry = gguf.probe_kv_geometry(MODEL, BIN)
if geometry:
    gguf.apply_kv_geometry(info, geometry)

cfg = {
    "engine": "minerva-pc",
    "model": MODEL,
    "quant": info["quant"],
    "kv_dtype": KV_CODEC,
    "ctx": CTX,
    "threads": THREADS,
    "threads_batch": THREADS_BATCH,
    "batch": BATCH,
    "ubatch": UBATCH,
    "flash_attn": True,
    "mmap": True,
    "n_gpu_layers": 99,
    "cpu_moe": N_CPU_MOE,
    "kv_offload": not PRESET.get("host_kv", False),
    "seed": 42,
    "safety": 0.9,
}
flags = planner.to_server_flags(cfg, port=PORT, host="127.0.0.1")
flags += ["--alias", ALIAS]
if LAZY:
    flags += ["--lazy-mode", LAZY]
cmd = [BIN] + flags
log(f"starting ({MODE}): " + " ".join(cmd))
if geometry:
    log(f"kv geometry: {geometry['kv_layers']} layers, "
        f"{geometry['kv_per_token_f16'] / 1024:.1f} KB/token f16, "
        f"state {geometry['kv_state_mb']:.0f}MB, k_only={geometry['kv_k_only']}")

limit = sysinfo.MemoryLimit(handle=None, limit_mb=COMMIT_CAP_MB,
                            working_set_mb=None)
proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL)
limit.handle = int(proc._handle)
limit.apply()
if limit.error:
    log("limit error: " + str(limit.error))

stop = threading.Event()
trims = 0


def monitor() -> None:
    """Trim the resident set only while the engine is idle."""
    global trims
    last_cpu = sysinfo.process_cpu_time(proc.pid)
    last_trim = 0.0
    while not stop.wait(1.0):
        # mode change -> step aside, the provider will respawn us
        try:
            wanted = MODE_FILE.read_text(encoding="utf-8").strip()
        except Exception:
            wanted = ""
        if wanted and wanted != MODE:
            log(f"mode changed to {wanted}, exiting for a respawn")
            try:
                proc.terminate()
            except Exception:
                pass
            return
        mem = sysinfo.process_memory(proc.pid)
        if mem is None:
            return
        cpu = sysinfo.process_cpu_time(proc.pid)
        busy = (cpu - last_cpu) > IDLE_CPU_S
        last_cpu = cpu
        rss_mb = mem["rss_kb"] / 1024
        if busy or rss_mb <= WS_TARGET_MB:
            continue
        if time.monotonic() - last_trim < TRIM_COOLDOWN_S:
            continue
        if sysinfo.trim_working_set(proc.pid, WS_TARGET_MB * 1024 * 1024):
            trims += 1
            last_trim = time.monotonic()
            log(f"idle trim #{trims}: rss {rss_mb:.0f} -> "
                f"target {WS_TARGET_MB}MB")


threading.Thread(target=monitor, daemon=True).start()
try:
    PID_FILE.write_text(str(proc.pid), encoding="utf-8")
except Exception:
    pass
log(f"server pid {proc.pid} up (ctx {CTX}, {MODE})")
try:
    proc.wait()
finally:
    stop.set()
    limit.release()
    try:
        if PID_FILE.exists() and PID_FILE.read_text(
                encoding="utf-8").strip() == str(proc.pid):
            PID_FILE.unlink()
    except Exception:
        pass
    log(f"server exited rc={proc.returncode} trims={trims}")
