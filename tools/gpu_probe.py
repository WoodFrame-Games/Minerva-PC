"""Spawn llama-cli with a long generation and sample system RAM + VRAM live.

Usage: python tools/gpu_probe.py <llama-cli.exe> [-ngl N]
"""
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minerva import sysinfo

MODEL = r"C:\Work\gguf\Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"
BIN = sys.argv[1] if len(sys.argv) > 1 else \
    r"C:\Work\llama.cpp\build-vulkan\bin\llama-cli.exe"
NGL = sys.argv[2] if len(sys.argv) > 2 else "999"

cmd = [BIN, "-m", MODEL, "-p", "Write a detailed essay about the history "
       "of computing.", "-n", "200", "-t", "8", "-c", "2048",
       "--no-warmup", "-lm", "none", "--temp", "0", "-s", "42", "-st",
       "-fa", "on", "-ngl", NGL]

print(f"[probe] {Path(BIN).name} -ngl {NGL}: {Path(BIN).parent}")
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        text=True, errors="replace")
print(f"[probe] pid: {proc.pid}")
peak_vram = 0.0
peak_rss = 0.0
peak_commit = 0.0
samples = 0
snapshots = 0
while proc.poll() is None:
    vram = sysinfo.gpu_process_mb(proc.pid)
    mem = sysinfo.process_memory(proc.pid)
    if vram is not None:
        peak_vram = max(peak_vram, vram)
    if mem:
        peak_rss = max(peak_rss, mem["rss_kb"] / 1024)
        peak_commit = max(peak_commit, mem["vpeak_kb"] / 1024)
    samples += 1
    # mid-life typeperf snapshots to correlate instance names
    if snapshots < 2 and samples in (25, 45):
        snapshots += 1
        out = subprocess.run(
            ["typeperf", r"\GPU Process Memory(*)\Dedicated Usage",
             "-sc", "1"], capture_output=True, text=True, timeout=60)
        lines = [ln for ln in (out.stdout or "").splitlines() if ln]
        val = None
        if len(lines) >= 2:
            # columns 1:1 between header and value line
            cols = [i for i, c in enumerate(lines[0].split('","'))
                    if f"pid_{proc.pid}_" in c]
            vline = lines[1].split(",")
            for i in cols:
                if i < len(vline):
                    try:
                        val = float(vline[i]) / 1048576
                    except ValueError:
                        pass
        print(f"[probe] typeperf@{samples}: "
              f"{val:.0f}MB" if val is not None else
              f"[probe] typeperf@{samples}: no instance", flush=True)
    time.sleep(0.05)
try:
    out, _ = proc.communicate(timeout=45)
except subprocess.TimeoutExpired:
    proc.kill()
    out, _ = proc.communicate()
    print("[probe] watchdog killed the engine")
print(f"[probe] samples={samples} rc={proc.returncode} "
      f"peak_rss={peak_rss:.0f}MB peak_commit={peak_commit:.0f}MB "
      f"peak_vram={peak_vram:.0f}MB", flush=True)
tail = [l for l in (out or "").splitlines() if "t/s" in l or "equal" in l
        or "essay" in l.lower()][-2:]
for line in tail:
    print(f"[probe] out: {line.strip()[:100]}")