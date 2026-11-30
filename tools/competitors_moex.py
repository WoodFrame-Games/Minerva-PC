"""moex (specialized heavy-MoE runtime) vs MINERVA on the same model class.

moex runs its own i4-gs64 quant of Qwen3.6-35B-A3B as safetensors; MINERVA
runs the GGUF IQ2_M. Same architecture, different quant files - the
comparison is runtime behavior on this box.
"""
import json
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minerva import sysinfo  # noqa: E402

MOEX = r"C:\Work\competitors\moex\moex.exe"
PORT = 8765
PROMPT = "Write a 300-word essay about trains."


class Sampler(threading.Thread):
    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid = pid
        self.stop = threading.Event()
        self.rss = self.vram = 0.0

    def run(self):
        while not self.stop.is_set():
            m = sysinfo.process_memory(self.pid)
            if m:
                self.rss = max(self.rss, m["rss_kb"] / 1024)
            used = sysinfo.gpu_used_mb()
            if used:
                self.vram = max(self.vram, used)
            self.stop.wait(0.05)

    def join(self, timeout=None):
        self.stop.set()
        super().join(timeout)


t0 = time.monotonic()
proc = subprocess.Popen([MOEX, "serve", "--ctx", "8192", "--port", str(PORT),
                         "--host", "127.0.0.1"],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, errors="replace", bufsize=1)
log: list[str] = []
threading.Thread(target=lambda: [log.append(l) for l in
                                 iter(proc.stdout.readline, "")],
                 daemon=True).start()
s = Sampler(proc.pid)
s.start()
ready = False
while time.monotonic() - t0 < 900:
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health",
                               timeout=2).close()
        ready = True
        break
    except Exception:
        if proc.poll() is not None:
            break
        time.sleep(1.0)
if not ready:
    print(f"moex FAILED rc={proc.returncode} ::{''.join(log)[-300:]}")
    s.join()
    sys.exit(1)
load = time.monotonic() - t0
print(f"moex ready in {load:.0f}s", flush=True)

for n in (32, 256):
    body = json.dumps({"messages": [{"role": "user", "content": PROMPT}],
                       "max_tokens": n, "temperature": 0}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=body,
                                 headers={"Content-Type": "application/json"})
    t1 = time.monotonic()
    obj = json.loads(urllib.request.urlopen(req, timeout=1800).read())
    wall = time.monotonic() - t1
    usage = obj.get("usage", {})
    out_n = usage.get("completion_tokens") or 0
    tps = round(out_n / max(0.001, wall), 1)
    content = obj.get("choices", [{}])[0].get("message", {}).get("content", "")
    print(f"moex n={n}: tokens={out_n} wall={wall:.2f}s tps={tps} "
          f"ans={content[:40]!r}", flush=True)

s.join()
print(f"moex TOTAL: rss={s.rss:.0f}MB vram={s.vram:.0f}MB wall={time.monotonic()-t0:.0f}s",
      flush=True)
try:
    proc.terminate()
    proc.wait(timeout=20)
except Exception:
    proc.kill()