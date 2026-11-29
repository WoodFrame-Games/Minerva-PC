"""Ollama probe: same model file, same prompts; live RSS/VRAM sampling."""
import json
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minerva import sysinfo

TAG = "gigachat-minerva"
PROMPTS = ["Count slowly from 1 to 40.",
           "What is 2+2? Answer just the number."]

stop = threading.Event()
peak = {"vram": 0.0, "rss": 0.0}


def sampler():
    while not stop.is_set():
        used = sysinfo.gpu_used_mb()
        if used:
            peak["vram"] = max(peak["vram"], used)
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-Process | Where-Object { $_.ProcessName -match 'ollama|llama' } "
             "| Select-Object Id,ProcessName,WorkingSet64 | ConvertTo-Json -Compress"],
            capture_output=True, text=True, timeout=60)
        try:
            for row in json.loads(out.stdout or "[]"):
                peak["rss"] = max(peak["rss"],
                                  int(row.get("WorkingSet64", 0)) / 1048576)
        except Exception:
            pass
        stop.wait(0.25)


t = threading.Thread(target=sampler, daemon=True)
t.start()

t0 = time.monotonic()
for p in PROMPTS:
    body = json.dumps({
        "model": TAG, "prompt": p, "stream": False,
        "options": {"num_predict": 64, "temperature": 0},
    }).encode()
    req = urllib.request.Request("http://127.0.0.1:11434/api/generate",
                                 data=body,
                                 headers={"Content-Type": "application/json"})
    t1 = time.monotonic()
    obj = json.loads(urllib.request.urlopen(req, timeout=1800).read())
    wall = time.monotonic() - t1
    eval_ms = obj.get("eval_duration", 0) / 1e6
    tps = (obj.get("eval_count") or 0) / max(0.001, eval_ms / 1000)
    print(f"chat: n={obj.get('eval_count')} tps={tps:.1f} wall={wall:.1f}s "
          f"load_ms={obj.get('load_duration', 0)/1e6:.0f} "
          f"prompt_ms={obj.get('prompt_eval_duration', 0)/1e6:.0f} :: "
          f"{obj.get('response', '')[:100]!r}")

stop.set()
t.join(timeout=2)
print(f"peak: rss={peak['rss']:.0f}MB vram={peak['vram']:.0f}MB")
print(f"total wall: {time.monotonic() - t0:.1f}s")