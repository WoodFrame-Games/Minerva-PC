"""Three engines, one model, ctx 262144: stock llama vs MINERVA vs Magnitude.

Model is Qwen3.5-4B (arch qwen35) - the only Qwen all three engines load;
the 1.5B (qwen2) is refused by Magnitude's family registry.

Legs:
  stock-f16   llama-cli, stock defaults, f16 KV, -ngl 999, -c 262144
  stock-q8    same, but the minimal manual fix (-ctk/-ctv q8_0)
  minerva     pc tune auto at the same ctx with a 9GB budget
  magnitude   magnitude-engine --context-tokens 262144
"""
import json
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minerva import gguf, runner, sysinfo  # noqa: E402

MODEL = r"C:\Work\gguf\Qwen3.5-4B-Instruct-Q4_K_M.gguf"
BIN = r"C:\Work\llama.cpp\build-vulkan\bin\llama-cli.exe"
MAGNITUDE = r"C:\Work\magnitude\inference\target\release\magnitude-engine.exe"
PROMPT = "What is 2+2? Answer just the number."
info = gguf.analyze(MODEL)


class Sampler(threading.Thread):
    def __init__(self, pid, gpu=True):
        super().__init__(daemon=True)
        self.pid, self.gpu = pid, gpu
        self.stop = threading.Event()
        self.peak_rss = self.peak_commit = self.peak_vram = 0.0

    def run(self):
        while not self.stop.is_set():
            m = sysinfo.process_memory(self.pid)
            if m:
                self.peak_rss = max(self.peak_rss, m["rss_kb"] / 1024)
                self.peak_commit = max(self.peak_commit, m["vpeak_kb"] / 1024)
            if self.gpu:
                used = sysinfo.gpu_used_mb()
                if used:
                    self.peak_vram = max(self.peak_vram, used)
            self.stop.wait(0.05)

    def join(self, timeout=None):
        self.stop.set()
        super().join(timeout)


def llama_leg(tag, extra):
    cmd = [BIN, "-m", MODEL, "-p", PROMPT, "-n", "32", "-c", "262144"] + extra
    print(f"[run] {tag}: {' '.join(cmd)}", flush=True)
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            errors="replace", bufsize=1)
    s = Sampler(proc.pid)
    s.start()
    try:
        out, _ = proc.communicate(timeout=1800)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
    s.join()
    import re
    m = re.search(r"Generation:\s*([\d.]+)\s*t/s", out or "")
    print(f"{tag:>10}: rc={proc.returncode} rss={s.peak_rss:>7.0f} "
          f"commit={s.peak_commit:>7.0f} vram={s.peak_vram:>7.0f} "
          f"tps={m.group(1) if m else '-'} wall={time.monotonic()-t0:>6.0f}s",
          flush=True)


def minerva_leg():
    import re
    t0 = time.monotonic()
    out = subprocess.run(
        [sys.executable, "-m", "minerva.cli", "pc", "tune", MODEL,
         "--bin", BIN, "--ctx", "262144", "--target", "vram",
         "--vram-budget-mb", "9000", "-p", PROMPT, "--n", "32"],
        capture_output=True, text=True, timeout=2400).stdout + ""
    tail = [l for l in out.splitlines() if "[pc] budget" in l]
    print(f"{'minerva':>10}: {tail[-1] if tail else out[-300:]} "
          f"total_wall={time.monotonic()-t0:.0f}s", flush=True)


def magnitude_leg():
    port = 8250
    cmd = [MAGNITUDE, "--model", MODEL, "--port", str(port),
           "--host", "127.0.0.1", "--device", "vulkan",
           "--context-tokens", "262144"]
    print(f"[run] magnitude: {' '.join(cmd)}", flush=True)
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            errors="replace", bufsize=1)
    log: list[str] = []
    drain = threading.Thread(
        target=lambda: [log.append(l) for l in iter(proc.stdout.readline, "")],
        daemon=True)
    drain.start()
    s = Sampler(proc.pid)
    s.start()
    ready = False
    while time.monotonic() - t0 < 900 and not ready:
        if any("serving http" in l for l in log):
            ready = True
            break
        if proc.poll() is not None:
            break
        time.sleep(1.0)
    if not ready:
        print(f"{'magnitude':>10}: FAILED rc={proc.returncode} "
              f"::{''.join(log)[-200:]}", flush=True)
        s.join()
        try:
            proc.kill()
        except Exception:
            pass
        return
    load_s = time.monotonic() - t0
    body = json.dumps({
        "model": "Qwen3.5-4B-Instruct-Q4_K_M", "messages": [
            {"role": "user", "content": PROMPT}],
        "max_tokens": 32, "temperature": 0, "stream": False,
    }).encode()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json"})
        obj = json.loads(urllib.request.urlopen(req, timeout=1200).read())
        t = obj.get("timings", {})
        tps = (t.get("predicted_n") or 0) / max(
            0.001, (t.get("predicted_ms") or 1) / 1000)
        content = obj.get("choices", [{}])[0].get("message", {}).get("content")
    except Exception as exc:
        tps, content = None, f"ERR {exc}"
    s.join()
    try:
        proc.terminate()
        proc.wait(timeout=20)
    except Exception:
        proc.kill()
    print(f"{'magnitude':>10}: rc=0 rss={s.peak_rss:>7.0f} "
          f"commit={s.peak_commit:>7.0f} vram={s.peak_vram:>7.0f} "
          f"tps={tps} load={load_s:.0f}s ans={str(content)[:40]!r} "
          f"wall={time.monotonic()-t0:.0f}s", flush=True)


print(f"== model {info['size_mb']}MB, ctx 262144, free vram "
      f"{sum(a['dedicated_mb'] for a in sysinfo.gpu_adapters_registry()) - (sysinfo.gpu_used_mb() or 0):.0f}MB",
      flush=True)
llama_leg("stock-f16", ["-ngl", "999"])
llama_leg("stock-q8", ["-ngl", "999", "-ctk", "q8_0", "-ctv", "q8_0"])
minerva_leg()
magnitude_leg()
print("== done ==", flush=True)