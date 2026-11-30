"""Three engines, Qwen3.6-35B-A3B (11.5GB IQ2_M, arch qwen35moe): the
heavier model all three run. Each engine gets its own GPU placement:
  stock   - llama-cli, -ngl fitted by MINERVA's device-room math, mmap
  minerva - pc tune auto (vram budget)
  magnitude - its own vulkan planning
"""
import json
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minerva import gguf, sysinfo  # noqa: E402

MODEL = r"C:\Work\gguf\Qwen3.6-35B-A3B-UD-IQ2_M.gguf"
BIN = r"C:\Work\llama.cpp\build-vulkan\bin\llama-cli.exe"
MAGNITUDE = r"C:\Work\magnitude\inference\target\release\magnitude-engine.exe"
PROMPT = "What is 2+2? Answer just the number."
info = gguf.analyze(MODEL)
CTX = 8192


class Sampler(threading.Thread):
    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid = pid
        self.stop = threading.Event()
        self.rss = self.commit = self.vram = 0.0

    def run(self):
        while not self.stop.is_set():
            m = sysinfo.process_memory(self.pid)
            if m:
                self.rss = max(self.rss, m["rss_kb"] / 1024)
                self.commit = max(self.commit, m["vpeak_kb"] / 1024)
            used = sysinfo.gpu_used_mb()
            if used:
                self.vram = max(self.vram, used)
            self.stop.wait(0.05)

    def join(self, timeout=None):
        self.stop.set()
        super().join(timeout)


adapters = sysinfo.gpu_adapters_registry()
vram_free = sum(a["dedicated_mb"] for a in adapters) - (sysinfo.gpu_used_mb() or 0)
per_layer = info["size_mb"] / info["layers"]
fit_layers = max(1, int((vram_free - 1200) / per_layer))
print(f"model {info['size_mb']:.0f}MB arch={info['architecture']} "
      f"layers={info['layers']} per-layer={per_layer:.0f}MB "
      f"vram_free={vram_free:.0f}MB -> stock ngl={fit_layers}", flush=True)


def llama(tag, extra):
    cmd = [BIN, "-m", MODEL, "-p", PROMPT, "-n", "32", "-c", str(CTX)] + extra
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
    print(f"{tag:>10}: rc={proc.returncode} rss={s.rss:>7.0f} "
          f"commit={s.commit:>7.0f} vram={s.vram:>7.0f} "
          f"tps={m.group(1) if m else '-'} wall={time.monotonic()-t0:>6.0f}s",
          flush=True)


def minerva():
    t0 = time.monotonic()
    out = subprocess.run(
        [sys.executable, "-m", "minerva.cli", "pc", "tune", MODEL,
         "--bin", BIN, "--ctx", str(CTX), "--target", "vram",
         "--vram-budget-mb", "7000", "-p", PROMPT, "--n", "32"],
        capture_output=True, text=True, timeout=2400,
        env={"PYTHONPATH": "C:/Work/Minerva", "PATH": __import__("os").environ["PATH"]},
    ).stdout
    tail = [l for l in out.splitlines() if "[pc] budget" in l]
    print(f"{'minerva':>10}: {tail[-1] if tail else out[-200:]} "
          f"wall={time.monotonic()-t0:.0f}s", flush=True)


def magnitude():
    port = 8251
    cmd = [MAGNITUDE, "--model", MODEL, "--port", str(port),
           "--host", "127.0.0.1", "--device", "vulkan",
           "--context-tokens", str(CTX)]
    print(f"[run] magnitude: {' '.join(cmd)}", flush=True)
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            errors="replace", bufsize=1)
    log: list[str] = []
    threading.Thread(target=lambda: [log.append(l) for l in
                                     iter(proc.stdout.readline, "")],
                     daemon=True).start()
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
        print(f"{'magnitude':>10}: FAILED rc={proc.returncode} ::"
              f"{''.join(log)[-200:]}", flush=True)
        s.join()
        try:
            proc.kill()
        except Exception:
            pass
        return
    load = time.monotonic() - t0
    body = json.dumps({"model": Path(MODEL).stem, "messages": [
        {"role": "user", "content": PROMPT}], "max_tokens": 32,
        "temperature": 0, "stream": False}).encode()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json"})
        obj = json.loads(urllib.request.urlopen(req, timeout=1200).read())
        t = obj.get("timings", {})
        tps = (t.get("predicted_n") or 0) / max(0.001,
                                                (t.get("predicted_ms") or 1) / 1000)
        content = obj.get("choices", [{}])[0].get("message", {}).get("content")
    except Exception as exc:
        tps, content = None, f"ERR {exc}"
    s.join()
    try:
        proc.terminate()
        proc.wait(timeout=20)
    except Exception:
        proc.kill()
    print(f"{'magnitude':>10}: rc=0 rss={s.rss:>7.0f} commit={s.commit:>7.0f} "
          f"vram={s.vram:>7.0f} tps={tps} load={load:.0f}s "
          f"ans={str(content)[:40]!r} wall={time.monotonic()-t0:.0f}s",
          flush=True)


llama("stock", ["-ngl", str(fit_layers)])
minerva()
magnitude()
print("== done ==", flush=True)