"""Competitor shootout on Qwen2.5-1.5B-Instruct-Q4_K_M: five runtimes,
one prompt, live RSS/VRAM sampling + engine-reported t/s.

  llama.cpp   stock vulkan llama-cli, -ngl 999
  minerva     pc tune, prefer speed
  ollama      qwen2.5:1.5b, /api/generate
  llamafile   --gpu nvidia
  koboldcpp   --usecuda --gpulayers 999 (server on 5001)
"""
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minerva import gguf, sysinfo  # noqa: E402

MODEL = r"C:\Work\gguf\Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"
BIN = r"C:\Work\llama.cpp\build-vulkan\bin\llama-cli.exe"
PROMPT = "What is 2+2? Answer just the number."


class Sampler(threading.Thread):
    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid = pid
        self.stop = threading.Event()
        self.rss = self.vram = 0.0

    def run(self):
        while not self.stop.is_set():
            m = sysinfo.process_memory(self.pid) if self.pid else None
            if m:
                self.rss = max(self.rss, m["rss_kb"] / 1024)
            used = sysinfo.gpu_used_mb()
            if used:
                self.vram = max(self.vram, used)
            self.stop.wait(0.05)

    def join(self, timeout=None):
        self.stop.set()
        super().join(timeout)


def row(tag, rc, s, tps, wall, note=""):
    print(f"{tag:>10}: rc={rc} rss={s.rss:>7.0f} vram={s.vram:>7.0f} "
          f"tps={tps} wall={wall:>5.0f}s {note}", flush=True)


def llama(tag, extra):
    cmd = [BIN, "-m", MODEL, "-p", PROMPT, "-n", "32", "-c", "2048"] + extra
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            errors="replace", bufsize=1)
    s = Sampler(proc.pid)
    s.start()
    out, _ = proc.communicate(timeout=1200)
    s.join()
    m = re.search(r"Generation:\s*([\d.]+)\s*t/s", out or "")
    row(tag, proc.returncode, s, m.group(1) if m else "-",
        time.monotonic() - t0)


def ollama():
    t0 = time.monotonic()
    body = json.dumps({"model": "qwen2.5:1.5b", "prompt": PROMPT,
                       "stream": False,
                       "options": {"num_predict": 32,
                                   "temperature": 0}}).encode()
    req = urllib.request.Request("http://127.0.0.1:11434/api/generate",
                                 data=body,
                                 headers={"Content-Type": "application/json"})
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-Process ollama -ErrorAction SilentlyContinue | "
         "Select-Object -First 1).Id"], capture_output=True,
        text=True).stdout.strip()
    s = Sampler(int(out)) if out.isdigit() else Sampler(0)
    s.start()
    obj = json.loads(urllib.request.urlopen(req, timeout=1200).read())
    eval_ms = obj.get("eval_duration", 0) / 1e6
    tps = round((obj.get("eval_count") or 0) / max(0.001, eval_ms / 1000), 1)
    s.join()
    row("ollama", 0, s, tps, time.monotonic() - t0,
        note=f"ans={obj.get('response', '')[:20]!r}")


def llamafile():
    t0 = time.monotonic()
    cmd = [r"C:\Work\competitors\llamafile.exe", "--model", MODEL,
           "--gpu", "nvidia", "-c", "2048", "-p", PROMPT, "-n", "32",
           "-t", "16"]
    print(f"[run] llamafile: --gpu nvidia -c 2048", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            errors="replace", bufsize=1)
    s = Sampler(proc.pid)
    s.start()
    out, _ = proc.communicate(timeout=1200)
    s.join()
    m = re.search(r"Generation:\s*([\d.]+)", out or "") or \
        re.search(r"eval time.*?([\d.]+) runs/sec", out or "")
    err = "" if proc.returncode == 0 else (out or "")[-150:].replace("\n", " ")
    row("llamafile", proc.returncode, s, m.group(1) if m else "-",
        time.monotonic() - t0, note=err)


def kobold():
    t0 = time.monotonic()
    cmd = [r"C:\Work\competitors\koboldcpp.exe", "--usecuda", "--gpulayers",
           "999", "--model", MODEL, "--quiet", "--skiplauncher",
           "--port", "5001", "--host", "127.0.0.1"]
    print("[run] koboldcpp: --usecuda --gpulayers 999 (server 5001)",
          flush=True)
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
    while time.monotonic() - t0 < 600:
        try:
            urllib.request.urlopen("http://127.0.0.1:5001/health",
                                   timeout=2).close()
            ready = True
            break
        except Exception:
            if proc.poll() is not None:
                break
            time.sleep(1.0)
    tps = "-"
    note = ""
    if ready:
        try:
            body = json.dumps({"prompt": PROMPT, "max_context_length": 512,
                               "max_length": 32, "temperature": 0,
                               "rep_pen": 1.0}).encode()
            req = urllib.request.Request(
                "http://127.0.0.1:5001/api/v1/generate?genkey=",
                data=body, headers={"Content-Type": "application/json"})
            obj = json.loads(urllib.request.urlopen(req, timeout=900).read())
            tps = str(obj.get("results", [{}])[0])[:80]
            note = "server+api ok"
        except Exception as exc:
            note = f"api blocked: {str(exc)[:80]}"
    else:
        note = f"server not ready rc={proc.returncode}"
    row("koboldcpp", proc.returncode, s, tps, time.monotonic() - t0, note=note)
    try:
        proc.terminate()
        proc.wait(timeout=20)
    except Exception:
        proc.kill()
    s.join()


llama("stock", ["-ngl", "999"])
t0 = time.monotonic()
out = subprocess.run(
    [sys.executable, "-m", "minerva.cli", "pc", "tune", MODEL, "--bin", BIN,
     "--prefer", "speed", "-p", PROMPT, "--n", "32"],
    capture_output=True, text=True, timeout=2400,
    env={**os.environ, "PYTHONPATH": "C:/Work/Minerva"}).stdout
tail = [l for l in out.splitlines() if "[pc] budget" in l]
print(f"{'minerva':>10}: {tail[-1] if tail else out[-200:]}", flush=True)
ollama()
llamafile()
kobold()
print("== done ==", flush=True)