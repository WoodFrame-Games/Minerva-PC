"""Live memory-optimization probes for MINERVA's heavy-MoE path.

For each candidate flag set it spawns llama-cli, samples the child's RSS /
commit / adapter VRAM at 20 ms (the same sampler MINERVA's runner uses),
reads the engine's own KV-cache line, and reports measured peak + t/s.

  python tools/mem_opt_probe.py --model <gguf> --tag A \
      --extra "-ngl 18 -lm mmap -b 512 -ub 128"

No caps, no predictions: numbers only.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minerva import sysinfo  # noqa: E402

BIN = r"C:\Work\llama.cpp\build-vulkan\bin\llama-cli.exe"
PROMPT = "Write a 200-word essay about trains."
TS = re.compile(r"Prompt:\s*([\d.]+)\s*t/s.*?Generation:\s*([\d.]+)\s*t/s", re.S)
KV = re.compile(r"(?:KV self size|llama_kv_cache:\s*.*size)\s*=?\s*([\d.]+)\s*MiB")


class Sampler(threading.Thread):
    def __init__(self, pid: int):
        super().__init__(daemon=True)
        self.pid = pid
        self.stop = threading.Event()
        self.rss = self.commit = self.vram = 0.0
        self.base_vram = sysinfo.gpu_used_mb() or 0.0

    def run(self) -> None:
        while not self.stop.is_set():
            m = sysinfo.process_memory(self.pid)
            if m:
                self.rss = max(self.rss, m["rss_kb"] / 1024)
                self.commit = max(self.commit, m["vpeak_kb"] / 1024)
            u = sysinfo.gpu_used_mb()
            if u:
                self.vram = max(self.vram, u - self.base_vram)
            self.stop.wait(0.05)

    def join(self, timeout=None) -> None:
        self.stop.set()
        super().join(timeout)


def _prompt_file(text: str) -> str:
    """Windows caps a command line at 32k chars; long prompts go via -f."""
    import tempfile
    path = Path(tempfile.gettempdir()) / f"minerva_prompt_{len(text)}.txt"
    path.write_text(text, encoding="utf-8")
    return str(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--extra", default="")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--long", type=int, default=0,
                    help="repeat the context block N times (120 ~= 1460 "
                         "tokens, 900 ~= 11k): touches a wide expert set")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--threads-batch", type=int, default=0,
                    help="default: same as --threads")
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--ubatch", type=int, default=128)
    a = ap.parse_args()

    prompt = a.prompt
    if a.long:
        prompt = ("You are a coding assistant. Here is the repository "
                  "context. " * a.long) + PROMPT

    cmd = [BIN, "-m", a.model] + (
        ["-p", prompt] if len(prompt) < 4000 else ["-f", _prompt_file(prompt)]) + [
        "-n", str(a.n),
           "-c", str(a.ctx), "-t", str(a.threads),
           "-tb", str(a.threads_batch or a.threads),
           "-b", str(a.batch), "-ub", str(a.ubatch),
           "-fa", "on",
           "--no-warmup", "--temp", "0", "-s", "42", "-st"] + a.extra.split()

    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            errors="replace", bufsize=1)
    s = Sampler(proc.pid)
    s.start()
    try:
        out, _ = proc.communicate(timeout=a.timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
    s.join()

    clean = re.sub(r"\x1b\[[0-9;]*m", "", out or "")
    ts = TS.search(clean)
    kv = KV.search(clean)
    print(f"{a.tag:>12}: rc={proc.returncode} rss={s.rss:>7.0f} "
          f"commit={s.commit:>7.0f} vram={s.vram:>6.0f} "
          f"prompt={ts.group(1) if ts else '-':>7} "
          f"gen={ts.group(2) if ts else '-':>6} "
          f"kv={kv.group(1) if kv else '-':>7} wall={time.monotonic()-t0:>5.0f}s "
          f"| {a.extra}", flush=True)
    if proc.returncode != 0:
        tail = [l for l in clean.splitlines() if l.strip()][-3:]
        for line in tail:
            print(f"    | {line[:140]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
