"""Context ladder: what a bigger context really costs, measured.

Stage 1 (alloc): the KV cache is allocated for the full -c at load time,
so a tiny prompt isolates the price of the context itself: VRAM (device
KV), commit and host RSS (host KV), and whether the engine loads at all.
The first sweep showed the conflict this script has to respect: the
prefill batch also lives in VRAM, so -ub 2048 and a 256k context do not
fit together on an 8 GB card even though each fits alone.

  python tools/ctx_ladder.py --model <gguf> --stage alloc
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
TS = re.compile(r"Prompt:\s*([\d.]+)\s*t/s.*?Generation:\s*([\d.]+)\s*t/s", re.S)
KVLINE = re.compile(r"llama_kv_cache: size =\s*([\d.]+) MiB")
STATE = re.compile(r"llama_memory_recurrent: size =\s*([\d.]+) MiB")


class Sampler(threading.Thread):
    def __init__(self, pid: int):
        super().__init__(daemon=True)
        self.pid = pid
        self.stop = threading.Event()
        self.rss = self.commit = self.vram = 0.0
        self.base = sysinfo.gpu_used_mb() or 0.0

    def run(self) -> None:
        while not self.stop.is_set():
            m = sysinfo.process_memory(self.pid)
            if m:
                self.rss = max(self.rss, m["rss_kb"] / 1024)
                self.commit = max(self.commit, m["vpeak_kb"] / 1024)
            u = sysinfo.gpu_used_mb()
            if u:
                self.vram = max(self.vram, u - self.base)
            self.stop.wait(0.05)

    def join(self, timeout=None) -> None:
        self.stop.set()
        super().join(timeout)


def run_case(model: str, tag: str, extra: list[str], *, ctx: int,
             batch: int, ubatch: int, prompt_file: str | None,
             n: int, timeout: int = 2400) -> dict:
    cmd = [BIN, "-m", model]
    cmd += ["-f", prompt_file] if prompt_file else ["-p", "hi"]
    cmd += ["-n", str(n), "-c", str(ctx), "-t", "8", "-tb", "16",
            "-b", str(batch), "-ub", str(ubatch), "-fa", "on", "--no-warmup",
            "--temp", "0", "-s", "42", "-st"] + extra
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            errors="replace", bufsize=1)
    s = Sampler(proc.pid)
    s.start()
    try:
        out, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
    s.join()
    clean = re.sub(r"\x1b\[[0-9;]*m", "", out or "")
    ts = TS.search(clean)
    kv = KVLINE.search(clean)
    st = STATE.search(clean)
    print(f"{tag:>24}: rc={proc.returncode} rss={s.rss:>7.0f} "
          f"commit={s.commit:>7.0f} vram={s.vram:>6.0f} "
          f"kv={kv.group(1) if kv else '-':>7} "
          f"state={st.group(1) if st else '-':>6} "
          f"gen={ts.group(2) if ts else '-':>6} "
          f"wall={time.monotonic() - t0:>5.0f}s | {' '.join(extra)} "
          f"b{batch}/ub{ubatch}", flush=True)
    if proc.returncode:
        for line in [l for l in clean.splitlines()
                     if re.search(r"error|fail|exceed|memory", l, re.I)][:3]:
            print(f"    | {line.strip()[:160]}", flush=True)
    return {"tag": tag, "rc": proc.returncode, "rss": s.rss,
            "commit": s.commit, "vram": s.vram,
            "kv_mb": float(kv.group(1)) if kv else None,
            "gen": float(ts.group(2)) if ts else None}


M = ["-ngl", "99", "-lm", "mmap"]
Q8 = ["-ctk", "q8_0", "-ctv", "q8_0"]
Q4 = ["-ctk", "q4_0", "-ctv", "q4_0"]

# (tag, ctx, extra, batch, ubatch)
ALLOC = [
    ("64k-f16-dev", 65536, M + ["-ncmoe", "30"], 4096, 2048),
    ("128k-f16-dev", 131072, M + ["-ncmoe", "30"], 4096, 2048),
    ("256k-f16-dev-b512", 262144, M + ["-ncmoe", "30"], 512, 256),
    ("256k-q8-dev", 262144, M + ["-ncmoe", "30"] + Q8, 4096, 2048),
    ("512k-q8-dev", 524288, M + ["-ncmoe", "30"] + Q8, 1024, 512),
    ("512k-q8-dev-cmoe", 524288, M + ["-cmoe"] + Q8, 1024, 512),
    ("1M-q4-dev", 1048576, M + ["-ncmoe", "30"] + Q4, 1024, 512),
    ("1M-q8-dev-cmoe", 1048576, M + ["-cmoe"] + Q8, 1024, 512),
    ("1M-f16-host", 1048576, M + ["-ncmoe", "30"] + ["-nkvo"], 1024, 512),
    ("1M-q8-host", 1048576, M + ["-ncmoe", "30"] + Q8 + ["-nkvo"], 1024, 512),
    ("1M-q4-host-small", 1048576, M + ["-ncmoe", "30"] + Q4 + ["-nkvo"], 256, 128),
    ("1M-q8-host-small", 1048576, M + ["-ncmoe", "30"] + Q8 + ["-nkvo"], 256, 128),
    ("1M-q4-dev-cmoe-small", 1048576, M + ["-cmoe"] + Q4, 256, 128),
    ("1M-q4-dev-cmoe-b4k", 1048576, M + ["-cmoe"] + Q4, 4096, 128),
    ("1M-q8-dev-cmoe-small", 1048576, M + ["-cmoe"] + Q8, 256, 128),
    ("768k-q8-dev-cmoe", 786432, M + ["-cmoe"] + Q8, 512, 256),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--stage", choices=["alloc", "fill"], default="alloc")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--only", default="", help="substring filter over tags")
    ap.add_argument("--fill", type=int, default=0,
                    help="fill the cache with this many real tokens")
    a = ap.parse_args()
    if a.stage == "fill":
        block = ("You are an AI agent working through a repository, "
                 "reading files and running tools. ")
        reps = max(1, a.fill // (len(block) // 4))
        path = Path(__file__).resolve().parent / f"_fill_{a.fill}.txt"
        path.write_text(block * reps, encoding="utf-8")
        for tag, ctx, extra, batch, ubatch in ALLOC:
            if a.only and a.only not in tag:
                continue
            run_case(a.model, tag, extra, ctx=ctx, batch=batch, ubatch=ubatch,
                     prompt_file=str(path), n=a.n)
        return 0
    for tag, ctx, extra, batch, ubatch in ALLOC:
        if a.only and a.only not in tag:
            continue
        run_case(a.model, tag, extra, ctx=ctx, batch=batch, ubatch=ubatch,
                 prompt_file=None, n=a.n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
