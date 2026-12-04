"""MTP A/B: does the multi-token head buy decode speed here?

The MTP sidecar is a 1-layer drafter trained with the model; llama.cpp
runs it with --spec-type draft-mtp. Same prompt, same seed, both arms
fresh processes, engine-reported t/s:

  python tools/qwen4_mtp.py --model <gguf> --mtp <mtp.gguf> --n 128
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

BIN = r"C:\Work\llama.cpp\build-vulkan\bin\llama-cli.exe"
PROMPT = "Write a detailed 300-word essay about the history of railways."


def run(tag: str, model: str, mtp: str | None, n: int, threads: int,
        tb: int) -> None:
    cmd = [BIN, "-m", model, "-p", PROMPT, "-n", str(n), "-c", "4096",
           "-t", str(threads), "-tb", str(tb), "-fa", "on", "--no-warmup",
           "--temp", "0", "-s", "42", "-st", "-ngl", "99", "-ncmoe", "40",
           "-lzm", "auto", "-ctk", "q8_0", "-ctv", "q8_0",
           "-b", "4096", "-ub", "2048"]
    if mtp:
        cmd += ["-md", mtp, "--spec-type", "draft-mtp",
                "--spec-draft-n-max", "3"]
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            errors="replace", bufsize=1)
    out, _ = proc.communicate(timeout=3600)
    clean = re.sub(r"\x1b\[[0-9;]*m", "", out or "")
    m = re.search(r"Prompt:\s*([\d.]+)\s*t/s.*?Generation:\s*([\d.]+)\s*t/s",
                  clean, re.S)
    wall = time.monotonic() - t0
    draft = ""
    md = re.search(r"(draft\S*|spec)\S*:\s*(\d+)\s*tokens?", clean, re.I)
    if md:
        draft = md.group(0)[:40]
    print(f"{tag}: rc={proc.returncode} prefill={m.group(1) if m else '-'} "
          f"decode={m.group(2) if m else '-'} t/s wall={wall:.0f}s {draft}",
          flush=True)
    if proc.returncode:
        for line in [l for l in clean.splitlines() if l.strip()][-3:]:
            print(f"    | {line.strip()[:150]}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mtp", required=True)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tb", type=int, default=16)
    a = ap.parse_args()
    run("no-mtp", a.model, None, a.n, a.threads, a.tb)
    run("mtp-3", a.model, a.mtp, a.n, a.threads, a.tb)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
