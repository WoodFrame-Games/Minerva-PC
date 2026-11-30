"""Memory-reduction runs on the heavy model: the same 18 t/s class config
under three budgets. Each leg is the tuner in prefer=speed mode with a
different bound; the result line carries peak RSS/commit/VRAM + t/s.
"""
import os
import subprocess
import sys

MODEL = r"C:\Work\gguf\Qwen3.6-35B-A3B-UD-IQ2_M.gguf"
BIN = r"C:\Work\llama.cpp\build-vulkan\bin\llama-cli.exe"
PROMPT = "What is 2+2? Answer just the number."

LEGS = [
    ("baseline (no extra bound)", ["--target", "vram", "--vram-budget-mb", "7000"]),
    ("+ ws-cap 7000 (RSS trim)", ["--target", "vram", "--vram-budget-mb", "7000",
                                   "--ws-cap", "7000"]),
    ("+ commit budget 4500", ["--target", "commit", "--budget-mb", "4500"]),
    ("+ vram budget 4500", ["--target", "vram", "--vram-budget-mb", "4500"]),
    ("+ vram 4500 + ws 7000", ["--target", "vram", "--vram-budget-mb", "4500",
                                "--ws-cap", "7000"]),
]

for name, extra in LEGS:
    cmd = [sys.executable, "-m", "minerva.cli", "pc", "tune", MODEL,
           "--bin", BIN, "--ctx", "8192", "--prefer", "speed",
           "-p", PROMPT, "--n", "32"] + extra
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=3000,
                         env={**os.environ,
                              "PYTHONPATH": "C:/Work/Minerva"}).stdout
    tail = [l for l in out.splitlines() if "[pc] budget" in l]
    print(f"{name:>28}: {tail[-1] if tail else out[-200:]}", flush=True)
print("== done ==", flush=True)