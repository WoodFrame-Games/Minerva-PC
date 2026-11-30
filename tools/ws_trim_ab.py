"""Does MINERVA's working-set cap cost speed on an mmap'd MoE?

Runs the same llama-cli config through minerva.runner three ways:
no cap, a tight cap (trims every 20 ms), and a loose cap. Reports measured
peak RSS / commit / t/s and the number of trim calls made.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minerva import runner  # noqa: E402

BIN = r"C:\Work\llama.cpp\build-vulkan\bin\llama-cli.exe"
MODEL = sys.argv[1] if len(sys.argv) > 1 else \
    r"C:\Work\gguf\Qwen3.6-35B-A3B-UD-IQ2_M.gguf"
PROMPT = "Write a 200-word essay about trains."


def cfg(ctx: int, kv: str, ngl: int, ncmoe: int) -> dict:
    return {
        "engine": "MINERVA", "model": MODEL, "quant": "IQ2_M",
        "model_path": MODEL, "kv_dtype": kv, "ctx": ctx,
        "threads": 8, "threads_batch": 8, "batch": 512, "ubatch": 128,
        "flash_attn": True, "mmap": True, "n_gpu_layers": ngl,
        "cpu_moe": ncmoe, "seed": 42,
    }


for label, ws in (("no-cap", None), ("cap-6000", 6000), ("cap-4500", 4500)):
    r = runner.run(cfg(8192, "f16", 99, 30), PROMPT, bin_path=BIN,
                   n_predict=48, timeout=1800, working_set_mb=ws,
                   label=label)
    print(f"{label:>9}: ok={r['ok']} rss={r['peak_rss_mb']} "
          f"commit={r['peak_vsize_mb']} trims={r['trims']} "
          f"gen={r['gen_tps']} wall={r['elapsed_s']}", flush=True)
    if not r["ok"]:
        print("    |", (r.get("stderr_tail") or "").replace("\n", " ")[-160:],
              flush=True)
