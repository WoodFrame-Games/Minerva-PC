"""Stage 3: one-parameter-at-a-time comparison, raw CSV in evidence/.

Usage: python3 tools/evidence_single_param.py [model.gguf]
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minerva import gguf, server_runner  # noqa: E402

MODEL = (sys.argv[1] if len(sys.argv) > 1
         else str(Path.home() / "models" / "SmolLM2-135M-Instruct-Q4_K_M.gguf"))
PROMPT = "What is 2+2? Answer with just the number."
REPEATS = 5
BASE = {
    "model": MODEL, "ctx": 1024, "kv_dtype": "f16", "flash_attn": True,
    "mmap": True, "threads": 4, "threads_batch": 4,
    "batch": 512, "ubatch": 128, "seed": 42,
}
VARIANTS = {
    "stock_mmap": {},
    "no_mmap_only": {"mmap": False},
}


def main() -> None:
    info = gguf.analyze(MODEL)
    out = ROOT / "evidence" / "single_param.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["variant", "changed", "repeat", "model", "quant", "ctx",
              "rss_mb", "hwm_mb", "vpeak_mb", "ttft_s", "prefill_ms",
              "decode_ms", "tps", "load_s", "quality"]
    with open(out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for name, override in VARIANTS.items():
            cfg = {**BASE, **override}
            for rep in range(REPEATS):
                srv = server_runner.Server(cfg)
                srv.start()
                try:
                    r = srv.chat(PROMPT, 16, stream=True)
                    m = srv.metrics()
                    n = r.get("predicted_n") or 0
                    writer.writerow({
                        "variant": name,
                        "changed": ",".join(override) or "none",
                        "repeat": rep,
                        "model": Path(MODEL).name,
                        "quant": info["quant"], "ctx": cfg["ctx"],
                        "rss_mb": m["rss_mb"], "hwm_mb": m["hwm_mb"],
                        "vpeak_mb": m["vpeak_mb"], "ttft_s": r["ttft_s"],
                        "prefill_ms": r["prompt_ms"],
                        "decode_ms": r["predicted_ms"],
                        "tps": round(n / max(0.001, (r["predicted_ms"] or 1) / 1000), 2),
                        "load_s": srv.load_s,
                        "quality": int("4" in (r["content"] or "").lower()),
                    })
                    print(f"[evidence] {name} rep={rep} rss={m['rss_mb']} "
                          f"tps={r.get('predicted_n')}")
                finally:
                    srv.stop()
    print(f"CSV: {out}")


if __name__ == "__main__":
    main()
