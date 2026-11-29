"""Windows A/R/bench: baseline llama-cli vs MINERVA policy, measured live.

Usage:
  python tools/win_bench.py --model C:\\models\\Qwen2.5-1.5B-Instruct-Q4_K_M.gguf ^
      --bin C:\\llama.cpp\\build\\bin\\llama-cli.exe --threads 14 --repeats 3

Three configurations, interleaved per repeat to cancel thermal drift:
  baseline     stock flags: model ctx (32k), f16 KV, mmap, FA off
  baseline_2k  identical except ctx 2048  -> isolates the KV-cache effect
  minerva      ctx 2048, -lm none, FA on  -> the full policy

RAM is measured, not predicted: WorkingSet/PeakWorkingSet/commit sampled at
20 ms from the live process (sysinfo.process_memory). Output: table + CSV.
"""
from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

MINERVA_HOME = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MINERVA_HOME))

from minerva import gguf, planner, probe as device, quality, runner  # noqa: E402

DEFAULT_PROMPTS = [
    "What is 17 + 26? Answer with just the number.",
    "What is 9 * 8? Answer with just the number.",
    "What is 100 - 37? Answer with just the number.",
    "What is the capital of France? Answer with just the name.",
    "Why is the sky blue? Answer in one sentence.",
    "What is 15 % of 200? Answer with just the number.",
]


def strict_grade(prompt: str, answer: str) -> int | None:
    """quality.score_pair returns 1.0/0.0 for strict prompts, None if unknown."""
    score = quality.score_pair(prompt, answer)
    if score is None:
        return None
    return int(score)


def build_configs(info: dict, threads: int, ctx: int,
                  mem: dict, cpu: dict) -> dict[str, dict]:
    base = planner.baseline_config(info, threads=threads)
    base["ctx"] = info.get("context_length", 4096)
    base["mmap"] = True

    base_2k = dict(base)
    base_2k["ctx"] = min(ctx, info.get("context_length", ctx))
    base_2k["estimated_rss_mb"] = planner.estimate_rss_mb(
        info, base_2k["ctx"], "f16", planner.COMPUTE_OVERHEAD_MB)

    mine = planner.make_plan(
        info, mem, cpu, ctx_request=ctx, kv_dtype="auto",
        threads=threads, flash_attn=True, mmap=False,
    )
    return {
        "baseline": base,
        "baseline_2k": base_2k,
        "minerva": mine,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bin", default=str(MINERVA_HOME.parent / "llama.cpp" /
                                         "build" / "bin" / "llama-cli.exe"))
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--n-predict", type=int, default=64)
    ap.add_argument("--cooldown", type=float, default=5.0)
    ap.add_argument("--out", default=str(MINERVA_HOME / "bench_windows.csv"))
    ap.add_argument("--prompt", action="append", default=None,
                    help="extra prompts; defaults to the built-in six")
    args = ap.parse_args()

    bin_path = args.bin
    if not os.path.isfile(bin_path):
        print(f"FATAL: llama-cli not found at {bin_path}")
        return 2

    prompts = args.prompt or DEFAULT_PROMPTS

    info = gguf.analyze(args.model)
    print(f"model      : {args.model}")
    print(f"binary     : {bin_path}")
    print(f"gguf       : {info['quant']} {info['params_b']}B "
          f"ctx={info['context_length']} kv_f16/B/token="
          f"{info['kv_per_token_bytes_f16']} size={info['size_mb']}MB")
    print(f"threads    : {args.threads}  repeats: {args.repeats}  "
          f"ctx: {args.ctx}  n_predict: {args.n_predict}")

    mem = device.memory_snapshot()
    cpu = device.cpu_info()
    print(f"device     : cores={cpu['cores']} avail={mem['available_mb']}MB "
          f"budget={mem['ram_budget_mb']}MB")

    configs = build_configs(info, args.threads, args.ctx, mem, cpu)
    for name, cfg in configs.items():
        print(f"plan[{name:10s}] ctx={cfg['ctx']:>6} kv={cfg.get('kv_dtype', 'f16'):>4} "
              f"fa={'on' if cfg.get('flash_attn') else 'off'} "
              f"lm={'none' if not cfg.get('mmap', True) else 'mmap'} "
              f"est_rss={cfg.get('estimated_rss_mb')}MB")

    rows: list[dict] = []
    order = ["baseline", "baseline_2k", "minerva"]

    for rep in range(args.repeats):
        for name in order:
            cfg = configs[name]
            for pi, prompt in enumerate(prompts):
                r = runner.run(cfg, prompt, bin_path=bin_path,
                               n_predict=args.n_predict,
                               label=f"{name}")
                r.update({
                    "repeat": rep, "prompt_idx": pi, "plan": name,
                    "threads": args.threads,
                    "grade": strict_grade(prompt, r.get("answer", "")),
                    "timestamp": datetime.now(timezone.utc).isoformat(
                        timespec="seconds"),
                })
                rows.append(r)
                print(f"[{rep}] {name:10s} p{pi} rc={r['returncode']} "
                      f"ok={r['ok']} peak_rss={r['peak_rss_mb']:>7}MB "
                      f"peak_hwm={r['peak_hwm_mb']:>7}MB commit={r['peak_vsize_mb']:>7}MB "
                      f"gen_t/s={r['gen_tps']} grade={r['grade']} "
                      f"avail_min={r['min_available_mb']}")
                time.sleep(args.cooldown)

    # ---- aggregate -------------------------------------------------------
    print("\n================ SUMMARY (median over repeats) ================")
    header = f"{'config':>12} {'peak_rss':>10} {'peak_hwm':>10} {'commit':>9} " \
             f"{'gen_t/s':>8} {'ok':>6} {'graded':>7} {'delta':>8}"
    print(header)
    print("-" * len(header))
    agg: dict[str, dict] = {}
    for name in order:
        sub = [r for r in rows if r["plan"] == name]
        if not sub:
            continue
        peaks = [r["peak_rss_mb"] for r in sub]
        hwms = [r["peak_hwm_mb"] for r in sub]
        commits = [r["peak_vsize_mb"] for r in sub]
        tps = [r["gen_tps"] for r in sub if r["gen_tps"]]
        grades = [r["grade"] for r in sub if r["grade"] is not None]
        passed = sum(1 for r in sub if r["ok"])
        agg[name] = {
            "peak_rss_med": round(statistics.median(peaks), 1),
            "peak_hwm_med": round(statistics.median(hwms), 1),
            "commit_med": round(statistics.median(commits), 1),
            "tps_med": round(statistics.median(tps), 2) if tps else None,
            "ok": passed, "n": len(sub),
            "graded": f"{sum(grades)}/{len(grades)}" if grades else "-",
        }

    ref = agg.get("baseline", {}).get("peak_rss_med")
    for name in order:
        if name not in agg:
            continue
        a = agg[name]
        delta = ""
        if ref and a["peak_rss_med"]:
            d = a["peak_rss_med"] - ref
            pct = d / ref * 100
            delta = f"{d:+.0f}MB ({pct:+.1f}%)"
        print(f"{name:>12} {a['peak_rss_med']:>9}MB {a['peak_hwm_med']:>9}MB "
              f"{a['commit_med']:>8}MB {str(a['tps_med']):>8} "
              f"{a['ok']:>3}/{a['n']:<2} {a['graded']:>7} {delta:>8}")

    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        cols = ["plan", "repeat", "prompt_idx", "prompt", "ok", "returncode",
                "peak_rss_mb", "peak_hwm_mb", "peak_vsize_mb",
                "min_available_mb", "prompt_tps", "gen_tps", "grade",
                "elapsed_s", "answer", "timestamp"]
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"\ncsv: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())