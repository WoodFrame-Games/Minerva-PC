"""Stage 5.0/8: soak, static-vs-adaptive comparison and SQLite reports."""
from __future__ import annotations

import json
import statistics
import time

from . import budget, gguf, hardware, quality, store, thermal
from .autotuner import RuntimeAutotuner
from .unified_controller import UnifiedController


def _med(xs):
    return round(statistics.median(xs), 3) if xs else 0.0


def soak(model: str, *, engine: str = "llama-server", duration_s: int = 600,
         ctx: int = 512) -> dict:
    ctrl = UnifiedController(model, engine=engine, max_restarts=1,
                             max_session_restarts=6)
    prompt = quality.prompts()[0]  # quality-scored prompt
    t0 = time.monotonic()
    rows = []
    statuses = []
    errors = 0
    try:
        while time.monotonic() - t0 < duration_s:
            r = ctrl.generate(prompt, n_predict=12, stream=False)
            statuses.append(ctrl.thermal_tracker.last_classification)
            if not r.get("ok"):
                errors += 1
            if r.get("ok"):
                m = r["metrics"]
                rows.append({
                    "t": round(time.monotonic() - t0, 1),
                    "rss": m.get("actual_mb") or 0.0,
                    "tps": m.get("tps") or 0.0,
                    "quality": m.get("quality"),
                    "threads": ctrl.config.get("threads"),
                    "batch": ctrl.config.get("batch"),
                })
            if len(rows) % 20 == 0 and rows:
                print(f"[soak5] t={rows[-1]['t']}s rss={rows[-1]['rss']} "
                      f"ok={len(rows)} restarts={ctrl.total_restarts}",
                      flush=True)
    finally:
        ctrl.close()
    metrics = {
        "engine": engine, "duration_s": round(time.monotonic() - t0, 1),
        "requests": len(rows), "errors": errors,
        "rss_start_mb": round(rows[0]["rss"], 1) if rows else 0.0,
        "rss_end_mb": round(rows[-1]["rss"], 1) if rows else 0.0,
        "rss_growth_mb": round(
            (rows[-1]["rss"] - rows[0]["rss"]) if len(rows) > 1 else 0.0, 1),
        "rss_max_mb": round(max((r["rss"] for r in rows), default=0), 1),
        "tps_median": _med([r["tps"] for r in rows]),
        "quality_median": _med([r["quality"] for r in rows
                                if r["quality"] is not None]),
        "thermal_statuses": {
            s: statuses.count(s) for s in set(statuses)
        },
        "restarts": ctrl.total_restarts,
    }
    store.save_validation("soak5", engine, model, ctrl.config, metrics)
    print(f"[soak5] DONE {json.dumps(metrics)}", flush=True)
    return metrics


def compare_static_adaptive(model: str, *, engine: str = "llama-server",
                            ctx: int = 1024, prompts: int = 3,
                            repeats: int = 3) -> dict:
    cases = quality.prompts()[:prompts]
    best = RuntimeAutotuner.best(model, engine)
    base = dict(best["config"]) if best and best["config"].get("model") else {
        "model": model, "ctx": ctx, "kv_dtype": "f16", "flash_attn": True,
        "mmap": False, "threads": 4, "threads_batch": 4,
        "batch": 512, "ubatch": 128, "seed": 42,
    }
    base.setdefault("ctx", ctx)
    base["model"] = model
    info = gguf.analyze(model)
    bm = budget.BudgetManager(info, engine=engine)
    for _ in range(4):
        if bm.assess(base)["level"] != "danger":
            break
        base["ctx"] = max(256, int(base.get("ctx", ctx)) // 2)
        base["kv_dtype"] = "q8_0"
        base["batch"] = 128
        base["ubatch"] = 32
    out = {}
    for label, adaptive in (("static", False), ("adaptive", True)):
        ctrl = UnifiedController(
            model, engine=engine, max_restarts=1, max_session_restarts=4,
            adapt_enabled=adaptive, lock_config=not adaptive
        )
        ctrl.config = dict(base)
        rows = []
        used_configs = []
        try:
            for prompt in cases:
                for _ in range(repeats):
                    r = ctrl.generate(prompt, n_predict=16, stream=False)
                    used_configs.append({
                        "ctx": ctrl.config.get("ctx"),
                        "kv": ctrl.config.get("kv_dtype"),
                        "threads": ctrl.config.get("threads"),
                        "batch": ctrl.config.get("batch"),
                    })
                    if r.get("ok"):
                        rows.append(r["metrics"])
        finally:
            ctrl.close()
        metrics = {
            "mode": label, "requests": len(rows),
            "ctx": ctrl.config.get("ctx"),
            "kv": ctrl.config.get("kv_dtype"),
            "threads": ctrl.config.get("threads"),
            "batch": ctrl.config.get("batch"),
            "used_configs": used_configs,
            "config": ctrl.config,
            "rss_mb": _med([r.get("actual_mb") or r.get("peak_rss_mb") or 0
                            for r in rows]),
            "tps": _med([r.get("tps") or 0 for r in rows]),
            "ttft_s": _med([r["ttft_s"] for r in rows
                            if r.get("ttft_s") is not None]),
            "quality": _med([r["quality"] for r in rows
                             if r.get("quality") is not None]),
            "restarts": ctrl.total_restarts,
            "config": ctrl.config,
        }
        out[label] = metrics
        store.save_validation("static_vs_adaptive5", label, model,
                              ctrl.config, metrics)
        print(f"[compare5] {label:<8} RSS={metrics['rss_mb']} "
              f"tps={metrics['tps']} q={metrics['quality']} "
              f"restarts={metrics['restarts']}")
    return out


def report(limit: int = 40) -> None:
    for table in ("hardware_profiles", "thermal_metrics", "runtime_profiles"):
        print(f"--- {table} ---")
        for r in store.query(
                f"SELECT COUNT(*) n FROM {table}")[0:1]:
            print(f"  rows={r['n']}")
    for r in store.query(
            "SELECT label, metrics FROM validation "
            "WHERE section IN ('soak5','static_vs_adaptive5','autotune',"
            "'perf_predictor') ORDER BY id DESC LIMIT ?", (limit,)):
        m = json.loads(r["metrics"])
        keys = ("rss_mb", "rss_growth_mb", "tps", "tps_median", "quality",
                "quality_median", "restarts", "best", "aggregate",
                "thermal_statuses", "duration_s")
        print(f"{r['label']:<22} "
              f"{json.dumps({k: m[k] for k in keys if k in m}, ensure_ascii=False)}")
