"""Stage 6 (4.0): adaptive engine + configuration selection from real data."""
from __future__ import annotations

import json
import statistics

from . import budget, model_catalog, store


def _history(model: str, engine: str) -> dict:
    rows = store.query(
        "SELECT metrics FROM cross_runs WHERE engine=? AND model=?",
        (engine, model),
    )
    runs = store.query(
        "SELECT gen_tps, quality, ok FROM runs WHERE engine=? AND model=?",
        (engine, model),
    )
    tps, quality, ok, rss = [], [], [], []
    for r in rows:
        m = json.loads(r["metrics"])
        if m.get("tps"):
            tps.append(float(m["tps"]))
        if m.get("quality") is not None:
            quality.append(float(m["quality"]))
        if m.get("rss_mb") or m.get("actual_mb"):
            rss.append(float(m.get("rss_mb") or m["actual_mb"]))
        ok.append(1 if m.get("ok", True) else 0)
    for r in runs:
        if r.get("gen_tps"):
            tps.append(float(r["gen_tps"]))
        if r.get("quality") is not None:
            quality.append(float(r["quality"]))
        ok.append(1 if r.get("ok") else 0)
    return {
        "tps": statistics.median(tps) if tps else 0.0,
        "quality": statistics.median(quality) if quality else None,
        "stability": sum(ok) / len(ok) if ok else 0.5,
        "rss_mb": statistics.median(rss) if rss else None,
        "samples": len(tps),
    }


def select(model: str, *, reserve_mb: int = 256,
           safety: float = 0.9) -> dict:
    desc = model_catalog.describe(model)
    options = []
    for engine in desc["compatible_engines"]:
        bm = budget.BudgetManager(desc, reserve_mb=reserve_mb,
                                  safety=safety, engine=engine)
        base = {
            "model": model, "ctx": min(2048, desc.get("context_length", 2048)),
            "kv_dtype": "f16", "flash_attn": True, "mmap": False,
            "threads": max(2, bm.snapshot["cores"] - 4),
            "threads_batch": max(2, bm.snapshot["cores"] - 4),
            "batch": 512, "ubatch": 128, "seed": 42,
        }
        rec = bm.recommend()
        cfg = rec.get("config") or base
        assessment = bm.assess(cfg)
        hist = _history(model, engine)
        fits = assessment["level"] != "danger"
        quality_ok = hist["quality"] is None or hist["quality"] >= 0.6
        score = (
            (1.0 if fits else 0.0)
            * (0.45 * hist["stability"])
            * (0.35 * min(1.0, hist["tps"] / 30.0))
            * (0.20 * (1.0 - min(1.0, assessment["prediction"]["conservative_mb"]
                                  / max(1.0, assessment["budget_mb"]))))
            * (1.0 if quality_ok else 0.3)
        )
        options.append({
            "engine": engine, "config": cfg, "assessment": assessment,
            "history": hist, "fits": fits, "quality_ok": quality_ok,
            "score": round(score, 4),
        })
    options.sort(key=lambda o: o["score"], reverse=True)
    # Prefer the engine with the smallest predicted RAM among those within
    # 10% of the fastest measured engine (MINERVA's low-RAM principle).
    viable = [o for o in options if o["fits"] and o["quality_ok"]]
    best = {}
    if viable:
        top_tps = max(o["history"]["tps"] for o in viable)
        near = [o for o in viable
                if o["history"]["tps"] >= 0.9 * top_tps]
        best = min(
            near,
            key=lambda o: o["history"]["rss_mb"]
            or o["assessment"]["prediction"]["conservative_mb"],
        )
    result = {
        "model": model, "architecture": desc.get("architecture"),
        "quant": desc.get("quant"), "budget": options[0]["assessment"]["budget_mb"]
        if options else None,
        "best": best, "options": options,
    }
    store.save_validation("engine_select", (best.get("engine") or "none"),
                          model, best.get("config", {}), result)
    return result
