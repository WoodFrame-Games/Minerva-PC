"""Stage 6.0/2: intelligent local model catalog with usage history."""
from __future__ import annotations

import statistics
from pathlib import Path

from . import config, model_catalog, store

MODELS_DIR = config.MODELS_DIR


def discover(directory: str | Path | None = None, *, save: bool = True) -> dict:
    root = Path(directory or MODELS_DIR)
    if not root.is_dir():
        return {}
    found = {}
    for path in sorted(root.glob("*.gguf")):
        try:
            desc = model_catalog.describe(path)
        except Exception:
            continue
        found[str(path)] = desc
        if save:
            store.save_model_registry(desc)
    return found


def usage(model: str) -> dict:
    rows = store.query(
        "SELECT action, load_s, rss_mb, tps, quality FROM model_usage "
        "WHERE model=?", (model,)
    )
    loads = [r["load_s"] for r in rows
             if r["action"] == "load" and r["load_s"] is not None]
    last = store.query(
        "SELECT ts FROM model_usage WHERE model=? ORDER BY id DESC LIMIT 1",
        (model,)
    )
    return {
        "total_events": len(rows),
        "loads": len(loads),
        "median_load_s": round(statistics.median(loads), 2) if loads else None,
        "last_used": last[0]["ts"] if last else None,
    }


def list_models(directory: str | Path | None = None) -> list[dict]:
    catalog = discover(directory, save=False)
    out = []
    for path, desc in catalog.items():
        row = dict(desc)
        row["usage"] = usage(path)
        out.append(row)
    return out


def best_profile(model: str, engine: str) -> dict | None:
    from .autotuner import RuntimeAutotuner
    return RuntimeAutotuner.best(model, engine)


def recommended_config(model: str, engine: str, *,
                       ctx: int = 1024) -> dict:
    best = best_profile(model, engine)
    if best and best.get("config", {}).get("model"):
        cfg = dict(best["config"])
        cfg.setdefault("ctx", ctx)
        return cfg
    return {
        "model": model, "ctx": ctx, "kv_dtype": "f16",
        "flash_attn": True, "mmap": False, "threads": 4,
        "threads_batch": 4, "batch": 512, "ubatch": 128, "seed": 42,
    }
