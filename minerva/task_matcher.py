"""Stage 7.0/3: task-to-model effectiveness profiles from measured results.

Keyword probes are stored as `heuristic`; they never replace objective scores.
"""
from __future__ import annotations

import statistics

from . import store


def record(query_hash: str, task_type: str, model: str, engine: str,
           stage: str, *, score: float | None, score_kind: str,
           latency_s: float | None = None, rss_mb: float | None = None,
           tps: float | None = None, answer: str = "") -> int:
    return store.save_task_result(
        query_hash, task_type, model, engine, stage, score, score_kind,
        latency_s, rss_mb, tps, answer,
    )


def profiles(task_type: str | None = None) -> dict:
    rows = store.query("SELECT * FROM task_results")
    grouped: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        # Invalidated (old broken scoring) rows must never penalize a model.
        if r["score_kind"] not in ("objective", "heuristic"):
            continue
        if r["score"] is None:
            continue
        if task_type and r["task_type"] != task_type:
            continue
        grouped.setdefault((r["task_type"], r["model"]), []).append(r)
    out = {}
    for (tt, model), items in grouped.items():
        objective = [r["score"] for r in items
                     if r["score_kind"] == "objective" and r["score"] is not None]
        heuristic = [r["score"] for r in items
                     if r["score_kind"] == "heuristic" and r["score"] is not None]
        latency = [r["latency_s"] for r in items if r["latency_s"] is not None]
        rss = [r["rss_mb"] for r in items if r["rss_mb"] is not None]
        tps = [r["tps"] for r in items if r["tps"] is not None]
        obj = statistics.median(objective) if objective else None
        heur = statistics.median(heuristic) if heuristic else None
        out.setdefault(tt, {})[model] = {
            "objective_score": obj, "heuristic_score": heur,
            "effective_score": obj if obj is not None else heur,
            "score_kind": "objective" if obj is not None else "heuristic",
            "samples": len(items),
            "latency_s": statistics.median(latency) if latency else None,
            "rss_mb": statistics.median(rss) if rss else None,
            "tps": statistics.median(tps) if tps else None,
        }
    return out


def rank(task_type: str, *, prefer_low_ram: bool = False) -> list[dict]:
    data = profiles(task_type).get(task_type, {})
    ranked = []
    for model, p in data.items():
        score = p["effective_score"] or 0.0
        penalty = 0.0
        if p["latency_s"]:
            penalty += min(0.2, p["latency_s"] / 100.0)
        if prefer_low_ram and p["rss_mb"]:
            penalty += min(0.2, p["rss_mb"] / 10000.0)
        ranked.append({
            "model": model, **p,
            "rank_score": round(score - penalty, 4),
        })
    ranked.sort(key=lambda r: r["rank_score"], reverse=True)
    return ranked
