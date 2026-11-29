"""Stage 7.0/8: direct vs routing vs cascade on identical query sets."""
from __future__ import annotations

import json
import statistics
import time

from . import orchestrator, quality, store

# Objective: exact numeric answer. Heuristic: keyword presence.
OBJECTIVE = [
    ("What is 12+7? Answer with just the number.", ["19"]),
    ("What is 8*6? Answer with just the number.", ["48"]),
    ("What is 30-11? Answer with just the number.", ["19"]),
    ("What is 9+13? Answer with just the number.", ["22"]),
    ("What is 5*7? Answer with just the number.", ["35"]),
    ("What is 44/4? Answer with just the number.", ["11"]),
]
HEURISTIC = [
    ("What is the capital of France? Answer with one word.", ["paris"]),
    ("What is H2O commonly called?", ["water"]),
    ("Which planet is closest to the Sun?", ["mercury"]),
    ("Summarize in one word: a large frozen water mass.", ["ice"]),
    ("Translate to English: bonjour", ["hello"]),
    ("Explain in one sentence why the sky is blue.", ["scatter", "atmosphere"]),
]
# Unfamiliar cases are excluded from routing profile construction.
UNFAMILIAR = [
    ("What is 17+26? Answer with just the number.", ["43"]),
    ("What is 6*9? Answer with just the number.", ["54"]),
    ("Name the largest ocean on Earth.", ["pacific"]),
]


def _score(answer: str, expected: list[str], kind: str) -> float:
    from .quality import _has_token
    text = (answer or "").lower()
    return float(any(_has_token(text, e) for e in expected))


def compare(*, modes=("direct", "routed", "cascade"),
            include_unfamiliar: bool = True) -> dict:
    cases = [(p, e, "objective", False) for p, e in OBJECTIVE]
    cases += [(p, e, "heuristic", False) for p, e in HEURISTIC]
    if include_unfamiliar:
        cases += [(p, e, "objective" if "number" in p else "heuristic", True)
                  for p, e in UNFAMILIAR]
    results = {}
    for mode in modes:
        orch = orchestrator.Orchestrator(max_retries=1)
        rows = []
        t0 = time.monotonic()
        try:
            for prompt, expected, kind, is_unfamiliar in cases:
                r = orch.run(prompt, mode=mode)
                if is_unfamiliar:
                    # Unfamiliar probes must never train routing profiles.
                    from . import query_analyzer
                    h = query_analyzer.query_hash(prompt)
                    with store.connect() as con:
                        con.execute(
                            "DELETE FROM task_results WHERE query_hash=?", (h,)
                        )
                answer = r.get("content") or r.get("answer") or ""
                score = _score(answer, expected, kind)
                rows.append({
                    "score": score, "score_kind": kind,
                    "latency_s": r.get("latency_s", 0),
                    "rss_mb": (r.get("metrics", {}).get("actual_mb")
                               if r.get("metrics") else None),
                    "attempts": r.get("attempts", len(r.get("stages", [])) or 1),
                    "fallback": float(r.get("fallback_rate", 0) > 0
                                      or r.get("attempts", 1) > 1),
                    "ok": r.get("ok", False),
                })
        finally:
            orch.close()
        objective = [r["score"] for r in rows if r["score_kind"] == "objective"]
        heuristic = [r["score"] for r in rows if r["score_kind"] == "heuristic"]
        summary = {
            "mode": mode, "queries": len(rows),
            "objective_accuracy": round(
                statistics.mean(objective), 3) if objective else None,
            "objective_known": len(objective),
            "heuristic_score": round(
                statistics.mean(heuristic), 3) if heuristic else None,
            "heuristic_known": len(heuristic),
            "latency_s": round(statistics.median(
                [r["latency_s"] for r in rows]), 3),
            "rss_mb": round(statistics.median(
                [r["rss_mb"] for r in rows if r["rss_mb"]]), 1)
            if any(r["rss_mb"] for r in rows) else None,
            "fallback_rate": round(statistics.mean(
                [r["fallback"] for r in rows]), 3),
            "errors": sum(1 for r in rows if not r["ok"]),
        }
        results[mode] = summary
        store.save_validation("routing_compare", mode, "all", {}, summary)
        obj_label = quality.label(summary["objective_accuracy"],
                                  summary["objective_known"],
                                  summary["objective_known"])
        heur_label = quality.label(summary["heuristic_score"],
                                   summary["heuristic_known"],
                                   summary["heuristic_known"])
        print(f"[route7] {mode:<8} obj={obj_label} "
              f"heur={heur_label} "
              f"lat={summary['latency_s']}s RSS={summary['rss_mb']} "
              f"fallback={summary['fallback_rate']} errors={summary['errors']}")
    return results


def report(limit: int = 40) -> None:
    for table in ("query_metrics", "routing_decisions", "task_results",
                  "routing_profiles"):
        print(f"--- {table}: "
              f"{store.query(f'SELECT COUNT(*) n FROM {table}')[0]['n']} rows")
    for r in store.query(
            "SELECT label, metrics FROM validation "
            "WHERE section='routing_compare' ORDER BY id DESC LIMIT ?",
            (limit,)):
        print(r["label"], json.dumps(json.loads(r["metrics"]),
                                     ensure_ascii=False))
