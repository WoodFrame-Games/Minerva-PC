"""Stage 7.0/2: intelligent model routing from measured data."""
from __future__ import annotations

from pathlib import Path

from . import (memory_scheduler, model_catalog, model_registry, query_analyzer,
               store, task_matcher)

# Rough capability tier; real measurements override this when available.
CAPABILITY = {
    "TinyStories-3m": 0.05, "SmolLM2-135M": 0.2, "Qwen3-0.6B": 0.45,
    "Qwen2.5-0.5B": 0.45, "Llama-3.2-1B": 0.6, "gemma-3-1b": 0.65,
    "Qwen2.5-1.5B": 0.85, "Qwen3-1.7B": 0.9,
}


class ModelRouter:
    def __init__(self, *, strategy: str = "balanced"):
        self.catalog = model_registry.discover(save=False)
        self.scheduler = memory_scheduler.MemoryScheduler()
        self.strategy = strategy

    @staticmethod
    def _capability(desc: dict) -> float:
        name = Path(desc["path"]).name
        for key, value in CAPABILITY.items():
            if key.lower() in name.lower():
                return value
        params = desc.get("params_b") or 0.0
        return min(1.0, params / 2.0)

    def candidates(self, analysis: dict, *, engine: str = "llama-server",
                   exclude: list[str] | None = None) -> list[dict]:
        exclude = exclude or []
        task_type = analysis["task_type"]
        ranked = {r["model"]: r for r in task_matcher.rank(
            task_type,
            prefer_low_ram=analysis["requirements"]["prefer_low_ram"],
        )}
        out = []
        for path, desc in self.catalog.items():
            if path in exclude or not Path(path).is_file():
                continue
            if engine not in desc.get("compatible_engines", []):
                continue
            cfg = model_registry.recommended_config(path, engine, ctx=1024)
            check = self.scheduler.can_load(desc, cfg, engine, [])
            measured = ranked.get(path)
            proxy = min(1.0, self._capability(desc) * 0.8 + 0.2)
            quality = measured["effective_score"] if measured else None
            quality_source = (measured["score_kind"] if measured
                              else "capability_proxy")
            if quality is None:
                quality = proxy
            elif measured["samples"] < 3 or quality <= 0.01:
                # A few failed keyword probes are not proof of incapability.
                quality = 0.5 * proxy + 0.5 * quality
                quality_source = "blended_proxy"
            score = (
                quality * 0.55
                + (measured["rank_score"] if measured else quality) * 0.2
                - min(1.0, check["needed_mb"] / 4000.0) * 0.2
                + (0.05 if check["allowed"] else -0.3)
            )
            out.append({
                "model": path, "engine": engine, "config": cfg,
                "score": round(score, 4), "quality_estimate": round(quality, 3),
                "quality_source": quality_source,
                "memory": check, "measured": measured,
                "capability": self._capability(desc),
            })
        out.sort(key=lambda r: r["score"], reverse=True)
        return out

    def route(self, prompt: str, *, engine: str = "llama-server",
              analysis: dict | None = None) -> dict:
        analysis = analysis or query_analyzer.analyze(prompt)
        candidates = self.candidates(analysis, engine=engine)
        viable = [c for c in candidates if c["memory"]["allowed"]]
        chosen = (viable or candidates)[0] if candidates else None
        if chosen is None:
            raise RuntimeError("no compatible model available")
        store.save_routing(
            analysis["query_hash"], chosen["model"], engine, chosen["score"],
            {"task_type": analysis["task_type"],
             "complexity": analysis["complexity"],
             "quality_source": chosen["quality_source"],
             "strategy": self.strategy},
            [c["model"] for c in candidates[1:5]],
            fallback_used=not viable,
        )
        return {
            "analysis": analysis, "selected": chosen,
            "alternatives": [c["model"] for c in candidates[1:5]],
            "fallback_used": not viable,
        }
