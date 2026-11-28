"""Stage 7.0/2: intelligent model routing from measured data."""
from __future__ import annotations

from pathlib import Path

from . import (memory_scheduler, model_catalog, model_registry, query_analyzer,
               store, task_matcher)

# Capability is derived from GGUF metadata, never from filename strings.
class ModelRouter:
    def __init__(self, *, strategy: str = "balanced"):
        self.catalog = model_registry.discover(save=False)
        self.scheduler = memory_scheduler.MemoryScheduler()
        self.strategy = strategy

    @staticmethod
    def _capability(desc: dict) -> float:
        """Log-scaled, quantization-aware capability from GGUF metadata."""
        import math
        params = max(0.0, float(desc.get("params_b") or 0.0))
        base = min(1.0, 0.20 + 0.25 * math.log2(params + 1.0))
        quant = str(desc.get("quant", "")).upper()
        q_factor = {
            "Q2_K": 0.80, "Q3_K": 0.88, "Q4_K": 0.95,
            "Q5_K": 0.98, "Q6_K": 1.00, "Q8_0": 1.00, "F16": 1.00,
            "F32": 1.00,
        }
        factor = next((v for k, v in q_factor.items() if quant.startswith(k)),
                      0.92)
        return round(min(1.0, base * factor), 4)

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
