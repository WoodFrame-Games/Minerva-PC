"""Stage 7.0/5: bounded cascade inference with cost/benefit control."""
from __future__ import annotations

import time

from . import quality, query_analyzer, store, task_matcher


class Cascade:
    def __init__(self, manager, *, quality_router=None, max_stages: int = 2):
        self.manager = manager
        self.qrouter = quality_router
        self.max_stages = max_stages

    @staticmethod
    def _score(prompt: str, answer: str) -> tuple[float, str]:
        # Only a boundary-aware keyword probe is available locally.
        score = quality.score_pair(prompt, answer)
        return score, ("heuristic" if score is not None else "unknown")

    def run(self, prompt: str, *, engine: str = "llama-server",
            analysis: dict | None = None) -> dict:
        analysis = analysis or query_analyzer.analyze(prompt)
        if self.qrouter is None:
            from .quality_router import QualityRouter
            self.qrouter = QualityRouter()
        threshold = self.qrouter.threshold(analysis)
        used: list[str] = []
        stages = []
        current_prompt = prompt
        final = None
        for stage in range(self.max_stages):
            if stage == 0 or self.qrouter:
                cand = self.qrouter.escalation(
                    prompt, engine=engine, analysis=analysis,
                    exclude=used, attempt=(0 if stage == 0 else stage - 1),
                ) if self.qrouter else None
                if cand is None:
                    from .router import ModelRouter
                    cand = ModelRouter().route(prompt, engine=engine,
                                               analysis=analysis)["selected"]
                model = cand["model"]
            used.append(model)
            t0 = time.monotonic()
            try:
                result = self.manager.generate(model, current_prompt,
                                               n_predict=32, engine=engine)
            except Exception as exc:
                alt = self.qrouter.escalation(
                    prompt, engine=engine, analysis=analysis,
                    exclude=used, attempt=stage,
                )
                if not alt:
                    stages.append({"stage": stage, "model": model,
                                   "error": str(exc)})
                    break
                model = alt["model"]
                used.append(model)
                try:
                    result = self.manager.generate(model, current_prompt,
                                                   n_predict=32, engine=engine)
                except Exception as exc2:
                    stages.append({"stage": stage, "model": model,
                                   "error": str(exc2)})
                    break
            latency = round(time.monotonic() - t0, 2)
            answer = result.get("content") or result.get("answer") or ""
            score, kind = self._score(prompt, answer)
            m = result.get("metrics", {})
            task_matcher.record(
                analysis["query_hash"], analysis["task_type"], model, engine,
                f"cascade:{stage}", score=score, score_kind=kind,
                latency_s=latency, rss_mb=m.get("actual_mb"),
                tps=m.get("tps"), answer=answer,
            )
            stages.append({
                "stage": stage, "model": model, "score": score,
                "score_kind": kind, "latency_s": latency,
                "rss_mb": m.get("actual_mb"), "answer": answer[:400],
            })
            final = result
            if self.qrouter.acceptable(score, kind, analysis):
                break
            if stage + 1 >= self.max_stages:
                break
            # Cost/benefit: do not escalate when the memory/switch cost is
            # larger than the expected quality gain.
            next_cand = self.qrouter.escalation(
                prompt, engine=engine, analysis=analysis,
                exclude=used, attempt=stage,
            )
            if not next_cand:
                break
            gain = max(0.0, threshold - score) * (
                next_cand["capability"] - cand["capability"]
            )
            switch_cost = (0.02 * next_cand["memory"]["needed_mb"] / 1000.0
                           + 0.3)
            if gain <= switch_cost:
                stages.append({"stage": stage + 1, "model": None,
                               "reason": "switch cost exceeds expected gain"})
                break
            current_prompt = (
                f"Previous draft:\n{answer[:800]}\n"
                f"Improve the answer to: {prompt}"
            )
        return {
            "ok": bool(final and final.get("ok")),
            "answer": (final or {}).get("content", ""),
            "stages": stages, "models_used": used,
            "fallback_rate": 1.0 if len(used) > 1 else 0.0,
            "analysis": analysis,
        }
