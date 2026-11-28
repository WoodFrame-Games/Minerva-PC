"""Stage 7.0/6: unified workload orchestration."""
from __future__ import annotations

import time

from . import (cascade, lifecycle, query_analyzer, router, task_matcher,
               task_scheduler)
from .quality_router import QualityRouter


class Orchestrator:
    def __init__(self, *, strategy: str = "balanced", max_retries: int = 1,
                 lifecycle_strategy: str = "lru"):
        self.manager = lifecycle.LifecycleManager(strategy=lifecycle_strategy)
        self.router = router.ModelRouter(strategy=strategy)
        self.qrouter = QualityRouter(max_retries=max_retries)
        self.queue = task_scheduler.TaskScheduler()
        self.cascade_engine = cascade.Cascade(self.manager,
                                              quality_router=self.qrouter)

    def run(self, prompt: str, *, mode: str = "routed",
            engine: str = "llama-server") -> dict:
        analysis = query_analyzer.analyze(prompt)
        started = time.monotonic()
        if mode == "cascade":
            result = self.cascade_engine.run(prompt, engine=engine,
                                             analysis=analysis)
            result["mode"] = mode
            result["latency_s"] = round(time.monotonic() - started, 2)
            return result

        if mode == "direct":
            candidates = self.router.candidates(analysis, engine=engine)
            viable = [c for c in candidates if c["memory"]["allowed"]]
            capable = [c for c in viable if c["capability"] >= 0.5]
            chosen = (capable or viable or candidates)[0] if candidates else None
        else:
            route = self.router.route(prompt, engine=engine, analysis=analysis)
            chosen = route["selected"]

        if chosen is None:
            return {"ok": False, "error": "no model available", "mode": mode}
        model = chosen["model"]
        alternatives = (route.get("alternatives", []) if mode == "routed"
                        else [c["model"] for c in
                              self.router.candidates(analysis, engine=engine)
                              if c["model"] != model])
        used = []
        for attempt in range(self.qrouter.max_retries + 1):
            used.append(model)
            t0 = time.monotonic()
            try:
                r = self.manager.generate(model, prompt, n_predict=32,
                                          engine=engine)
            except Exception as exc:
                fallback = next((m for m in alternatives if m not in used), None)
                if fallback is None or attempt >= self.qrouter.max_retries:
                    return {"ok": False, "error": str(exc), "mode": mode,
                            "model": model, "attempts": len(used)}
                model = fallback
                continue
            latency = round(time.monotonic() - t0, 2)
            answer = r.get("content") or r.get("answer") or ""
            from . import quality
            score = quality.score_pair(prompt, answer)
            kind = "heuristic" if score is not None else "unknown"
            m = r.get("metrics", {})
            task_matcher.record(
                analysis["query_hash"], analysis["task_type"], model, engine,
                mode, score=score, score_kind=kind, latency_s=latency,
                rss_mb=m.get("actual_mb"), tps=m.get("tps"), answer=answer,
            )
            result = dict(r)
            result.update({
                "mode": mode, "model": model, "score": score,
                "score_kind": kind, "latency_s": latency,
                "attempts": len(used), "analysis": analysis,
            })
            if self.qrouter.acceptable(score, kind, analysis):
                return result
            if attempt >= self.qrouter.max_retries:
                break
            nxt = self.qrouter.escalation(
                prompt, engine=engine, analysis=analysis,
                exclude=used, attempt=attempt,
            )
            if not nxt:
                break
            model = nxt["model"]
        return result

    def enqueue(self, prompt: str, *, priority: int = 0,
                mode: str = "routed", engine: str = "llama-server") -> None:
        task = self.queue.add(prompt, prompt, priority=priority)
        task.mode = mode
        task.engine = engine

    def run_queue(self, *, max_tasks: int | None = None) -> list[dict]:
        results = []
        count = 0
        while True:
            task = self.queue.next()
            if task is None:
                break
            count += 1
            results.append(self.run(
                task.prompt, mode=getattr(task, "mode", "routed"),
                engine=getattr(task, "engine", "llama-server"),
            ))
            if max_tasks and count >= max_tasks:
                break
        return results

    def close(self) -> None:
        self.manager.close_all()
