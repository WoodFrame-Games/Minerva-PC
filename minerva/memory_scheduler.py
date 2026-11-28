"""Stage 6.0/3: memory-aware scheduling for several resident models.

Only MemAvailable and measured per-process RSS are trusted. Shared/file-cache
pages are never counted as guaranteed free RAM.
"""
from __future__ import annotations

import time

from . import monitor, predictor


class MemoryScheduler:
    def __init__(self, *, reserve_mb: int = 256, safety: float = 0.9):
        self.snapshot = monitor.monitor_command()
        self.reserve_mb = reserve_mb
        self.safety = safety
        self.budget_mb = max(
            0.0, (self.snapshot["available_mb"] - reserve_mb) * safety
        )

    def refresh(self) -> None:
        self.snapshot = monitor.monitor_command()
        self.budget_mb = max(
            0.0, (self.snapshot["available_mb"] - self.reserve_mb) * self.safety
        )

    def estimate(self, desc: dict, cfg: dict, engine: str) -> dict:
        return predictor.predict_peak(
            desc, cfg, self.snapshot["available_mb"], True, engine
        )

    @staticmethod
    def resident_mb(handles: list) -> float:
        # Informational only. MemAvailable already includes these processes;
        # subtracting them again would double-count resident models.
        return sum(
            float(getattr(h, "rss_mb", 0) or 0)
            for h in handles
            if getattr(h, "state", "unloaded") in ("ready", "busy")
        )

    def headroom_mb(self, handles: list) -> float:
        return self.budget_mb

    def can_load(self, desc: dict, cfg: dict, engine: str,
                 handles: list) -> dict:
        prediction = self.estimate(desc, cfg, engine)
        need = prediction["conservative_mb"]
        headroom = self.headroom_mb(handles)
        return {
            "allowed": need <= headroom,
            "needed_mb": round(need, 1),
            "headroom_mb": round(headroom, 1),
            "budget_mb": round(self.budget_mb, 1),
            "prediction": prediction,
        }

    @staticmethod
    def eviction_candidates(handles: list, *, strategy: str = "lru") -> list:
        candidates = [
            h for h in handles
            if getattr(h, "state", "unloaded") in ("ready", "busy")
            and getattr(h, "busy", False) is False
        ]
        now = time.monotonic()
        if strategy == "memory":
            return sorted(candidates,
                          key=lambda h: -(getattr(h, "rss_mb", 0) or 0))
        if strategy == "usage":
            return sorted(candidates,
                          key=lambda h: getattr(h, "usage_count", 0))
        return sorted(candidates,
                      key=lambda h: getattr(h, "last_used", now))

    def plan_eviction(self, handles: list, needed_mb: float, *,
                      strategy: str = "lru") -> dict:
        freed = 0.0
        victims = []
        for h in self.eviction_candidates(handles, strategy=strategy):
            if freed >= needed_mb:
                break
            victims.append(h)
            freed += float(getattr(h, "rss_mb", 0) or 0)
        return {
            "victims": victims, "freed_mb": round(freed, 1),
            "needed_mb": round(needed_mb, 1),
            "sufficient": freed >= needed_mb,
            "strategy": strategy,
        }

    def schedule(self, desc: dict, cfg: dict, engine: str,
                 handles: list, *, strategy: str = "lru") -> dict:
        self.refresh()
        check = self.can_load(desc, cfg, engine, handles)
        decision = {
            "model": desc.get("path"), "engine": engine,
            "config": cfg, "check": check, "actions": [],
        }
        if check["allowed"]:
            decision["actions"].append("load")
            return decision
        plan = self.plan_eviction(
            handles, check["needed_mb"] - check["headroom_mb"],
            strategy=strategy,
        )
        decision["eviction"] = {
            "victims": [getattr(h, "path", str(h)) for h in plan["victims"]],
            "freed_mb": plan["freed_mb"], "sufficient": plan["sufficient"],
        }
        if plan["sufficient"]:
            decision["actions"] = (
                ["unload:" + getattr(h, "path", "") for h in plan["victims"]]
                + ["load"]
            )
        else:
            decision["actions"] = ["block:insufficient_memory"]
        from . import store
        store.save_schedule(decision.get("eviction", {}), decision)
        return decision
