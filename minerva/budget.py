"""Stage 2: dynamic RAM budget recalculated from live resources.

Swap is never counted. Conservative predictor output is used so that an
unseen model gets a larger safety margin, not a smaller one.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

from . import gguf, hardware, monitor, predictor, store


class BudgetManager:
    def __init__(self, info: dict, *, reserve_mb: int = 256,
                 safety: float = 0.90, margin_mb: float | None = None,
                 engine: str = "llama-server"):
        self.info = info
        self.engine = engine
        self.reserve_mb = reserve_mb
        self.safety = safety
        self.extra_margin = margin_mb or 0.0
        self.snapshot = monitor.monitor_command()
        self.updated = datetime.now(timezone.utc).isoformat(timespec="seconds")

    def refresh(self) -> dict:
        self.snapshot = monitor.monitor_command()
        self.updated = datetime.now(timezone.utc).isoformat(timespec="seconds")
        return self.snapshot

    @property
    def budget_mb(self) -> float:
        return max(0.0, (self.snapshot["available_mb"] - self.reserve_mb)
                   * self.safety - self.extra_margin)

    def predict(self, cfg: dict, conservative: bool = True) -> dict:
        hw = hardware.snapshot()
        freq = hw.get("freq_mean_mhz") or 0
        hw["freq_mhz"] = freq if isinstance(freq, (int, float)) else 0
        hw["thermal_status"] = "normal"
        return predictor.predict_peak(
            self.info, cfg, self.snapshot["available_mb"], conservative,
            self.engine, hw,
        )

    def assess(self, cfg: dict) -> dict:
        p = self.predict(cfg)
        peak = p["conservative_mb"]
        ratio = peak / self.budget_mb if self.budget_mb else float("inf")
        if ratio > 1.0:
            level, action = "danger", "block"
        elif ratio > 0.88:
            level, action = "warn", "reduce_context_or_kv"
        else:
            level, action = "ok", "allow"
        return {
            "budget_mb": round(self.budget_mb, 1),
            "prediction": p,
            "risk_ratio": round(ratio, 3),
            "level": level,
            "action": action,
            "available_mb": self.snapshot["available_mb"],
            "cores": self.snapshot["cores"],
            "cpu_pct": self.snapshot["cpu_load_pct"],
            "updated": self.updated,
        }

    def safe_context(self, base_cfg: dict, *, min_ctx: int = 128) -> dict:
        """Largest context whose conservative peak fits the live budget."""
        lo, hi = min_ctx, self.info.get("context_length", 32768)
        best = None
        while lo < hi:
            mid = (lo + hi + 1) // 2
            cfg = dict(base_cfg, ctx=mid)
            if self.predict(cfg)["conservative_mb"] <= self.budget_mb:
                lo = mid
                best = cfg
            else:
                hi = mid - 1
        cfg = dict(base_cfg, ctx=lo)
        return {
            "ctx": lo, "config": cfg,
            "prediction": self.predict(cfg),
            "budget_mb": round(self.budget_mb, 1),
            "level": self.assess(cfg)["level"],
        }

    def _measured_tps(self, cfg: dict) -> float | None:
        rows = store.query(
            "SELECT config, gen_tps FROM runs WHERE ok=1 AND model=? "
            "AND gen_tps IS NOT NULL", (self.info["path"],)
        )
        tps = []
        for row in rows:
            try:
                c = json.loads(row["config"])
            except Exception:
                continue
            if (c.get("ctx") == cfg.get("ctx")
                    and bool(c.get("flash_attn")) == bool(cfg.get("flash_attn"))
                    and bool(c.get("mmap", True)) == bool(cfg.get("mmap", True))
                    and c.get("threads") == cfg.get("threads")):
                tps.append(row["gen_tps"])
        return sorted(tps)[len(tps) // 2] if tps else None

    def recommend(self, *, max_candidates: int = 24) -> dict:
        """Choose the lowest-RAM config among near-fastest safe options."""
        cores = self.snapshot["cores"]
        threads_options = sorted({2, max(2, cores - 2), cores})
        candidates = []
        for kv in ("f16", "q8_0"):
            for fa in (True, False):
                for mmap in (False, True):
                    for threads in threads_options:
                        for ctx in (512, 1024, 2048, 4096, 8192):
                            cfg = {
                                "model": self.info["path"], "ctx": ctx,
                                "kv_dtype": kv, "flash_attn": fa,
                                "mmap": mmap, "threads": threads,
                                "threads_batch": threads, "batch": 512,
                                "ubatch": 128, "seed": 42,
                            }
                            p = self.predict(cfg)
                            peak = p["conservative_mb"]
                            if peak > self.budget_mb:
                                continue
                            tps = self._measured_tps(cfg) or 0.0
                            candidates.append({
                                "config": cfg, "prediction": p,
                                "tps": tps, "peak": peak,
                            })
        if not candidates:
            base = {
                "model": self.info["path"], "ctx": 512, "kv_dtype": "q8_0",
                "flash_attn": True, "mmap": False, "threads": 2,
                "threads_batch": 2, "batch": 128, "ubatch": 32, "seed": 42,
            }
            return {"config": base, "safe": False,
                    "reason": "no configuration fits the current budget",
                    "prediction": self.predict(base)}
        top = max(c["tps"] for c in candidates)
        near = [c for c in candidates if c["tps"] >= 0.9 * top]
        chosen = min(near, key=lambda c: c["peak"])
        return {
            "config": chosen["config"], "safe": True,
            "prediction": chosen["prediction"],
            "measured_or_estimated_tps": chosen["tps"],
            "evaluated": len(candidates),
            "budget_mb": round(self.budget_mb, 1),
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }


def save_decision(decision: dict, model: str) -> int:
    return store.save_validation("budget", "decision", model,
                                 decision.get("config", {}), decision)
