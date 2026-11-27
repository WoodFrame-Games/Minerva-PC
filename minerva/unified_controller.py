"""Stage 8 (4.0): engine-independent unified controller.

Extends the 3.0 controller; all MINERVA 3.0 behavior is preserved for the
default `llama-server` engine.
"""
from __future__ import annotations

import time

from . import budget, engines, model_catalog, monitor, quality, store
from .controller import AdaptiveController


class UnifiedController(AdaptiveController):
    def __init__(self, model: str, *, engine: str = "llama-server",
                 reserve_mb: int = 256, safety: float = 0.9,
                 max_restarts: int = 2, max_session_restarts: int | None = None):
        super().__init__(model, reserve_mb=reserve_mb, safety=safety,
                         max_restarts=max_restarts,
                         max_session_restarts=max_session_restarts)
        self.desc = model_catalog.describe(model)
        if not model_catalog.supports(self.desc, engine):
            raise ValueError(
                f"engine {engine} incompatible with {self.desc.get('format')}: "
                f"available {self.desc['compatible_engines']}"
            )
        self.engine_name = engine
        self.adapter = engines.get(engine)
        self.budget = budget.BudgetManager(
            self.info, reserve_mb=reserve_mb, safety=safety, engine=engine
        )
        self.config = self._recommend()
        self._event("info", f"unified controller engine={engine}", self.config)

    def _start(self) -> None:
        self.adapter.start(self.config)
        pid = None
        srv = getattr(self.adapter, "server", None)
        if srv is not None and getattr(srv, "proc", None):
            pid = srv.proc.pid
        elif getattr(self.adapter, "proc", None):
            pid = self.adapter.proc.pid
        if pid and self.monitor is None:
            self.monitor = monitor.ResourceMonitor(
                pid, interval=0.1, history=True
            ).start()
        self._event("info", f"{self.engine_name} started", self.config)

    def _stop(self) -> None:
        if self.monitor:
            self.monitor.stop()
            self.monitor = None
        self.adapter.stop()

    def generate(self, prompt: str, n_predict: int = 32,
                 stream: bool = True) -> dict:
        started = time.monotonic()
        avail_before = monitor.monitor_command()["available_mb"]
        errors = 0
        self.restarts = 0  # per-request budget; total_restarts keeps history
        if not self.preflight():
            metrics = {
                "avail_before_mb": avail_before,
                "avail_after_mb": monitor.monitor_command()["available_mb"],
                "errors": 1, "restarts": self.restarts,
                "predicted_mb": self.budget.predict(self.config)[
                    "conservative_mb"],
            }
            store.save_metrics3(self.session, self.model, self.config, metrics,
                                self.engine_name)
            return {"ok": False, "error": "unsafe configuration",
                    "prompt": prompt, "engine": self.engine_name}

        last_error = None
        pending: dict | None = None
        for attempt in range(self.max_restarts + 1):
            try:
                self._start()
                r = self.adapter.generate(prompt, n_predict, stream=stream)
                if not r.get("ok", True):
                    raise RuntimeError(
                        f"engine returned failure: {r.get('error', 'unknown')}"
                    )
                m = self.monitor.summary() if self.monitor else {}
                pred = self.budget.predict(self.config)["conservative_mb"]
                rss = r.get("rss_mb") or m.get("peak_rss_mb")
                hwm = r.get("hwm_mb") or m.get("vmhwm_mb")
                vpeak = r.get("vpeak_mb") or m.get("vmpeak_mb")
                q = quality.score_pair(prompt, r.get("content", ""))
                metrics = {
                    "peak_rss_mb": rss, "vmhwm_mb": hwm, "vmpeak_mb": vpeak,
                    "ttft_s": r.get("ttft_s"), "prefill_ms": r.get("prefill_ms"),
                    "decode_ms": r.get("decode_ms"), "tps": r.get("tps"),
                    "load_s": r.get("load_s"), "avail_before_mb": avail_before,
                    "avail_after_mb": monitor.monitor_command()["available_mb"],
                    "errors": errors, "restarts": self.restarts,
                    "quality": q, "predicted_mb": pred, "actual_mb": rss,
                    "elapsed_s": round(time.monotonic() - started, 2),
                }
                store.save_metrics3(self.session, self.model, self.config,
                                    metrics, self.engine_name)
                store.save_cross_run(self.engine_name, self.model,
                                     self.config, metrics)
                result = dict(r)
                result.update({"ok": True, "prompt": prompt,
                               "engine": self.engine_name, "metrics": metrics,
                               "restarts": self.restarts,
                               "total_restarts": self.total_restarts})
                pending = result
                break  # generation already succeeded; never re-send it
            except Exception as exc:
                errors += 1
                last_error = str(exc)
                self._event("error", f"{self.engine_name} failed: {last_error}")
                self._stop()
                if (attempt >= self.max_restarts
                        or self.total_restarts >= self.max_session_restarts):
                    self._can_restart()  # journal the active limit once
                    break
                self.config = self._recommend(force_cheaper=True)
                if not self._bump_restart("engine recovery"):
                    break
                self._event("warn", "retrying with cheaper configuration")

        if pending is not None:
            # Post-request adaptation must never cause the request to run twice.
            try:
                self._restart_if_needed("post-request check")
            except Exception as exc:
                self._event("error",
                            f"post-request restart check failed: {exc}")
            return pending

        metrics = {
            "avail_before_mb": avail_before,
            "avail_after_mb": monitor.monitor_command()["available_mb"],
            "errors": errors, "restarts": self.restarts,
            "predicted_mb": self.budget.predict(self.config)["conservative_mb"],
        }
        store.save_metrics3(self.session, self.model, self.config, metrics,
                            self.engine_name)
        store.save_cross_run(self.engine_name, self.model, self.config, metrics)
        return {"ok": False, "error": last_error, "prompt": prompt,
                "engine": self.engine_name, "restarts": self.restarts}

    def close(self) -> None:
        self._stop()
        self._event("info", "unified session closed",
                    {"engine": self.engine_name, "restarts": self.restarts})
