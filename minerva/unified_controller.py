"""Stage 8 (4.0): engine-independent unified controller.

Extends the 3.0 controller; all MINERVA 3.0 behavior is preserved for the
default `llama-server` engine.
"""
from __future__ import annotations

import statistics
import time

from . import (budget, cpu_manager, efficiency, engines, gguf, model_catalog,
               monitor, quality, store, thermal)
from .controller import AdaptiveController


class UnifiedController(AdaptiveController):
    def __init__(self, model: str, *, engine: str = "llama-server",
                 reserve_mb: int = 256, safety: float = 0.9,
                 max_restarts: int = 2, max_session_restarts: int | None = None,
                 restart_cooldown_s: int = 300, adapt_enabled: bool = True,
                 lock_config: bool = False, adapter=None):
        super().__init__(model, reserve_mb=reserve_mb, safety=safety,
                         max_restarts=max_restarts,
                         max_session_restarts=max_session_restarts,
                         restart_cooldown_s=restart_cooldown_s,
                         adapt_enabled=adapt_enabled,
                         lock_config=lock_config)
        self.desc = model_catalog.describe(model)
        if adapter is None and not model_catalog.supports(self.desc, engine):
            raise ValueError(
                f"engine {engine} incompatible with {self.desc.get('format')}: "
                f"available {self.desc['compatible_engines']}"
            )
        self.engine_name = engine
        self.adapter = adapter if adapter is not None else engines.get(engine)
        self.cpu = cpu_manager.CpuManager()
        self.thermal_tracker = thermal.ThermalTracker()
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
        # Rebase after our own engine load so it is not mistaken for
        # external memory pressure.
        self.baseline_available_mb = monitor.monitor_command()["available_mb"]
        self._event("info", f"{self.engine_name} started", self.config)

    def _stop(self) -> None:
        if self.monitor:
            self.monitor.stop()
            self.monitor = None
        self.adapter.stop()

    def _thread_samples(self) -> dict:
        rows = store.query(
            "SELECT config, gen_tps FROM runs "
            "WHERE engine=? AND model=? AND ok=1 AND gen_tps IS NOT NULL",
            (self.engine_name, self.model),
        )
        import json
        samples: dict[int, list[float]] = {}
        for row in rows:
            try:
                cfg = json.loads(row["config"])
            except Exception:
                continue
            threads = cfg.get("threads")
            if threads:
                samples.setdefault(int(threads), []).append(float(row["gen_tps"]))
        return {k: statistics.median(v) for k, v in samples.items()}

    def _adapt_runtime(self, hw: dict, metrics: dict) -> None:
        """Re-tune threads/batch between requests and restart only if needed."""
        if not self.adapt_enabled or self.lock_config:
            return
        from . import hardware
        snap = hardware.snapshot()
        status = self.thermal_tracker.observe(
            metrics.get("tps"),
            cpu_pct=(self.monitor.last_proc_cpu_pct if self.monitor else 0.0),
            available_mb=hw.get("available_mb", 0),
            mem_budget_mb=hw.get("budget_mb", 0),
            baseline_available_mb=self.baseline_available_mb,
            freq_mhz=snap.get("freq_mean_mhz"),
            temp_c=(snap.get("thermal_c") or [None])[0],
        )
        rec = self.cpu.recommend_threads(
            self.engine_name, samples=self._thread_samples()
        )
        threads = rec["threads"]
        if status["status"].startswith(("thermal", "cpu_contention")):
            threads = max(2, threads - 1)
        if snap.get("core_count", threads) < threads:
            threads = max(1, snap["core_count"] - 1)
        kv_mb = gguf.kv_mb(
            self.info, int(self.config.get("ctx", 1024)),
            self.config.get("kv_dtype", "f16"),
        )
        batch = self.cpu.recommend_batch(
            int(self.config.get("ctx", 1024)), kv_mb=kv_mb,
            available_mb=hw.get("available_mb", 0),
        )
        desired = dict(self.config)
        changed = (
            desired.get("threads") != threads
            or desired.get("batch") != batch["batch"]
            or desired.get("ubatch") != batch["ubatch"]
        )
        if changed:
            desired.update({
                "threads": threads, "threads_batch": threads,
                "batch": batch["batch"], "ubatch": batch["ubatch"],
            })
        assessment = self.budget.assess(desired)
        if assessment["level"] == "danger":
            # Never restart *into* a config the guard rejected.
            cheaper = self._recommend(force_cheaper=True)
            if self.budget.assess(cheaper)["level"] == "danger":
                self._event("error",
                            "runtime adaptation skipped: no safe config found")
                return
            desired = cheaper
            changed = True
        if not changed:
            return
        if (self.restarts >= self.max_restarts
                or self.total_restarts >= self.max_session_restarts):
            self._can_restart()
            return
        self._event("warn",
                    f"runtime adaptation: {status['status']}, "
                    f"threads={desired.get('threads')}, "
                    f"batch={desired.get('batch')}")
        self._stop()
        self.config = desired
        self._bump_restart("runtime adaptation")
        self._start()

    def generate(self, prompt: str, n_predict: int = 32,
                 stream: bool = True) -> dict:
        started = time.monotonic()
        avail_before = monitor.monitor_command()["available_mb"]
        errors = 0
        hw = self._hardware_context()
        self.restarts = 0  # per-request budget; total_restarts keeps history
        self._can_restart()  # recover session budget *before* this request
        if not self.preflight():
            metrics = {
                "avail_before_mb": avail_before,
                "avail_after_mb": monitor.monitor_command()["available_mb"],
                "errors": 1, "restarts": self.restarts,
                "predicted_mb": self.budget.predict(self.config)[
                    "conservative_mb"],
            }
            store.save_metrics3(self.session, self.model, self.config, metrics,
                                self.engine_name, hardware=hw)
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
                hw["efficiency"] = efficiency.analyze(
                    metrics,
                    cpu_pct=(self.monitor.last_proc_cpu_pct
                             if self.monitor else 0.0),
                    thermal_status=thermal.read()["status"],
                    n_predict=n_predict,
                )
                store.save_metrics3(self.session, self.model, self.config,
                                    metrics, self.engine_name, hardware=hw)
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
                srv = getattr(self.adapter, "server", None)
                proc = getattr(srv, "proc", None) if srv else None
                died = proc is not None and proc.poll() is not None
                self._event(
                    "error",
                    f"{self.engine_name} failed: {last_error}"
                    + (" (process killed; restart will use smaller ctx)"
                       if died else ""),
                )
                self._stop()
                if (attempt >= self.max_restarts
                        or self.total_restarts >= self.max_session_restarts):
                    self._can_restart()  # journal the active limit once
                    break
                if self.lock_config:
                    self._event("error",
                                "config locked: refusing cheaper engine config")
                    break
                self.config = self._recommend(force_cheaper=True)
                if not self._bump_restart("engine recovery"):
                    break
                self._event("warn", "retrying with cheaper configuration")

        if pending is not None:
            # Post-request adaptation must never cause the request to run twice.
            try:
                self._adapt_runtime(hw, pending["metrics"])
            except Exception as exc:
                self._event("error",
                            f"post-request runtime adaptation failed: {exc}")
            return pending

        metrics = {
            "avail_before_mb": avail_before,
            "avail_after_mb": monitor.monitor_command()["available_mb"],
            "errors": errors, "restarts": self.restarts,
            "predicted_mb": self.budget.predict(self.config)["conservative_mb"],
        }
        store.save_metrics3(self.session, self.model, self.config, metrics,
                            self.engine_name, hardware=hw)
        store.save_cross_run(self.engine_name, self.model, self.config, metrics)
        return {"ok": False, "error": last_error, "prompt": prompt,
                "engine": self.engine_name, "restarts": self.restarts}

    def close(self) -> None:
        self._stop()
        self._event("info", "unified session closed",
                    {"engine": self.engine_name, "restarts": self.restarts})
