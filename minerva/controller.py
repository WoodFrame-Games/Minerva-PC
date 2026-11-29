"""Stages 3-4: adaptive inference controller with OOM guard.

Decisions are applied only between requests, via a safe server restart.
llama.cpp parameters that cannot change in a live process are never mutated
in place. Restart count is capped, so a failing configuration cannot loop.
"""
from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone

from . import budget, gguf, hardware, monitor, quality, server_runner, store, thermal


class AdaptiveController:
    def __init__(self, model: str, *, reserve_mb: int = 256,
                 safety: float = 0.9, max_restarts: int = 2,
                 max_session_restarts: int | None = None,
                 restart_cooldown_s: int = 300,
                 adapt_enabled: bool = True, lock_config: bool = False,
                 bin_path: str | None = None):
        self.model = model
        self.info = gguf.analyze(model)
        self.budget = budget.BudgetManager(self.info, reserve_mb=reserve_mb,
                                           safety=safety)
        self.max_restarts = max_restarts
        self.max_session_restarts = (max_session_restarts
                                     if max_session_restarts is not None
                                     else max(2, max_restarts * 2))
        self.restarts = 0          # reset for every request
        self.total_restarts = 0    # cumulative journal counter
        self.restart_cooldown_s = max(5, int(restart_cooldown_s))
        self.last_restart_at: float | None = None
        self.adapt_enabled = adapt_enabled
        self.lock_config = lock_config
        self.baseline_available_mb = monitor.monitor_command()["available_mb"]
        self.bin = bin_path
        self.session = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"
        self.config = self._recommend()
        self.server: server_runner.Server | None = None
        self.monitor: monitor.ResourceMonitor | None = None
        self.events: list[dict] = []
        self._event("info", "session started", self.config)

    def _hardware_context(self) -> dict:
        hw = hardware.snapshot()
        hw["cores"] = hw.get("core_count") or len(hw.get("online", []))
        freq = hw.get("freq_mean_mhz") or 0
        hw["freq_mhz"] = freq if isinstance(freq, (int, float)) else 0
        hw["thermal_status"] = thermal.read()["status"]
        hw["available_mb"] = monitor.monitor_command()["available_mb"]
        hw["budget_mb"] = self.budget.budget_mb
        return hw

    def _event(self, level: str, message: str, cfg: dict | None = None) -> None:
        rec = {"level": level, "message": message, "config": cfg or self.config,
               "ts": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        self.events.append(rec)
        store.save_event(self.session, level, message, cfg or self.config)
        if level in ("warn", "error"):
            print(f"[MINERVA/{level}] {message}")

    def _recommend(self, force_cheaper: bool = False) -> dict:
        if force_cheaper:
            # Cheapen the CURRENT config cumulatively. A fresh recommendation
            # would return the same config on every fallback attempt.
            base = dict(getattr(self, "config", None)
                        or self.budget.recommend()["config"])
        else:
            base = dict(self.budget.recommend()["config"])
        cfg = dict(base)
        cfg["seed"] = 42
        if force_cheaper:
            cfg["ctx"] = max(128, int(cfg.get("ctx", 1024)) // 2)
            cfg["kv_dtype"] = "q8_0" if cfg.get("kv_dtype") == "f16" else cfg.get("kv_dtype")
            cfg["batch"] = min(cfg.get("batch", 512), 128)
            cfg["ubatch"] = min(cfg.get("ubatch", 128), 32)
            if cfg.get("threads", 2) > 2:
                cfg["threads"] -= 1
                cfg["threads_batch"] = cfg["threads"]
        return cfg

    def _can_restart(self) -> bool:
        # The session budget slowly recovers when things stay calm.
        if (self.last_restart_at is not None
                and time.monotonic() - self.last_restart_at
                >= self.restart_cooldown_s
                and self.total_restarts > 0):
            self.total_restarts = max(0, self.total_restarts - 1)
            self.last_restart_at = time.monotonic()
            self._event("info", "session restart budget recovered by 1")
        if self.restarts >= self.max_restarts:
            self._event("error", "per-request restart limit reached")
            return False
        if self.total_restarts >= self.max_session_restarts:
            self._event("error",
                        f"session restart limit reached "
                        f"({self.total_restarts}/{self.max_session_restarts})")
            return False
        return True

    def _bump_restart(self, reason: str) -> bool:
        if not self._can_restart():
            return False
        self.restarts += 1
        self.total_restarts += 1
        self.last_restart_at = time.monotonic()
        self._event("warn",
                    f"{reason}: restart {self.restarts}/{self.max_restarts} "
                    f"(session {self.total_restarts}/{self.max_session_restarts})",
                    self.config)
        return True

    def preflight(self) -> bool:
        """Check the initial config, then every cheaper fallback candidate."""
        for attempt in range(self.max_restarts + 1):
            self.budget.refresh()
            assessment = self.budget.assess(self.config)
            if assessment["level"] != "danger":
                if assessment["level"] == "warn":
                    self._event("warn",
                                f"risk ratio {assessment['risk_ratio']}; "
                                "considering context reduction", self.config)
                return True
            self._event("error",
                        f"blocked unsafe config: predicted "
                        f"{assessment['prediction']['conservative_mb']} MB "
                        f"> budget {assessment['budget_mb']} MB", self.config)
            if self.lock_config:
                self._event("error",
                            "config locked for controlled benchmark; "
                            "refusing to substitute a cheaper config")
                return False
            if self.restarts >= self.max_restarts or (
                    self.total_restarts >= self.max_session_restarts):
                self._can_restart()  # journal the reason once
                break
            self.config = self._recommend(force_cheaper=True)
            self._bump_restart("preflight fallback")
        return False

    def _start(self) -> None:
        self.server = server_runner.Server(self.config, self.bin)
        self.server.start()
        self.monitor = monitor.ResourceMonitor(
            self.server.proc.pid, interval=0.1, history=True
        ).start()
        self._event("info", "server started", self.config)

    def _stop(self) -> None:
        if self.monitor:
            self.monitor.stop()
            self.monitor = None
        if self.server:
            self.server.stop()
            self.server = None

    def _restart_if_needed(self, reason: str) -> bool:
        self.budget.refresh()
        assessment = self.budget.assess(self.config)
        m = self.monitor.summary() if self.monitor else {}
        avail_drop = (self.budget.snapshot["available_mb"]
                      - m.get("min_available_mb", self.budget.snapshot["available_mb"]))
        risky = (assessment["level"] == "danger" or avail_drop > 350
                 or m.get("process_state") in ("D", "Z", "T"))
        if not risky:
            return False
        if (self.restarts >= self.max_restarts
                or self.total_restarts >= self.max_session_restarts):
            self._can_restart()  # journal which limit was hit
            self._event("error", f"restart skipped ({reason}); keeping current config")
            return False
        self._stop()
        self.config = self._recommend(force_cheaper=True)
        if self.budget.snapshot["cpu_load_pct"] > 85 and self.config.get("threads", 2) > 2:
            self.config["threads"] -= 1
            self.config["threads_batch"] = self.config["threads"]
        self._bump_restart(f"post-request check: {reason}, drop={avail_drop:.0f} MB")
        self._start()
        return True

    def generate(self, prompt: str, n_predict: int = 32,
                 stream: bool = True) -> dict:
        """One request with guard, monitoring, journaling and bounded retries."""
        started = time.monotonic()
        avail_before = monitor.monitor_command()["available_mb"]
        errors = 0
        hw = self._hardware_context()
        self.restarts = 0  # per-request budget; total_restarts keeps history
        self._can_restart()  # recover session budget *before* this request
        if not self.preflight():
            result = {"ok": False, "answer": "", "error": "unsafe configuration",
                      "prompt": prompt}
            store.save_metrics3(self.session, self.model, self.config, {
                "avail_before_mb": avail_before,
                "avail_after_mb": monitor.monitor_command()["available_mb"],
                "errors": 1, "restarts": self.restarts,
                "predicted_mb": self.budget.assess(self.config)["prediction"]["conservative_mb"],
            }, hardware=hw)
            return result

        try:
            if self.server is None:
                self._start()
        except Exception as exc:
            self._event("error", f"engine start failed: {exc}")
            store.save_metrics3(self.session, self.model, self.config, {
                "avail_before_mb": avail_before,
                "avail_after_mb": monitor.monitor_command()["available_mb"],
                "errors": 1, "restarts": self.restarts,
            }, hardware=hw)
            return {"ok": False, "answer": "", "error": str(exc),
                    "prompt": prompt}

        last_error = None
        pending: dict | None = None
        for attempt in range(self.max_restarts + 1):
            try:
                r = self.server.chat(prompt, n_predict, stream=stream)
                m = self.monitor.summary() if self.monitor else {}
                pred = self.budget.predict(self.config)["conservative_mb"]
                metrics = {
                    "peak_rss_mb": m.get("peak_rss_mb"),
                    "vmhwm_mb": m.get("vmhwm_mb"),
                    "vmpeak_mb": m.get("vmpeak_mb"),
                    "ttft_s": r.get("ttft_s"),
                    "prefill_ms": r.get("prompt_ms"),
                    "decode_ms": r.get("predicted_ms"),
                    "tps": (r.get("predicted_n") or 0) / max(
                        0.001, (r.get("predicted_ms") or 1) / 1000),
                    "load_s": self.server.load_s,
                    "avail_before_mb": avail_before,
                    "avail_after_mb": monitor.monitor_command()["available_mb"],
                    "errors": errors, "restarts": self.restarts,
                    "quality": quality.score_pair(prompt, r.get("content", "")),
                    "predicted_mb": pred,
                    "actual_mb": m.get("peak_rss_mb"),
                }
                store.save_metrics3(self.session, self.model, self.config,
                                    metrics, hardware=hw)
                result = dict(r)
                result.update({"ok": True, "prompt": prompt, "metrics": metrics,
                               "restarts": self.restarts,
                               "total_restarts": self.total_restarts})
                pending = result
                break  # generation already succeeded; never re-send it
            except Exception as exc:  # network hiccup, server crash, etc.
                errors += 1
                last_error = str(exc)
                self._event("error", f"request failed: {last_error}")
                self._stop()
                if (attempt >= self.max_restarts
                        or self.total_restarts >= self.max_session_restarts):
                    self._can_restart()  # journal the active limit once
                    break
                if self.lock_config:
                    self._event("error",
                                "config locked: refusing cheaper config")
                    break
                self.config = self._recommend(force_cheaper=True)
                if not self._bump_restart("request retry"):
                    break
                self._start()

        if pending is not None:
            # Post-request adaptation must never cause the request to run twice.
            try:
                self._restart_if_needed("post-request check")
            except Exception as exc:
                self._event("error",
                            f"post-request restart check failed: {exc}")
            return pending

        store.save_metrics3(self.session, self.model, self.config, {
            "avail_before_mb": avail_before,
            "avail_after_mb": monitor.monitor_command()["available_mb"],
            "errors": errors, "restarts": self.restarts,
            "predicted_mb": self.budget.predict(self.config)["conservative_mb"],
        }, hardware=hw)
        return {"ok": False, "answer": "", "error": last_error,
                "prompt": prompt, "restarts": self.restarts}

    def close(self) -> None:
        self._stop()
        self._event("info", "session closed",
                    {"restarts": self.restarts, "model": self.model})
