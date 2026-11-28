"""Stage 6.0/1: centralized model lifecycle manager.

States: unloaded -> loading -> ready <-> busy -> unloading -> unloaded.
All transitions are serialized; busy models are never evicted.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from . import (memory_scheduler, model_catalog, model_registry, store)
from .unified_controller import UnifiedController

ALLOWED = {
    "unloaded": {"loading"}, "loading": {"ready", "failed"},
    "ready": {"busy", "unloading"}, "busy": {"ready"},
    "unloading": {"unloaded", "failed"}, "failed": {"loading", "unloaded"},
}


@dataclass
class ModelHandle:
    path: str
    state: str = "unloaded"
    engine: str = "llama-server"
    controller: UnifiedController | None = None
    rss_mb: float = 0.0
    usage_count: int = 0
    last_used: float = 0.0
    load_s: float | None = None
    busy: bool = False
    last_error: str | None = None
    history: list[str] = field(default_factory=list)


class LifecycleManager:
    def __init__(self, *, reserve_mb: int = 256, safety: float = 0.9,
                 strategy: str = "lru"):
        self.lock = threading.RLock()
        self.handles: dict[str, ModelHandle] = {}
        self.scheduler = memory_scheduler.MemoryScheduler(
            reserve_mb=reserve_mb, safety=safety
        )
        self.strategy = strategy

    def _handle(self, path: str) -> ModelHandle:
        if path not in self.handles:
            self.handles[path] = ModelHandle(path=path)
        return self.handles[path]

    def _transition(self, handle: ModelHandle, state: str,
                    reason: str, detail: dict | None = None) -> None:
        if state not in ALLOWED.get(handle.state, set()):
            raise RuntimeError(
                f"illegal transition {handle.state} -> {state} for {handle.path}"
            )
        old = handle.state
        handle.state = state
        handle.history.append(f"{old}->{state}:{reason}")
        store.save_lifecycle(handle.path, old, state, reason, detail)

    def load(self, model: str, *, engine: str = "llama-server",
             ctx: int = 1024) -> ModelHandle:
        with self.lock:
            handle = self._handle(model)
            if handle.state in ("ready", "busy"):
                return handle  # reuse, no duplicate engine process
            desc = model_catalog.describe(model)
            cfg = model_registry.recommended_config(model, engine, ctx=ctx)
            decision = self.scheduler.schedule(
                desc, cfg, engine, list(self.handles.values()),
                strategy=self.strategy,
            )
            if "block:insufficient_memory" in decision["actions"]:
                raise MemoryError(
                    f"cannot load {model}: {decision['check']}"
                )
            for victim in decision.get("eviction", {}).get("victims", []):
                victim_handle = victim if isinstance(
                    victim, ModelHandle) else self._handle(str(victim))
                if victim_handle.state != "unloaded":
                    self.unload(victim_handle.path, reason="eviction")

            self._transition(handle, "loading", "scheduled",
                             {"engine": engine, "ctx": ctx})
            try:
                controller = UnifiedController(model, engine=engine)
                controller.config = cfg
                started = time.monotonic()
                controller._start()
                handle.load_s = round(time.monotonic() - started, 2)
                handle.controller = controller
                handle.engine = engine
                handle.rss_mb = decision["check"]["needed_mb"]
                # Rebase: our own model load is not external memory pressure.
                from . import monitor
                stable_available = monitor.monitor_command()["available_mb"]
                for h in self.handles.values():
                    if h.controller:
                        h.controller.baseline_available_mb = stable_available
                self._transition(handle, "ready", "loaded",
                                 {"load_s": handle.load_s})
                store.save_usage(model, engine, "load", handle.load_s,
                                 handle.rss_mb)
            except Exception as exc:
                handle.last_error = str(exc)
                self._transition(handle, "failed", str(exc)[:80])
                raise
            return handle

    def unload(self, model: str, *, reason: str = "manual") -> bool:
        with self.lock:
            handle = self._handle(model)
            if handle.state == "unloaded":
                return False
            if handle.busy or handle.state == "busy":
                store.save_lifecycle(model, handle.state, handle.state,
                                     "refused:busy", {})
                return False
            if handle.state not in ALLOWED:
                return False
            if handle.state in ("loading", "unloading"):
                return False
            if handle.state == "failed":
                self._transition(handle, "unloaded", reason)
                return True
            self._transition(handle, "unloading", reason)
            if handle.controller:
                handle.controller.close()
                handle.controller = None
            self._transition(handle, "unloaded", reason)
            store.save_usage(model, handle.engine, "unload")
            return True

    def generate(self, model: str, prompt: str, *, n_predict: int = 24,
                 engine: str = "llama-server", ctx: int = 1024) -> dict:
        with self.lock:
            handle = self.load(model, engine=engine, ctx=ctx)
            if handle.state != "ready" or handle.controller is None:
                return {"ok": False, "error": "model not ready"}
            handle.busy = True
            self._transition(handle, "busy", "request")
            try:
                result = handle.controller.generate(prompt, n_predict=n_predict)
                m = result.get("metrics", {})
                if m.get("actual_mb"):
                    handle.rss_mb = float(m["actual_mb"])
                handle.usage_count += 1
                handle.last_used = time.monotonic()
                store.save_usage(
                    model, handle.engine, "generate", None, handle.rss_mb,
                    m.get("tps"), m.get("quality"),
                )
                return result
            finally:
                handle.busy = False
                if handle.state == "busy":
                    self._transition(handle, "ready", "request_done")

    def switch_to(self, model: str, *, engine: str = "llama-server",
                  ctx: int = 1024) -> ModelHandle:
        """Ensure the requested model is ready, evicting only if necessary."""
        return self.load(model, engine=engine, ctx=ctx)

    def close_all(self) -> None:
        with self.lock:
            for path in list(self.handles):
                self.unload(path, reason="shutdown")

    def status(self) -> list[dict]:
        with self.lock:
            return [{
                "model": h.path, "state": h.state, "engine": h.engine,
                "rss_mb": round(h.rss_mb, 1), "usage": h.usage_count,
                "load_s": h.load_s, "last_error": h.last_error,
            } for h in self.handles.values()]

    def shared_resources(self) -> dict:
        """Report confirmed sharing only; never claim reclaimable RAM is free."""
        with self.lock:
            active = [h for h in self.handles.values()
                      if h.state in ("ready", "busy")]
            binaries = []
            for h in active:
                if h.controller and h.controller.adapter:
                    binaries.append(h.controller.adapter.binary)
            return {
                "active_models": [h.path for h in active],
                "engine_binaries": sorted(set(str(b) for b in binaries)),
                "confirmed_weight_sharing": False,
                "notes": [
                    "shared libraries are mapped by the OS but are not counted "
                    "as guaranteed free RAM",
                    "mmap file pages are reclaimable, not available RAM; they "
                    "are not subtracted from resident usage",
                    "no cross-model tensor sharing is implemented in llama.cpp "
                    "without explicit support",
                ],
            }
