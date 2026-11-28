"""Stage 6.0/8: single-vs-multi model validation and multi-model soak."""
from __future__ import annotations

import json
import statistics
import time

from . import lifecycle, store, task_scheduler

MODELS_DIR = str(__import__("pathlib").Path.home() / "models")
SMALL = MODELS_DIR + "/SmolLM2-135M-Instruct-Q4_K_M.gguf"
MEDIUM = MODELS_DIR + "/Qwen3-0.6B-Q4_K_M.gguf"
LARGE = MODELS_DIR + "/qwen2.5-1.5b-instruct-Q4_K_M.gguf"
PROMPT = "What is 2+2? Answer with just the number."


def _med(xs):
    return round(statistics.median(xs), 3) if xs else 0.0


def single_vs_multi(*, repeats: int = 3) -> dict:
    result = {}
    for label, models in (("single", [SMALL]), ("multi", [SMALL, MEDIUM])):
        manager = lifecycle.LifecycleManager()
        loads, switches, rss, tps, errors = [], [], [], [], []
        try:
            for i in range(repeats):
                for model in models:
                    t0 = time.monotonic()
                    try:
                        r = manager.generate(model, PROMPT, n_predict=12)
                    except Exception as exc:
                        errors.append(str(exc))
                        continue
                    switches.append(round(time.monotonic() - t0, 2))
                    if r.get("ok"):
                        m = r["metrics"]
                        tps.append(m.get("tps") or 0)
                        rss.append(sum(
                            h.rss_mb for h in manager.handles.values()
                            if h.state in ("ready", "busy")))
                    h = manager.handles[model]
                    if h.load_s is not None:
                        loads.append(h.load_s)
        finally:
            manager.close_all()
        metrics = {
            "models": models, "requests": repeats * len(models),
            "switch_latency_s": _med(switches), "load_s": _med(loads),
            "rss_mb": _med(rss), "tps": _med(tps), "errors": len(errors),
            "states": manager.status(),
        }
        result[label] = metrics
        store.save_validation("lifecycle", label, ",".join(models),
                              {}, metrics)
        print(f"[lifecycle] {label:<7} switch={metrics['switch_latency_s']}s "
              f"load={metrics['load_s']}s RSS={metrics['rss_mb']} "
              f"t/s={metrics['tps']} errors={metrics['errors']}")
    return result


def eviction_test() -> dict:
    """Force eviction by loading a large model into a small budget."""
    manager = lifecycle.LifecycleManager()
    decisions = []
    try:
        manager.generate(SMALL, PROMPT, n_predict=8)
        manager.generate(MEDIUM, PROMPT, n_predict=8)
        before = manager.status()
        decision = manager.scheduler.schedule(
            __import__("minerva.model_catalog", fromlist=["describe"]).describe(
                LARGE),
            __import__("minerva.model_registry", fromlist=["recommended_config"])
            .recommended_config(LARGE, "llama-server", ctx=512),
            "llama-server", list(manager.handles.values()),
        )
        decisions.append(decision)
        try:
            manager.load(LARGE, engine="llama-server", ctx=512)
            loaded = True
        except MemoryError as exc:
            loaded = False
        after = manager.status()
    finally:
        manager.close_all()
    metrics = {
        "before": before, "after": after, "decision": decisions[0],
        "large_loaded": loaded,
    }
    store.save_validation("eviction", "large-after-small", LARGE, {}, metrics)
    print(f"[eviction] decision={decisions[0]['actions']} "
          f"large_loaded={loaded} "
          f"after={[h['state'] for h in after]}")
    return metrics


def soak(*, duration_s: int = 300) -> dict:
    manager = lifecycle.LifecycleManager()
    scheduler = task_scheduler.TaskScheduler()
    for i in range(12):
        scheduler.add(SMALL if i % 2 == 0 else MEDIUM, PROMPT,
                      priority=i % 3, n_predict=8)
    t0 = time.monotonic()
    rows = []
    try:
        while time.monotonic() - t0 < duration_s:
            results = scheduler.run(manager, max_tasks=4)
            for r in results:
                rows.append({
                    "ok": r.get("ok", False),
                    "model": r.get("task_model"),
                    "rss": sum(h.rss_mb for h in manager.handles.values()
                               if h.state in ("ready", "busy")),
                })
            if not scheduler.tasks:
                for i in range(12):
                    scheduler.add(SMALL if i % 2 == 0 else MEDIUM, PROMPT,
                                  priority=i % 3, n_predict=8)
            if len(rows) % 20 == 0 and rows:
                print(f"[soak6] t={round(time.monotonic()-t0,1)}s "
                      f"requests={len(rows)} ok={sum(r['ok'] for r in rows)}",
                      flush=True)
    finally:
        manager.close_all()
    ok = [r for r in rows if r["ok"]]
    metrics = {
        "duration_s": round(time.monotonic() - t0, 1),
        "requests": len(rows), "ok": len(ok),
        "errors": len(rows) - len(ok),
        "rss_start_mb": round(ok[0]["rss"], 1) if ok else 0.0,
        "rss_end_mb": round(ok[-1]["rss"], 1) if ok else 0.0,
        "rss_growth_mb": round(
            (ok[-1]["rss"] - ok[0]["rss"]) if len(ok) > 1 else 0.0, 1),
        "rss_max_mb": round(max((r["rss"] for r in ok), default=0), 1),
        "final_states": manager.status(),
    }
    store.save_validation("soak6", "multi-model", ",".join([SMALL, MEDIUM]),
                          {}, metrics)
    print(f"[soak6] DONE {json.dumps({k:v for k,v in metrics.items() if k!='final_states'})}")
    return metrics


def report(limit: int = 40) -> None:
    for table in ("lifecycle_events", "model_usage", "memory_schedule",
                  "model_registry"):
        print(f"--- {table}: "
              f"{store.query(f'SELECT COUNT(*) n FROM {table}')[0]['n']} rows")
    for r in store.query(
            "SELECT label, metrics FROM validation "
            "WHERE section IN ('lifecycle','eviction','soak6') "
            "ORDER BY id DESC LIMIT ?", (limit,)):
        m = json.loads(r["metrics"])
        print(f"{r['label']:<20} {json.dumps({k: m[k] for k in ('switch_latency_s','load_s','rss_mb','tps','errors','large_loaded','requests','ok','rss_growth_mb') if k in m}, ensure_ascii=False)}")
