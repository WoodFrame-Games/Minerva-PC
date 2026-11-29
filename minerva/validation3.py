"""MINERVA 3.0 validation: unfamiliar models, long runs, tuned comparison."""
from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

from . import controller, gguf, monitor, predictor, quality, server_runner, store

HOME = Path.home()
MODELS = HOME / "models"
UNFAMILIAR = [
    str(MODELS / "Qwen3-0.6B-Q4_K_M.gguf"),
    str(MODELS / "gemma-3-1b-it-Q4_K_M.gguf"),
    str(MODELS / "Llama-3.2-1B-Instruct-Q4_K_M.gguf"),
]


def _med(xs: list[float]) -> float:
    return round(statistics.median(xs), 3) if xs else 0.0


def _save(label: str, model: str, cfg: dict, metrics: dict,
          section: str = "validation3") -> int:
    return store.save_validation(section, label, model, cfg, metrics)


def unfamiliar(models: list[str] | None = None, *, prompts: int = 4,
               repeats: int = 3) -> dict:
    """Stage 6: evaluate on models absent from predictor training.

    Predictions are computed BEFORE the new measurements are added to `runs`.
    """
    models = models or UNFAMILIAR
    cases = quality.prompts()[:prompts]
    result = {}
    for model in models:
        if not Path(model).is_file():
            print(f"[unfamiliar] skip missing {model}")
            continue
        info = gguf.analyze(model)
        ctrl = controller.AdaptiveController(model, max_restarts=1)
        cfg = dict(ctrl.config)
        prediction = predictor.predict_peak(info, cfg)  # before saving runs
        rows = []
        try:
            for rep in range(repeats):
                for prompt in cases:
                    r = ctrl.generate(prompt, n_predict=20, stream=False)
                    rows.append(r)
                    if r.get("ok"):
                        m = r["metrics"]
                        store.save_run({
                            "engine": "MINERVA3", "model": model,
                            "quant": info["quant"], "config": cfg,
                            "peak_rss_mb": m.get("actual_mb"),
                            "gen_tps": m.get("tps"),
                            "ok": True,
                        }, m.get("quality"))
        finally:
            ctrl.close()
        ok = [r for r in rows if r.get("ok")]
        actual_rss = _med([r["metrics"]["actual_mb"] for r in ok])
        metrics = {
            "model": info["path"], "arch": info["architecture"],
            "quant": info["quant"], "params_b": info["params_b"],
            "kv_heads": info["kv_heads"], "head_dim": info["head_dim"],
            "model_ctx": info["context_length"],
            "ctx": cfg.get("ctx"), "kv": cfg.get("kv_dtype"),
            "requests": len(rows), "ok": len(ok),
            "quality": quality.median_known(r["metrics"]["quality"] for r in ok),
            "rss_mb": _med([r["metrics"]["actual_mb"] for r in ok]),
            "tps": _med([r["metrics"]["tps"] for r in ok]),
            "restarts": ctrl.restarts, "errors": sum(
                1 for r in rows if not r.get("ok")),
            "predicted_mb": prediction["conservative_mb"],
            "predicted_point_mb": prediction["point_mb"],
            "prediction_model": prediction["model"],
            "actual_mb": actual_rss,
            "prediction_error_mb": round(
                prediction["conservative_mb"] - actual_rss, 1),
            "conservative_ok": prediction["conservative_mb"] >= actual_rss,
        }
        result[info["architecture"] + "/" + info["quant"]] = metrics
        _save(f"unfamiliar/{info['quant']}", model, cfg, metrics)
        print(f"[unfamiliar] {info['architecture']:<10} {info['quant']:<8} "
              f"ctx={cfg.get('ctx')} ok={len(ok)}/{len(rows)} "
              f"RSS={metrics['rss_mb']} pred={metrics['predicted_mb']} "
              f"q={metrics['quality']}")
    return result


def _memory_hog(mb: int, seconds: int) -> subprocess.Popen:
    code = (
        "import time,sys\n"
        f"b=bytearray({int(mb)}*1024*1024)\n"
        "for i in range(0,len(b),4096): b[i]=1\n"
        f"time.sleep({seconds})\n"
    )
    return subprocess.Popen([sys.executable, "-c", code],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)


def stress(model: str | None = None, *, duration_s: int = 1800,
           change_ctx: bool = True, hog_mb: int = 250) -> dict:
    """Stage 7: long run with ctx changes and simulated RAM pressure."""
    model = model or str(MODELS / "SmolLM2-135M-Instruct-Q4_K_M.gguf")
    ctrl = controller.AdaptiveController(model, max_restarts=2)
    prompt = "Count slowly from 1 to 20."
    t0 = time.monotonic()
    samples = []
    hogs: list[subprocess.Popen] = []
    iteration = 0

    def checkpoint(partial: bool = True) -> None:
        done = [s for s in samples if s["ok"]]
        metrics = {
            "duration_s": round(time.monotonic() - t0, 1),
            "requests": len(samples), "ok": len(done),
            "rss_start_mb": round(done[0]["rss"], 1) if done else 0.0,
            "rss_end_mb": round(done[-1]["rss"], 1) if done else 0.0,
            "rss_growth_mb": round(
                (done[-1]["rss"] - done[0]["rss"]) if len(done) > 1 else 0.0, 1),
            "rss_max_mb": round(max((s["rss"] for s in done), default=0), 1),
            "hwm_max_mb": round(max((s["hwm"] for s in done), default=0), 1),
            "vpeak_max_mb": round(max((s["vpeak"] for s in done), default=0), 1),
            "tps_median": _med([s["tps"] for s in done]),
            "quality_median": _med([s["quality"] for s in done
                                    if s["quality"] is not None]),
            "restarts": ctrl.restarts,
            "errors": len(samples) - len(done),
            "partial": partial,
        }
        _save(f"stress/{int(metrics['duration_s'])}s{'-part' if partial else ''}",
              model, ctrl.config, metrics)
    try:
        while time.monotonic() - t0 < duration_s:
            iteration += 1
            hogs = [h for h in hogs if h.poll() is None]
            # Simulate a drop in available RAM every third iteration.
            if iteration % 3 == 1:
                hogs.append(_memory_hog(hog_mb, min(60, max(5, duration_s // 10))))
                ctrl._event("warn", f"simulated RAM pressure +{hog_mb} MB")
            if change_ctx and iteration % 4 == 0:
                cheaper = ctrl._recommend(force_cheaper=True)
                ctrl._stop()
                ctrl.config = cheaper
                ctrl._start()
                ctrl._event("info", f"context changed to {cheaper.get('ctx')}")
            r = ctrl.generate(prompt, n_predict=16, stream=False)
            m = r.get("metrics", {})
            samples.append({
                "t": round(time.monotonic() - t0, 1),
                "rss": m.get("actual_mb") or 0.0,
                "hwm": m.get("vmhwm_mb") or 0.0,
                "vpeak": m.get("vmpeak_mb") or 0.0,
                "tps": m.get("tps") or 0.0,
                "ok": bool(r.get("ok")),
                "restarts": ctrl.restarts,
                "quality": m.get("quality"),
            })
            if iteration % 10 == 0:
                print(f"[stress] t={samples[-1]['t']}s rss={samples[-1]['rss']} "
                      f"ok={sum(s['ok'] for s in samples)}/{len(samples)} "
                      f"restarts={ctrl.restarts}", flush=True)
                checkpoint(partial=True)
    finally:
        for h in hogs:
            if h.poll() is None:
                h.terminate()
        ctrl.close()
    checkpoint(partial=False)
    ok = [s for s in samples if s["ok"]]
    metrics = {
        "duration_s": round(time.monotonic() - t0, 1),
        "requests": len(samples), "ok": len(ok),
        "rss_start_mb": round(ok[0]["rss"], 1) if ok else 0.0,
        "rss_end_mb": round(ok[-1]["rss"], 1) if ok else 0.0,
        "rss_growth_mb": round(
            (ok[-1]["rss"] - ok[0]["rss"]) if len(ok) > 1 else 0.0, 1),
        "rss_max_mb": round(max((s["rss"] for s in ok), default=0), 1),
        "hwm_max_mb": round(max((s["hwm"] for s in ok), default=0), 1),
        "vpeak_max_mb": round(max((s["vpeak"] for s in ok), default=0), 1),
        "tps_median": _med([s["tps"] for s in ok]),
        "quality_median": _med([s["quality"] for s in ok
                                if s["quality"] is not None]),
        "restarts": ctrl.restarts, "errors": len(samples) - len(ok),
    }
    _save(f"stress/{int(duration_s)}s", model, ctrl.config, metrics)
    print(f"[stress] DONE {json.dumps(metrics)}", flush=True)
    return metrics


def compare_tuned(model: str | None = None, *, ctx: int = 2048,
                  prompts: int = 4, repeats: int = 5) -> dict:
    """Stage 9: same model/ctx/prompts/gen params, tuned static vs adaptive."""
    model = model or str(MODELS / "qwen2.5-1.5b-instruct-Q4_K_M.gguf")
    info = gguf.analyze(model)
    mem = monitor.monitor_command()
    cases = quality.prompts()[:prompts]
    tuned = {
        "model": model, "ctx": ctx, "kv_dtype": "f16", "flash_attn": True,
        "mmap": True, "threads": max(2, min(4, mem["cores"])),
        "threads_batch": max(2, min(4, mem["cores"])),
        "batch": 512, "ubatch": 128, "seed": 42,
    }
    ctrl = controller.AdaptiveController(model, max_restarts=2)
    adaptive = dict(ctrl.config)
    adaptive["ctx"] = ctx  # same context for a fair comparison
    adaptive["threads"] = tuned["threads"]
    adaptive["threads_batch"] = tuned["threads"]
    ctrl.config = adaptive
    output = {}
    for label, cfg in (("tuned_llama", tuned), ("MINERVA3", adaptive)):
        for cold in (True, False):
            rows = server_runner.run_batch(
                cfg, cases, n_predict=20, repeats=repeats,
                stream=True, cold=cold, label=f"v3/compare/{label}/{cold}")
            metrics = {
                "cold": cold, "requests": len(rows),
                "rss_mb": _med([r["rss_mb"] for r in rows]),
                "hwm_mb": _med([r["hwm_mb"] for r in rows]),
                "vpeak_mb": _med([r["vpeak_mb"] for r in rows]),
                "ttft_s": _med([r["ttft_s"] or 0 for r in rows]),
                "prefill_ms": _med([r["prompt_ms"] or 0 for r in rows]),
                "decode_ms": _med([r["predicted_ms"] or 0 for r in rows]),
                "tps": _med([
                    (r.get("predicted_n") or 0)
                    / max(0.001, (r.get("predicted_ms") or 1) / 1000)
                    for r in rows]),
                "load_s": _med([r["load_s"] or 0 for r in rows]),
                "quality": quality.median_known(
                    quality.score_pair(r["prompt"], r["content"]) for r in rows),
                "predicted_mb": predictor.predict_peak(info, cfg)["conservative_mb"],
            }
            key = f"{label}/{'cold' if cold else 'warm'}"
            output[key] = metrics
            _save(f"compare/{key}", model, cfg, metrics)
            store.save_metrics3("compare3", model, cfg, metrics)
            print(f"[compare] {key:<24} RSS={metrics['rss_mb']} "
                  f"TTFT={metrics['ttft_s']} tps={metrics['tps']} "
                  f"q={metrics['quality']}")
    ctrl.close()
    return output


def report(limit: int = 40) -> None:
    for r in store.query(
            "SELECT id, label, metrics FROM validation "
            "WHERE section IN ('validation3','predictor_eval','guard') "
            "ORDER BY id DESC LIMIT ?", (limit,)):
        m = json.loads(r["metrics"])
        keys = ("rss_mb", "rss_growth_mb", "peak", "tps", "tps_median",
                "ttft_s", "quality", "ok", "errors", "restarts",
                "predicted_mb", "conservative_ok", "best", "mae_mb",
                "r2", "risk_ratio", "duration_s", "partial", "arch")
        compact = {k: m[k] for k in keys if k in m}
        print(f"{r['id']:>4} {r['label']:<30} {json.dumps(compact)}")
    print("--- events (last 12) ---")
    for e in store.query("SELECT level, message FROM events ORDER BY id DESC LIMIT 12"):
        print(f"  {e['level']:<5} {e['message'][:100]}")
