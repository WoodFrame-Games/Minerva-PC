"""MINERVA 2.0 validation suite.

Sections 1-8: controlled benchmarks (same context, 100-300 quality tests,
5-10 repeats, RSS/VmHWM/VmPeak, TTFT/prefill/decode, cold vs warm, multiple
models, long-run stability).

Sections 9-12: adaptive memory, safe context detection, peak-RAM prediction
and per-device mode selection.
"""
from __future__ import annotations

import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

from . import config, gguf, planner, probe as device, quality, runner, server_runner, store

DEFAULT_MODEL = str(config.MODELS_DIR / "qwen2.5-1.5b-instruct-Q4_K_M.gguf")


def _med(values: list[float]) -> float:
    return round(statistics.median(values), 3) if values else 0.0


def _cfg(info: dict, mem: dict, cpu: dict, ctx: int, *, engine: str,
         threads: int = 4, kv: str = "auto") -> dict:
    if engine == "baseline":
        cfg = planner.baseline_config(info, threads=threads)
        cfg["ctx"] = ctx
        cfg["mmap"] = True
        cfg["flash_attn"] = False
        cfg["kv_dtype"] = "f16"
    else:
        cfg = planner.make_plan(info, mem, cpu, ctx_request=ctx,
                                kv_dtype=kv, threads=threads)
    cfg["seed"] = 42
    cfg["timestamp"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return cfg


def _save(section: str, label: str, model: str, config: dict, metrics: dict) -> int:
    return store.save_validation(section, label, model, config, metrics)


# ---------------------------------------------------------------- 1-4, 7
def same_context(model: str = DEFAULT_MODEL, ctx: int = 2048,
                 repeats: int = 5, prompts: int = 4, threads: int = 4) -> dict:
    """1/3/4/7: identical context, repeats, RSS+HWM+Peak, one model set."""
    info = gguf.analyze(model)
    mem = device.memory_snapshot()
    cpu = device.cpu_info()
    cases = quality.prompts()[:prompts]
    bin_path = device.llama_bin()
    result = {}
    for engine in ("baseline", "MINERVA"):
        cfg = _cfg(info, mem, cpu, ctx, engine=engine, threads=threads)
        rows = []
        for rep in range(repeats):
            for prompt in cases:
                r = runner.run(cfg, prompt, bin_path=bin_path, n_predict=24,
                               label=f"v2/samectx/{engine}/r{rep}")
                r["quality"] = quality.score_run(r)
                store.save_run(r, r["quality"])
                rows.append(r)
        metrics = {
            "ctx": ctx, "repeats": repeats, "requests": len(rows),
            "rss_mb": _med([r["peak_rss_mb"] for r in rows]),
            "hwm_mb": _med([r["peak_hwm_mb"] for r in rows]),
            "vpeak_mb": _med([r["peak_vsize_mb"] for r in rows]),
            "gen_tps": _med([r["gen_tps"] for r in rows
                             if r.get("gen_tps") is not None]),
            "quality": quality.median_known(r["quality"] for r in rows),
            "quality_known": sum(1 for r in rows if r.get("quality") is not None),
            "quality_total": len(rows),
            "kv_dtype": cfg["kv_dtype"],
            "mmap": cfg.get("mmap", True),
            "fa": cfg.get("flash_attn", False),
        }
        result[engine] = metrics
        _save("same_context", engine, model, cfg, metrics)
        print(f"[samectx] {engine:<8} ctx={ctx} rss={metrics['rss_mb']} "
              f"hwm={metrics['hwm_mb']} peak={metrics['vpeak_mb']} "
              f"t/s={metrics['gen_tps']} q={quality.label(metrics['quality'], metrics['quality_known'], metrics['quality_total'])}")
    b, m = result["baseline"], result["MINERVA"]
    delta = ("n/a" if m["quality"] is None or b["quality"] is None
             else f"{m['quality'] - b['quality']:+.3f}")
    print(f"[samectx] RSS delta={m['rss_mb']-b['rss_mb']:+.1f} MB "
          f"(reduction {(1-m['rss_mb']/b['rss_mb'])*100:.1f}%) "
          f"speed={(m['gen_tps']/b['gen_tps']-1)*100:+.1f}% "
          f"quality={delta}")
    return result


def models_sweep(models: list[str] | None = None, *, ctx: int = 1024,
                 repeats: int = 5, prompts: int = 3) -> dict:
    """7: multiple GGUF models under identical context, warm server."""
    models = models or [
        str(config.MODELS_DIR / "qwen2.5-1.5b-instruct-q2_k.gguf"),
        str(config.MODELS_DIR / "qwen2.5-1.5b-instruct-Q4_K_M.gguf"),
        str(config.MODELS_DIR / "qwen2.5-1.5b-instruct-q5_k_m.gguf"),
        str(config.MODELS_DIR / "qwen2.5-1.5b-instruct-q8_0.gguf"),
        str(config.MODELS_DIR / "SmolLM2-135M-Instruct-Q4_K_M.gguf"),
    ]
    mem = device.memory_snapshot()
    cpu = device.cpu_info()
    cases = quality.prompts()[:prompts]
    result = {}
    for model in models:
        info = gguf.analyze(model)
        name = f"{info['quant']}/{Path(model).name}"
        for engine in ("baseline", "MINERVA"):
            cfg = _cfg(info, mem, cpu, ctx, engine=engine, threads=4)
            rows = server_runner.run_batch(
                cfg, cases, n_predict=16, repeats=repeats, stream=False,
                label=f"v2/models/{engine}/{info['quant']}")
            values = [{
                "rss": r["rss_mb"], "hwm": r["hwm_mb"], "peak": r["vpeak_mb"],
                "ttft": r["ttft_s"] or 0.0,
                "prefill": r["prompt_ms"] or 0.0,
                "decode": r["predicted_ms"] or 0.0,
                "q": quality.score_pair(r["prompt"], r["content"]),
            } for r in rows]
            metrics = {
                "model": name, "size_mb": info["size_mb"], "ctx": ctx,
                "repeats": repeats, "requests": len(rows),
                "rss_mb": _med([v["rss"] for v in values]),
                "hwm_mb": _med([v["hwm"] for v in values]),
                "vpeak_mb": _med([v["peak"] for v in values]),
                "ttft_s": _med([v["ttft"] for v in values]),
                "prefill_ms": _med([v["prefill"] for v in values]),
                "decode_ms": _med([v["decode"] for v in values]),
                "quality": quality.median_known(v["q"] for v in values),
                "quality_known": sum(1 for v in values if v["q"] is not None),
                "quality_total": len(values),
            }
            result[f"{name}/{engine}"] = metrics
            _save("models", f"{engine}/{info['quant']}", model, cfg, metrics)
            print(f"[models] {name:<50} {engine:<8} rss={metrics['rss_mb']} "
                  f"peak={metrics['vpeak_mb']} ttft={metrics['ttft_s']} "
                  f"q={metrics['quality']}")
    return result


# ---------------------------------------------------------------- 2, 5, 6
def quality_sweep(model: str | None = None, n: int = 200, repeats: int = 5,
                  n_predict: int = 12, ctx: int = 1024) -> dict:
    """2/3/5/6: 100-300 tests, repeats, TTFT, cold vs warm."""
    model = model or str(config.MODELS_DIR / "SmolLM2-135M-Instruct-Q4_K_M.gguf")
    info = gguf.analyze(model)
    mem = device.memory_snapshot()
    cpu = device.cpu_info()
    cases = [p for p, _ in quality.dataset(n)]
    result = {}
    for engine in ("baseline", "MINERVA"):
        for cold in (True, False):
            cfg = _cfg(info, mem, cpu, ctx, engine=engine, threads=4)
            # Cold mode restarts the server per request; use a representative
            # subset so 100-300 unique tests remain in the warm sweep.
            batch = cases[:min(20, len(cases))] if cold else cases
            reps = 2 if cold else repeats
            rows = server_runner.run_batch(
                cfg, batch, n_predict=n_predict, repeats=reps,
                stream=True, cold=cold,
                label=f"v2/quality/{engine}/{'cold' if cold else 'warm'}")
            scores = [quality.score_pair(r["prompt"], r["content"]) for r in rows]
            known = [x for x in scores if x is not None]
            metrics = {
                "engine": engine, "cold": cold, "tests": len(rows),
                "unique_prompts": len({r["prompt"] for r in rows}),
                "repeats": 2 if cold else repeats,
                "quality": round(sum(known) / len(known), 4) if known else None,
                "quality_known": len(known),
                "quality_total": len(rows),
                "ttft_s": _med([r["ttft_s"] or 0 for r in rows]),
                "prefill_ms": _med([r["prompt_ms"] or 0 for r in rows]),
                "decode_ms": _med([r["predicted_ms"] or 0 for r in rows]),
                "load_s": _med([r["load_s"] or 0 for r in rows]),
                "rss_mb": _med([r["rss_mb"] for r in rows]),
                "hwm_mb": _med([r["hwm_mb"] for r in rows]),
                "vpeak_mb": _med([r["vpeak_mb"] for r in rows]),
            }
            key = f"{engine}/{'cold' if cold else 'warm'}"
            result[key] = metrics
            _save("quality", key, model, cfg, metrics)
            print(f"[quality] {key:<20} n={len(rows)} q={metrics['quality']} "
                  f"ttft={metrics['ttft_s']} prefill={metrics['prefill_ms']} "
                  f"decode={metrics['decode_ms']} load={metrics['load_s']}")
    return result


def timings_detail(model: str = DEFAULT_MODEL, *, repeats: int = 5,
                   n_predict: int = 24, ctx: int = 1024) -> dict:
    """5/6: dedicated TTFT / prefill / decode comparison, cold and warm."""
    info = gguf.analyze(model)
    mem = device.memory_snapshot()
    cpu = device.cpu_info()
    cases = quality.prompts()[:4]
    result = {}
    for engine in ("baseline", "MINERVA"):
        for cold in (True, False):
            cfg = _cfg(info, mem, cpu, ctx, engine=engine, threads=4)
            rows = server_runner.run_batch(
                cfg, cases, n_predict=n_predict, repeats=repeats,
                stream=True, cold=cold,
                label=f"v2/timings/{engine}/{'cold' if cold else 'warm'}")
            metrics = {
                "cold": cold, "requests": len(rows),
                "load_s": _med([r["load_s"] or 0 for r in rows]),
                "ttft_s": _med([r["ttft_s"] or 0 for r in rows]),
                "prefill_ms": _med([r["prompt_ms"] or 0 for r in rows]),
                "decode_ms": _med([r["predicted_ms"] or 0 for r in rows]),
                "rss_mb": _med([r["rss_mb"] for r in rows]),
                "hwm_mb": _med([r["hwm_mb"] for r in rows]),
                "vpeak_mb": _med([r["vpeak_mb"] for r in rows]),
            }
            key = f"{engine}/{'cold' if cold else 'warm'}"
            result[key] = metrics
            _save("timings", key, model, cfg, metrics)
            print(f"[timings] {key:<20} load={metrics['load_s']} "
                  f"ttft={metrics['ttft_s']} prefill={metrics['prefill_ms']} "
                  f"decode={metrics['decode_ms']}")
    return result


# ---------------------------------------------------------------- 8
def soak(model: str | None = None, *, duration_s: int = 120,
         ctx: int = 1024) -> dict:
    """8: long-run stability, RSS growth and crash check."""
    model = model or str(config.MODELS_DIR / "SmolLM2-135M-Instruct-Q4_K_M.gguf")
    info = gguf.analyze(model)
    mem = device.memory_snapshot()
    cpu = device.cpu_info()
    cfg = _cfg(info, mem, cpu, ctx, engine="MINERVA", threads=4)
    srv = server_runner.Server(cfg)
    srv.start()
    from . import sysinfo
    history = []
    prompt = "Count slowly from 1 to 20."
    t0 = time.monotonic()
    try:
        while time.monotonic() - t0 < duration_s:
            srv.chat(prompt, n_predict=24, stream=False)
            mem = sysinfo.process_memory(srv.proc.pid)
            if mem is not None:
                history.append((round(time.monotonic() - t0, 2),
                                mem["rss_kb"] / 1024))
    finally:
        srv.stop()
    first = history[0][1] if history else 0.0
    last = history[-1][1] if history else 0.0
    metrics = {
        "duration_s": round(time.monotonic() - t0, 1),
        "requests": len(history), "rss_start_mb": round(first, 1),
        "rss_end_mb": round(last, 1), "rss_growth_mb": round(last - first, 1),
        "rss_max_mb": round(max((v for _, v in history), default=0), 1),
        "crashed": srv.proc.poll() is not None,
        **srv.metrics(),
    }
    _save("soak", f"{duration_s}s", model, cfg, metrics)
    print(f"[soak] requests={metrics['requests']} "
          f"RSS {first:.1f} -> {last:.1f} MB "
          f"(growth {metrics['rss_growth_mb']:+.1f}) max={metrics['rss_max_mb']}")
    return metrics


# ---------------------------------------------------------------- 9-12
def _features(info: dict, cfg: dict) -> list[float]:
    kv = cfg.get("kv_dtype", "f16")
    if kv == "auto":
        kv = "f16"
    return [
        1.0,
        info["size_mb"],
        gguf.kv_mb(info, int(cfg.get("ctx", 2048)), kv),
        1.0 if not cfg.get("mmap", True) else 0.0,
        1.0 if cfg.get("flash_attn") else 0.0,
        float(cfg.get("threads", 4)),
    ]


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        a[col], a[pivot] = a[pivot], a[col]
        b[col], b[pivot] = b[pivot], b[col]
        div = a[col][col]
        if abs(div) < 1e-12:
            continue
        for j in range(col, n):
            a[col][j] /= div
        b[col] /= div
        for r in range(n):
            if r == col:
                continue
            factor = a[r][col]
            for j in range(col, n):
                a[r][j] -= factor * a[col][j]
            b[r] -= factor * b[col]
    return b


def fit_peak_model() -> dict:
    """11: fit peak-RSS predictor from every successful measured run."""
    rows = store.query(
        "SELECT model, config, peak_rss_mb FROM runs "
        "WHERE ok=1 AND peak_rss_mb IS NOT NULL"
    )
    X, y, meta = [], [], []
    cache: dict[str, dict] = {}
    for row in rows:
        cfg = json.loads(row["config"])
        path = cfg.get("model", row["model"])
        if path not in cache:
            try:
                cache[path] = gguf.analyze(path)
            except Exception:
                continue
        X.append(_features(cache[path], cfg))
        y.append(float(row["peak_rss_mb"]))
        meta.append(path)
    if len(X) < 6:
        raise RuntimeError(f"not enough measured runs: {len(X)}")
    n = len(X[0])
    a = [[sum(x[i] * x[j] for x in X) for j in range(n)] for i in range(n)]
    b = [sum(x[i] * yy for x, yy in zip(X, y)) for i in range(n)]
    coef = _solve(a, b)
    preds = [sum(c * v for c, v in zip(coef, x)) for x in X]
    errors = [abs(p - yy) for p, yy in zip(preds, y)]
    mean = statistics.mean(y)
    ss_tot = sum((yy - mean) ** 2 for yy in y)
    ss_res = sum((p - yy) ** 2 for p, yy in zip(preds, y))
    metrics = {
        "samples": len(X),
        "coefficients": [round(c, 4) for c in coef],
        "terms": ["intercept", "model_mb", "kv_mb", "no_mmap",
                  "flash_attn", "threads"],
        "mae_mb": round(statistics.mean(errors), 1),
        "rmse_mb": round(math.sqrt(sum(e * e for e in errors) / len(errors)), 1),
        "r2": round(1 - ss_res / ss_tot, 4) if ss_tot else 0.0,
    }
    _save("predict", "linear-peak-rss", "all", {}, metrics)
    print("[predict]", json.dumps(metrics, ensure_ascii=False))
    return metrics


def predict_peak(info: dict, cfg: dict, coef: list[float] | None = None) -> float:
    if coef is None:
        coef = fit_peak_model()["coefficients"]
    return sum(c * v for c, v in zip(coef, _features(info, cfg)))


def safe_context(model: str = DEFAULT_MODEL, *, reserve_mb: int = 256,
                 safety: float = 0.9, coef: list[float] | None = None) -> dict:
    """10: binary search the largest context predicted to fit RAM."""
    info = gguf.analyze(model)
    mem = device.memory_snapshot()
    cpu = device.cpu_info()
    budget = (mem["available_mb"] - reserve_mb) * safety
    base_cfg = _cfg(info, mem, cpu, 2048, engine="MINERVA", threads=4)
    if coef is None:
        coef = fit_peak_model()["coefficients"]
    lo, hi = 128, info["context_length"]
    while lo < hi:
        mid = (lo + hi + 1) // 2
        cfg = dict(base_cfg, ctx=mid)
        if predict_peak(info, cfg, coef) <= budget:
            lo = mid
        else:
            hi = mid - 1
    metrics = {
        "model": info["path"], "model_mb": info["size_mb"],
        "available_mb": mem["available_mb"], "budget_mb": round(budget, 1),
        "safe_ctx": lo, "predicted_rss_mb": round(
            predict_peak(info, dict(base_cfg, ctx=lo), coef), 1),
        "model_ctx": info["context_length"],
    }
    _save("safe_context", info["quant"], model, base_cfg, metrics)
    print(f"[safe_ctx] {info['quant']:<8} budget={budget:.0f} MB "
          f"safe_ctx={lo} predicted={metrics['predicted_rss_mb']} MB")
    return metrics


def select_mode(model: str = DEFAULT_MODEL, *, reserve_mb: int = 256,
                safety: float = 0.9) -> dict:
    """9/12: adaptive mode choice from predicted RAM + measured speed."""
    info = gguf.analyze(model)
    mem = device.memory_snapshot()
    cpu = device.cpu_info()
    budget = (mem["available_mb"] - reserve_mb) * safety
    coef = fit_peak_model()["coefficients"]
    rows = store.query(
        "SELECT config, gen_tps, quality, peak_rss_mb FROM runs "
        "WHERE ok=1 AND model=? AND gen_tps IS NOT NULL", (model,)
    )
    options = {}
    for row in rows:
        cfg = json.loads(row["config"])
        key = (cfg.get("kv_dtype"), bool(cfg.get("flash_attn")),
               cfg.get("mmap", True), cfg.get("threads"), cfg.get("ctx"))
        options.setdefault(key, []).append(row)
    ranked = []
    for key, group in options.items():
        kv, fa, mmap, threads, ctx = key
        cfg = dict(_cfg(info, mem, cpu, ctx or 2048, engine="MINERVA",
                        threads=threads or 4))
        cfg.update({"kv_dtype": kv, "flash_attn": fa, "mmap": mmap})
        predicted = predict_peak(info, cfg, coef)
        tps = _med([g["gen_tps"] for g in group])
        q = quality.median_known(g["quality"] for g in group)
        ranked.append({
            "kv": kv, "fa": fa, "mmap": mmap, "threads": threads,
            "ctx": ctx, "predicted_rss_mb": round(predicted, 1),
            "measured_rss_mb": _med([g["peak_rss_mb"] for g in group]),
            "gen_tps": tps, "quality": q,
            "fits": predicted <= budget,
        })
    ranked.sort(key=lambda r: (r["fits"], r["gen_tps"], r["quality"] or 0.0),
                reverse=True)
    # Prefer the lowest predicted RAM among configs within 10% of best speed.
    viable = [r for r in ranked if r["fits"]]
    best = {}
    if viable:
        top_tps = max(r["gen_tps"] for r in viable)
        near = [r for r in viable if r["gen_tps"] >= 0.9 * top_tps]
        best = min(near, key=lambda r: r["predicted_rss_mb"])
    metrics = {"budget_mb": round(budget, 1), "best": best,
               "options": ranked[:12]}
    _save("select", info["quant"], model, {}, metrics)
    print("[select] budget", metrics["budget_mb"], "best", json.dumps(best))
    return metrics


def report(limit: int = 50) -> None:
    rows = store.query(
        "SELECT id, section, label, metrics FROM validation "
        "ORDER BY id DESC LIMIT ?", (limit,)
    )
    for r in rows:
        m = json.loads(r["metrics"])
        compact = {k: v for k, v in m.items()
                   if k in ("rss_mb", "hwm_mb", "vpeak_mb", "ttft_s",
                            "prefill_ms", "decode_ms", "quality", "safe_ctx",
                            "r2", "mae_mb", "rss_growth_mb")}
        print(f"{r['id']:>3} {r['section']:<14} {r['label']:<24} "
              f"{json.dumps(compact, ensure_ascii=False)}")
