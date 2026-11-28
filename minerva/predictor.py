"""Stage 5: peak-RAM predictor with leakage-free holdout evaluation.

Compares linear, linear-with-interactions, kNN and a constant baseline.
Holdout is leave-one-model-out, so no test model participates in training.
"""
from __future__ import annotations

import json
import math
import statistics

from . import gguf, hardware, store

FEATURE_NAMES = [
    "intercept", "model_mb", "params_b", "kv_mb", "ctx_k",
    "no_mmap", "flash_attn", "threads", "batch_k", "available_mb",
    "engine_cli", "engine_ollama", "cores", "freq_khz", "thermal_hot",
    "hw_known",
]
ENGINE_FLAGS = {"llama-server": (0.0, 0.0), "llama-cli": (1.0, 0.0),
                "ollama": (0.0, 1.0)}


def _kv_mb_effective(info: dict, ctx: int, dtype: str) -> float:
    """Conservative KV estimate.

    Gemma 3 mixes sliding-window and full-attention layers. Without an
    explicit per-layer map we MUST budget as if all layers use full ctx;
    assuming the window everywhere underestimates memory and risks OOM.
    """
    return gguf.kv_mb(info, int(ctx), dtype)


def features(info: dict, cfg: dict, available_mb: float = 0.0,
             engine: str = "llama-server",
             hw: dict | None = None) -> list[float]:
    kv = cfg.get("kv_dtype", "f16")
    if kv == "auto":
        kv = "f16"
    ctx = int(cfg.get("ctx", 2048) or 2048)
    return [
        1.0,
        info["size_mb"],
        info.get("params_b", 0.0),
        _kv_mb_effective(info, ctx, kv),
        ctx / 1000.0,
        1.0 if not cfg.get("mmap", True) else 0.0,
        1.0 if cfg.get("flash_attn") else 0.0,
        float(cfg.get("threads", 4)),
        float(cfg.get("batch", 512)) / 1000.0,
        available_mb,
        *ENGINE_FLAGS.get(engine, (0.0, 0.0)),
        float((hw or {}).get("cores", 0) or 0),
        float((hw or {}).get("freq_mhz", 0) or 0) / 1000.0,
        1.0 if str((hw or {}).get("thermal_status", "")).startswith(
            ("thermal", "hot")) else 0.0,
        1.0 if (hw or {}).get("cores", 0) else 0.0,
    ]


def _solve(a: list[list[float]], b: list[float], ridge: float = 1e-6) -> list[float]:
    n = len(b)
    trace = sum(a[i][i] for i in range(n)) or 1.0
    for i in range(n):
        a[i][i] += ridge * trace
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


def _fit_linear(X: list[list[float]], y: list[float],
                interactions: bool = False) -> list[float]:
    rows = [list(x) for x in X]
    if interactions:
        for x in rows:
            x.extend([x[1] * x[5], x[3] * x[6], x[4] * x[7]])
    n = len(rows[0])
    a = [[sum(r[i] * r[j] for r in rows) for j in range(n)] for i in range(n)]
    b = [sum(r[i] * yy for r, yy in zip(rows, y)) for i in range(n)]
    return _solve(a, b)


def _predict_linear(coef: list[float], x: list[float],
                    interactions: bool = False) -> float:
    row = list(x)
    if interactions:
        row.extend([x[1] * x[5], x[3] * x[6], x[4] * x[7]])
    return sum(c * v for c, v in zip(coef, row))


def _scale(X: list[list[float]]) -> tuple[list[list[float]], list[float], list[float]]:
    cols = list(zip(*X))
    lo = [min(c) for c in cols]
    hi = [max(c) for c in cols]
    span = [(h - l) or 1.0 for l, h in zip(lo, hi)]
    return [[(v - l) / s for v, l, s in zip(row, lo, span)] for row in X], lo, span


def _fit_knn(X: list[list[float]], y: list[float], k: int = 5):
    xs, lo, span = _scale(X)
    return xs, lo, span, y


def _predict_knn(model, x: list[float]) -> float:
    xs, lo, span, y = model
    q = [(v - l) / s for v, l, s in zip(x, lo, span)]
    dist = [(math.dist(q, row), yy) for row, yy in zip(xs, y)]
    dist.sort(key=lambda t: t[0])
    near = dist[:5]
    weights = [1 / (d + 1e-3) for d, _ in near]
    return sum(w * yy for w, (_, yy) in zip(weights, near)) / sum(weights)


def load_samples() -> list[dict]:
    rows = store.query(
        "SELECT model, config, engine, peak_rss_mb, min_available_mb, "
        "cores, freq_mhz, thermal_status FROM runs "
        "WHERE ok=1 AND peak_rss_mb IS NOT NULL"
    )
    cache: dict[str, dict] = {}
    out = []
    for row in rows:
        cfg = json.loads(row["config"])
        path = cfg.get("model") or row["model"]
        if path not in cache:
            try:
                cache[path] = gguf.analyze(path)
            except Exception:
                continue
        engine = row.get("engine") or "llama-server"
        hw = {"cores": row.get("cores") or 0,
              "freq_mhz": row.get("freq_mhz") or 0,
              "thermal_status": row.get("thermal_status") or ""}
        out.append({
            "model": path, "engine": engine,
            "base": _simple_base(cache[path], cfg, engine),
            "x": features(cache[path], cfg,
                          row.get("min_available_mb") or 0.0, engine, hw),
            "y": float(row["peak_rss_mb"]),
            "cfg": cfg,
        })
    return out


def _metrics(pairs: list[tuple[float, float]]) -> dict:
    err = [p - y for p, y in pairs]
    abs_err = [abs(e) for e in err]
    ys = [y for _, y in pairs]
    mean = statistics.mean(ys)
    ss_tot = sum((y - mean) ** 2 for y in ys)
    ss_res = sum((p - y) ** 2 for p, y in pairs)
    return {
        "n": len(pairs),
        "mae_mb": round(statistics.mean(abs_err), 1),
        "rmse_mb": round(math.sqrt(sum(e * e for e in err) / len(err)), 1),
        "r2": round(1 - ss_res / ss_tot, 4) if ss_tot else 0.0,
        "underestimates": sum(1 for e in err if e < 0),
        "p95_error_mb": round(sorted(abs_err)[int(0.95 * (len(abs_err) - 1))], 1),
        "max_underestimate_mb": round(-min(min(err), 0), 1),
    }


def _simple_base(info: dict, cfg: dict, engine: str) -> float:
    from . import planner
    kv = cfg.get("kv_dtype", "f16")
    if kv == "auto":
        kv = "f16"
    return (info["size_mb"] + _kv_mb_effective(info, int(cfg.get("ctx", 2048)), kv)
            + planner.COMPUTE_OVERHEAD_MB + ENGINE_OVERHEAD_MB.get(engine, 0.0))


def _simple_predict(info: dict, cfg: dict, engine: str,
                    calibration: float) -> float:
    return _simple_base(info, cfg, engine) * calibration


def evaluate() -> dict:
    """Leave-one-model-out evaluation; returns per-model and aggregate metrics."""
    data = load_samples()
    groups: dict[tuple[str, str], list[dict]] = {}
    for s in data:
        groups.setdefault(s["model"], []).append(s)
    if len(groups) < 2:
        # Fresh install: no measurements yet. Report an empty evaluation and
        # let the caller fall back to the analytic estimator (see fit_final).
        report = {
            "samples": len(data), "groups": len(groups), "models": len(groups),
            "features": FEATURE_NAMES, "aggregate": {}, "per_model": {},
            "predictions": {n: {} for n in
                            ("linear", "interaction", "knn", "constant")},
            "best": "analytic",
            "protocol": "insufficient data; analytic fallback used",
        }
        store.save_validation("predictor_eval", "analytic", "all", {}, report)
        return report

    names = ("linear", "interaction", "knn", "constant", "simple")
    predictions: dict[str, dict[str, list[tuple[float, float]]]] = {
        name: {} for name in names
    }
    per_model: dict[str, dict[str, dict]] = {}
    for held, test in groups.items():
        train = [s for m, rows in groups.items() if m != held for s in rows]
        if len(train) < 6:
            continue
        X = [s["x"] for s in train]
        y = [s["y"] for s in train]
        lin = _fit_linear(X, y)
        inter = _fit_linear(X, y, interactions=True)
        knn = _fit_knn(X, y)
        median = statistics.median(y)
        ratios = [yy / max(1.0, s["base"])
                  for s, yy in zip(train, y)]
        calibration = statistics.median(ratios) if ratios else 1.0

        def predict_one(s: dict) -> dict[str, float]:
            return {
                "linear": _predict_linear(lin, s["x"]),
                "interaction": _predict_linear(inter, s["x"], interactions=True),
                "knn": _predict_knn(knn, s["x"]),
                "constant": median,
                "simple": s["base"] * calibration,
            }

        for name in names:
            predictions[name][held] = [
                (predict_one(s)[name], s["y"]) for s in test
            ]
        per_model[held] = {
            name: _metrics(predictions[name][held]) for name in names
        }

    aggregate = {}
    for name, by_model in predictions.items():
        pairs = [pair for rows in by_model.values() for pair in rows]
        if pairs:
            aggregate[name] = _metrics(pairs)

    if not aggregate:
        # Two tiny groups are not enough for a holdout comparison: every
        # fold was skipped because its training set had <6 samples.
        report = {
            "samples": len(data), "groups": len(groups), "models": len(groups),
            "features": FEATURE_NAMES, "aggregate": {}, "per_model": {},
            "predictions": {n: {} for n in
                            ("linear", "interaction", "knn", "constant")},
            "best": "analytic",
            "protocol": "insufficient data; analytic fallback used",
        }
        store.save_validation("predictor_eval", "analytic", "all", {}, report)
        return report
    best = min(aggregate, key=lambda n: aggregate[n]["mae_mb"])
    def key_name(k) -> str:
        return "|".join(k) if isinstance(k, tuple) else str(k)

    def flat(d: dict) -> dict:
        return {key_name(k): v for k, v in d.items()}
    report = {
        "samples": len(data), "models": len(groups),
        "features": FEATURE_NAMES,
        "aggregate": aggregate,
        "per_model": {key_name(k): v for k, v in per_model.items()},
        "predictions": {name: flat(by_model)
                        for name, by_model in predictions.items()},
        "best": best,
        "protocol": "leave-one-model-out; test model excluded from training",
    }
    store.save_validation("predictor_eval", best, "all", {}, report)
    return report


_CACHE: dict = {}


def fit_final(model: str | None = None) -> dict:
    """Pick the holdout-best model and cache the fit for repeated calls."""
    if "fit" in _CACHE and model is None:
        return _CACHE["fit"]
    if model is None:
        report = evaluate()
        model = report["best"]
        errors = [
            y - p for pairs in report["predictions"].get(model, {}).values()
            for p, y in pairs if y > p
        ]
        # A full p95 margin made the controller block valid runs on unfamiliar
        # models. Use a bounded, still conservative margin instead.
        median_under = statistics.median(errors) if errors else 128.0
        margin = min(256.0, max(128.0, 1.5 * median_under))
    else:
        margin = 256.0
    if model == "analytic":
        fit = {"model": "analytic", "features": FEATURE_NAMES,
               "ref_ctx": 2048, "margin_mb": 256.0, "samples": 0,
               "max_model_mb": 0.0}
        _CACHE["fit"] = fit
        return fit
    data = load_samples()
    if not data:
        fit = {"model": "analytic", "features": FEATURE_NAMES,
               "ref_ctx": 2048, "margin_mb": 256.0, "samples": 0,
               "max_model_mb": 0.0}
        _CACHE["fit"] = fit
        return fit
    X = [s["x"] for s in data]
    y = [s["y"] for s in data]
    ref_ctx = int(statistics.median([s["x"][4] * 1000 for s in data])) or 1024
    fit: dict = {"model": model, "features": FEATURE_NAMES,
                 "ref_ctx": ref_ctx, "margin_mb": round(margin, 1),
                 "samples": len(data),
                 "max_model_mb": max(s["x"][1] for s in data)}
    if model == "interaction":
        fit["coefficients"] = [round(c, 4) for c in _fit_linear(X, y, True)]
    elif model == "linear":
        fit["coefficients"] = [round(c, 4) for c in _fit_linear(X, y)]
    elif model == "knn":
        fit["knn"] = _fit_knn(X, y)
    elif model == "simple":
        ratios = [yy / max(1.0, s["base"])
                  for s, yy in zip(data, y)]
        fit["calibration"] = statistics.median(ratios)
    else:
        fit["median"] = statistics.median(y)
    _CACHE["fit"] = fit
    return fit


def _predict_with(fit: dict, x: list[float]) -> float:
    model = fit["model"]
    if model == "linear":
        return _predict_linear(fit["coefficients"], x)
    if model == "interaction":
        return _predict_linear(fit["coefficients"], x, interactions=True)
    if model == "knn":
        return _predict_knn(fit["knn"], x)
    return fit["median"]


def kv_delta_mb(info: dict, cfg: dict, ref_ctx: int) -> float:
    """Physical KV-cache scaling the statistical model may not extrapolate."""
    kv = cfg.get("kv_dtype", "f16")
    if kv == "auto":
        kv = "f16"
    ctx = int(cfg.get("ctx", 2048) or 2048)
    return (_kv_mb_effective(info, ctx, kv)
            - _kv_mb_effective(info, ref_ctx, kv))


ENGINE_OVERHEAD_MB = {"llama-server": 48.0, "llama-cli": 0.0, "ollama": 200.0}


def analytic_peak(info: dict, cfg: dict,
                  engine: str = "llama-server") -> float:
    """Data-free fallback: model weights + KV cache + fixed overhead."""
    from . import planner
    kv = cfg.get("kv_dtype", "f16")
    if kv == "auto":
        kv = "f16"
    base = planner.estimate_rss_mb(
        info, min(int(cfg.get("ctx", 2048) or 2048),
                  int(info.get("sliding_window", 0) or 10**9)),
        kv,
        planner.COMPUTE_OVERHEAD_MB + ENGINE_OVERHEAD_MB.get(engine, 0.0),
    )
    # With file-backed mmap llama.cpp keeps both the mapping and the weight
    # buffer resident. VALIDATION.md: Q4_K_M ctx 1024 measured ~2059 MB with
    # mmap vs ~1160 MB with -lm none. A 0.85x model-size surcharge keeps the
    # data-free estimate conservative instead of undercounting ~800 MB.
    mmap_surcharge = info["size_mb"] * 0.85 if cfg.get("mmap", True) else 0.0
    return base + mmap_surcharge


def predict_peak(info: dict, cfg: dict, available_mb: float = 0.0,
                 conservative: bool = True,
                 engine: str = "llama-server",
                 hw: dict | None = None) -> dict:
    fit = fit_final()
    analytic = analytic_peak(info, cfg, engine)
    if fit["model"] == "simple":
        # Calibration must come from the currently visible measurements, not
        # from a fit cached against a different database.
        current = load_samples()
        ratios = [s["y"] / max(1.0, s["x"][1] + s["x"][3] + 200.0)
                  for s in current]
        calibration = (statistics.median(ratios) if ratios
                       else fit.get("calibration", 1.0))
        point = _simple_predict(info, cfg, engine, calibration)
    elif (fit["model"] == "analytic"
          or info["size_mb"] > fit.get("max_model_mb", 0) * 1.3):
        # Never extrapolate a small-model statistical model to a much larger model.
        point = analytic
    else:
        statistical = (_predict_with(
            fit, features(info, cfg, available_mb, engine, hw))
            + kv_delta_mb(info, cfg, fit["ref_ctx"]))
        # Physical floor: weights + KV + minimal buffers. Never claim that a
        # model can fit in less memory than its own tensors require.
        kv = _kv_mb_effective(info, int(cfg.get("ctx", 2048) or 2048),
                              cfg.get("kv_dtype", "f16"))
        floor = info["size_mb"] + kv + 32.0
        point = max(statistical, floor)
    value = point + fit["margin_mb"] if conservative else point
    return {
        "point_mb": round(point, 1),
        "conservative_mb": round(value, 1),
        "margin_mb": fit["margin_mb"],
        "model": fit["model"],
        "ref_ctx": fit["ref_ctx"],
    }


# ---- throughput / latency prediction (5.0) -----------------------------

_PERF_CACHE: dict = {}


def load_perf_samples() -> list[dict]:
    rows = store.query(
        "SELECT model, config, engine, gen_tps, cores, freq_mhz, "
        "thermal_status FROM runs "
        "WHERE ok=1 AND gen_tps IS NOT NULL AND gen_tps > 0"
    )
    cache: dict[str, dict] = {}
    out = []
    for row in rows:
        cfg = json.loads(row["config"])
        path = cfg.get("model") or row["model"]
        if path not in cache:
            try:
                cache[path] = gguf.analyze(path)
            except Exception:
                continue
        engine = row.get("engine") or "llama-server"
        hw = {"cores": row.get("cores") or 0,
              "freq_mhz": row.get("freq_mhz") or 0,
              "thermal_status": row.get("thermal_status") or ""}
        out.append({
            "model": path, "engine": engine,
            "x": features(cache[path], cfg, 0.0, engine, hw),
            "y": float(row["gen_tps"]),
        })
    return out


def evaluate_performance() -> dict:
    """Holdout evaluation for throughput prediction (tokens/sec)."""
    data = load_perf_samples()
    groups: dict[tuple[str, str], list[dict]] = {}
    for s in data:
        groups.setdefault(s["model"], []).append(s)
    if len(groups) < 2:
        return {"samples": len(data), "groups": len(groups),
                "best": "insufficient_data", "aggregate": {}}
    pairs: list[tuple[float, float]] = []
    for held, test in groups.items():
        train = [s for k, rows in groups.items() if k != held for s in rows]
        if len(train) < 4:
            continue
        knn = _fit_knn([s["x"] for s in train], [s["y"] for s in train])
        pairs.extend((_predict_knn(knn, s["x"]), s["y"]) for s in test)
    if not pairs:
        return {"samples": len(data), "groups": len(groups),
                "best": "insufficient_data", "aggregate": {}}
    metrics = _metrics(pairs)
    if "perf" not in _PERF_CACHE:
        _PERF_CACHE["perf"] = _fit_knn(
            [s["x"] for s in data], [s["y"] for s in data]
        )
    result = {"samples": len(data), "groups": len(groups),
              "best": "knn", "aggregate": metrics,
              "target": "tokens/sec"}
    store.save_validation("perf_predictor", "knn", "all", {}, result)
    return result


def predict_performance(info: dict, cfg: dict, *,
                        engine: str = "llama-server",
                        hw: dict | None = None) -> dict:
    """Predict tokens/sec and per-token latency from real measurements."""
    if "perf" not in _PERF_CACHE:
        data = load_perf_samples()
        if not data:
            return {"tps": None, "ms_per_token": None, "samples": 0}
        _PERF_CACHE["perf"] = _fit_knn(
            [s["x"] for s in data], [s["y"] for s in data]
        )
    hw = hw or hardware.snapshot()
    freq = hw.get("freq_mean_mhz") or hw.get("freq_mhz") or 0
    hw["freq_mhz"] = freq if isinstance(freq, (int, float)) else 0
    tps = _predict_knn(
        _PERF_CACHE["perf"], features(info, cfg, 0.0, engine, hw)
    )
    return {
        "tps": round(tps, 2),
        "ms_per_token": round(1000 / max(0.001, tps), 2),
        "samples": len(load_perf_samples()),
    }

