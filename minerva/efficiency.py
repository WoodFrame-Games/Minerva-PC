"""Stage 5.0/7: energy/efficiency analysis with explicit indirect metrics.

No battery/power telemetry is readable from Termux without root. All energy
figures are therefore proxies and are labelled as such; no watts are invented.
"""
from __future__ import annotations


def analyze(metrics: dict, *, cpu_pct: float = 0.0,
            thermal_status: str = "stable", n_predict: int = 32) -> dict:
    tps = metrics.get("tps") or 0.0
    rss = metrics.get("actual_mb") or metrics.get("peak_rss_mb") or 0.0
    ttft = metrics.get("ttft_s")
    prefill = metrics.get("prefill_ms") or 0.0
    decode = metrics.get("decode_ms") or 0.0
    ms_per_token = round(1000 / tps, 2) if tps else None
    return {
        "tokens_per_sec": round(tps, 2),
        "ms_per_token": ms_per_token,
        "ttft_s": ttft,
        "prefill_ms": round(prefill, 2),
        "decode_ms": round(decode, 2),
        "rss_mb": round(rss, 1),
        "mb_per_token": round(rss / max(1, n_predict), 2),
        "cpu_pct": round(cpu_pct, 1),
        "cpu_pct_per_token": (round(cpu_pct / tps, 3) if tps else None),
        "energy_proxy": (
            round(tps / max(1.0, cpu_pct), 3) if cpu_pct else None),
        "energy_proxy_note": (
            "tokens/sec per CPU percent; indirect only, not watts"),
        "thermal_status": thermal_status,
        "efficiency_score": round(
            min(1.0, tps / 40.0) * 0.5
            + max(0.0, 1 - rss / 4096.0) * 0.3
            + (0.2 if thermal_status in ("stable", "normal", "unknown")
               else 0.0), 3),
    }


def report(rows: list[dict]) -> dict:
    if not rows:
        return {"samples": 0}
    keys = ("tokens_per_sec", "ms_per_token", "mb_per_token",
            "cpu_pct_per_token", "efficiency_score")
    import statistics
    return {
        "samples": len(rows),
        "medians": {
            k: round(statistics.median(
                [r[k] for r in rows if r.get(k) is not None]), 3)
            for k in keys if any(r.get(k) is not None for r in rows)
        },
        "note": "energy values are proxies, not measured watts",
    }
