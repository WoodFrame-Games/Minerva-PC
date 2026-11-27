"""Stage 5.0/3: thermal and performance degradation monitoring.

No sysfs thermal zones are exposed to Termux on this device. Temperature is
therefore inferred from throughput and frequency changes and explicitly
labelled `inferred`; no fake sensor values are invented.
"""
from __future__ import annotations

import glob
import statistics
import subprocess
from datetime import datetime, timezone

from . import hardware, store


def _prop(name: str) -> str:
    try:
        return subprocess.run(["getprop", name], capture_output=True,
                              text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def sensors() -> dict:
    zones = []
    for path in sorted(glob.glob("/sys/class/thermal/thermal_zone*/temp")):
        try:
            temp = round(int(open(path).read().strip()) / 1000, 1)
            zones.append({
                "path": path, "temp_c": temp,
                "type": (open(path.replace("/temp", "/type")).read().strip()
                         if glob.glob(path.replace("/temp", "/type")) else "?"),
            })
        except (OSError, ValueError):
            continue
    return {
        "zones": zones,
        "available": bool(zones),
        "android_thermald": _prop("init.svc.thermald"),
        "note": ("sysfs thermal zones unavailable; use inferred status"
                 if not zones else "sysfs thermal zones readable"),
    }


def read() -> dict:
    s = sensors()
    temps = [z["temp_c"] for z in s["zones"]]
    max_temp = max(temps) if temps else None
    freq = hardware.snapshot().get("freq_mean_mhz")
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "sysfs" if s["available"] else "inferred",
        "temp_c": max_temp,
        "freq_mean_mhz": freq,
        "status": ("hot" if max_temp is not None and max_temp > 45
                   else ("normal" if max_temp is not None else "unknown")),
        "zones": s,
    }


class ThermalTracker:
    """Classifies throughput degradation using memory / CPU / thermal signals."""

    def __init__(self, window: int = 6):
        self.window = window
        self.baseline_tps: float | None = None
        self.baseline_freq: float | None = None
        self.tps_history: list[float] = []
        self.temp_history: list[float] = []
        self.freq_history: list[float] = []
        self.last_classification = "stable"

    def observe(self, tps: float | None, *, cpu_pct: float = 0.0,
                available_mb: float = 0.0, mem_budget_mb: float = 0.0,
                baseline_available_mb: float = 0.0,
                freq_mhz: float | None = None,
                temp_c: float | None = None) -> dict:
        if tps and tps > 0:
            self.tps_history.append(tps)
            if self.baseline_tps is None and len(self.tps_history) >= 3:
                self.baseline_tps = statistics.median(self.tps_history)
        if freq_mhz and freq_mhz > 0:
            self.freq_history.append(freq_mhz)
            if self.baseline_freq is None and len(self.freq_history) >= 3:
                self.baseline_freq = statistics.median(self.freq_history)
        if temp_c is not None:
            self.temp_history.append(temp_c)
        self.tps_history = self.tps_history[-self.window:]
        self.freq_history = self.freq_history[-self.window:]
        self.temp_history = self.temp_history[-self.window:]

        ratio = 1.0
        if self.baseline_tps and tps:
            ratio = tps / self.baseline_tps
        freq_ratio = 1.0
        if self.baseline_freq and freq_mhz:
            freq_ratio = freq_mhz / self.baseline_freq
        temp_delta = 0.0
        if len(self.temp_history) >= 2:
            temp_delta = self.temp_history[-1] - self.temp_history[0]

        classification = "stable"
        detail = {
            "tps_ratio": round(ratio, 3), "freq_ratio": round(freq_ratio, 3),
            "temp_delta_c": round(temp_delta, 2), "cpu_pct": round(cpu_pct, 1),
            "available_mb": round(available_mb, 1),
            "mem_budget_mb": round(mem_budget_mb, 1),
            "baseline_available_mb": round(baseline_available_mb, 1),
            "tps": tps,
        }
        # Compare against the *session baseline*, never against a budget
        # derived from the same instantaneous MemAvailable value.
        if (baseline_available_mb and available_mb <
                baseline_available_mb * 0.85) or available_mb < 300:
            classification = "memory_pressure"
        elif freq_ratio < 0.9 and temp_delta > 1.5:
            classification = "thermal_throttling"
        elif freq_ratio < 0.9 and ratio < 0.95:
            classification = "thermal_throttling_inferred"
        elif ratio < 0.85 and cpu_pct > 30:
            classification = "cpu_contention"
        elif ratio < 0.8 and temp_delta > 1.5:
            classification = "thermal_throttling_inferred"
        elif ratio < 0.75 and cpu_pct > 85:
            classification = "cpu_contention"

        if classification != self.last_classification:
            record = {
                "timestamp": datetime.now(timezone.utc).isoformat(
                    timespec="seconds"),
                "source": ("inferred" if not sensors()["available"]
                           else "sysfs"),
                "temp_c": temp_c, "status": classification,
                "throttling": classification.startswith("thermal"),
                "detail": detail,
            }
            store.save_thermal(record)
            self.last_classification = classification
        return {"status": classification, **detail}
