"""Stage 1: lightweight real-time resource monitor.

No root, no cgroups. POSIX: /proc files. Windows: GlobalMemoryStatusEx +
GetSystemTimes + GetProcessMemoryInfo (see sysinfo.py). Keeps aggregates in
fixed-size counters; full history is optional and downsampled to at most
1 point/second.
"""
from __future__ import annotations

import os
import statistics
import threading
import time
from datetime import datetime, timezone

from . import sysinfo


def _kv(path: str) -> dict[str, str]:
    out = {}
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                key, _, value = line.partition(":")
                if value:
                    out[key.strip()] = value.strip()
    except OSError:
        pass
    return out


def _num(text: str) -> float | None:
    try:
        return float(text.split()[0])
    except (ValueError, IndexError):
        return None


def online_cores() -> int:
    try:
        with open("/sys/devices/system/cpu/online", encoding="utf-8") as fh:
            text = fh.read().strip()
        count = 0
        for part in text.split(","):
            if "-" in part:
                a, b = part.split("-", 1)
                count += int(b) - int(a) + 1
            elif part:
                count += 1
        if count:
            return count
    except (OSError, ValueError):
        pass
    return os.cpu_count() or 1


def _cpu_jiffies() -> tuple[float, float]:
    snap = sysinfo.cpu_times()
    if snap is not None:
        return snap
    try:
        with open("/proc/stat", encoding="utf-8") as fh:
            parts = fh.readline().split()
        vals = [float(v) for v in parts[1:]]
        total = sum(vals)
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        return total, idle
    except (OSError, ValueError, IndexError):
        return 0.0, 0.0


class ResourceMonitor:
    def __init__(self, pid: int, interval: float = 0.1, history: bool = False):
        self.pid = pid
        self.interval = max(0.02, interval)
        self.history_enabled = history
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.started = time.monotonic()
        self.samples = 0
        self.last_mem_available_mb = 0.0
        self.last_rss_mb = 0.0
        self.last_hwm_mb = 0.0
        self.last_vpeak_mb = 0.0
        self.last_state = "?"
        self.last_cpu_load_pct = 0.0
        self.last_proc_cpu_pct = 0.0
        self.cores = online_cores()
        self.error: str | None = None
        self._max_rss = 0.0
        self._max_hwm = 0.0
        self._max_vpeak = 0.0
        self._min_avail = float("inf")
        self._cpu_samples: list[float] = []
        self._proc_cpu_samples: list[float] = []
        self._avail_samples: list[float] = []
        self.history: list[dict] = []
        self._last_history = 0.0
        self._prev_total, self._prev_idle = _cpu_jiffies()
        self._prev_proc = self._proc_jiffies()
        self._prev_t = time.monotonic()

    def _proc_jiffies(self) -> float:
        """CPU time in clock ticks (POSIX) or a scaled equivalent (Windows)."""
        if os.name != "nt":
            try:
                fields = open(f"/proc/{self.pid}/stat", encoding="utf-8").read().split()
                return float(fields[13]) + float(fields[14])
            except (OSError, ValueError, IndexError):
                return 0.0
        return sysinfo.process_cpu_time(self.pid) * (
            os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
        )

    def start(self) -> "ResourceMonitor":
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def _run(self) -> None:
        while not self.stop_event.wait(self.interval):
            now = time.monotonic()
            mem = sysinfo.process_memory(self.pid)
            avail = sysinfo.memory_mb().get("available_mb") * 1024
            rss = hwm = vpeak = None
            state = "?"
            if mem is not None:
                rss, hwm, vpeak = mem["rss_kb"], mem["hwm_kb"], mem["vpeak_kb"]

            total, idle = _cpu_jiffies()
            dtotal, didle = total - self._prev_total, idle - self._prev_idle
            cpu_load = (1 - didle / dtotal) * 100 if dtotal > 0 else 0.0
            proc_now = self._proc_jiffies()
            dproc = proc_now - self._prev_proc
            dt = max(1e-6, (now - self._prev_t) * (
                os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100))
            proc_cpu = min(100.0 * self.cores, dproc / dt * 100)

            if avail is not None:
                self.last_mem_available_mb = avail / 1024
                self._min_avail = min(self._min_avail, self.last_mem_available_mb)
                self._avail_samples.append(self.last_mem_available_mb)
            if rss is not None:
                self.last_rss_mb = rss / 1024
                self._max_rss = max(self._max_rss, self.last_rss_mb)
            if hwm is not None:
                self.last_hwm_mb = hwm / 1024
                self._max_hwm = max(self._max_hwm, self.last_hwm_mb)
            if vpeak is not None:
                self.last_vpeak_mb = vpeak / 1024
                self._max_vpeak = max(self._max_vpeak, self.last_vpeak_mb)
            self.last_state = state
            self.last_cpu_load_pct = round(cpu_load, 1)
            self.last_proc_cpu_pct = round(proc_cpu, 1)
            self._cpu_samples.append(self.last_cpu_load_pct)
            self._proc_cpu_samples.append(self.last_proc_cpu_pct)
            self.samples += 1

            if self.history_enabled and now - self._last_history >= 1.0:
                self._last_history = now
                self.history.append({
                    "t": round(now - self.started, 2),
                    "available_mb": round(self.last_mem_available_mb, 1),
                    "rss_mb": round(self.last_rss_mb, 1),
                    "hwm_mb": round(self.last_hwm_mb, 1),
                    "vpeak_mb": round(self.last_vpeak_mb, 1),
                    "cpu_pct": self.last_cpu_load_pct,
                    "proc_cpu_pct": self.last_proc_cpu_pct,
                    "state": state,
                })
                if len(self.history) > 3600:
                    self.history = self.history[-1800:]

            self._prev_total, self._prev_idle, self._prev_proc, self._prev_t = (
                total, idle, proc_now, now
            )

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=2)

    def summary(self) -> dict:
        med = lambda xs: round(statistics.median(xs), 2) if xs else 0.0
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "samples": self.samples,
            "duration_s": round(time.monotonic() - self.started, 2),
            "available_mb": round(self.last_mem_available_mb, 1),
            "min_available_mb": (round(self._min_avail, 1)
                                 if self._min_avail != float("inf") else None),
            "rss_mb": round(self.last_rss_mb, 1),
            "peak_rss_mb": round(self._max_rss, 1),
            "vmhwm_mb": round(self._max_hwm, 1),
            "vmpeak_mb": round(self._max_vpeak, 1),
            "cpu_load_pct": med(self._cpu_samples),
            "process_cpu_pct": med(self._proc_cpu_samples),
            "cores": self.cores,
            "process_state": self.last_state,
            "error": self.error,
        }


def monitor_command() -> dict:
    """Snapshot of current device state without a child process."""
    total, idle = _cpu_jiffies()
    time.sleep(0.2)
    total2, idle2 = _cpu_jiffies()
    load = (1 - (idle2 - idle) / (total2 - total)) * 100 if total2 > total else 0.0
    mem = sysinfo.memory_mb()
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "available_mb": mem["available_mb"],
        "cpu_load_pct": round(load, 1),
        "cores": online_cores(),
        "swap_mb": None,
        "note": "swap excluded from RAM budget",
    }
