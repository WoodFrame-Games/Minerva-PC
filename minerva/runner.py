"""Run llama.cpp and measure real RAM + throughput.

RSS is sampled from /proc/<pid>/status, not estimated. No root required,
no cgroups required. An optional RLIMIT_AS emulates a hard memory ceiling
without touching Android settings.
"""
from __future__ import annotations

import os
import re
import resource
import subprocess
import threading
import time
from datetime import datetime, timezone

from . import planner

_TS_RE = re.compile(r"Prompt:\s*([\d.]+)\s*t/s.*?Generation:\s*([\d.]+)\s*t/s", re.S)


def _read_kb(path: str, key: str) -> float | None:
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith(key + ":"):
                    return float(line.split()[1])
    except (OSError, IndexError, ValueError):
        pass
    return None


def _monitor(pid: int, stop: threading.Event, stats: dict) -> None:
    status = f"/proc/{pid}/status"
    while not stop.is_set():
        rss = _read_kb(status, "VmRSS")
        hwm = _read_kb(status, "VmHWM")
        vpeak = _read_kb(status, "VmPeak")
        if rss is not None:
            stats["samples"] += 1
            stats["last_rss_kb"] = rss
            stats["max_rss_kb"] = max(stats["max_rss_kb"], rss)
        if hwm is not None:
            stats["max_hwm_kb"] = max(stats["max_hwm_kb"], hwm)
        if vpeak is not None:
            stats["max_vpeak_kb"] = max(stats["max_vpeak_kb"], vpeak)
        avail = _read_kb("/proc/meminfo", "MemAvailable")
        if avail is not None:
            stats["min_avail_kb"] = min(stats["min_avail_kb"], avail)
        stop.wait(0.02)


def _set_rlimit(limit_bytes: int) -> None:
    resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))


def run(config: dict, prompt: str, *, bin_path: str, n_predict: int = 64,
        timeout: int = 900, rlimit_as_mb: int | None = None,
        label: str = "") -> dict:
    """Execute one generation and return measured metrics."""
    cmd = [bin_path] + planner.to_flags(
        config, prompt=prompt, n_predict=n_predict, single_turn=True
    )
    preexec = None
    if rlimit_as_mb:
        limit_bytes = int(rlimit_as_mb * 1024 * 1024)
        preexec = lambda: _set_rlimit(limit_bytes)

    stats = {
        "samples": 0, "last_rss_kb": 0.0, "max_rss_kb": 0.0,
        "max_hwm_kb": 0.0, "max_vpeak_kb": 0.0,
        "min_avail_kb": float("inf"),
    }
    stop = threading.Event()
    started = time.monotonic()
    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, errors="replace", bufsize=1, preexec_fn=preexec,
        )
    except Exception as exc:
        return {
            "label": label, "ok": False, "error": str(exc), "cmd": cmd,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }

    watcher = threading.Thread(target=_monitor, args=(proc.pid, stop, stats),
                               daemon=True)
    watcher.start()
    try:
        out, err = proc.communicate(timeout=timeout)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
        rc = -99
    finally:
        stop.set()
        watcher.join(timeout=1)

    elapsed = round(time.monotonic() - started, 2)
    clean_err = re.sub(r"\x1b\[[0-9;]*m", "", (err or "") + "\n" + (out or ""))
    match = _TS_RE.search(clean_err)
    prompt_ts = float(match.group(1)) if match else None
    gen_ts = float(match.group(2)) if match else None

    answer = out or ""
    idx = answer.find(prompt)
    if idx >= 0:
        answer = answer[idx + len(prompt):]
    answer = re.split(r"\[\s*Prompt:|Exiting\.\.\.", answer)[0].strip()

    min_avail = stats["min_avail_kb"]
    return {
        "label": label,
        "engine": config.get("engine", "unknown"),
        "model": config.get("model", ""),
        "quant": config.get("quant", ""),
        "config": config,
        "prompt": prompt,
        "answer": answer,
        "prompt_tps": prompt_ts,
        "gen_tps": gen_ts,
        "peak_rss_mb": round(stats["max_rss_kb"] / 1024, 1),
        "peak_hwm_mb": round(stats["max_hwm_kb"] / 1024, 1),
        "peak_vsize_mb": round(stats["max_vpeak_kb"] / 1024, 1),
        "min_available_mb": (round(min_avail / 1024, 1)
                             if min_avail != float("inf") else None),
        "elapsed_s": elapsed,
        "returncode": rc,
        "ok": rc == 0 and bool(answer),
        "rlimit_as_mb": rlimit_as_mb,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stderr_tail": (err or "")[-400:],
        "cmd": cmd,
    }
