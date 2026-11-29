"""Run llama.cpp and measure real RAM + throughput.

RSS is sampled from the live process, not estimated:
  * POSIX:    /proc/<pid>/status (VmRSS / VmHWM / VmPeak)
  * Windows:  GetProcessMemoryInfo (WorkingSet / PeakWorkingSet / commit)

No root required, no cgroups required. The optional memory ceiling is applied
via RLIMIT_AS on POSIX and a job object (ProcessMemoryLimit) on Windows,
set on the child only - never touching system settings.
"""
from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from datetime import datetime, timezone

from . import planner, sysinfo

_TS_RE = re.compile(r"Prompt:\s*([\d.]+)\s*t/s.*?Generation:\s*([\d.]+)\s*t/s", re.S)


def _monitor(pid: int, stop: threading.Event, stats: dict) -> None:
    while not stop.is_set():
        mem = sysinfo.process_memory(pid)
        if mem is not None:
            stats["samples"] += 1
            stats["last_rss_kb"] = mem["rss_kb"]
            stats["max_rss_kb"] = max(stats["max_rss_kb"], mem["rss_kb"])
            stats["max_hwm_kb"] = max(stats["max_hwm_kb"], mem["hwm_kb"])
            stats["max_vpeak_kb"] = max(stats["max_vpeak_kb"], mem["vpeak_kb"])
        avail = sysinfo.memory_mb()["available_mb"]
        if avail:
            stats["min_avail_kb"] = min(stats["min_avail_kb"], avail * 1024)
        stop.wait(0.02)


def run(config: dict, prompt: str, *, bin_path: str, n_predict: int = 64,
        timeout: int = 900, rlimit_as_mb: int | None = None,
        label: str = "") -> dict:
    """Execute one generation and return measured metrics."""
    cmd = [bin_path] + planner.to_flags(
        config, prompt=prompt, n_predict=n_predict, single_turn=True
    )

    stats = {
        "samples": 0, "last_rss_kb": 0.0, "max_rss_kb": 0.0,
        "max_hwm_kb": 0.0, "max_vpeak_kb": 0.0,
        "min_avail_kb": float("inf"), "limit_error": None,
    }
    stop = threading.Event()
    started = time.monotonic()

    limit = sysinfo.MemoryLimit(
        handle=None, limit_mb=rlimit_as_mb or None
    )
    preexec = None
    if rlimit_as_mb and not sysinfo.IS_WINDOWS:
        preexec = limit.preexec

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

    # Windows: the job object can only be applied after the process exists.
    if rlimit_as_mb and sysinfo.IS_WINDOWS:
        limit.handle = int(proc._handle)  # type: ignore[attr-defined]
        limit.apply()
        if limit.error:
            stats["limit_error"] = limit.error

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
        if rlimit_as_mb and sysinfo.IS_WINDOWS:
            limit.release()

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
        "cap_error": stats.get("limit_error"),
        "elapsed_s": elapsed,
        "returncode": rc,
        "ok": rc == 0 and bool(answer),
        "rlimit_as_mb": rlimit_as_mb,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stderr_tail": (err or "")[-400:],
        "cmd": cmd,
    }