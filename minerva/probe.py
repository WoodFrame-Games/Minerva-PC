"""MINERVA device profiler.

Rules:
  * no root, no system settings
  * no cgroups
  * swap is NOT counted as usable RAM
  * no CUDA / NVIDIA assumptions
"""
from __future__ import annotations

import os
import resource
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

HOME = Path.home()
MINERVA_DIR = HOME / "minerva"
RESERVE_MB = 256  # Android + Termux + shell must stay alive


def _run(cmd: str, timeout: int = 15) -> str:
    try:
        out = subprocess.run(
            cmd, shell=True, capture_output=True, text=True, timeout=timeout
        )
        return (out.stdout or out.stderr or "").strip()
    except Exception as exc:  # pragma: no cover - defensive
        return f"ERR: {exc}"


def meminfo() -> dict[str, int]:
    """Raw /proc/meminfo values in kB."""
    result: dict[str, int] = {}
    with open("/proc/meminfo", encoding="utf-8") as fh:
        for line in fh:
            key, _, value = line.partition(":")
            if not value:
                continue
            parts = value.split()
            try:
                result[key.strip()] = int(parts[0])
            except (ValueError, IndexError):
                pass
    return result


def memory_snapshot(reserve_mb: int = RESERVE_MB) -> dict:
    """Memory view that deliberately ignores swap as usable RAM."""
    m = meminfo()
    kb2mb = lambda v: round(v / 1024, 1)
    available_mb = kb2mb(m.get("MemAvailable", 0))
    total_mb = kb2mb(m.get("MemTotal", 0))
    return {
        "total_mb": total_mb,
        "free_mb": kb2mb(m.get("MemFree", 0)),
        "available_mb": available_mb,
        "cached_mb": kb2mb(m.get("Cached", 0)),
        "swap_total_mb": kb2mb(m.get("SwapTotal", 0)),
        "swap_free_mb": kb2mb(m.get("SwapFree", 0)),
        "ram_budget_mb": max(0.0, round(available_mb - reserve_mb, 1)),
        "reserve_mb": reserve_mb,
        "note": "swap excluded from budget; Android LMK may still reclaim cached pages",
    }


def cpu_info() -> dict:
    """CPU cores and ARM feature flags reported to a Termux process."""
    info: dict = {}
    cores = 0
    with open("/proc/cpuinfo", encoding="utf-8") as fh:
        for line in fh:
            key, _, value = line.partition(":")
            key, value = key.strip(), value.strip()
            if key == "processor":
                cores += 1
            elif key in ("Features", "Processor", "CPU implementer",
                         "CPU architecture", "CPU variant", "CPU part",
                         "Hardware", "model name"):
                info[key] = value
    features = info.get("Features", "").split()
    return {
        "cores": cores or os.cpu_count() or 1,
        "features": features,
        "has_fp16": "asimdhp" in features or "fphp" in features,
        "has_dotprod": "asimddp" in features,
        "has_sve": "sve" in features,
        "model": info.get("Processor") or info.get("Hardware")
                 or info.get("model name") or "unknown",
        "implementer": info.get("CPU implementer", ""),
        "part": info.get("CPU part", ""),
        "architecture": info.get("CPU architecture", ""),
    }


def tools() -> dict:
    result: dict = {}
    for name in ("clang", "clang++", "cmake", "make", "python3", "git",
                 "llama-cli", "llama-server"):
        path = shutil.which(name)
        version = ""
        if path:
            version = _run(f'"{path}" --version 2>&1 | head -1', timeout=10)
        result[name] = {"path": path, "version": version}
    return result


def llama_bin(name: str = "llama-cli") -> str:
    """Prefer the locally built ARM64 binary over the Termux package one."""
    built = MINERVA_DIR / "llama.cpp" / "build" / "bin" / name
    if built.is_file() and os.access(built, os.X_OK):
        return str(built)
    return shutil.which(name) or name


def disk_info() -> dict:
    usage = shutil.disk_usage(str(HOME))
    mb = lambda v: round(v / 1024 / 1024, 1)
    return {
        "path": str(HOME),
        "total_mb": mb(usage.total),
        "used_mb": mb(usage.used),
        "free_mb": mb(usage.free),
    }


def rlimit_info() -> dict:
    limits = {}
    for name in ("RLIMIT_AS", "RLIMIT_DATA", "RLIMIT_RSS"):
        lim = getattr(resource, name, None)
        if lim is None:
            continue
        soft, hard = resource.getrlimit(lim)
        limits[name] = {
            "soft": None if soft == resource.RLIM_INFINITY else soft,
            "hard": None if hard == resource.RLIM_INFINITY else hard,
        }
    return limits


def probe(reserve_mb: int = RESERVE_MB) -> dict:
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": {
            "model": _run("getprop ro.product.model"),
            "android": _run("getprop ro.build.version.release"),
            "sdk": _run("getprop ro.build.version.sdk"),
            "root": os.geteuid() == 0,
            "user": os.getenv("USER", ""),
        },
        "cpu": cpu_info(),
        "memory": memory_snapshot(reserve_mb),
        "disk": disk_info(),
        "tools": tools(),
        "limits": rlimit_info(),
        "platform": {
            "system": "Android / Termux",
            "arch": os.uname().machine,
            "python": os.sys.version.split()[0],
        },
    }


if __name__ == "__main__":
    import json
    print(json.dumps(probe(), indent=2, ensure_ascii=False))
