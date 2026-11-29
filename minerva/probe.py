"""MINERVA device profiler.

Rules:
  * no root, no system settings
  * no cgroups
  * swap is NOT counted as usable RAM
  * no CUDA / NVIDIA assumptions

Platform: Termux/Linux via /proc, Windows via GlobalMemoryStatusEx + WMI-free
ctypes (see sysinfo.py). Same JSON shape on both.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from . import config, sysinfo

HOME = Path.home()
MINERVA_DIR = config.HOME
RESERVE_MB = 256  # OS + shell must stay alive


def _run(cmd: str, timeout: int = 15) -> str:
    try:
        out = subprocess.run(
            cmd, shell=True, capture_output=True, text=True, timeout=timeout
        )
        return (out.stdout or out.stderr or "").strip()
    except Exception as exc:  # pragma: no cover - defensive
        return f"ERR: {exc}"


def meminfo() -> dict[str, int]:
    """Raw memory values in kB (POSIX-compatible key names on both OSes)."""
    m = sysinfo.memory_mb()
    return {
        "MemTotal": int(m["total_mb"] * 1024),
        "MemAvailable": int(m["available_mb"] * 1024),
        "MemFree": int(m["free_mb"] * 1024),
        "SwapTotal": 0,
        "SwapFree": 0,
    }


def memory_snapshot(reserve_mb: int = RESERVE_MB) -> dict:
    """Memory view that deliberately ignores swap as usable RAM."""
    m = sysinfo.memory_mb()
    available_mb = m["available_mb"]
    total_mb = m["total_mb"]
    return {
        "total_mb": total_mb,
        "free_mb": m["free_mb"],
        "available_mb": available_mb,
        "cached_mb": None,
        "swap_total_mb": None,
        "swap_free_mb": None,
        "ram_budget_mb": max(0.0, round(available_mb - reserve_mb, 1)),
        "reserve_mb": reserve_mb,
        "note": (
            "GlobalMemoryStatusEx.ullAvailPhys; swap excluded from budget"
            if os.name == "nt" else
            "swap excluded from budget; Android LMK may still reclaim cached pages"
        ),
    }


def cpu_info() -> dict:
    """CPU cores and feature flags; ARM details only exist on Linux."""
    info = sysinfo.cpu_summary()
    return info


def tools() -> dict:
    result: dict = {}
    for name in ("clang", "clang++", "cmake", "make", "python3", "git",
                 "llama-cli", "llama-server"):
        path = shutil.which(name)
        version = ""
        if path:
            try:
                out = subprocess.run(
                    [path, "--version"], capture_output=True, text=True,
                    timeout=10,
                )
                line = (out.stdout or out.stderr or "").strip().splitlines()
                version = line[0][:120] if line else ""
            except Exception:
                version = ""
        result[name] = {"path": path, "version": version}
    return result


def llama_bin(name: str = "llama-cli") -> str:
    """Prefer a local build over any package-manager binary."""
    built = Path(config.llama_bin(name))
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
    """POSIX RLIMITs; on Windows there is no equivalent API."""
    if os.name == "nt":
        return {"note": "RLIMITs are POSIX-only; Windows uses job objects"}
    import resource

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


def _device_block() -> dict:
    block: dict = {
        "os": "windows" if os.name == "nt" else "android/termux",
    }
    if os.name == "nt":
        block["arch"] = os.environ.get("PROCESSOR_ARCHITECTURE", "unknown")
        block["root"] = None  # elevation concept differs; not used by MINERVA
    else:
        try:
            block["model"] = _run("getprop ro.product.model")
            block["android"] = _run("getprop ro.build.version.release")
            block["sdk"] = _run("getprop ro.build.version.sdk")
        except Exception:
            pass
        block["root"] = os.geteuid() == 0  # type: ignore[attr-defined]
    block["user"] = os.environ.get("USER", os.environ.get("USERNAME", ""))
    return block


def probe(reserve_mb: int = RESERVE_MB) -> dict:
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": _device_block(),
        "cpu": cpu_info(),
        "memory": memory_snapshot(reserve_mb),
        "disk": disk_info(),
        "tools": tools(),
        "limits": rlimit_info(),
        "platform": {
            "system": ("Windows" if os.name == "nt" else "Android / Termux"),
            "arch": (os.environ.get("PROCESSOR_ARCHITECTURE")
                     if os.name == "nt" else
                     getattr(os.uname(), "machine", "unknown")),
            "python": os.sys.version.split()[0],
        },
    }


if __name__ == "__main__":
    import json

    print(json.dumps(probe(), indent=2, ensure_ascii=False))