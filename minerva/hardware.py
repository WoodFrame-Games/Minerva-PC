"""Stage 5.0/1: hardware discovery without root.

Only readable sysfs/proc nodes are used. Anything requiring root is reported
as a limitation, never attempted. Swap is not treated as physical RAM.
"""
from __future__ import annotations

import glob
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from . import config, engines, store, sysinfo

PART_NAMES = {
    "0xd05": "Cortex-A55", "0xd41": "Cortex-A78", "0xd07": "Cortex-A57",
    "0xd08": "Cortex-A72", "0xd09": "Cortex-A73", "0xd0a": "Cortex-A75",
    "0xd4d": "Cortex-A715", "0xd46": "Cortex-A510", "0xd4e": "Cortex-X3",
    "0xd82": "Cortex-X4", "0xd85": "Cortex-X925",
}


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _parse_range(text: str | None) -> list[int]:
    if not text:
        return []
    out: list[int] = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        elif part.strip():
            out.append(int(part))
    return out


def cpuinfo() -> list[dict]:
    if os.name == "nt":
        # Windows: no /proc/cpuinfo - synthesize from host properties.
        s = sysinfo.cpu_summary()
        return [{
            "id": i,
            "model name": s["model"],
            "Features": " ".join(s["features"]),
        } for i in range(s["cores"])]
    cores: list[dict] = []
    current: dict = {}
    for line in Path("/proc/cpuinfo").read_text(encoding="utf-8",
                                                errors="replace").splitlines():
        if not line.strip():
            if current:
                cores.append(current)
                current = {}
            continue
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if key == "processor":
            current = {"id": int(value)}
        elif current:
            current[key] = value
    if current:
        cores.append(current)
    return cores


def online_cores() -> list[int]:
    return _parse_range(_read("/sys/devices/system/cpu/online"))


def possible_cores() -> list[int]:
    return _parse_range(_read("/sys/devices/system/cpu/possible")) or online_cores()


def clusters() -> dict:
    """Group cores by ARM CPU part (big.LITTLE awareness)."""
    groups: dict[str, dict] = {}
    for core in cpuinfo():
        part = core.get("CPU part", "unknown").lower()
        g = groups.setdefault(part, {
            "part": part,
            "name": PART_NAMES.get(part, "unknown"),
            "cores": [],
        })
        g["cores"].append(core["id"])
    return groups


def frequencies() -> dict:
    """Readable cpufreq data. cpuinfo_cur_freq usually needs root - reported."""
    out: dict[str, dict] = {}
    denied = []
    for cluster_id, group in clusters().items():
        representative = group["cores"][0] if group["cores"] else 0
        base = f"/sys/devices/system/cpu/cpu{representative}/cpufreq"
        entry = {"cores": group["cores"], "name": group["name"]}
        for key, field in (
            ("scaling_cur_mhz", "scaling_cur_freq"),
            ("scaling_min_mhz", "scaling_min_freq"),
            ("scaling_max_mhz", "scaling_max_freq"),
            ("governor", "scaling_governor"),
            ("driver", "scaling_driver"),
        ):
            value = _read(f"{base}/{field}")
            if value is None:
                continue
            entry[key] = (round(int(value) / 1000, 1)
                          if value.isdigit() else value)
        raw = _read(f"{base}/cpuinfo_cur_freq")
        if raw is None or not raw.isdigit():
            denied.append(f"cpu{representative}/cpuinfo_cur_freq")
        out[cluster_id] = entry
    return {"clusters": out, "denied": denied}


def accelerators() -> dict:
    """Detected runtime backends. Presence of a GPU node is NOT usability."""
    build = config.BUILD_DIR / "bin"
    backend_libs = sorted(p.name for p in build.glob("libggml-*.*"))
    gpu_nodes = sorted(glob.glob("/dev/dri/*") + glob.glob("/dev/kgsl*"))
    usable = []
    if any("vulkan" in lib.lower() for lib in backend_libs) and gpu_nodes:
        usable.append("vulkan")
    if any("opencl" in lib.lower() for lib in backend_libs) and gpu_nodes:
        usable.append("opencl")
    return {
        "gpu_nodes": gpu_nodes,
        "backend_libs": backend_libs,
        "usable_backends": usable,
        "cuda": False,
        "note": "CUDA/NVIDIA is not assumed on Android",
    }


def runtime_capabilities() -> dict:
    caps = {
        "root": (False if os.name == "nt" else os.geteuid() == 0),
        "cgroups": os.path.isfile("/sys/fs/cgroup/memory.max"),
        "affinity_read": hasattr(os, "sched_getaffinity"),
        "affinity_write_tested": False,
        "sysfs_freq": bool(glob.glob(
            "/sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq")),
        "sysfs_thermal_zones": len(glob.glob(
            "/sys/class/thermal/thermal_zone*")),
        "llama_engines": sorted(engines.capabilities()),
    }
    return caps


def telemetry_limits() -> list[str]:
    limits = []
    if not runtime_capabilities()["root"]:
        limits.append("no root: cannot set CPU governor or affinity policy")
    if not runtime_capabilities()["cgroups"]:
        limits.append("no cgroup memory controller available")
    if runtime_capabilities()["sysfs_thermal_zones"] == 0:
        limits.append("no sysfs thermal zones: temperature must be inferred "
                      "from frequency/throughput changes")
    if frequencies()["denied"]:
        limits.append("cpuinfo_cur_freq denied: only scaling_cur_freq readable")
    return limits


def detect(save: bool = True) -> dict:
    cores = cpuinfo()
    online = online_cores()
    possible = possible_cores()
    machine = (os.environ.get("PROCESSOR_ARCHITECTURE")
               if os.name == "nt" else os.uname().machine)
    device = machine if os.name == "nt" else (
        f"{machine} {os.getenv('TERMUX_APP__APP_VERSION_NAME', '')}".strip())
    profile = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": device,
        "arch": machine,
        "cores": len(possible),
        "online": online,
        "offline": sorted(set(possible) - set(online)),
        "features": (cores[0].get("Features", "") if cores else "").split(),
        "clusters": clusters(),
        "frequencies": frequencies(),
        "accelerators": accelerators(),
        "capabilities": runtime_capabilities(),
        "limits": telemetry_limits(),
        "swap_mb": None,
    }
    if os.name != "nt":
        for line in Path("/proc/meminfo").read_text(
                encoding="utf-8").splitlines():
            key, _, value = line.partition(":")
            if key == "SwapTotal" and value.strip().split():
                profile["swap_mb"] = round(int(value.split()[0]) / 1024, 1)
    if save:
        store.save_hardware_profile(profile)
    return profile


def snapshot() -> dict:
    """Cheap live view used between requests."""
    freq = frequencies()["clusters"]
    cur = [v.get("scaling_cur_mhz") for v in freq.values()
           if isinstance(v.get("scaling_cur_mhz"), (int, float))]
    thermal = []
    for path in sorted(glob.glob("/sys/class/thermal/thermal_zone*/temp")):
        raw = _read(path)
        if raw and raw.isdigit():
            thermal.append(round(int(raw) / 1000, 1))
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "online": online_cores(),
        "core_count": len(online_cores()),
        "freq_mhz": cur,
        "freq_mean_mhz": round(sum(cur) / len(cur), 1) if cur else None,
        "thermal_c": thermal,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(detect(), indent=2, ensure_ascii=False))
