"""Stage 5.0/2: CPU runtime management for heterogeneous ARM (big.LITTLE).

Never changes governor or affinity: unavailable without root. All decisions
are advisory thread/batch choices applied by restarting the inference engine.
"""
from __future__ import annotations

import os
import subprocess

from . import hardware, store


class CpuManager:
    def __init__(self, profile: dict | None = None):
        self.profile = profile or hardware.detect(save=False)
        self.clusters = self.profile["clusters"]
        big_hints = ("A78", "A715", "A75", "A73", "A72", "A57", "X")
        little_hints = ("A55", "A510", "A53")
        big_groups = [
            g for g in self.clusters.values()
            if any(h in g.get("name", "") for h in big_hints)
        ]
        little_groups = [
            g for g in self.clusters.values()
            if any(h in g.get("name", "") for h in little_hints)
        ]
        if big_groups:
            self.big_cores = [c for g in big_groups for c in g["cores"]]
            self.little_cores = [c for g in little_groups for c in g["cores"]]
        else:
            ranked = sorted(
                self.clusters.values(),
                key=lambda g: self.profile["frequencies"]["clusters"].get(
                    g["part"], {}).get("scaling_max_mhz", 0),
                reverse=True,
            )
            self.big_cores = ranked[0]["cores"] if ranked else []
            self.little_cores = ranked[-1]["cores"] if len(ranked) > 1 else []

    @property
    def online_count(self) -> int:
        return len(hardware.online_cores())

    def affinity_report(self) -> dict:
        result = {
            "getaffinity": (sorted(os.sched_getaffinity(0))
                            if hasattr(os, "sched_getaffinity") else None),
            "taskset_available": False,
            "taskset_current": "",
            "can_set_affinity": False,
        }
        try:
            out = subprocess.run(["taskset", "-p", str(os.getpid())],
                                 capture_output=True, text=True, timeout=5)
            result["taskset_available"] = out.returncode == 0
            result["taskset_current"] = out.stdout.strip()
        except Exception:
            pass
        result["note"] = (
            "affinity read is available; setting affinity/governor is not "
            "used because it is not reliable without root"
        )
        return result

    def recommend_threads(self, engine: str, *, samples: dict | None = None,
                          reserve: int | None = None) -> dict:
        """Pick thread count from online cores, big.LITTLE and measurements."""
        if reserve is None:
            reserve = 2 if engine == "llama-server" else 1
        cap = max(1, self.online_count - reserve)
        big = len([c for c in self.big_cores if c in hardware.online_cores()])
        default = min(cap, max(2, big))
        chosen = default
        reason = f"big.LITTLE: {big} big cores, cap {cap}"
        if samples:
            viable = {int(k): float(v) for k, v in samples.items()
                      if int(k) <= cap and float(v) > 0}
            if viable:
                chosen = max(viable, key=lambda k: (viable[k], -k))
                reason = f"measured best of {viable}"
        return {
            "threads": chosen, "cap": cap, "big_cores": self.big_cores,
            "little_cores": self.little_cores, "reason": reason,
            "online": hardware.online_cores(),
        }

    def recommend_batch(self, ctx: int, *, kv_mb: float = 0.0,
                        available_mb: float = 0.0,
                        safety_mb: float = 256.0) -> dict:
        batch = 512
        ubatch = min(128, batch)
        reason = "default batch for prompt throughput"
        if available_mb and available_mb - safety_mb - kv_mb < 512:
            batch = 128
            ubatch = 32
            reason = "tight RAM: reduced batch/ubatch"
        return {"batch": batch, "ubatch": ubatch, "reason": reason}

    def save_profile(self, model: str, engine: str, config: dict,
                     metrics: dict) -> int:
        return store.save_runtime_profile(
            self.profile.get("device", "unknown"), model, engine,
            config, metrics,
        )


def describe() -> dict:
    m = CpuManager()
    return {
        "big_cores": m.big_cores, "little_cores": m.little_cores,
        "online": m.online_count,
        "affinity": m.affinity_report(),
        "recommend_server": m.recommend_threads("llama-server"),
        "recommend_cli": m.recommend_threads("llama-cli"),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(describe(), indent=2, ensure_ascii=False))
