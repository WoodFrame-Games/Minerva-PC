"""Sample RSS / commit / adapter VRAM of any live process.

  python tools/watch_pid.py <pid> <seconds> [tag]

Used for engines that do not go through MINERVA's runner (competitors).
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minerva import sysinfo  # noqa: E402

pid = int(sys.argv[1])
seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 60.0
tag = sys.argv[3] if len(sys.argv) > 3 else str(pid)

state = {"rss": 0.0, "commit": 0.0, "vram": 0.0}
base = sysinfo.gpu_used_mb() or 0.0
stop = threading.Event()


def watch() -> None:
    while not stop.is_set():
        m = sysinfo.process_memory(pid)
        if m:
            state["rss"] = max(state["rss"], m["rss_kb"] / 1024)
            state["commit"] = max(state["commit"], m["vpeak_kb"] / 1024)
        u = sysinfo.gpu_used_mb()
        if u:
            state["vram"] = max(state["vram"], u - base)
        stop.wait(0.1)


t = threading.Thread(target=watch, daemon=True)
t.start()
time.sleep(seconds)
stop.set()
t.join(timeout=2)
print(f"{tag}: peak_rss={state['rss']:.0f}MB peak_commit={state['commit']:.0f}MB "
      f"vram_delta={state['vram']:.0f}MB ({seconds:.0f}s)")
