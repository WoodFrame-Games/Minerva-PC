"""Live VRAM/RSS probe of a running llama-cli process (Windows)."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minerva import sysinfo

pid = int(sys.argv[1])
cycles = int(sys.argv[2]) if len(sys.argv) > 2 else 6
peak_vram = 0.0
peak_rss = 0.0
for _ in range(cycles):
    vram = sysinfo.gpu_process_mb(pid)
    mem = sysinfo.process_memory(pid)
    if vram is not None:
        peak_vram = max(peak_vram, vram)
        print(f"vram={vram:>8}MB", end=" ")
    else:
        print("vram=   none ", end=" ")
    if mem:
        peak_rss = max(peak_rss, mem["rss_kb"] / 1024)
        print(f"rss={mem['rss_kb']/1024:>8.0f}MB")
    else:
        print("rss=gone (process exited)")
    time.sleep(0.5)
print(f"peak: vram={peak_vram}MB rss={peak_rss:.0f}MB")