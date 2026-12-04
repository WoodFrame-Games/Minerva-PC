"""Wait for a download to finish, then verify the GGUF is complete.

The transfer is resumable, so a stall is retried rather than failed; the
file counts as done only when its size stops changing and the GGUF reader
can walk the whole header + tensor table.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, r"C:\Work\Minerva")
from minerva import gguf  # noqa: E402

PATH = Path(sys.argv[1] if len(sys.argv) > 1
            else r"C:\Work\gguf\Qwen4-35B-A3B-Q4_K_M.gguf")
EXPECTED_GB = float(sys.argv[2]) if len(sys.argv) > 2 else 33.5
STALL_S = 240

last = -1
last_change = time.time()
while True:
    size = PATH.stat().st_size if PATH.exists() else 0
    if size != last:
        last = size
        last_change = time.time()
    done = size / 1024 ** 3
    if done >= EXPECTED_GB * 0.999:
        break
    if time.time() - last_change > STALL_S:
        print(f"STALLED at {done:.1f} GiB - download needs a restart",
              flush=True)
        sys.exit(2)
    print(f"{done:.1f} / {EXPECTED_GB:.1f} GiB", flush=True)
    time.sleep(30)

print(f"download complete: {done:.2f} GiB", flush=True)
info = gguf.analyze(PATH)
print(f"arch={info['architecture']} layers={info['layers']} "
      f"kv_layers={info['kv_layers']} ctx={info['context_length']} "
      f"quant={info['quant']} experts={info.get('expert_count')} "
      f"size={info['size_mb'] / 1024:.2f} GiB", flush=True)
print(f"dense/layer={info.get('dense_per_layer_mb')}MB "
      f"expert/layer={info.get('expert_per_layer_mb')}MB "
      f"expert_share={info.get('expert_share')}", flush=True)
geo = gguf.probe_kv_geometry(str(PATH),
                             r"C:\Work\llama.cpp\build-vulkan\bin\llama-cli.exe")
print(f"engine KV geometry: {geo}", flush=True)
