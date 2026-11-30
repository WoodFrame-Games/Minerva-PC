"""GigaChat under cap: mmap + device-room GPU offload (the missing rung)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minerva import gguf, runner, sysinfo  # noqa: E402

GGUF = r"C:\Work\gguf\GigaChat4-37B-A4B-Q4_K_M\GigaChat4-37B-A4B-Q4_K_M.gguf"
BIN = r"C:\Work\llama.cpp\build-vulkan\bin\llama-cli.exe"
PROMPT = "What is 2+2? Answer just the number."

info = gguf.analyze(GGUF)
per_layer = info["size_mb"] / info["layers"]
used = sysinfo.gpu_used_mb() or 0
total = sum(a["dedicated_mb"] for a in sysinfo.gpu_adapters_registry())
fit = int((total - used - 1200) / per_layer)
print(f"free vram={total - used:.0f}MB per-layer={per_layer:.0f}MB "
      f"-> fitted layers={fit} (of {info['layers']})")

cfg = {"engine": "mmap+fit", "model": GGUF, "quant": info["quant"],
       "kv_dtype": "f16", "kv_dtype_k": "f16", "kv_dtype_v": "f16",
       "ctx": 2048, "threads": 8, "threads_batch": 8, "batch": 512,
       "ubatch": 128, "flash_attn": True, "mmap": True,
       "n_gpu_layers": max(1, fit), "seed": 42, "safety": 0.9}
r = runner.run(cfg, PROMPT, bin_path=BIN, n_predict=64,
               rlimit_as_mb=21574, label="mmap+fit")
if "peak_rss_mb" not in r:
    print(f"FAILED: {r.get('error')}")
else:
    print(f"rc={r['returncode']} rss={r['peak_rss_mb']}MB "
          f"commit={r['peak_vsize_mb']}MB vram={r['peak_vram_mb']}MB "
          f"tps={r['gen_tps']} answer={r['answer'][:40]!r} "
          f"ok={r['ok']} wall={r['elapsed_s']}s cap_error={r.get('cap_error')}")