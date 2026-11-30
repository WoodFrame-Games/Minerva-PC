"""Speed-per-VRAM sweep: full vs partial offload x ubatch, measured.

Goal: maximum gen t/s at the minimum adapter VRAM. Layers are fitted in
llama.cpp's order (first N), and the GPU workspace shrinks with ubatch,
so the sweep covers both axes.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minerva import gguf, runner, sysinfo  # noqa: E402

MODEL = r"C:\Work\gguf\Qwen3.5-4B-Instruct-Q4_K_M.gguf"
BIN = r"C:\Work\llama.cpp\build-vulkan\bin\llama-cli.exe"
PROMPT = "What is 2+2? Answer just the number."

info = gguf.analyze(MODEL)
rows = sysinfo.gpu_adapters_registry()
total = sum(a["dedicated_mb"] for a in rows)
base = sysinfo.gpu_used_mb() or 0
print(f"vram total={total:.0f}MB desktop={base:.0f}MB "
      f"layers={info['layers']} per_layer={info['size_mb']/info['layers']:.0f}MB")


def run(layers, ubatch, batch=512):
    cfg = {"engine": f"ngl{len(layers) if isinstance(layers, list) else layers}",
           "model": MODEL, "quant": info["quant"],
           "kv_dtype": "f16", "kv_dtype_k": "f16", "kv_dtype_v": "f16",
           "ctx": 2048, "threads": 8, "threads_batch": 8, "batch": batch,
           "ubatch": ubatch, "flash_attn": True, "mmap": False,
           "n_gpu_layers": layers, "kv_offload": True,
           "seed": 42, "safety": 0.9}
    n = layers if isinstance(layers, int) else 999
    r = runner.run(cfg, PROMPT, bin_path=BIN, n_predict=64, label=f"ngl{n}/ub{ubatch}")
    if "peak_rss_mb" not in r:
        print(f"ngl={n:>3} ub={ubatch:>3}: FAILED {str(r.get('error'))[:70]}")
        return
    vram_engine = (r["peak_vram_mb"] or 0) - base
    print(f"ngl={n:>3} ub={ubatch:>3}: vram_abs={r['peak_vram_mb']:>7} "
          f"vram_engine={vram_engine:>7} tps={r['gen_tps']:>6} "
          f"rss={r['peak_rss_mb']:>7} ok={r['ok']}")


for ub in (128, 64, 32):
    run(999, ub)
for layers in (28, 24, 16):
    run(layers, 64)