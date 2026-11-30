"""The last two context points: 512k and the native 1M."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minerva import gguf, runner  # noqa: E402

GGUF = r"C:\Work\gguf\GigaChat4-37B-A4B-Q4_K_M\GigaChat4-37B-A4B-Q4_K_M.gguf"
BIN = r"C:\Work\llama.cpp\build-vulkan\bin\llama-cli.exe"
info = gguf.analyze(GGUF)

for ctx in (524288, 1048576):
    cfg = {"engine": f"ctx{ctx}", "model": GGUF, "quant": info["quant"],
           "kv_dtype": "q8_0", "kv_dtype_k": "q8_0", "kv_dtype_v": "q8_0",
           "ctx": ctx, "threads": 8, "threads_batch": 8, "batch": 512,
           "ubatch": 128, "flash_attn": True, "mmap": True,
           "n_gpu_layers": 9, "kv_offload": True, "seed": 42,
           "safety": 0.9}
    r = runner.run(cfg, "What is 2+2?", bin_path=BIN, n_predict=32,
                   rlimit_as_mb=22500, working_set_mb=9500,
                   label=f"ctx{ctx}")
    if "peak_rss_mb" not in r:
        tail = ""
        print(f"ctx={ctx:>8}: FAILED {str(r.get('error'))[:80]}", flush=True)
        continue
    print(f"ctx={ctx:>8}: rc={r['returncode']} rss={r['peak_rss_mb']} "
          f"commit={r['peak_vsize_mb']} vram={r['peak_vram_mb']} "
          f"tps={r['gen_tps']} ok={r['ok']} wall={r['elapsed_s']}s",
          flush=True)