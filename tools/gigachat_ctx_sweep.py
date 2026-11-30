"""Max-context sweep, GPU path, q8_0 KV (the combo that allocates).

k8v4 (ctv q4_0) is a hard no on this build with -ngl>0 for gigachat4
(common_fit_params cannot create a context), so the sweep uses the
uniform q8_0 codec - and one f16 reference point at the top.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minerva import gguf, runner  # noqa: E402

GGUF = r"C:\Work\gguf\GigaChat4-37B-A4B-Q4_K_M\GigaChat4-37B-A4B-Q4_K_M.gguf"
BIN = r"C:\Work\llama.cpp\build-vulkan\bin\llama-cli.exe"
PROMPT = "What is 2+2? Answer just the number."
info = gguf.analyze(GGUF)

for ctx in (8192, 16384, 32768, 65536, 131072, 262144):
    cfg = {"engine": f"ctx{ctx}", "model": GGUF, "quant": info["quant"],
           "kv_dtype": "q8_0", "kv_dtype_k": "q8_0", "kv_dtype_v": "q8_0",
           "ctx": ctx, "threads": 8, "threads_batch": 8, "batch": 512,
           "ubatch": 128, "flash_attn": True, "mmap": True,
           "n_gpu_layers": 9, "kv_offload": True, "seed": 42,
           "safety": 0.9}
    r = runner.run(cfg, PROMPT, bin_path=BIN, n_predict=64,
                   rlimit_as_mb=22500, working_set_mb=9500,
                   label=f"ctx{ctx}")
    if "peak_rss_mb" not in r:
        print(f"ctx={ctx:>7}: FAILED {str(r.get('error'))[:70]}", flush=True)
        continue
    print(f"ctx={ctx:>7}: rc={r['returncode']} rss={r['peak_rss_mb']:>7} "
          f"commit={r['peak_vsize_mb']:>7} vram={r['peak_vram_mb']:>7} "
          f"tps={str(r['gen_tps']):>6} wall={r['elapsed_s']:>6} "
          f"ok={r['ok']}", flush=True)