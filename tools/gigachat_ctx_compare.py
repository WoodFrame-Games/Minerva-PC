"""Max context: stock llama (no caps) vs the same config through MINERVA.

Same binary, same flags - the only difference is MINERVA's two bounds
(job-object commit cap 22.5GB, live ws trim 9.5GB) and, for the third row,
stock defaults (no -ngl, no -ctk, native ctx request).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minerva import gguf, runner  # noqa: E402

GGUF = r"C:\Work\gguf\GigaChat4-37B-A4B-Q4_K_M\GigaChat4-37B-A4B-Q4_K_M.gguf"
BIN = r"C:\Work\llama.cpp\build-vulkan\bin\llama-cli.exe"
info = gguf.analyze(GGUF)


def cfg_for(ctx, ngl, kv_k, kv_v, mmap=True, t=8):
    return {"engine": "cmp", "model": GGUF, "quant": info["quant"],
            "kv_dtype": "custom", "kv_dtype_k": kv_k, "kv_dtype_v": kv_v,
            "ctx": ctx, "threads": t, "threads_batch": t, "batch": 512,
            "ubatch": 128, "flash_attn": True, "mmap": mmap,
            "n_gpu_layers": ngl, "kv_offload": True, "seed": 42,
            "safety": 0.9}


def show(tag, r):
    if "peak_rss_mb" not in r:
        print(f"{tag:>34}: FAILED {str(r.get('error'))[:70]}", flush=True)
        return
    print(f"{tag:>34}: rc={r['returncode']} rss={r['peak_rss_mb']:>7} "
          f"commit={r['peak_vsize_mb']:>7} "
          f"vram={str(r.get('peak_vram_mb')):>7} "
          f"tps={str(r['gen_tps']):>6} wall={r['elapsed_s']:>7} "
          f"ok={r['ok']}", flush=True)


for ctx in (262144, 524288, 1048576):
    r = runner.run(cfg_for(ctx, 9, "q8_0", "q8_0"), "What is 2+2? Answer "
                   "with just the number.", bin_path=BIN, n_predict=32)
    show(f"uncapped ctx={ctx}", r)
# stock defaults: native ctx request, f16 KV, no offload
r = runner.run(cfg_for(32768, 0, "f16", "f16"), "What is 2+2?",
               bin_path=BIN, n_predict=32)
show("stock defaults (ngl=0, f16, 32k)", r)