"""RSS-cap experiment on the GigaChat GPU path: does the working-set limit
buy resident RAM without costing tokens?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minerva import gguf, runner, sysinfo  # noqa: E402

GGUF = r"C:\Work\gguf\GigaChat4-37B-A4B-Q4_K_M\GigaChat4-37B-A4B-Q4_K_M.gguf"
BIN = r"C:\Work\llama.cpp\build-vulkan\bin\llama-cli.exe"
PROMPT = "What is 2+2? Answer just the number."
info = gguf.analyze(GGUF)


def run(ws_cap, ngl=9, ctx=2048, ubatch=128):
    cfg = {"engine": f"ws{ws_cap}", "model": GGUF, "quant": info["quant"],
           "kv_dtype": "f16", "kv_dtype_k": "f16", "kv_dtype_v": "f16",
           "ctx": ctx, "threads": 8, "threads_batch": 8, "batch": 512,
           "ubatch": ubatch, "flash_attn": True, "mmap": True,
           "n_gpu_layers": ngl, "kv_offload": True, "seed": 42,
           "safety": 0.9}
    t0 = __import__("time").monotonic()
    r = runner.run(cfg, PROMPT, bin_path=BIN, n_predict=64,
                   working_set_mb=ws_cap, rlimit_as_mb=22500,
                   label=f"ws{ws_cap}")
    if "peak_rss_mb" not in r:
        print(f"ws_cap={str(ws_cap):>6}: FAILED {str(r.get('error'))[:80]}")
        return
    print(f"ws_cap={str(ws_cap):>6}: peak={r['peak_rss_mb']:>7} "
          f"final={str(r.get('final_rss_mb')):>7} "
          f"trims={str(r.get('trims')):>4} "
          f"commit={r['peak_vsize_mb']:>7} tps={str(r['gen_tps']):>6} "
          f"wall={r['elapsed_s']:>6} ok={r['ok']}", flush=True)


for cap in (None, 16000, 14000, 12000, 9000):
    run(cap)