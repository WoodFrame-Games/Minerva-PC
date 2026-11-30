"""Huge-context KV ladder: which codec keeps RSS flat at big context?

The KV cache is the context's whole memory price. f16 KV at 262144 tokens
on the 1.5B (28.7KB/token) is 7.3GB - more than the card, so it spills
into host RSS. The question is which codec (or placement) keeps the
context resident on the GPU instead. k8v4 (K q8_0 + V q4_0) is the
interesting one: on gigachat4 it dies on the GPU path; Qwen may take it.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minerva import gguf, runner, sysinfo  # noqa: E402

MODEL = r"C:\Work\gguf\Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"
BIN = r"C:\Work\llama.cpp\build-vulkan\bin\llama-cli.exe"
PROMPT = "What is 2+2? Answer just the number."
info = gguf.analyze(MODEL)
CTX = 262144
vram_total = sum(a["dedicated_mb"] for a in sysinfo.gpu_adapters_registry())
per = info["kv_per_token_bytes_f16"]
print(f"model {info['size_mb']}MB, KV f16/token={per}B -> at ctx {CTX}: "
      f"f16 {CTX*per/1048576:.0f}MB | q8_0 {CTX*per//2/1048576:.0f}MB | "
      f"k8v4 {CTX*(per//2+per//4)//2/1048576:.0f}MB | "
      f"q4_0 {CTX*per//4/1048576:.0f}MB ; vram {vram_total:.0f}MB "
      f"(free {vram_total - (sysinfo.gpu_used_mb() or 0):.0f}MB)")

CODECS = {
    "f16": ("f16", "f16"),
    "q8_0": ("q8_0", "q8_0"),
    "k8v4": ("q8_0", "q4_0"),
    "q4_0": ("q4_0", "q4_0"),
}
for name, (k, v) in CODECS.items():
    cfg = {"engine": f"kv{name}", "model": MODEL, "quant": info["quant"],
           "kv_dtype": name, "kv_dtype_k": k, "kv_dtype_v": v,
           "ctx": CTX, "threads": 8, "threads_batch": 8, "batch": 512,
           "ubatch": 128, "flash_attn": True, "mmap": False,
           "n_gpu_layers": 999, "kv_offload": True, "seed": 42,
           "safety": 0.9}
    r = runner.run(cfg, PROMPT, bin_path=BIN, n_predict=32,
                   rlimit_as_mb=22500, label=f"kv{name}")
    if "peak_rss_mb" not in r:
        print(f"kv={name:>5}: FAILED {str(r.get('error'))[:70]}", flush=True)
        continue
    print(f"kv={name:>5}: rc={r['returncode']} rss={r['peak_rss_mb']:>7} "
          f"commit={r['peak_vsize_mb']:>7} "
          f"vram={str(r.get('peak_vram_mb')):>7} "
          f"tps={str(r['gen_tps']):>6} wall={r['elapsed_s']:>6} "
          f"ok={r['ok']}", flush=True)