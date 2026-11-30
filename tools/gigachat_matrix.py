"""GigaChat4-37B-A4B: the full CPU/GPU matrix through MINERVA's runner.

Sequenced, measured live (RSS/commit/VRAM + engine timings), one row per
config. The 22GB model is the long pole (~1-3 min per load from page
cache); every config is a separate process so nothing carries over.

Configs: load mode x KV codec x threads x GPU layers x ubatch x KV
placement, with the hard job cap where the RAM budget demands it.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minerva import gguf, runner, sysinfo  # noqa: E402

GGUF = r"C:\Work\gguf\GigaChat4-37B-A4B-Q4_K_M\GigaChat4-37B-A4B-Q4_K_M.gguf"
BIN_CPU = r"C:\Work\llama.cpp\build\bin\llama-cli.exe"
BIN_GPU = r"C:\Work\llama.cpp\build-vulkan\bin\llama-cli.exe"
PROMPT = "What is 2+2? Answer just the number."
info = gguf.analyze(GGUF)
CAP = 22500  # hard job cap (commit) for runs that must stay in RAM


def run(tag, *, binary, layers=0, kv="f16", threads=8, mmap=True,
        ubatch=128, batch=512, kv_offload=True, ctx=2048, cap=None, n=64):
    cfg = {"engine": tag, "model": GGUF, "quant": info["quant"],
           "kv_dtype": kv, "ctx": ctx, "threads": threads,
           "threads_batch": threads, "batch": batch, "ubatch": ubatch,
           "flash_attn": True, "mmap": mmap, "n_gpu_layers": layers,
           "kv_offload": kv_offload, "seed": 42, "safety": 0.9}
    t0 = time.monotonic()
    r = runner.run(cfg, PROMPT, bin_path=binary, n_predict=n,
                   rlimit_as_mb=cap, label=tag)
    if "peak_rss_mb" not in r:
        print(f"{tag:>34}: FAILED {str(r.get('error'))[:90]}", flush=True)
        return
    vram_engine = max(0.0, (r.get("peak_vram_mb") or 0)
                      - (sysinfo.gpu_used_mb() or 0))
    print(f"{tag:>34}: rc={r['returncode']} rss={r['peak_rss_mb']:>7} "
          f"commit={r['peak_vsize_mb']:>7} vram={vram_engine:>6} "
          f"tps={str(r['gen_tps']):>6} wall={r['elapsed_s']:>6} "
          f"ok={r['ok']} cap_err={'Y' if r.get('cap_error') else '-'}",
          flush=True)


print(f"== GigaChat4-37B-A4B matrix | weights={info['size_mb']}MB "
      f"layers={info['layers']} per_layer={info['size_mb']/info['layers']:.0f}MB "
      f"kv_f16/token={info['kv_per_token_bytes_f16']} | "
      f"avail={sysinfo.memory_mb()['available_mb']:.0f}MB "
      f"vram_free={sum(a['dedicated_mb'] for a in sysinfo.gpu_adapters_registry()) - (sysinfo.gpu_used_mb() or 0):.0f}MB",
      flush=True)

print("--- CPU: load mode x KV x threads (job cap 22.5GB) ---", flush=True)
for kv in ("f16", "k8v4", "q8_0"):
    run(f"cpu mmap kv={kv}", binary=BIN_CPU, kv=kv, cap=CAP)
for t in (4, 16):
    run(f"cpu mmap kv=k8v4 t={t}", binary=BIN_CPU, kv="k8v4", threads=t,
        cap=CAP)
run("cpu mmap kv=k8v4 ctx=8192", binary=BIN_CPU, kv="k8v4", ctx=8192, cap=CAP)
run("cpu -lm none kv=q8_0", binary=BIN_CPU, kv="q8_0", mmap=False, cap=CAP)

print("--- GPU: offload fit x ubatch x KV placement ---", flush=True)
for ngl in (4, 8, 9):
    run(f"gpu mmap ngl={ngl} ub=128", binary=BIN_GPU, layers=ngl, cap=CAP)
run("gpu mmap ngl=8 ub=32", binary=BIN_GPU, layers=8, ubatch=32, cap=CAP)
run("gpu mmap ngl=8 nkvo", binary=BIN_GPU, layers=8, kv_offload=False,
    cap=CAP)
run("gpu -lm none ngl=8 (no cap)", binary=BIN_GPU, layers=8, mmap=False)
print("== matrix done ==", flush=True)