"""VRAM-budget A/B on the shared model: full offload vs budgeted fit."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minerva import gguf, planner, runner, sysinfo  # noqa: E402

MODEL = r"C:\Work\gguf\Qwen3.5-4B-Instruct-Q4_K_M.gguf"
BIN = r"C:\Work\llama.cpp\build-vulkan\bin\llama-cli.exe"
PROMPT = "What is 2+2? Answer just the number."

info = gguf.analyze(MODEL)
rows = sysinfo.gpu_adapters_registry()
print(f"vram total={sum(a['dedicated_mb'] for a in rows):.0f} "
      f"used={sysinfo.gpu_used_mb()}")


def run(tag, n_gpu_layers, kv_offload, budget=None):
    cfg = {"engine": tag, "model": MODEL, "quant": info["quant"],
           "kv_dtype": "f16", "kv_dtype_k": "f16", "kv_dtype_v": "f16",
           "ctx": 2048, "threads": 8, "threads_batch": 8, "batch": 512,
           "ubatch": 128, "flash_attn": True, "mmap": True,
           "n_gpu_layers": n_gpu_layers, "kv_offload": kv_offload,
           "vram_budget_mb": budget, "seed": 42, "safety": 0.9}
    cap = int(budget) if budget else None
    r = runner.run(cfg, PROMPT, bin_path=BIN, n_predict=64, rlimit_as_mb=cap,
                   label=tag)
    if "peak_rss_mb" not in r:
        print(f"{tag:>22}: FAILED {str(r.get('error'))[:80]}")
        return
    print(f"{tag:>22}: rc={r['returncode']} vram={r['peak_vram_mb']} "
          f"rss={r['peak_rss_mb']} commit={r['peak_vsize_mb']} "
          f"tps={r['gen_tps']} ok={r['ok']} cap_err={r.get('cap_error')}")


base = sysinfo.gpu_used_mb() or 0
run("full offload (999)", 999, True)
print(f"{'(baseline vram was':>22}  {base:.0f}MB)")
for budget in (2500, 1500):
    plan = planner.vram_plan(info, 2048, "f16", vram_budget_mb=budget)
    print(f"{'plan ' + str(budget):>22}: {plan['reason']}, "
          f"kv_offload={plan['kv_offload']}, est {plan['est_vram_mb']}MB")
    run(f"budget {budget}", plan["n_gpu_layers"], plan["kv_offload"], budget)