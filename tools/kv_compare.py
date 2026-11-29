"""Targeted A/B: f16 vs k8v4 vs q8_0 KV at one ctx, measured (llama-cli)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minerva import gguf, runner  # noqa: E402

MODEL = r"C:\Work\gguf\Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"
BIN = r"C:\Work\llama.cpp\build-vulkan\bin\llama-cli.exe"
PROMPT = "What is 2+2? Answer with just the number."
CTX = 8192

info = gguf.analyze(MODEL)
kv_kv = {"f16": ("f16", "f16"), "k8v4": ("q8_0", "q4_0"), "q8_0": ("q8_0", "q8_0")}
print(f"model kv bytes/token: f16={info['kv_per_token_bytes_f16']} "
      f"q8_0={info['kv_per_token_bytes_q8_0']}  ctx={CTX}")
for name, (k, v) in kv_kv.items():
    cfg = {"engine": "AB", "model": MODEL, "quant": info["quant"],
           "kv_dtype": name, "kv_dtype_k": k, "kv_dtype_v": v,
           "ctx": CTX, "threads": 8, "threads_batch": 8, "batch": 512,
           "ubatch": 128, "flash_attn": True, "mmap": False,
           "seed": 42, "safety": 0.9}
    r = runner.run(cfg, PROMPT, bin_path=BIN, n_predict=32)
    if "returncode" not in r:
        print(f"kv={name:>5}: FAILED {r.get('error')}")
        continue
    print(f"kv={name:>5}: rc={r['returncode']} rss={r['peak_rss_mb']}MB "
          f"commit={r['peak_vsize_mb']}MB tps={r['gen_tps']} "
          f"answer={r['answer'][:30]!r} ok={r['ok']}")