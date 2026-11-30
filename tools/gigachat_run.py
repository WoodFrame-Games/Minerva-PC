"""Run GigaChat4-37B-A4B through MINERVA with the measured winning config.

Defaults reproduce the 9.3GB-RSS row (GPU path, ngl=9, mmap, ctx 2048,
job cap 22.5GB commit, live ws trim 9.0/9.5GB resident, 64 tokens):

    python tools/gigachat_run.py -p "What is 2+2?"
    python tools/gigachat_run.py -p "..." --ws-cap 9500 --layers 9

The two things plain llama-cli cannot do (both are MINERVA's runner duty):
  * the job-object commit cap (RLIMIT_AS analog)
  * the live resident-set trim (SetProcessWorkingSetSizeEx, hard max)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minerva import gguf, runner  # noqa: E402

GGUF = r"C:\Work\gguf\GigaChat4-37B-A4B-Q4_K_M\GigaChat4-37B-A4B-Q4_K_M.gguf"
BIN = r"C:\Work\llama.cpp\build-vulkan\bin\llama-cli.exe"

ap = argparse.ArgumentParser()
ap.add_argument("-p", "--prompt", default="What is 2+2? Answer just the number.")
ap.add_argument("-n", type=int, default=64)
ap.add_argument("--layers", type=int, default=9,
                help="layers offloaded to the GPU (room-fit on this box)")
ap.add_argument("--ctx", type=int, default=2048)
ap.add_argument("--kv", default="f16", choices=["f16", "k8v4", "q8_0"])
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--ubatch", type=int, default=128)
ap.add_argument("--batch", type=int, default=512)
ap.add_argument("--ws-cap", type=int, default=9500,
                help="hard resident-set ceiling in MB (the trim lags the "
                     "cap by ~3%%, so 9500 holds a 9.3GB peak)")
ap.add_argument("--commit-cap", type=int, default=22500,
                help="job-object ProcessMemoryLimit in MB (host commit)")
ap.add_argument("--model", default=GGUF)
ap.add_argument("--bin", default=BIN)
args = ap.parse_args()

info = gguf.analyze(args.model)
cfg = {"engine": "minerva-pc", "model": args.model, "quant": info["quant"],
       "kv_dtype": args.kv, "ctx": args.ctx, "threads": args.threads,
       "threads_batch": args.threads, "batch": args.batch,
       "ubatch": args.ubatch, "flash_attn": True, "mmap": True,
       "n_gpu_layers": args.layers, "kv_offload": True,
       "seed": 42, "safety": 0.9}
r = runner.run(cfg, args.prompt, bin_path=args.bin, n_predict=args.n,
               rlimit_as_mb=args.commit_cap,
               working_set_mb=args.ws_cap,
               label="gigachat")
if "peak_rss_mb" not in r:
    print(f"FAILED: {r.get('error')}")
    raise SystemExit(1)
print(f"answer : {r['answer'][:200]}")
print(f"rc={r['returncode']} ok={r['ok']} gen_tps={r['gen_tps']}")
print(f"peak_rss={r['peak_rss_mb']}MB final_rss={r.get('final_rss_mb')}MB "
      f"trims={r.get('trims')} commit={r['peak_vsize_mb']}MB "
      f"vram={r.get('peak_vram_mb')}MB wall={r['elapsed_s']}s")
print(f"cmd    : {' '.join(r['cmd'])}")