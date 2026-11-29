"""Server-side GPU probe: llama-server (Vulkan) vs CPU, measured live.

Spawns llama-server with a config, issues chat requests, samples system RAM
and per-process VRAM through the whole server lifetime.

Usage:
  python tools/gpu_server_probe.py [--ngl 999|0] [--lm mmap|none] [--ctx 2048]
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minerva import gguf, planner, server_runner, sysinfo  # noqa: E402

MODEL = r"C:\Work\gguf\Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"
BIN_CPU = r"C:\Work\llama.cpp\build\bin\llama-server.exe"
BIN_GPU = r"C:\Work\llama.cpp\build-vulkan\bin\llama-server.exe"

ap = argparse.ArgumentParser()
ap.add_argument("--ngl", type=int, default=999)
ap.add_argument("--lm", choices=["mmap", "none"], default="mmap")
ap.add_argument("--ctx", type=int, default=2048)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--duration", type=int, default=30)
ap.add_argument("--model", default=MODEL)
args = ap.parse_args()

info = gguf.analyze(args.model)
cfg = planner.baseline_config(info, threads=args.threads)
cfg.update({
    "engine": "probe",
    "ctx": args.ctx,
    "kv_dtype": "f16",
    "mmap": args.lm == "mmap",
    "flash_attn": True,
    "n_gpu_layers": args.ngl,
})

bin_path = BIN_GPU if args.ngl else BIN_CPU
print(f"[probe] bin={bin_path}")
print(f"[probe] ngl={args.ngl} lm={args.lm} ctx={args.ctx} "
      f"threads={args.threads}")
print(f"[probe] gpu: {sysinfo.gpu_adapters_registry()} "
      f"used now: {sysinfo.gpu_used_mb()}MB")

srv = server_runner.Server(cfg, bin_path)
t0 = time.monotonic()
srv.start()
print(f"[probe] server up in {time.monotonic() - t0:.1f}s pid={srv.proc.pid}")
try:
    vram_seen = 0.0
    dumped = False
    prompts = ["What is 17+26? Answer with just the number.",
               "Why is the sky blue? Answer briefly.",
               "Count slowly from 1 to 40."]
    idle_start = time.monotonic()
    rps = 0
    while time.monotonic() - t0 < args.duration:
        r = srv.chat(prompts[rps % len(prompts)], n_predict=32,
                     stream=False)
        vram_seen = max(vram_seen, srv.stats["max_vram_kb"] / 1024)
        print(f"[probe] chat {rps}: ok={bool(r.get('content'))} "
              f"tps={(r.get('predicted_n') or 0)/max(0.001,(r.get('predicted_ms') or 1)/1000):.1f} "
              f"vram={vram_seen:.0f}MB")
        rps += 1
        if not dumped and rps == 3:
            dumped = True
            import subprocess
            for i in range(3):
                smi = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used",
                     "--format=csv,noheader"], capture_output=True,
                    text=True, timeout=30)
                nv = sysinfo.gpu_nvml_memory()
                print(f"[probe] #{i} nvml={nv} "
                      f"nvidia-smi={(smi.stdout or '').strip()!r}")
                break
        time.sleep(1.0)
finally:
    m = srv.metrics()
    srv.stop()
print(f"[probe] RESULT ngl={args.ngl} lm={args.lm} "
      f"rss={m['rss_mb']}MB commit={m['vpeak_mb']}MB "
      f"vram={m['vram_mb']}MB chats={rps}")