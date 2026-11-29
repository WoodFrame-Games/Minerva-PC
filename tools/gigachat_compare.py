"""GigaChat-37B-A4B Q4_K_M: MINERVA (llama-server/Vulkan) vs Ollama.

Same model file, same prompts, live sampling of RSS / commit / VRAM
(nvidia-smi) and engine-reported throughput.

Usage: python tools/gigachat_compare.py [--ctx 2048] [--n 64]
"""
import argparse
import json
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minerva import gguf, planner, server_runner, sysinfo  # noqa: E402

GGUF = r"C:\Work\gguf\GigaChat4-37B-A4B-Q4_K_M\GigaChat4-37B-A4B-Q4_K_M.gguf"
SERVER_VK = r"C:\Work\llama.cpp\build-vulkan\bin\llama-server.exe"
OLLAMA = r"C:\Users\USER\AppData\Local\Programs\Ollama\ollama.exe"
TAG = "gigachat-minerva"

PROMPTS = ["Count slowly from 1 to 40.", "What is 2+2? Answer just the number."]


def sample_stream(stop: threading.Event, out: dict, pid_filter=None):
    """1Hz sampler: RSS of target processes + adapter VRAM (absolute)."""
    peak_rss = peak_commit = peak_vram = 0.0
    psutil_free = False
    while not stop.is_set():
        rss = commit = 0.0
        names = ("ollama", "ollama_llama_server", "llama-server")
        out_ps = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-Process | Where-Object { $_.ProcessName -match 'ollama|llama' } "
             "| Select-Object Id,ProcessName,WorkingSet64 | ConvertTo-Json -Compress"],
            capture_output=True, text=True, timeout=60)
        try:
            for row in json.loads(out_ps.stdout or "[]"):
                row = row if isinstance(row, dict) else {}
                name = str(row.get("ProcessName", "")).lower()
                if pid_filter and int(row.get("Id", 0)) != pid_filter:
                    continue
                if not pid_filter and not any(n in name for n in names):
                    continue
                rss += int(row.get("WorkingSet64", 0)) / 1048576
        except Exception:
            pass
        used = sysinfo.gpu_used_mb()
        if used:
            peak_vram = max(peak_vram, used)
        if rss:
            peak_rss = max(peak_rss, rss)
        stop.wait(1.0)
    out.update({"peak_rss": round(peak_rss, 1), "peak_vram": round(peak_vram, 1)})


def run_minerva(ctx: int, n: int) -> dict:
    info = gguf.analyze(GGUF)
    cfg = planner.baseline_config(info, threads=8)
    cfg.update({"engine": "minerva", "ctx": ctx, "kv_dtype": "f16",
                "mmap": True, "flash_attn": True, "n_gpu_layers": 999})
    print(f"[minerva] server start (33 layers, 22.2GB, ngl=999, ctx={ctx}) ...",
          flush=True)
    t0 = time.monotonic()
    srv = server_runner.Server(cfg, SERVER_VK)
    srv.start(timeout=1200)
    load_s = round(time.monotonic() - t0, 1)
    print(f"[minerva] server up in {load_s}s (auto-reduced offload), "
          f"vr={srv.metrics()}", flush=True)

    stats: dict = {}
    stop = threading.Event()
    pid = srv.proc.pid
    sampler = threading.Thread(target=sample_stream,
                               args=(stop, stats, pid), daemon=True)
    sampler.start()
    results = []
    try:
        for p in PROMPTS:
            t0 = time.monotonic()
            r = srv.chat(p, n_predict=n, stream=False, timeout=1200)
            wall = round(time.monotonic() - t0, 2)
            tps = ((r.get("predicted_n") or 0)
                   / max(0.001, (r.get("predicted_ms") or 1) / 1000))
            print(f"[minerva] chat: n={r.get('predicted_n')} tps={tps:.1f} "
                  f"wall={wall}s vram_now={sysinfo.gpu_used_mb()}", flush=True)
            results.append({"tps": round(tps, 1), "n": r.get("predicted_n")})
    finally:
        stop.set()
        sampler.join(timeout=3)
        m = srv.metrics()
        srv.stop()
    return {"load_s": load_s, "rss_mb": m["rss_mb"], "commit_mb": m["vpeak_mb"],
            "vram_abs_mb": round(m["vram_mb"] or 0, 1),
            "vram_sampled_mb": stats.get("peak_vram"),
            "rss_sampled": stats.get("peak_rss"), "chats": results,
            "answer": r.get("content", "")[:200]}


def run_ollama(n: int) -> dict:
    modelfile = Path(r"C:\Work\gguf\Modelfile.gigachat")
    modelfile.write_text(f"FROM {GGUF}\n", encoding="utf-8")
    print("[ollama] creating model from local gguf ...", flush=True)
    t0 = time.monotonic()
    created = subprocess.run([OLLAMA, "create", TAG, "-f", str(modelfile)],
                             capture_output=True, text=True, timeout=1800)
    print(f"[ollama] create rc={created.returncode} in "
          f"{time.monotonic() - t0:.0f}s :: "
          f"{(created.stderr or created.stdout or '').strip()[:200]}",
          flush=True)

    stats: dict = {}
    stop = threading.Event()
    sampler = threading.Thread(target=sample_stream,
                               args=(stop, stats, None), daemon=True)
    sampler.start()
    results = []
    t_load = time.monotonic()
    try:
        for p in PROMPTS:
            body = json.dumps({
                "model": TAG, "prompt": p, "stream": False,
                "options": {"num_predict": n, "temperature": 0},
            }).encode()
            req = urllib.request.Request(
                "http://127.0.0.1:11434/api/generate", data=body,
                headers={"Content-Type": "application/json"})
            t0 = time.monotonic()
            obj = json.loads(urllib.request.urlopen(req, timeout=1800).read())
            wall = round(time.monotonic() - t0, 2)
            load = round(time.monotonic() - t_load, 2)
            t_load = time.monotonic()
            eval_ms = obj.get("eval_duration", 0) / 1e6
            tps = (obj.get("eval_count") or 0) / max(0.001, eval_ms / 1000)
            print(f"[ollama] chat: n={obj.get('eval_count')} tps={tps:.1f} "
                  f"wall={wall}s (first call includes load {load}s) "
                  f"vram_now={sysinfo.gpu_used_mb()}", flush=True)
            results.append({"tps": round(tps, 1), "n": obj.get("eval_count")})
            answer = obj.get("response", "")[:200]
    finally:
        stop.set()
        sampler.join(timeout=3)
    return {"rss_sampled": stats.get("peak_rss"),
            "vram_sampled_mb": stats.get("peak_vram"), "chats": results,
            "answer": answer}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--only", choices=["minerva", "ollama", "both"],
                    default="both")
    args = ap.parse_args()

    rows = {}
    if args.only in ("minerva", "both"):
        rows["minerva"] = run_minerva(args.ctx, args.n)
    if args.only in ("ollama", "both"):
        rows["ollama"] = run_ollama(args.n)

    print("\n================ GigaChat-37B-A4B Q4_K_M (22.2GB) ================")
    print(f"{'engine':>10} {'load_s':>8} {'RSS':>9} {'commit':>9} {'VRAM':>9} {'t/s':>7}")
    for name, r in rows.items():
        tps = r["chats"][-1]["tps"] if r.get("chats") else None
        print(f"{name:>10} {r.get('load_s', '-'):>8} "
              f"{str(r.get('rss_mb') or r.get('rss_sampled')):>9} "
              f"{str(r.get('commit_mb', '-')):>9} "
              f"{str(r.get('vram_abs_mb') or r.get('vram_sampled_mb')):>9} "
              f"{str(tps):>7}")
    for name, r in rows.items():
        print(f"[{name}] answer: {r.get('answer', '')!r}")
    print("VRAM is adapter usage sampled at 1Hz; absolute includes desktop "
          "compositing (~1.4GB baseline).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())