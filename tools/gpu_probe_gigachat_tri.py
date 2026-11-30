"""GigaChat4-37B-A4B: three-way engine comparison, measured live.

  stock    - plain llama-cli with stock flags (mmap, f16 KV, FA auto,
             thread auto), only -c given (the model's native 1M ctx cannot
             allocate) and -n for token count
  minerva  - the same model through MINERVA's planner/tuner path
  magnitude- handled separately once the family port lands

Every leg samples system RAM/commit (GetProcessMemoryInfo) and adapter VRAM
(nvidia-smi, 1Hz) around the child, and reads engine-reported throughput.

Usage: python tools/gigachat_tri.py --legs stock,minerva
"""
import argparse
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minerva import gguf, planner, probe as device, runner, sysinfo  # noqa: E402

GGUF = r"C:\Work\gguf\GigaChat4-37B-A4B-Q4_K_M\GigaChat4-37B-A4B-Q4_K_M.gguf"
BIN_CPU = r"C:\Work\llama.cpp\build\bin\llama-cli.exe"        # stock CPU build
PROMPT = "Count slowly from 1 to 40."


class Sampler(threading.Thread):
    def __init__(self, pid: int, gpu: bool):
        super().__init__(daemon=True)
        self.pid = pid
        self.gpu = gpu
        self.stop = threading.Event()
        self.peak_rss = self.peak_commit = self.peak_vram = 0.0

    def run(self):
        while not self.stop.is_set():
            m = sysinfo.process_memory(self.pid)
            if m:
                self.peak_rss = max(self.peak_rss, m["rss_kb"] / 1024)
                self.peak_commit = max(self.peak_commit, m["vpeak_kb"] / 1024)
            if self.gpu:
                used = sysinfo.gpu_used_mb()
                if used:
                    self.peak_vram = max(self.peak_vram, used)
            self.stop.wait(0.05)

    def join(self, timeout=None):
        self.stop.set()
        super().join(timeout)


def spawn_and_watch(cmd, gpu: bool, timeout: int = 1800) -> dict:
    print(f"[run] {' '.join(cmd)}", flush=True)
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            errors="replace", bufsize=1)
    s = Sampler(proc.pid, gpu)
    s.start()
    try:
        out, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
    s.join()
    return {
        "rc": proc.returncode, "out": out or "",
        "wall_s": round(time.monotonic() - t0, 1),
        "peak_rss_mb": round(s.peak_rss, 1),
        "peak_commit_mb": round(s.peak_commit, 1),
        "peak_vram_mb": round(s.peak_vram, 1),
    }


def tps_from_out(text: str):
    import re

    m = re.search(r"Prompt:\s*([\d.]+)\s*t/s.*?Generation:\s*([\d.]+)\s*t/s",
                  text, re.S)
    if not m:
        return None, None
    return float(m.group(1)), float(m.group(2))


def leg_stock(n: int) -> dict:
    cmd = [BIN_CPU, "-m", GGUF, "-p", PROMPT, "-n", str(n), "-c", "2048"]
    r = spawn_and_watch(cmd, gpu=False)
    p_tps, g_tps = tps_from_out(r["out"])
    r.update({"prompt_tps": p_tps, "gen_tps": g_tps, "leg": "stock"})
    return r


def leg_minerva(n: int) -> dict:
    info = gguf.analyze(GGUF)
    probed = device.probe()
    print(f"[minerva] planner: avail={probed['memory']['available_mb']}MB "
          f"weights={info['size_mb']}MB", flush=True)
    verdict = {"leg": "minerva", "planner": None, "runs": []}
    try:
        cfg = planner.make_plan(info, probed["memory"], probed["cpu"],
                                ctx_request=2048)
        print(f"[minerva] plan: {cfg['ctx']} {cfg['kv_dtype']} "
              f"t={cfg['threads']} est={cfg['estimated_rss_mb']}", flush=True)
        cmd = [BIN_CPU] + planner.to_flags(cfg, prompt=PROMPT, n_predict=n)
        r = spawn_and_watch(cmd, gpu=False)
        p_tps, g_tps = tps_from_out(r["out"])
        r.update({"prompt_tps": p_tps, "gen_tps": g_tps, "plan": cfg})
        verdict["runs"].append(r)
    except (MemoryError, ValueError) as exc:
        verdict["planner"] = f"REFUSED: {exc}"
        print(f"[minerva] planner refused: {exc}", flush=True)
    return verdict


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--legs", default="stock,minerva")
    ap.add_argument("--n", type=int, default=64)
    args = ap.parse_args()

    print(f"[env] gpu={sysinfo.gpu_adapters_registry()} "
          f"avail={sysinfo.memory_mb()['available_mb']}MB", flush=True)
    results = {}
    for leg in args.legs.split(","):
        if leg == "stock":
            results["stock"] = leg_stock(args.n)
        elif leg == "minerva":
            results["minerva"] = leg_minerva(args.n)

    print("\n================ GigaChat4-37B-A4B Q4_K_M ================")
    for name, r in results.items():
        if name == "minerva":
            print(f"minerva: planner: {r['planner']}")
            for run in r["runs"]:
                print(f"  run: rc={run['rc']} rss={run['peak_rss_mb']}MB "
                      f"commit={run['peak_commit_mb']}MB "
                      f"gen_t/s={run['gen_tps']} wall={run['wall_s']}s")
            if not r["runs"]:
                print("  (no execution: refused by the planner)")
            continue
        print(f"{name:>8}: rc={r['rc']} rss={r['peak_rss_mb']}MB "
              f"commit={r['peak_commit_mb']}MB vram={r['peak_vram_mb']}MB "
              f"gen_t/s={r['gen_tps']} wall={r['wall_s']}s")
        tail = (r["out"] or "").strip().splitlines()[-3:]
        for line in tail:
            print(f"    | {line[:120]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())