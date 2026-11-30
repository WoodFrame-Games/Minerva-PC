"""Three-way engine comparison on a SHARED model (one file, three runtimes).

  stock    - llama-cli, stock flags (mmap, f16 KV, FA auto, thread auto)
  minerva  - llama-cli, MINERVA plan (ctx from RAM budget, -lm none, FA on,
             tuned -b/-ub, threads = cores-2)
  magnitude- magnitude-engine (serve binary), its own auto device placement

Each leg is sampled live for system RAM/commit and adapter VRAM (nvidia-smi,
1Hz), and reads engine-reported throughput. llama-cli legs print t/s from
llama.cpp's own timings; magnitude reads /v1/chat/completions timings.

Usage: python tools/tri_shared.py --model M.gguf [--legs stock,minerva,magnitude]
"""
import argparse
import json
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minerva import gguf, planner, probe as device, sysinfo  # noqa: E402

BIN_CPU = r"C:\Work\llama.cpp\build\bin\llama-cli.exe"
MAGNITUDE = r"C:\Work\magnitude\inference\target\release\magnitude-engine.exe"
PROMPT = "Count slowly from 1 to 40."


class Sampler(threading.Thread):
    def __init__(self, pid, gpu=False):
        super().__init__(daemon=True)
        self.pid, self.gpu = pid, gpu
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


def _tps_llama(text):
    m = re.search(r"Prompt:\s*([\d.]+)\s*t/s.*?Generation:\s*([\d.]+)\s*t/s",
                  text, re.S)
    return (float(m.group(1)), float(m.group(2))) if m else (None, None)


def run_llama_cli(flags, n, gpu=False, binary=None):
    cmd = [binary or BIN_CPU] + flags
    print(f"[run] {' '.join(cmd)}", flush=True)
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            errors="replace", bufsize=1)
    s = Sampler(proc.pid, gpu)
    s.start()
    try:
        out, _ = proc.communicate(timeout=1800)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
    s.join()
    p_tps, g_tps = _tps_llama(out or "")
    return {"rc": proc.returncode, "prompt_tps": p_tps, "gen_tps": g_tps,
            "peak_rss_mb": round(s.peak_rss, 1),
            "peak_commit_mb": round(s.peak_commit, 1),
            "peak_vram_mb": round(s.peak_vram, 1),
            "wall_s": round(time.monotonic() - t0, 1)}


def _drain(pipe, sink: list):
    for line in iter(pipe.readline, ""):
        sink.append(line)
    pipe.close()


def run_magnitude(model, n, port=8231, device="vulkan", ctx=4096):
    cmd = [MAGNITUDE, "--model", model, "--port", str(port),
           "--host", "127.0.0.1", "--device", device,
           "--context-tokens", str(ctx)]
    print(f"[run] {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            errors="replace", bufsize=1)
    log: list[str] = []
    drain = threading.Thread(target=_drain,
                             args=(proc.stdout, log), daemon=True)
    drain.start()
    s = Sampler(proc.pid, gpu=True)
    s.start()
    try:
        ready = False
        t_start = time.monotonic()
        while time.monotonic() - t_start < 1800:
            if any("serving http" in line for line in log):
                ready = True
                break
            if any("internal load failure" in line for line in log):
                break
            if proc.poll() is not None:
                break
            time.sleep(0.5)
        if not ready:
            try:
                proc.terminate()
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
            s.join()
            return {"rc": proc.returncode, "error": "".join(log)[-300:],
                    "wall_s": round(time.monotonic() - t_start, 1)}
        load_s = round(time.monotonic() - t_start, 1)
        result = {"load_s": load_s, "chats": []}
        model_name = Path(model).stem
        for p in [PROMPT, "What is 2+2? Answer just the number."]:
            body = json.dumps({
                "model": model_name,
                "messages": [{"role": "user", "content": p}],
                "max_tokens": n, "temperature": 0, "stream": False,
            }).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                headers={"Content-Type": "application/json"})
            t0 = time.monotonic()
            obj = json.loads(urllib.request.urlopen(req, timeout=1800).read())
            wall = time.monotonic() - t0
            tms = obj.get("timings", {})
            tps = (tms.get("predicted_n") or 0) / max(
                0.001, (tms.get("predicted_ms") or 1) / 1000)
            print(f"[magnitude] n={tms.get('predicted_n')} tps={tps:.1f} "
                  f"wall={wall:.1f}s prompt_tps={tms.get('prompt_per_second')}",
                  flush=True)
            result["chats"].append({"tps": round(tps, 1)})
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=20)
        except Exception:
            proc.kill()
        s.join()
    result.update({
        "rc": 0,
        "gen_tps": result["chats"][-1]["tps"] if result["chats"] else None,
        "peak_rss_mb": round(s.peak_rss, 1),
        "peak_commit_mb": round(s.peak_commit, 1),
        "peak_vram_mb": round(s.peak_vram, 1),
    })
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--legs", default="stock,minerva,magnitude")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--bin", default=None,
                    help="llama-cli binary for the stock/minerva legs "
                         "(default: the CPU build)")
    ap.add_argument("--device", default="vulkan",
                    help="magnitude backend: vulkan|cuda|cpu")
    args = ap.parse_args()

    info = gguf.analyze(args.model)
    probed = device.probe()
    print(f"[env] model={info['quant']} {info['params_b']}B "
          f"size={info['size_mb']}MB cores={probed['cpu']['cores']} "
          f"avail={probed['memory']['available_mb']}MB "
          f"gpu={sysinfo.gpu_adapters_registry()}", flush=True)

    rows = {}
    legs = args.legs.split(",")
    for leg in legs:
        if leg == "stock":
            rows["stock"] = run_llama_cli(
                ["-m", args.model, "-p", PROMPT, "-n", str(args.n),
                 "-c", "2048"], args.n, binary=args.bin)
        elif leg == "minerva":
            try:
                cfg = planner.make_plan(info, probed["memory"],
                                        probed["cpu"], ctx_request=2048,
                                        threads=args.threads)
                rows["minerva"] = run_llama_cli(
                    planner.to_flags(cfg, prompt=PROMPT, n_predict=args.n),
                    args.n, binary=args.bin)
                rows["minerva"]["plan"] = {
                    "ctx": cfg["ctx"], "kv": cfg["kv_dtype"],
                    "threads": cfg["threads"], "est_rss": cfg["estimated_rss_mb"]}
            except (MemoryError, ValueError) as exc:
                rows["minerva"] = {"error": f"planner refused: {exc}"}
        elif leg == "magnitude":
            rows["magnitude"] = run_magnitude(args.model, args.n,
                                              device=args.device)

    print(f"\n================ THREE ENGINES — {Path(args.model).name} "
          f"({info['quant']} {info['params_b']}B) ================")
    print(f"{'engine':>10} {'rc':>4} {'RSS':>9} {'commit':>9} {'VRAM':>9} "
          f"{'gen t/s':>8} {'note'}")
    for name, r in rows.items():
        if r is None:
            continue
        if "error" in r:
            print(f"{name:>10} {'-':>4} {'-':>9} {'-':>9} {'-':>9} {'-':>8} "
                  f"{r['error'][:90]}")
            continue
        print(f"{name:>10} {r.get('rc'):>4} "
              f"{str(r.get('peak_rss_mb')):>9} "
              f"{str(r.get('peak_commit_mb')):>9} "
              f"{str(r.get('peak_vram_mb')):>9} "
              f"{str(r.get('gen_tps')):>8} "
              f"{'load ' + str(r['load_s']) + 's' if 'load_s' in r else ''}"
              f"{' est_rss ' + str(r['plan']['est_rss']) + 'MB' if 'plan' in r else ''}")
    print("VRAM = adapter usage sampled at 1Hz; absolute includes the "
          "~1.4GB desktop baseline.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())