"""Stage 3/4: long dialogue with memory pressure and kill-recovery."""
from __future__ import annotations

import csv
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minerva import server_runner  # noqa: E402

TURNS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
MODEL = str(Path.home() / "models" / "SmolLM2-135M-Instruct-Q4_K_M.gguf")
CFG = {
    "model": MODEL, "ctx": 2048, "kv_dtype": "f16", "flash_attn": True,
    "mmap": False, "threads": 4, "batch": 512, "ubatch": 128, "seed": 42,
}


def hog(mb: int, seconds: int):
    code = ("import time\n"
            f"b=bytearray({mb}*1024*1024)\n"
            "for i in range(0,len(b),4096): b[i]=1\n"
            f"time.sleep({seconds})\n")
    return subprocess.Popen([sys.executable, "-c", code],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)


def main() -> None:
    out = ROOT / "evidence" / "long_dialogue.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    srv = server_runner.Server(CFG)
    srv.start()
    extra = None
    history: list[dict] = []
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["turn", "rss_mb", "ttft_s", "predicted_n", "tps",
                    "pressure_mb", "ok"])
        for turn in range(TURNS):
            if turn == 2:
                extra = hog(200, 30)
            if turn == TURNS // 2 and srv.proc.poll() is None:
                print("[dialogue] simulating process kill", flush=True)
                srv.proc.kill()
                srv.stop()
                srv = server_runner.Server(dict(CFG, ctx=1024))
                srv.start()
                print("[dialogue] restarted with ctx=1024", flush=True)
            prompt = " ".join(m["content"] for m in history[-3:])
            question = f"Turn {turn}: repeat the word ok and add one short word."
            full = (prompt + "\n" + question).strip()
            try:
                r = srv.chat(full, 12, stream=True)
                m = srv.metrics()
                predicted = r.get("predicted_n") or 0
                tps = round(predicted / max(
                    0.001, (r.get("predicted_ms") or 1) / 1000), 2)
                w.writerow([turn, m["rss_mb"], r["ttft_s"], predicted, tps,
                            200 if extra and extra.poll() is None else 0, True])
                history.append({"role": "user", "content": question})
                history.append({"role": "assistant",
                                "content": r.get("content", "")})
            except Exception as exc:
                w.writerow([turn, "", "", "", "", str(exc)[:80]])
                break
    if extra and extra.poll() is None:
        extra.terminate()
    srv.stop()
    print(f"CSV: {out}")


if __name__ == "__main__":
    main()
