"""Phase F: context checkpoints and the shift.

`--ctx-checkpoints N` makes llama-server snapshot the parts of the
context that cannot be rolled back - for a recurrent stack (GigaChat4's
GatedDeltaNet layers) that is the 50 MB state, for a sliding-window model
the window KV. The snapshots are what lets the server shift an overlong
session instead of recomputing the state from scratch.

This probe compares a server with and without checkpoints on a prompt
that does not fit the window:

  * does the request succeed at all;
  * how many prompt tokens were cached (timings.cache_n);
  * does the answer about the recent part stay correct;
  * what the checkpoints cost (RSS/commit delta over the plain server).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minerva import sysinfo  # noqa: E402

BIN = r"C:\Work\llama.cpp\build-vulkan\bin\llama-server.exe"
MODEL = r"C:\Work\gguf\GigaChat4-37B-A4B-Q4_K_M\GigaChat4-37B-A4B-Q4_K_M.gguf"
PORT = 8099
FILLER = ("The maintenance log for the northern depot lists routine checks "
          "of the loading bay, the signal cabinet and the freight scale. ")


def build(tokens: int, code: str) -> str:
    per = len(FILLER) // 4
    blocks = max(1, tokens // per)
    parts = []
    for i in range(blocks):
        parts.append(FILLER)
        if i == blocks - 20:          # near the end: must survive
            parts.append(f"\nThe access code for the northern depot is "
                         f"{code}.\n")
    return "".join(parts)


def run(tag: str, ctx: int, checkpoints: int, tokens: int, code: str) -> dict:
    cmd = [BIN, "-m", MODEL, "-c", str(ctx), "-t", "8", "-tb", "16",
           "-b", "1024", "-ub", "512", "-np", "1", "--host", "127.0.0.1",
           "--port", str(PORT), "--no-webui", "-lm", "mmap", "-fa", "on",
           "--temp", "0", "-s", "42", "-ngl", "99", "-ncmoe", "30",
           "-ctk", "q8_0", "-ctv", "q8_0", "--alias", "gigachat4"]
    if checkpoints:
        cmd += ["--ctx-checkpoints", str(checkpoints)]
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    ready = False
    while time.monotonic() - t0 < 600:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health",
                                   timeout=2).close()
            ready = True
            break
        except Exception:
            if proc.poll() is not None:
                break
            time.sleep(1)
    if not ready:
        proc.kill()
        return {"config": tag, "ok": False}
    before = sysinfo.process_memory(proc.pid) or {}
    document = build(tokens, code)
    question = (f"Here is a document.\n\n{document}\n\n"
                f"What is the access code for the northern depot? "
                f"Answer with the code only.")
    body = json.dumps({
        "model": "gigachat4",
        "messages": [{"role": "user", "content": question}],
        "max_tokens": 32, "temperature": 0, "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=body,
                                 headers={"Content-Type": "application/json"})
    t1 = time.monotonic()
    try:
        obj = json.loads(urllib.request.urlopen(req, timeout=1800).read())
        answer = (obj.get("choices") or [{}])[0].get("message", {}).get(
            "content", "")
        timings = obj.get("timings", {})
        err = ""
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:300]
        answer, timings = "", {}
        err = f"HTTP {exc.code}: {body}"
    except Exception as exc:
        answer, timings, err = "", {}, str(exc)[:200]
    wall = time.monotonic() - t1
    after = sysinfo.process_memory(proc.pid) or {}
    try:
        proc.terminate()
        proc.wait(timeout=30)
    except Exception:
        proc.kill()
    time.sleep(2)
    hit = code.lower() in (answer or "").lower()
    row = {
        "config": tag, "ok": bool(answer), "hit": hit, "answer": answer[:60],
        "err": err, "wall": round(wall, 1),
        "prompt_n": timings.get("prompt_n"), "cache_n": timings.get("cache_n"),
        "prompt_tps": round(timings.get("prompt_per_second") or 0, 1),
        "decode_tps": round(timings.get("predicted_per_second") or 0, 1),
        "rss_after": round((after.get("rss_kb") or 0) / 1024),
        "commit_after": round((after.get("vpeak_kb") or 0) / 1024),
        "rss_before": round((before.get("rss_kb") or 0) / 1024),
    }
    print(f"{tag}: hit={hit} prompt_n={row['prompt_n']} cache_n={row['cache_n']} "
          f"prefill={row['prompt_tps']}t/s decode={row['decode_tps']}t/s "
          f"wall={row['wall']}s rss={row['rss_before']}->{row['rss_after']}MB "
          f"commit={row['commit_after']}MB {err}", flush=True)
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--tokens", type=int, default=50000)
    ap.add_argument("--checkpoints", type=int, default=4)
    a = ap.parse_args()
    rows = [
        run("no-checkpoints", a.ctx, 0, a.tokens, "QUARTZ-1111"),
        run(f"checkpoints-{a.checkpoints}", a.ctx, a.checkpoints, a.tokens,
            "QUARTZ-2222"),
    ]
    print("\n=== summary ===")
    for row in rows:
        print(f"{row['config']}: ok={row.get('ok')} hit={row.get('hit')} "
              f"cache_n={row.get('cache_n')} rss={row.get('rss_after')}MB "
              f"commit={row.get('commit_after')}MB {row.get('err', '')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
