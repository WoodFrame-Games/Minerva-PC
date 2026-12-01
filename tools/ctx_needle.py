"""Phase E2: needle-in-a-haystack across KV codecs.

Short factual questions do not stress the cache - Phase E showed 8/8
identical answers for f16@32k, q8_0@512k and q4_0@1M. The question that
matters for a long context is recall at depth: a unique fact buried in
the middle of a long document, then asked for.

  python tools/ctx_needle.py --ctx 131072 --depths 0.25,0.5,0.75

Each depth is a fresh prompt with the needle at that fraction of the
context; the answer is checked by exact token match.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minerva import sysinfo  # noqa: E402

BIN = r"C:\Work\llama.cpp\build-vulkan\bin\llama-server.exe"
MODEL = r"C:\Work\gguf\GigaChat4-37B-A4B-Q4_K_M\GigaChat4-37B-A4B-Q4_K_M.gguf"
PORT = 8098
FILLER = ("The maintenance log for the northern depot lists routine checks "
          "of the loading bay, the signal cabinet and the freight scale. ")


def build_needle(total_tokens: int, depth: float, code: str) -> str:
    """A document of ~total_tokens tokens with one unique fact at `depth`."""
    per = len(FILLER) // 4
    blocks = max(1, total_tokens // per)
    needle_at = int(blocks * depth)
    needle = (f"\nIMPORTANT: the access code for the northern depot is "
              f"{code}. Remember it exactly.\n")
    parts = []
    for i in range(blocks):
        if i == needle_at:
            parts.append(needle)
        parts.append(FILLER)
    return "".join(parts)


def ask(port: int, question: str) -> str:
    body = json.dumps({
        "model": "gigachat4",
        "messages": [{"role": "user", "content": question}],
        "max_tokens": 32, "temperature": 0, "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=body,
                                 headers={"Content-Type": "application/json"})
    obj = json.loads(urllib.request.urlopen(req, timeout=1800).read())
    return (obj.get("choices") or [{}])[0].get("message", {}).get("content", "")


def run_config(tag: str, ctx: int, codec: str, ncmoe: int, batch: int,
               ubatch: int, depths: list[float], tokens: int) -> list[dict]:
    cmd = [BIN, "-m", MODEL, "-c", str(ctx), "-t", "8", "-tb", "16",
           "-b", str(batch), "-ub", str(ubatch), "-np", "1",
           "--host", "127.0.0.1", "--port", str(PORT), "--no-webui",
           "-lm", "mmap", "-fa", "on", "--temp", "0", "-s", "42",
           "-ngl", "99", "-ncmoe", str(ncmoe),
           "-ctk", codec, "-ctv", codec, "--alias", "gigachat4"]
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
        print(f"{tag}: server did not start", flush=True)
        proc.kill()
        return []
    rows = []
    for depth in depths:
        code = f"QUARTZ-{int(depth * 1000):04d}"
        document = build_needle(tokens, depth, code)
        question = (f"Here is a document.\n\n{document}\n\n"
                    f"What is the access code for the northern depot? "
                    f"Answer with the code only.")
        t1 = time.monotonic()
        try:
            answer = ask(PORT, question)
        except Exception as exc:
            answer = f"<error {exc}>"
        hit = code.lower() in (answer or "").lower()
        rows.append({"config": tag, "depth": depth, "code": code,
                     "hit": hit, "answer": answer[:60],
                     "wall": round(time.monotonic() - t1, 1)})
        print(f"  {tag} depth={depth:.0%} tokens~{tokens} -> "
              f"{'HIT ' if hit else 'MISS'} {answer[:60]!r} "
              f"({rows[-1]['wall']}s)", flush=True)
    try:
        proc.terminate()
        proc.wait(timeout=30)
    except Exception:
        proc.kill()
    time.sleep(2)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--tokens", type=int, default=60000)
    ap.add_argument("--depths", default="0.25,0.5,0.75")
    ap.add_argument("--codecs", default="f16,q4_0")
    ap.add_argument("--ncmoe", type=int, default=30)
    a = ap.parse_args()
    depths = [float(x) for x in a.depths.split(",")]
    rows = []
    for codec in a.codecs.split(","):
        rows += run_config(f"{codec}@{a.ctx}", a.ctx, codec, a.ncmoe,
                           1024, 512, depths, a.tokens)
    print("\n=== summary ===")
    for tag in sorted({r["config"] for r in rows}):
        hits = sum(1 for r in rows if r["config"] == tag and r["hit"])
        total = sum(1 for r in rows if r["config"] == tag)
        print(f"{tag}: {hits}/{total} needles recalled")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
