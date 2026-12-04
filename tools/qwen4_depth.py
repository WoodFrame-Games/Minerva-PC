"""Depth: does decode stay flat, and is the needle found?

Qwen4 uses Qwen Sparse Attention with a 2048-token budget, so the whole
point of the architecture is that depth costs prefill, not decode.
GigaChat4's MLA fell from 15 to 1 t/s on the same shape of test.

  python tools/qwen4_depth.py --ctx 131072 --depths 0.1,0.35,0.6,0.85

One server per run; every depth is a fresh request with the needle at that
fraction of a ~50k-token document, so prefill is paid each time (that is
the honest number for a long session: every new document is a prefill).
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
PORT = 8094
FILLER = ("The maintenance log for the northern depot lists routine checks "
          "of the loading bay, the signal cabinet and the freight scale. ")


def build(tokens: int, depth: float, code: str) -> str:
    per = max(1, len(FILLER) // 4)
    blocks = max(2, tokens // per)
    at = int(blocks * depth)
    needle = (f"\nThe access code for the northern depot is {code}.\n")
    out = []
    for i in range(blocks):
        if i == at:
            out.append(needle)
        out.append(FILLER)
    return "".join(out)


def ask(question: str) -> dict:
    body = json.dumps({
        "model": "qwen4",
        "messages": [{"role": "user", "content": question}],
        "max_tokens": 24, "temperature": 0, "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    try:
        obj = json.loads(urllib.request.urlopen(req, timeout=3600).read())
    except urllib.error.HTTPError as exc:
        return {"error": f"HTTP {exc.code}: "
                         f"{exc.read().decode('utf-8', 'replace')[:120]}"}
    except Exception as exc:
        return {"error": str(exc)[:120]}
    t = obj.get("timings", {})
    return {
        "wall": round(time.monotonic() - t0, 1),
        "prompt_n": t.get("prompt_n"),
        "prefill": round(t.get("prompt_per_second") or 0, 1),
        "decode": round(t.get("predicted_per_second") or 0, 1),
        "answer": (obj.get("choices") or [{}])[0].get("message", {})
        .get("content", "")[:50].replace("\n", " "),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--tokens", type=int, default=50000)
    ap.add_argument("--depths", default="0.1,0.35,0.6,0.85")
    ap.add_argument("--ncmoe", type=int, default=40)
    ap.add_argument("--codec", default="q8_0")
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--ubatch", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tb", type=int, default=16)
    a = ap.parse_args()

    if a.tokens + 4096 >= a.ctx:
        print(f"refusing: {a.tokens} tokens does not fit ctx {a.ctx}",
              flush=True)
        return 2
    need = int(21658 + 1000)
    avail = int(sysinfo.memory_mb()["available_mb"])
    if avail < need:
        print(f"refusing: needs ~{need}MB, {avail}MB free", flush=True)
        return 2

    cmd = [BIN, "-m", a.model, "-c", str(a.ctx), "-t", str(a.threads),
           "-tb", str(a.tb), "-b", str(a.batch), "-ub", str(a.ubatch),
           "-np", "1", "--host", "127.0.0.1", "--port", str(PORT),
           "--no-webui", "-lm", "mmap", "-lzm", "auto", "-fa", "on",
           "--temp", "0", "-s", "42", "-ngl", "99", "-ncmoe", str(a.ncmoe),
           "-ctk", a.codec, "-ctv", a.codec, "--alias", "qwen4"]
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    ready = False
    while time.monotonic() - t0 < 900:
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
        print(f"server did not start (rc={proc.returncode})", flush=True)
        proc.kill()
        return 1
    print(f"ctx={a.ctx} codec={a.codec} ncmoe={a.ncmoe} "
          f"b{a.batch}/ub{a.ubatch}: up in {time.monotonic() - t0:.0f}s",
          flush=True)

    rows = []
    for depth in [float(x) for x in a.depths.split(",")]:
        code = f"QUARTZ-{int(depth * 1000):04d}"
        document = build(a.tokens, depth, code)
        result = ask("Here is a document.\n\n" + document +
                     "\n\nWhat is the access code for the northern depot? "
                     "Answer with the code only.")
        hit = code.lower() in (result.get("answer") or "").lower()
        rows.append((depth, hit, result))
        print(f"  depth={depth:.0%} -> {'HIT ' if hit else 'MISS'} "
              f"prompt={result.get('prompt_n')} "
              f"prefill={result.get('prefill')} "
              f"decode={result.get('decode')} "
              f"wall={result.get('wall')}s {result.get('error', '')}",
              flush=True)
        m = sysinfo.process_memory(proc.pid) or {}
        print(f"      rss={round((m.get('rss_kb') or 0) / 1024)}MB "
              f"commit={round((m.get('vpeak_kb') or 0) / 1024)}MB "
              f"vram={sysinfo.gpu_used_mb()} "
              f"avail={round(sysinfo.memory_mb()['available_mb'])}MB",
              flush=True)

    print("\n=== depth curve ===")
    hits = sum(1 for _, hit, _ in rows if hit)
    print(f"needles: {hits}/{len(rows)}")
    for depth, hit, r in rows:
        print(f"{depth:>5.0%} decode={r.get('decode')} "
              f"prefill={r.get('prefill')} {'HIT' if hit else 'MISS'}")
    try:
        proc.terminate()
        proc.wait(timeout=30)
    except Exception:
        proc.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
