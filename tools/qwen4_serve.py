"""Qwen4 serve path: TTFT and decode at depth on the new model.

Three questions answered with one engine, measured from the server's own
timings, so the numbers are prefill/decode rates and not wall guesses:

  1. fresh 11.6k-token prefix (the OpenCode system prompt) - TTFT;
  2. the same prefix again - the llama-server prompt cache;
  3. a 30k-token document - decode at depth (Qwen Sparse Attention is
     supposed to keep this flat; GigaChat4's MLA fell from 15 to 1 t/s).

  python tools/qwen4_serve.py --model <gguf> --ncmoe 30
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
PORT = 8096
BIN_CLI = r"C:\Work\llama.cpp\build-vulkan\bin\llama-cli.exe"


def ask(question: str, system: str, max_tokens: int = 64) -> dict:
    body = json.dumps({
        "model": "qwen4",
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": question}],
        "max_tokens": max_tokens, "temperature": 0, "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    try:
        obj = json.loads(urllib.request.urlopen(req, timeout=3600).read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:160]
        return {"error": f"HTTP {exc.code}: {detail}"}
    except Exception as exc:
        return {"error": str(exc)[:160]}
    wall = time.monotonic() - t0
    t = obj.get("timings", {})
    return {
        "use_wall": round(wall, 1),
        "prompt_n": t.get("prompt_n"),
        "cache_n": t.get("cache_n"),
        "prefill_tps": round(t.get("prompt_per_second") or 0, 1),
        "decode_tps": round(t.get("predicted_per_second") or 0, 1),
        "out_n": t.get("predicted_n"),
        "answer": (obj.get("choices") or [{}])[0].get("message", {})
        .get("content", "")[:60],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ncmoe", type=int, default=30)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tb", type=int, default=16)
    ap.add_argument("--ubatch", type=int, default=2048)
    a = ap.parse_args()

    cmd = [BIN, "-m", a.model, "-c", str(a.ctx), "-t", str(a.threads),
           "-tb", str(a.tb), "-b", str(a.ubatch * 2), "-ub", str(a.ubatch),
           "-np", "1", "--host", "127.0.0.1", "--port", str(PORT),
           "--no-webui", "-lm", "mmap", "-lzm", "auto", "-fa", "on",
           "--temp", "0", "-s", "42", "-ngl", "99", "-ncmoe", str(a.ncmoe),
           "-ctk", "q8_0", "-ctv", "q8_0", "--alias", "qwen4"]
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
    m = sysinfo.process_memory(proc.pid) or {}
    print(f"loaded in {time.monotonic() - t0:.0f}s, "
          f"rss={round((m.get('rss_kb') or 0) / 1024)}MB "
          f"commit={round((m.get('vpeak_kb') or 0) / 1024)}MB "
          f"vram={sysinfo.gpu_used_mb()}", flush=True)

    agent_system = ("You are an AI agent running in OpenCode. " +
                    "Repository context line for the agent prompt. " * 1450)
    print("turn 1 (fresh 11.6k prefix):",
          ask("Say one short sentence about trains.", agent_system), flush=True)
    print("turn 2 (same prefix, new question):",
          ask("Say one short sentence about ships.", agent_system), flush=True)

    deep = ("The maintenance log for the northern depot lists routine "
            "checks of the loading bay. ") * 1400
    doc = (deep + "\nThe access code for the northern depot is QUARTZ-4242.\n"
           + deep)
    print("turn 3 (~30k document, needle in the middle):",
          ask("Here is a document.\n\n" + doc +
              "\n\nWhat is the access code? Answer with the code only.",
              "", max_tokens=32), flush=True)
    m = sysinfo.process_memory(proc.pid) or {}
    print(f"after: rss={round((m.get('rss_kb') or 0) / 1024)}MB "
          f"commit={round((m.get('vpeak_kb') or 0) / 1024)}MB "
          f"avail={round(sysinfo.memory_mb()['available_mb'])}MB", flush=True)
    try:
        proc.terminate()
        proc.wait(timeout=30)
    except Exception:
        proc.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
