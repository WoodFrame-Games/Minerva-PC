"""Phase E: does the KV codec change the answers?

The same short question set answered by three live configurations of the
same model, so the only variable is the cache codec and the context it
lives in:

  f16 @ 32k     - the interactive point
  q8_0 @ 512k   - the session point (cmoe, because the card cannot hold
                  the experts and the cache at once)
  q4_0 @ 1M     - the archive point

Each configuration gets its own llama-server process; the answers are
compared by normalized equality. Nothing is judged by vibes: a config
that changes an answer is a config that changed the model.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minerva import sysinfo  # noqa: E402

BIN = r"C:\Work\llama.cpp\build-vulkan\bin\llama-server.exe"
MODEL = r"C:\Work\gguf\GigaChat4-37B-A4B-Q4_K_M\GigaChat4-37B-A4B-Q4_K_M.gguf"

QUESTIONS = [
    ("What is 2+2? Answer with just the number.", "4"),
    ("What is the capital of France? Answer with just the name.", "paris"),
    ("How many days are in a week? Answer with just the number.", "7"),
    ("What is 17 minus 9? Answer with just the number.", "8"),
    ("Name the largest planet in our solar system. One word.", "jupiter"),
    ("Who wrote the play Romeo and Juliet? Just the surname.", "shakespeare"),
    ("What is 144 divided by 12? Answer with just the number.", "12"),
    ("Is the Pacific Ocean larger than the Atlantic? Answer yes or no.",
     "yes"),
]

CONFIGS = [
    ("f16@32k", 32768, ["-ctk", "f16", "-ctv", "f16"], 30, 4096, 2048),
    ("q8@512k", 524288, ["-ctk", "q8_0", "-ctv", "q8_0"], 33, 1024, 512),
    ("q4@1M", 1048576, ["-ctk", "q4_0", "-ctv", "q4_0"], 33, 256, 128),
]

PORT = 8097


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", " ", (text or "").lower()).strip()


def ask(port: int, question: str) -> str:
    body = json.dumps({
        "model": "gigachat4",
        "messages": [{"role": "user", "content": question}],
        "max_tokens": 48, "temperature": 0, "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=body,
                                 headers={"Content-Type": "application/json"})
    obj = json.loads(urllib.request.urlopen(req, timeout=900).read())
    return (obj.get("choices") or [{}])[0].get("message", {}).get("content", "")


results: dict[str, list[str]] = {}
for tag, ctx, kv, ncmoe, batch, ubatch in CONFIGS:
    cmd = [BIN, "-m", MODEL, "-c", str(ctx), "-t", "8", "-tb", "16",
           "-b", str(batch), "-ub", str(ubatch), "-np", "1",
           "--host", "127.0.0.1", "--port", str(PORT), "--no-webui",
           "-lm", "mmap", "-fa", "on", "--temp", "0", "-s", "42",
           "-ngl", "99", "-ncmoe", str(ncmoe)] + kv + ["--alias", "gigachat4"]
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
        print(f"{tag}: server did not start (rc={proc.returncode})",
              flush=True)
        try:
            proc.kill()
        except Exception:
            pass
        continue
    answers = []
    for question, _ in QUESTIONS:
        try:
            answers.append(ask(PORT, question))
        except Exception as exc:
            answers.append(f"<error {exc}>")
    results[tag] = answers
    m = sysinfo.process_memory(proc.pid)
    print(f"{tag}: loaded in {time.monotonic() - t0:.0f}s, "
          f"rss={round(m['rss_kb'] / 1024) if m else 0}MB "
          f"commit={round(m['vpeak_kb'] / 1024) if m else 0}MB", flush=True)
    try:
        proc.terminate()
        proc.wait(timeout=30)
    except Exception:
        proc.kill()
    time.sleep(2)

tags = list(results)
print("\n=== answers ===")
for i, (question, expected) in enumerate(QUESTIONS):
    print(f"\nQ{i + 1}: {question}   [expect: {expected}]")
    for tag in tags:
        answer = results[tag][i] if i < len(results[tag]) else "<none>"
        ok = norm(expected) in norm(answer)
        print(f"   {tag:>9}: {'OK ' if ok else 'DIFF'} {answer[:70]!r}")

print("\n=== agreement ===")
for tag in tags[1:]:
    same = sum(1 for i in range(len(QUESTIONS))
               if norm(results[tags[0]][i]) == norm(results[tag][i]))
    same_exp = sum(1 for i in range(len(QUESTIONS))
                   if norm(QUESTIONS[i][1]) in norm(results[tag][i]))
    base_exp = sum(1 for i in range(len(QUESTIONS))
                   if norm(QUESTIONS[i][1]) in norm(results[tags[0]][i]))
    print(f"{tag} vs {tags[0]}: identical answers {same}/{len(QUESTIONS)}, "
          f"correct {same_exp}/{len(QUESTIONS)} (baseline {base_exp})")
