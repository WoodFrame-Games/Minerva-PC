"""Get token ids for a prompt straight from a GGUF's tokenizer table.

For the competitor A/B we only need a fixed, reproducible token stream;
the exact BPE boundaries do not affect decode throughput.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minerva import gguf  # noqa: E402

PATH = sys.argv[1] if len(sys.argv) > 1 else \
    r"C:\Work\gguf\atomic\Qwen4-35B-A3B-AD-IQ3_S-00001-of-00002.gguf"
TEXT = sys.argv[2] if len(sys.argv) > 2 else \
    "Write a complete Tetris game as one HTML file."

with open(PATH, "rb") as fh:
    r = gguf.Reader(fh)
    r.read(4); r.u32(); nt = r.u64(); nk = r.u64()
    tokens = None
    for _ in range(nk):
        key = r.string()
        if key == "tokenizer.ggml.tokens":
            tokens = r.value(r.u32())
        else:
            r.value(r.u32())

print("vocab:", len(tokens or []))
lookup = {t: i for i, t in enumerate(tokens or [])}
words = TEXT.split()
ids = []
for w in words:
    for variant in (w, " " + w, w.lower(), " " + w.lower()):
        if variant in lookup:
            ids.append(lookup[variant])
            break
    else:
        ids.extend(lookup.get(c, 0) for c in w)
print("prompt:", TEXT)
print("ids:", ",".join(str(i) for i in ids))
