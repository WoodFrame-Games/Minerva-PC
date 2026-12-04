"""Read the GGUF header over HTTP range: arch, layers, KV geometry, PLE size.

A 36 GB quant does not have to be downloaded to know what it costs: the
header (KV block + tensor descriptors) carries the architecture and the
per-tensor shapes. Pull the first few hundred KB with a Range request and
parse it with MINERVA's own reader.

  python tools/gguf_remote.py <hf-repo> <file>
"""
from __future__ import annotations

import struct
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minerva import gguf  # noqa: E402


def fetch_head(repo: str, name: str, nbytes: int = 96 * 1024 * 1024) -> bytes:
    """The header carries the tokenizer arrays, so it runs tens of MB."""
    url = f"https://huggingface.co/{repo}/resolve/main/{name}"
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{nbytes - 1}"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


class Buf:
    """Minimal file-like wrapper so gguf.Reader can run on bytes."""

    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def read(self, n: int) -> bytes:
        chunk = self.data[self.pos:self.pos + n]
        self.pos += n
        return chunk


def main() -> int:
    repo, name = sys.argv[1], sys.argv[2]
    raw = fetch_head(repo, name)
    print(f"head: {len(raw)} bytes from {repo}/{name}")
    r = gguf.Reader(Buf(raw))
    magic = r.read(4)
    version = r.u32()
    tensor_count = r.u64()
    kv_count = r.u64()
    print(f"magic={magic!r} version={version} tensors={tensor_count} kv={kv_count}")

    kv = {}
    for _ in range(kv_count):
        key = r.string()
        kv[key] = r.value(r.u32())

    # tensor descriptors: names are what the graph implementation must know
    import re as _re
    suffixes: dict[str, int] = {}
    try:
        for _ in range(tensor_count):
            tname = r.string()
            ndims = r.u32()
            dims = [r.u64() for _ in range(ndims)]
            r.u32()   # type
            r.u64()   # offset
            short = _re.sub(r"^blk\.\d+\.", "", tname)
            suffixes[short] = suffixes.get(short, 0) + 1
    except ValueError:
        print("\n(tensor list truncated by the range request)")
    if suffixes:
        print(f"\ntensor kinds ({len(suffixes)}):")
        for name in sorted(suffixes):
            print(f"  {name}  x{suffixes[name]}")

    arch = str(kv.get("general.architecture", "?"))
    p = arch + "."
    print(f"\narchitecture: {arch}")
    for key in sorted(kv):
        if key.startswith(p) and not isinstance(kv[key], list):
            print(f"  {key}: {kv[key]}")

    layers = int(kv.get(p + "block_count", 0) or 0)
    heads_kv = int(kv.get(p + "attention.head_count_kv",
                          kv.get(p + "attention.head_count", 1)) or 1)
    head_dim = int(kv.get(p + "attention.key_length", 0) or 0)
    value_dim = int(kv.get(p + "attention.value_length", 0) or 0) or head_dim
    interval = int(kv.get(p + "full_attention_interval", 0) or 0)
    kv_layers = (layers + interval - 1) // interval if interval else layers
    per_token = 2 * kv_layers * heads_kv * head_dim * 2  # K+V, f16
    print(f"\nlayers={layers} kv_heads={heads_kv} head_dim={head_dim} "
          f"value_dim={value_dim} full_attention_interval={interval} "
          f"-> kv_layers={kv_layers}")
    print(f"KV: {per_token / 1024:.2f} KB/token f16, "
          f"{per_token / 2 / 1024:.2f} KB/token q8_0, "
          f"{per_token / 4 / 1024:.2f} KB/token q4_0")
    for ctx in (32768, 131072, 1048576):
        print(f"  ctx {ctx:>8}: f16 {per_token * ctx / 1024 ** 3:.2f} GB, "
              f"q8_0 {per_token / 2 * ctx / 1024 ** 3:.2f} GB, "
              f"q4_0 {per_token / 4 * ctx / 1024 ** 3:.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
