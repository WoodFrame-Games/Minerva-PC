"""Dump GGUF tensor names (grouped, capped) to scope a port."""
import struct
import sys
from collections import defaultdict

path = sys.argv[1]
max_per_group = int(sys.argv[2]) if len(sys.argv) > 2 else 2

with open(path, "rb") as fh:
    magic = fh.read(4)
    assert magic == b"GGUF", magic
    version = struct.unpack("<I", fh.read(4))[0]
    n_tensors = struct.unpack("<Q", fh.read(8))[0]
    n_kv = struct.unpack("<Q", fh.read(8))[0]

    def u64():
        return struct.unpack("<Q", fh.read(8))[0]

    def u32():
        return struct.unpack("<I", fh.read(4))[0]

    def s():
        n = u64()
        return fh.read(n).decode("utf-8", "replace")

    def val(t):
        if t in (0, 1, 2, 3, 4, 5, 6, 10, 11, 12):
            sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 10: 8,
                     11: 8, 12: 8}
            fh.read(sizes[t])
            return None
        if t == 7:
            fh.read(1)
            return None
        if t == 8:
            return None if s() is None else None
        if t == 9:
            et = u32()
            cnt = u64()
            for _ in range(cnt):
                val(et)
            return None
        raise ValueError(f"unknown type {t}")

    kv = {}
    for _ in range(n_kv):
        k = s()
        kv[k] = val(u32())

    names = []
    for _ in range(n_tensors):
        name = s()
        nd = u32()
        dims = [u64() for _ in range(nd)]
        ttype = u32()
        off = u64()
        names.append((name, dims, ttype))

print(f"version={version} tensors={n_tensors} kv={n_kv}")
groups = defaultdict(list)
for name, dims, ttype in names:
    # normalize layer index
    parts = name.split(".")
    if len(parts) > 1 and parts[0] == "blk" and parts[1].isdigit():
        parts[1] = "N"
    key = ".".join(parts[1:]) if parts[0] == "blk" else name
    groups[key].append((name, dims, ttype))

for key in sorted(groups):
    rows = groups[key]
    print(f"\n== {key}  x{len(rows)}")
    for name, dims, ttype in rows[:max_per_group]:
        print(f"   {name} dims={dims} type={ttype}")

if len(sys.argv) > 3:
    for layer in sys.argv[3].split(","):
        print(f"\n==== all tensors of blk.{layer} ====")
        for name, dims, ttype in names:
            if name.startswith(f"blk.{layer}."):
                print(f"   {name} dims={dims} type={ttype}")
    print(f"\n==== non-blk tensors ====")
    for name, dims, ttype in names:
        if not name.startswith("blk."):
            print(f"   {name} dims={dims} type={ttype}")

print("\n== selected kv ==")
for k in sorted(kv):
    if k.startswith("gigachat4") or k in ("general.architecture",):
        v = kv[k]
        if isinstance(v, list):
            v = f"[{len(v)} items] {v[:8]}"
        print(f"   {k} = {v}")