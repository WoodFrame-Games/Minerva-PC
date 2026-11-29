"""One-shot patch 5: pc scan measures the mixed codec too."""
import pathlib

p = pathlib.Path(r"C:\Work\Minerva\minerva\pc_autotune.py")
s = p.read_text(encoding="utf-8")
old = '        for kv in ("f16", "q8_0"):'
new = '        for kv in ("f16", "k8v4", "q8_0"):'
if s.count(old) != 1:
    raise SystemExit(f"scan kv loop: {s.count(old)}")
p.write_text(s.replace(old, new), encoding="utf-8")
print("scan kv loop patched")