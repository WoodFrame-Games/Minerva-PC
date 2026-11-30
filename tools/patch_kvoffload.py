"""One-shot patch 13: -nkvo emission in both flag builders."""
import pathlib

p = pathlib.Path(r"C:\Work\Minerva\minerva\planner.py")
s = p.read_text(encoding="utf-8")
old = '''    if config.get("n_gpu_layers"):
        flags += ["-ngl", str(config["n_gpu_layers"])]
'''
new = '''    if config.get("n_gpu_layers"):
        flags += ["-ngl", str(config["n_gpu_layers"])]
    if config.get("kv_offload") is False:
        flags += ["-nkvo"]
'''
if s.count(old) != 2:
    raise SystemExit(f"patterns: {s.count(old)}")
p.write_text(s.replace(old, new), encoding="utf-8")
print("planner: -nkvo in both builders")