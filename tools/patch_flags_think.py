"""One-shot: to_flags gains the no_thinking switch (first builder only)."""
import pathlib

p = pathlib.Path(r"C:\Work\Minerva\minerva\planner.py")
s = p.read_text(encoding="utf-8")
old = '''    if config.get("n_gpu_layers"):
        flags += ["-ngl", str(config["n_gpu_layers"])]
'''
new = '''    if config.get("n_gpu_layers"):
        flags += ["-ngl", str(config["n_gpu_layers"])]
    if config.get("no_thinking"):
        # newer Qwen MoE models spend the budget in a reasoning block by
        # default; disable it for the run
        flags += ["--chat-template-kwargs", "enable_thinking=false"]
'''
if s.count(old) == 0:
    raise SystemExit("pattern already applied or missing")
p.write_text(s.replace(old, new, 1), encoding="utf-8")
print("flags patched")