"""One-shot patch 32: the ladder proposes BOTH fit orders + no-thinking runs.

Measured on Qwen3.6-35B-A3B: the KV-first fit kept 18 of 40 layers on the
GPU (the f16 cache reserves 640MB at 8k) and ran 5.7 t/s; stock's
layers-first 22 layers ran 18.9. Both allocations are legal; the tuner
should measure both and the budget decids. Also: these newer Qwen MoE
models burn tokens on a thinking block by default - disable it for the
bench (the runner's flag authority is to_flags).
"""
import pathlib

root = pathlib.Path(r"C:\Work\Minerva")

# ---- planner: vram_plan gains an order ------------------------------------
p = root / "minerva" / "planner.py"
s = p.read_text(encoding="utf-8")

old = '''def vram_plan(info: dict, ctx: int, kv: str, *, vram_budget_mb: float,
              kv_offload: bool = True, reserve_mb: int = 1200) -> dict:
'''
new = '''def vram_plan(info: dict, ctx: int, kv: str, *, vram_budget_mb: float,
              kv_offload: bool = True, reserve_mb: int = 1200,
              kv_first: bool = True) -> dict:
'''
if s.count(old) != 1:
    raise SystemExit(f"sig: {s.count(old)}")
s = s.replace(old, new)

old = '''    room = max(0.0, min(vram_budget_mb, total - used) - reserve_mb)
    per_layer = per_layer_mb(info)
    # Joint fit, KV first: the cache is the context's price and belongs
    # on the fastest memory; the layers take the remainder.
    kv = fit_kv_codec(info, ctx, room)
    kv_mb = kv_codec_mb(info, ctx, kv)
    if kv_mb > room:
        kv_offload = False  # even the floor cache does not fit beside the model
        layers = int(room / per_layer) if per_layer else 0
    else:
        room -= kv_mb
        layers = int(room / per_layer) if per_layer else 0
'''
new = '''    room = max(0.0, min(vram_budget_mb, total - used) - reserve_mb)
    per_layer = per_layer_mb(info)
    if kv_first:
        # The cache is the context's price and belongs on the fastest
        # memory; the layers take the remainder.
        kv = fit_kv_codec(info, ctx, room)
        kv_mb = kv_codec_mb(info, ctx, kv)
        if kv_mb > room:
            kv_offload = False
            layers = int(room / per_layer) if per_layer else 0
        else:
            room -= kv_mb
            layers = int(room / per_layer) if per_layer else 0
    else:
        # Layers first, cache in the remainder: on MoE the expert layers
        # are the speed, and the cache is cheap per token; measured 22.2
        # vs 18 layers on Qwen3.6-35B-A3B -> 18.9 vs 5.7 t/s.
        layers = int(room / per_layer) if per_layer else 0
        kv = fit_kv_codec(info, ctx,
                          max(0.0, room - layers * per_layer))
        kv_mb = kv_codec_mb(info, ctx, kv)
        if kv_mb > room - layers * per_layer:
            kv_offload = False
            kv = "q4_0"
            kv_mb = 0.0
'''
if s.count(old) != 1:
    raise SystemExit(f"fit order: {s.count(old)}")
s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("planner: vram_plan order")

# ---- to_flags: no-thinking flag -------------------------------------------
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
if s.count(old) != 1:
    raise SystemExit(f"flags: {s.count(old)}")
s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("planner: no_thinking flag")