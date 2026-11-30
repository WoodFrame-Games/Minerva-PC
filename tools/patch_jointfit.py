"""One-shot patch 30: joint fit puts the KV cache first.

At huge context the KV cache is the price of the context and must live
on the GPU beside the weights; the layers then fill what remains. The
old order (layers first, KV to host when it does not fit) traded the
wrong way: 262144 on the 1.5B put the 1.8GB q4_0 cache in host RSS and
capped the context at 65k, instead of the measured winner (full
offload + q4_0 KV on device: RSS 1220MB, 122.8 t/s).
"""
import pathlib

p = pathlib.Path(r"C:\Work\Minerva\minerva\planner.py")
s = p.read_text(encoding="utf-8")

old = '''    room = max(0.0, min(vram_budget_mb, total - used) - reserve_mb)
    per_layer = per_layer_mb(info)
    layers = int(room / per_layer) if per_layer else 0
    kv = fit_kv_codec(info, ctx, max(0.0, room - layers * per_layer))
    kv_mb = 0.0
    if kv_offload:
        kv_mb = kv_codec_mb(info, ctx, kv)
        if kv_mb > room - layers * per_layer and layers > 0:
            kv_offload = False  # host KV before fewer layers
        else:
            room -= kv_mb
            layers = int(room / per_layer) if per_layer else 0
'''
new = '''    room = max(0.0, min(vram_budget_mb, total - used) - reserve_mb)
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
if s.count(old) != 1:
    raise SystemExit(f"joint fit: {s.count(old)}")
s = s.replace(old, new)
old2 = '''    return {
        "n_gpu_layers": max(0, layers),
        "kv_offload": kv_offload,
        "kv_codec": kv,
'''
new2 = '''    return {
        "n_gpu_layers": max(0, layers),
        "kv_offload": kv_offload,
        "kv_codec": kv if kv_offload else "q4_0",
'''
if s.count(old2) != 1:
    raise SystemExit(f"ret: {s.count(old2)}")
s = s.replace(old2, new2)
p.write_text(s, encoding="utf-8")
print("planner: joint fit, KV first")