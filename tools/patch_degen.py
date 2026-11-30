"""One-shot patch 15: no layers in budget -> KV also on the host."""
import pathlib

p = pathlib.Path(r"C:\Work\Minerva\minerva\planner.py")
s = p.read_text(encoding="utf-8")
old = '''    return {
        "n_gpu_layers": max(0, layers),
        "kv_offload": kv_offload,
        "est_vram_mb": round(layers * per_layer + (kv_mb if kv_offload else 0), 1),
        "budget_mb": vram_budget_mb,
        "reason": f"{layers} layers x {per_layer:.0f}MB"
                  + (" + KV" if kv_offload else " (KV on host)"),
    }
'''
new = '''    if layers <= 0:
        kv_offload = False  # no room for anything: KV follows to the host
    return {
        "n_gpu_layers": max(0, layers),
        "kv_offload": kv_offload,
        "est_vram_mb": round(max(0.0, layers * per_layer)
                              + (kv_mb if kv_offload else 0), 1),
        "budget_mb": vram_budget_mb,
        "reason": f"{max(0, layers)} layers x {per_layer:.0f}MB"
                  + (" + KV" if kv_offload else " (KV on host)"),
    }
'''
if s.count(old) != 1:
    raise SystemExit(f"patterns: {s.count(old)}")
p.write_text(s.replace(old, new), encoding="utf-8")
print("planner: degenerate budget case fixed")