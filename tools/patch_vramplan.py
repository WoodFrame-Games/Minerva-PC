"""One-shot patch 14: vram_plan + per_layer_mb in the planner."""
import pathlib

p = pathlib.Path(r"C:\Work\Minerva\minerva\planner.py")
s = p.read_text(encoding="utf-8")

anchor = "def make_plan(info: dict, mem: dict, cpu: dict, *,"
helper = '''def per_layer_mb(info: dict) -> float:
    """Average weight MB per block (the device-room planning unit)."""
    return info["size_mb"] / max(1, info.get("layers") or 1)


def vram_plan(info: dict, ctx: int, kv: str, *, vram_budget_mb: float,
              kv_offload: bool = True, reserve_mb: int = 1200) -> dict:
    """Fit the offload layer count and the KV placement to a VRAM budget.

    Layers fit the budget after a workspace reserve; the KV cache moves
    to the host (`-nkvo`) when it does not fit beside the layers, so a
    small VRAM budget degrades weights first, KV last.
    """
    from . import sysinfo

    rows = sysinfo.gpu_adapters_registry()
    if not rows:
        return {"n_gpu_layers": 0, "kv_offload": False,
                "est_vram_mb": 0.0, "reason": "no adapter"}
    total = sum(a["dedicated_mb"] for a in rows)
    used = sysinfo.gpu_used_mb() or 0.0
    room = max(0.0, min(vram_budget_mb, total - used) - reserve_mb)
    per_layer = per_layer_mb(info)
    layers = int(room / per_layer) if per_layer else 0
    kv_mb = 0.0
    if kv_offload:
        if kv == "k8v4":
            kv_mb = kv_mb_mixed(info, ctx, "k8v4")
        else:
            kv_mb = gguf.kv_mb(info, ctx, kv)
        if kv_mb > room - layers * per_layer and layers > 0:
            kv_offload = False  # host KV before fewer layers
        else:
            room -= kv_mb
            layers = int(room / per_layer) if per_layer else 0
    return {
        "n_gpu_layers": max(0, layers),
        "kv_offload": kv_offload,
        "est_vram_mb": round(layers * per_layer + (kv_mb if kv_offload else 0), 1),
        "budget_mb": vram_budget_mb,
        "reason": f"{layers} layers x {per_layer:.0f}MB"
                  + (" + KV" if kv_offload else " (KV on host)"),
    }


'''
if s.count(anchor) != 1:
    raise SystemExit(f"anchor: {s.count(anchor)}")
s = s.replace(anchor, helper + anchor, 1)
p.write_text(s, encoding="utf-8")
print("planner: vram_plan")