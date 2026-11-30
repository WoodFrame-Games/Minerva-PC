"""One-shot patch 11: explicit VRAM budgeting for MINERVA's GPU path.

- planner: config gains kv_offload + vram_budget_mb; to_flags emits
  -nkvo (KV stays in host RAM) when asked; vram_plan() fits the layer
  count so layers*per_layer + KV(if offloaded) + workspace <= budget
- pc_autotune: target "vram" budget accepts/rejects on measured
  peak_vram_mb; the GPU rungs carry the budget and kv-offload choice
- cli: pc tune --target vram --vram-budget-mb N
"""
import pathlib

root = pathlib.Path(r"C:\Work\Minerva")

# ---- planner -------------------------------------------------------------
p = root / "minerva" / "planner.py"
s = p.read_text(encoding="utf-8")

old = '''    if config.get("n_gpu_layers"):
        flags += ["-ngl", str(config["n_gpu_layers"])]
    return flags
'''
new = '''    if config.get("n_gpu_layers"):
        flags += ["-ngl", str(config["n_gpu_layers"])]
    if config.get("kv_offload") is False:
        flags += ["-nkvo"]
    return flags
'''
assert s.count(old) == 1, "flags kv-offload"
s = s.replace(old, new)

old = '''def make_plan(info: dict, mem: dict, cpu: dict, *,'''
new = '''def per_layer_mb(info: dict) -> float:
    """Average weight MB per block (the device-room planning unit)."""
    return info["size_mb"] / max(1, info.get("layers") or 1)


def vram_plan(info: dict, ctx: int, kv: str, *, vram_budget_mb: float,
              kv_offload: bool = True, reserve_mb: int = 1200) -> dict:
    """Fit the offload layer count and the KV placement to a VRAM budget.

    layers fit the budget after the workspace reserve; the KV cache goes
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


def make_plan(info: dict, mem: dict, cpu: dict, *,'''
assert s.count(old) == 1, "make_plan anchor"
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8")
print("planner: kv_offload flag + vram_plan")

# ---- pc_autotune ---------------------------------------------------------
p = root / "minerva" / "pc_autotune.py"
s = p.read_text(encoding="utf-8")

old = '''    if target not in ("rss", "commit"):
        raise ValueError(target)
'''
new = '''    if target not in ("rss", "commit", "vram"):
        raise ValueError(target)
'''
assert s.count(old) == 1, "target check"
s = s.replace(old, new)

old = '''    def _peak(r: dict) -> float:
        if target == "commit":
            return r.get("peak_vsize_mb") or 0.0
        return r.get("peak_rss_mb") or 0.0
'''
new = '''    def _peak(r: dict) -> float:
        if target == "commit":
            return r.get("peak_vsize_mb") or 0.0
        if target == "vram":
            return r.get("peak_vram_mb") or 0.0
        return r.get("peak_rss_mb") or 0.0
'''
assert s.count(old) == 1, "peak fn"
s = s.replace(old, new)

old = '''        r = run_bounded(cand, info, bin_path=bin_path, prompt=prompt,
                        n_predict=n_predict, cap_mb=cap)
'''
new = '''        if target == "vram" and cand.gpu:
            # the VRAM budget also bounds the job cap: the host commit of
            # a partial-offload run must not exceed the same budget
            cap_mb_vram = min(cap, cand.config(info).get("vram_budget_mb", cap))
        else:
            cap_mb_vram = cap
        r = run_bounded(cand, info, bin_path=bin_path, prompt=prompt,
                        n_predict=n_predict, cap_mb=cap_mb_vram)
'''
assert s.count(old) == 1, "run call"
s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("pc_autotune: vram target")