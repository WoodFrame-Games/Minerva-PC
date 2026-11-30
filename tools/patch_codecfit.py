"""One-shot patch 29: the KV codec fits the VRAM room, not a default.

Huge context is a VRAM problem: the KV cache is the whole price, and at
262144 the f16 cache (7.2GB on the 1.5B) does not fit beside the weights.
The planner now steps the codec ladder (f16 -> q8_0 -> k8v4 -> q4_0)
until the cache fits the room left after the offloaded layers, and the
tuner's GPU rungs use it instead of a fixed f16.
"""
import pathlib

root = pathlib.Path(r"C:\Work\Minerva")

# ---- planner: fit_kv_codec ------------------------------------------------
p = root / "minerva" / "planner.py"
s = p.read_text(encoding="utf-8")

anchor = "def vram_plan(info: dict, ctx: int, kv: str, *, vram_budget_mb: float,"
helper = '''KV_CODEC_LADDER = ("f16", "q8_0", "k8v4", "q4_0")


def kv_codec_mb(info: dict, ctx: int, codec: str) -> float:
    """KV cache size in MB for a codec ('k8v4' = K q8_0, V q4_0)."""
    if codec == "k8v4":
        return kv_mb_mixed(info, ctx, "k8v4")
    return gguf.kv_mb(info, ctx, codec)


def fit_kv_codec(info: dict, ctx: int, room_mb: float) -> str:
    """The most precise KV codec whose cache fits `room_mb`.

    Measured on Qwen2.5-1.5B at ctx 262144 (model offloaded): f16 dies
    (7.2GB cache > room), q8_0 fits at 3.6GB, k8v4 at 2.7GB, q4_0 at
    1.8GB. Quality-first: take the first that fits.
    """
    for codec in KV_CODEC_LADDER:
        if kv_codec_mb(info, ctx, codec) <= room_mb:
            return codec
    return "q4_0"  # the floor: the smallest cache we speak


'''
if s.count(anchor) != 1:
    raise SystemExit(f"anchor: {s.count(anchor)}")
s = s.replace(anchor, helper + anchor, 1)

# vram_plan: the codec is chosen by fit, not passed in
old = '''    rows = sysinfo.gpu_adapters_registry()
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
'''
new = '''    rows = sysinfo.gpu_adapters_registry()
    if not rows:
        return {"n_gpu_layers": 0, "kv_offload": False,
                "est_vram_mb": 0.0, "reason": "no adapter"}
    total = sum(a["dedicated_mb"] for a in rows)
    used = sysinfo.gpu_used_mb() or 0.0
    room = max(0.0, min(vram_budget_mb, total - used) - reserve_mb)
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
if s.count(old) != 1:
    raise SystemExit(f"vram_plan: {s.count(old)}")
s = s.replace(old, new)
old2 = '''    return {
        "n_gpu_layers": max(0, layers),
        "kv_offload": kv_offload,
        "est_vram_mb": round(max(0.0, layers * per_layer)
                              + (kv_mb if kv_offload else 0), 1),
        "budget_mb": vram_budget_mb,
        "reason": f"{max(0, layers)} layers x {per_layer:.0f}MB"
                  + (" + KV" if kv_offload else " (KV on host)"),
    }
'''
new2 = '''    return {
        "n_gpu_layers": max(0, layers),
        "kv_offload": kv_offload,
        "kv_codec": kv,
        "est_vram_mb": round(max(0.0, layers * per_layer)
                              + (kv_mb if kv_offload else 0), 1),
        "budget_mb": vram_budget_mb,
        "reason": f"{max(0, layers)} layers x {per_layer:.0f}MB"
                  + (f" + KV {kv}" if kv_offload else " (KV on host)"),
    }
'''
if s.count(old2) != 1:
    raise SystemExit(f"vram_plan ret: {s.count(old2)}")
s = s.replace(old2, new2)
p.write_text(s, encoding="utf-8")
print("planner: fit_kv_codec + vram_plan uses it")

# ---- pc_autotune: the vram-budget rungs carry the fitted codec -----------
p = root / "minerva" / "pc_autotune.py"
s = p.read_text(encoding="utf-8")
old = '''            plan = planner.vram_plan(info, max_ctx, "f16",
                                     vram_budget_mb=vram_budget_mb)
            for ctx in (max_ctx, max(128, max_ctx // 4)):
                cand = Candidate(ctx, "f16", mmap=True,
'''
new = '''            plan = planner.vram_plan(info, max_ctx, "f16",
                                     vram_budget_mb=vram_budget_mb)
            for ctx in (max_ctx, max(128, max_ctx // 4)):
                cand = Candidate(ctx, plan["kv_codec"], mmap=True,
'''
if s.count(old) != 1:
    raise SystemExit(f"budget rung: {s.count(old)}")
s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("pc_autotune: budget rungs use the fitted codec")