"""One-shot patch 4: pc_autotune GPU rungs fit layers to free VRAM
(magnitude's device-room planning), and k8v4 joins the CPU ladder."""
import pathlib

p = pathlib.Path(r"C:\Work\Minerva\minerva\pc_autotune.py")
s = p.read_text(encoding="utf-8")

old = '''    if gpu:
        # Offload leaves system RAM almost untouched - first rungs when a
        # discrete GPU exists. gpu=999 = every layer offloaded.
        for ctx, why in ((max_ctx, "gpu full offload"),
                         (max(128, max_ctx // 4), "gpu + minimal ctx")):
            for kv in ("f16", "q8_0"):
                ladder.append(Candidate(
                    ctx, kv, mmap=False, batch=min(512, ctx),
                    ubatch=min(128, max(32, ctx // 4)), threads=t,
                    gpu=999, why=why))
'''
new = '''    if gpu:
        # Offload leaves system RAM almost untouched - first rungs when a
        # discrete GPU exists. Layer count fits the adapter's FREE VRAM
        # (magnitude's device-room planning; this llama.cpp build refuses
        # a user-forced -ngl 999 over budget), so the GPU branch spans
        # full, fitted and zero offload instead of a fixed 999.
        free_vram = None
        used = sysinfo.gpu_used_mb()
        adapters = sysinfo.gpu_adapters_registry()
        if used is not None and adapters:
            free_vram = max(0.0, sum(a["dedicated_mb"] for a in adapters)
                            - used - 1200)
        layers_fit = None
        if info.get("layers") and free_vram:
            layers_fit = int(free_vram / (info["size_mb"]
                                          / max(1, info["layers"])))
        variants = [999]
        if layers_fit:
            variants.append(max(1, layers_fit))
        variants.append(0)
        for gpu_layers in variants:
            for ctx in (max_ctx, max(128, max_ctx // 4)):
                kv = "f16" if gpu_layers else "k8v4"
                why = (f"gpu offload x{gpu_layers}" if gpu_layers
                       else "cpu fallback")
                ladder.append(Candidate(
                    ctx, kv, mmap=False, batch=min(512, ctx),
                    ubatch=min(128, max(32, ctx // 4)), threads=t,
                    gpu=gpu_layers, why=why))
'''
if s.count(old) != 1:
    raise SystemExit(f"gpu branch: {s.count(old)}")

# k8v4 joins the CPU ladder between f16 and q8_0
old2 = '''    for ctx in (max_ctx, max_ctx // 2, max(128, max_ctx // 4)):
        for kv in ("f16", "q8_0"):
            ladder.append(Candidate(
                ctx, kv, mmap=False, batch=min(512, ctx),
                ubatch=min(128, max(32, ctx // 4)), threads=t,
                why="-lm none, RSS-minimal"))
'''
new2 = '''    for ctx in (max_ctx, max_ctx // 2, max(128, max_ctx // 4)):
        for kv in ("f16", "k8v4", "q8_0"):
            ladder.append(Candidate(
                ctx, kv, mmap=False, batch=min(512, ctx),
                ubatch=min(128, max(32, ctx // 4)), threads=t,
                why="-lm none, RSS-minimal"))
'''
if s.count(old2) != 1:
    raise SystemExit(f"cpu ladder: {s.count(old2)}")

s = s.replace(old, new).replace(old2, new2)
p.write_text(s, encoding="utf-8")
print("pc_autotune patched: device-room layer fit + k8v4 ladder")