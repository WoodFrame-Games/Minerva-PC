"""One-shot patch 9: the tuner ladder gains mmap + fitted-GPU rungs.

Measured on GigaChat4-37B-A4B under a 21.5GB cap: the device-room fit
(mmapping, 8 of 33 layers on the 5060) survives the cap (commit 6.0GB)
and runs 8.5 t/s - 2x the mmap-only rung the ladder previously accepted,
7.7x stock - because the -lm none staging copy is what a hard cap kills.
"""
import pathlib

p = pathlib.Path(r"C:\Work\Minerva\minerva\pc_autotune.py")
s = p.read_text(encoding="utf-8")

old = '''        variants = [999]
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
new = '''        variants = [(999, False), (0, False)]
        if layers_fit:
            # fitted offload two ways: staged (RSS-cheap, commit-heavy)
            # and mmap'd (survives a hard commit cap; measured 8.5 t/s on
            # GigaChat4 under 21.5GB vs 4.2 for mmap-only)
            variants.append((max(1, layers_fit), False))
            variants.append((max(1, layers_fit), True))
        for gpu_layers, mmap in variants:
            for ctx in (max_ctx, max(128, max_ctx // 4)):
                kv = "f16" if gpu_layers else "k8v4"
                why = (f"gpu offload x{gpu_layers}"
                       + (" mmap" if mmap else "") if gpu_layers
                       else "cpu fallback")
                ladder.append(Candidate(
                    ctx, kv, mmap=mmap, batch=min(512, ctx),
                    ubatch=min(128, max(32, ctx // 4)), threads=t,
                    gpu=gpu_layers, why=why))
'''
if s.count(old) != 1:
    raise SystemExit(f"gpu variants: {s.count(old)}")
p.write_text(s.replace(old, new), encoding="utf-8")
print("pc_autotune patched: mmap + fitted-GPU rungs")