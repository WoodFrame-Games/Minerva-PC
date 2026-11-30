"""One-shot patch 33: the vram ladder carries both fit orders + a tight rung.

Qwen3.6-35B-A3B at budget 7000: kv-first -> 18 layers + f16 device KV
(5.7 t/s); layers-first -> 21 layers + host q4_0; stock's 22 layers +
f16 device KV (6943MB measured) -> 18.9 t/s. The conservative 1200MB
reserve is what costs the layers; a tight rung (300MB) proposes the
stock-shaped allocation. The tuner measures all and the budget decides.
"""
import pathlib

p = pathlib.Path(r"C:\Work\Minerva\minerva\pc_autotune.py")
s = p.read_text(encoding="utf-8")

old = '''        for ctx in (max_ctx, max(128, max_ctx // 4)):
            plan = planner.vram_plan(info, max_ctx, "f16",
                                     vram_budget_mb=vram_budget_mb)
            for ctx in (max_ctx, max(128, max_ctx // 4)):
                cand = Candidate(ctx, plan["kv_codec"], mmap=True,
                                 batch=min(512, ctx),
                                 ubatch=min(128, max(32, ctx // 4)),
                                 threads=t, gpu=plan["n_gpu_layers"],
                                 why=f"vram budget {vram_budget_mb}MB "
                                     f"({plan['reason']}, kv_offload="
                                     f"{plan['kv_offload']})")
                cand.kv_offload = plan["kv_offload"]
                cand.vram_budget = vram_budget_mb
                ladder.append(cand)
        return ladder
'''
new = '''        for ctx in (max_ctx, max(128, max_ctx // 4)):
            rungs = [
                planner.vram_plan(info, ctx, "f16",
                                  vram_budget_mb=vram_budget_mb),
                planner.vram_plan(info, ctx, "f16",
                                  vram_budget_mb=vram_budget_mb,
                                  kv_first=False),
                planner.vram_plan(info, ctx, "f16",
                                  vram_budget_mb=vram_budget_mb,
                                  kv_first=False, reserve_mb=300),
            ]
            for plan in rungs:
                cand = Candidate(ctx, plan["kv_codec"], mmap=True,
                                 batch=min(512, ctx),
                                 ubatch=min(128, max(32, ctx // 4)),
                                 threads=t, gpu=plan["n_gpu_layers"],
                                 why=f"vram budget {vram_budget_mb}MB "
                                     f"({plan['reason']}, kv_offload="
                                     f"{plan['kv_offload']})")
                cand.kv_offload = plan["kv_offload"]
                cand.vram_budget = vram_budget_mb
                ladder.append(cand)
        return ladder
'''
if s.count(old) != 1:
    raise SystemExit(f"budget rungs: {s.count(old)}")
s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("pc_autotune: three fit rungs per ctx")