"""One-shot patch 33: the vram ladder carries three fit rungs per ctx."""
import pathlib

p = pathlib.Path(r"C:\Work\Minerva\minerva\pc_autotune.py")
s = p.read_text(encoding="utf-8")

old = '''        if vram_budget_mb is not None:
            # an explicit VRAM budget replaces the "everything fits"
            # rungs with budget-fitted ones (weights degrade first, KV
            # last), and its rungs carry kv_offload to the host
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
new = '''        if vram_budget_mb is not None:
            # an explicit VRAM budget: three legal allocations per ctx -
            # KV-first (cache on the device, fewer layers), layers-first
            # (MoE expert layers on the device, host KV) and a tight
            # layers-first (matching stock packing - measured 22 layers +
            # f16 KV on Qwen3.6-35B-A3B at 6943MB). The tuner measures
            # all three; the budget decides.
            for ctx in (max_ctx, max(128, max_ctx // 4)):
                for label, kwargs in (
                        ("kv-first", {}),
                        ("layers-first", {"kv_first": False}),
                        ("layers-tight", {"kv_first": False,
                                          "reserve_mb": 300})):
                    plan = planner.vram_plan(info, ctx, "f16",
                                             vram_budget_mb=vram_budget_mb,
                                             **kwargs)
                    cand = Candidate(ctx, plan["kv_codec"], mmap=True,
                                     batch=min(512, ctx),
                                     ubatch=min(128, max(32, ctx // 4)),
                                     threads=t,
                                     gpu=plan["n_gpu_layers"],
                                     why=f"vram {vram_budget_mb}MB {label} "
                                         f"({plan['reason']}, kv_offload="
                                         f"{plan['kv_offload']})")
                    cand.kv_offload = plan["kv_offload"]
                    cand.vram_budget = vram_budget_mb
                    ladder.append(cand)
            return ladder
'''
if s.count(old) != 1:
    raise SystemExit(f"patterns: {s.count(old)}")
p.write_text(s.replace(old, new), encoding="utf-8")
print("pc_autotune: three fit rungs per ctx")