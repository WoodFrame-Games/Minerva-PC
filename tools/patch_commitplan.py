"""One-shot patch 31: commit-budget planning (anonymous memory is the
whole cost - choose load mode and codec so nothing anonymous buys RAM).

Levers, in the order they pay:
  load mode: mmap keeps the weights file-backed (0 commit) vs -lm none
    staging the whole file (measured on GigaChat: 22.0GB -> 7.1GB)
  KV placement: device KV costs host commit nothing; host KV is sized
    by the codec (Qwen at 262144: q8_0 5286 / k8v4 4388 / q4_0 3595 MB)
  workspace: smaller ubatch = smaller compute graph
"""
import pathlib

root = pathlib.Path(r"C:\Work\Minerva")

# ---- planner -------------------------------------------------------------
p = root / "minerva" / "planner.py"
s = p.read_text(encoding="utf-8")

anchor = "def make_plan(info: dict, mem: dict, cpu: dict, *,"
helper = '''WORKSPACE_MB = 700  # measured compute-graph reservation at ub<=128


def commit_plan(info: dict, ctx: int, *, budget_mb: float,
                vram_free_mb: float | None = None) -> dict:
    """Plan for a commit budget: nothing anonymous unless it must be.

    Returns the load mode, KV codec and placement that keep the host's
    private charge inside `budget_mb`.
    """
    # 1. weights: mmap first (file pages are not commit); -lm none only
    #    when the budget still has room for the staging copy.
    weights_commit = 0.0 if True else info["size_mb"]
    plan = {"kv_placement": "device", "kv_codec": "f16",
            "load_mode": "mmap", "est_commit_mb": WORKSPACE_MB,
            "est_workspace_mb": WORKSPACE_MB}
    room = budget_mb - WORKSPACE_MB
    # 2. KV on the device if the adapter has room; else host by codec
    kv_on_device = False
    if vram_free_mb is not None:
        for codec in ("f16", "q8_0", "k8v4", "q4_0"):
            if kv_codec_mb(info, ctx, codec) <= vram_free_mb:
                plan.update(kv_placement="device", kv_codec=codec,
                            est_commit_mb=WORKSPACE_MB)
                kv_on_device = True
                break
    if not kv_on_device:
        # host KV: the smallest codec that fits the commit budget
        chosen = "q4_0"
        for codec in ("q8_0", "k8v4", "q4_0"):
            if kv_codec_mb(info, ctx, codec) <= room:
                chosen = codec
                break
        plan.update(kv_placement="host", kv_codec=chosen,
                    est_commit_mb=round(WORKSPACE_MB
                                        + kv_codec_mb(info, ctx, chosen), 1))
    # 3. staged loading only if the budget explicitly absorbs it
    if budget_mb >= info["size_mb"] * 2 and room > info["size_mb"]:
        plan["load_mode"] = "none"  # -lm none when the budget is generous
        plan["est_commit_mb"] = round(plan["est_commit_mb"]
                                      + info["size_mb"], 1)
    return plan


'''
if s.count(anchor) != 1:
    raise SystemExit(f"anchor: {s.count(anchor)}")
s = s.replace(anchor, helper + anchor, 1)
p.write_text(s, encoding="utf-8")
print("planner: commit_plan")

# ---- pc_autotune: a commit-budget rung -----------------------------------
p = root / "minerva" / "pc_autotune.py"
s = p.read_text(encoding="utf-8")
old = '''    has_gpu = bool(sysinfo.gpu_adapters_registry())
    ladder = build_ladder(info, cores, threads=threads, max_ctx=max_ctx,
                          gpu=has_gpu, vram_budget_mb=budget_mb
                          if target == "vram" else None)
'''
new = '''    has_gpu = bool(sysinfo.gpu_adapters_registry())
    ladder = build_ladder(info, cores, threads=threads, max_ctx=max_ctx,
                          gpu=has_gpu, vram_budget_mb=budget_mb
                          if target == "vram" else None,
                          commit_budget_mb=budget_mb
                          if target == "commit" else None)
'''
if s.count(old) != 1:
    raise SystemExit(f"ladder call: {s.count(old)}")
s = s.replace(old, new)

old = '''def build_ladder(info: dict, cores: int, *, threads: int | None = None,
                 max_ctx: int = 2048, gpu: bool = False,
                 vram_budget_mb: float | None = None) -> list[Candidate]:
'''
new = '''def build_ladder(info: dict, cores: int, *, threads: int | None = None,
                 max_ctx: int = 2048, gpu: bool = False,
                 vram_budget_mb: float | None = None,
                 commit_budget_mb: float | None = None) -> list[Candidate]:
'''
if s.count(old) != 1:
    raise SystemExit(f"sig: {s.count(old)}")
s = s.replace(old, new)

old = '''    for ctx in (max_ctx, max_ctx // 2, max(128, max_ctx // 4)):
        for kv in ("f16", "k8v4", "q8_0"):
'''
new = '''    if commit_budget_mb is not None:
        # the commit plan first: mmap, device KV, host KV by codec fit,
        # then the shrunk-context fallback of the same shape
        vram_free = None
        if has_gpu:
            used = sysinfo.gpu_used_mb()
            adapters = sysinfo.gpu_adapters_registry()
            if used is not None and adapters:
                vram_free = max(0.0, sum(a["dedicated_mb"]
                                         for a in adapters) - used)
        for ctx in (max_ctx, max(128, max_ctx // 4)):
            plan = planner.commit_plan(info, ctx, budget_mb=commit_budget_mb,
                                       vram_free_mb=vram_free)
            kv = (plan["kv_codec"] if plan["kv_placement"] == "host"
                  else "f16")
            cand = Candidate(
                ctx, kv, mmap=plan["load_mode"] == "mmap",
                batch=min(512, ctx), ubatch=min(128, max(32, ctx // 4)),
                threads=t, gpu=(planner.per_layer_mb(info) and
                                (0 if plan["kv_placement"] == "host" else 999)),
                why=f"commit {commit_budget_mb:.0f}MB ({plan['kv_placement']} "
                    f"KV {plan['kv_codec']}, lm {plan['load_mode']}, "
                    f"est {plan['est_commit_mb']:.0f}MB)")
            cand.kv_offload = plan["kv_placement"] == "device"
            cand.vram_budget = None
            ladder.append(cand)
        return ladder
    for ctx in (max_ctx, max_ctx // 2, max(128, max_ctx // 4)):
        for kv in ("f16", "k8v4", "q8_0"):
'''
if s.count(old) != 1:
    raise SystemExit(f"commit branch: {s.count(old)}")
s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("pc_autotune: commit-budget rungs")