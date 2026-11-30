"""One-shot patch 12: build_ladder honors an explicit VRAM budget + CLI."""
import pathlib

root = pathlib.Path(r"C:\Work\Minerva")

# ---- pc_autotune: budget-aware GPU rungs --------------------------------
p = root / "minerva" / "pc_autotune.py"
s = p.read_text(encoding="utf-8")

old = '''def build_ladder(info: dict, cores: int, *, threads: int | None = None,
                 max_ctx: int = 2048, gpu: bool = False) -> list[Candidate]:
'''
new = '''def build_ladder(info: dict, cores: int, *, threads: int | None = None,
                 max_ctx: int = 2048, gpu: bool = False,
                 vram_budget_mb: float | None = None) -> list[Candidate]:
'''
assert s.count(old) == 1
s = s.replace(old, new)

old = '''        variants = [(999, False), (0, False)]
        if layers_fit:
'''
new = '''        if vram_budget_mb is not None:
            # an explicit VRAM budget replaces the "everything fits"
            # rungs with budget-fitted ones (weights degrade first, KV
            # last), and its rungs carry kv_offload to the host
            plan = planner.vram_plan(info, max_ctx, "f16",
                                     vram_budget_mb=vram_budget_mb)
            for ctx in (max_ctx, max(128, max_ctx // 4)):
                cand = Candidate(ctx, "f16", mmap=True,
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
        variants = [(999, False), (0, False)]
        if layers_fit:
'''
assert s.count(old) == 1
s = s.replace(old, new)

old = '''    def config(self, info: dict) -> dict:
        return {
'''
new = '''    def config(self, info: dict) -> dict:
        cfg = {
'''
assert s.count(old) == 1
s = s.replace(old, new)

old = '''            "estimated_rss_mb": planner.estimate_rss_mb(
                info, self.ctx, self.kv, planner.COMPUTE_OVERHEAD_MB),
        }
'''
new = '''            "estimated_rss_mb": planner.estimate_rss_mb(
                info, self.ctx, self.kv, planner.COMPUTE_OVERHEAD_MB),
        }
        if getattr(self, "kv_offload", None) is not None:
            cfg["kv_offload"] = self.kv_offload
        if getattr(self, "vram_budget", None) is not None:
            cfg["vram_budget_mb"] = self.vram_budget
        return cfg
'''
assert s.count(old) == 1
s = s.replace(old, new)

old = '''    ladder = build_ladder(info, cores, threads=threads, max_ctx=max_ctx,
                          gpu=has_gpu)
'''
new = '''    ladder = build_ladder(info, cores, threads=threads, max_ctx=max_ctx,
                          gpu=has_gpu, vram_budget_mb=budget_mb
                          if target == "vram" else None)
'''
assert s.count(old) == 1
s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("pc_autotune: vram-budget rungs")

# ---- cli: --vram-budget-mb ----------------------------------------------
p = root / "minerva" / "cli.py"
s = p.read_text(encoding="utf-8")
old = '''pc.add_argument("--target", choices=["rss", "commit"], default="rss",
                    help="budget metric: resident RAM or commit charge")'''
new = '''pc.add_argument("--target", choices=["rss", "commit", "vram"],
                    default="rss",
                    help="budget metric: resident RAM, commit charge or VRAM")
    pc.add_argument("--vram-budget-mb", type=float, default=None,
                    help="explicit VRAM budget for --target vram")'''
assert s.count(old) == 1
s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("cli: --vram-budget-mb")