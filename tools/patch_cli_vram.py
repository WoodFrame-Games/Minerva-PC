"""One-shot patch 18: --vram-budget-mb IS the budget under --target vram."""
import pathlib

p = pathlib.Path(r"C:\Work\Minerva\minerva\cli.py")
s = p.read_text(encoding="utf-8")
old = '''        result = pc_autotune.optimize(
            info["path"], bin_path=bin_path, prompt=args.prompt,
            budget_mb=args.budget_mb, threads=args.threads,
            max_ctx=args.ctx, n_predict=args.n, target=args.target,
        )
'''
new = '''        budget = args.budget_mb
        if budget is None and args.target == "vram":
            # under --target vram the vram budget is THE budget: it bounds
            # the fitted plan and the measured acceptance
            budget = args.vram_budget_mb
        result = pc_autotune.optimize(
            info["path"], bin_path=bin_path, prompt=args.prompt,
            budget_mb=budget, threads=args.threads,
            max_ctx=args.ctx, n_predict=args.n, target=args.target,
        )
'''
if s.count(old) != 1:
    raise SystemExit(f"patterns: {s.count(old)}")
p.write_text(s.replace(old, new), encoding="utf-8")
print("cli: vram budget flows into optimize")