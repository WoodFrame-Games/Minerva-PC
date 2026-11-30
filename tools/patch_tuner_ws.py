"""One-shot patch 27: the tuner bounds RSS itself (ws cap on every rung)."""
import pathlib

root = pathlib.Path(r"C:\Work\Minerva")

p = root / "minerva" / "pc_autotune.py"
s = p.read_text(encoding="utf-8")

old = '''def optimize(model: str, *, bin_path: str, prompt: str,
             budget_mb: int | None = None, reserve_mb: int = 256,
             n_predict: int = 48, threads: int | None = None,
             max_ctx: int = 2048, target: str = "rss",
             verbose: bool = True) -> dict:
'''
new = '''def optimize(model: str, *, bin_path: str, prompt: str,
             budget_mb: int | None = None, reserve_mb: int = 256,
             n_predict: int = 48, threads: int | None = None,
             max_ctx: int = 2048, target: str = "rss",
             ws_cap_mb: int | None = None,
             verbose: bool = True) -> dict:
'''
if s.count(old) != 1:
    raise SystemExit(f"sig: {s.count(old)}")
s = s.replace(old, new)

old = '''        r = run_bounded(cand, info, bin_path=bin_path, prompt=prompt,
                        n_predict=n_predict, cap_mb=cap)
'''
new = '''        r = run_bounded(cand, info, bin_path=bin_path, prompt=prompt,
                        n_predict=n_predict, cap_mb=cap,
                        ws_cap_mb=ws_cap_mb)
'''
if s.count(old) != 1:
    raise SystemExit(f"run call: {s.count(old)}")
s = s.replace(old, new)

old = '''def run_bounded(cand: Candidate, info: dict, *, bin_path: str,
                prompt: str, n_predict: int, cap_mb: int | None,
                timeout: int = 300) -> dict:
'''
new = '''def run_bounded(cand: Candidate, info: dict, *, bin_path: str,
                prompt: str, n_predict: int, cap_mb: int | None,
                ws_cap_mb: int | None = None,
                timeout: int = 300) -> dict:
'''
if s.count(old) != 1:
    raise SystemExit(f"run_bounded sig: {s.count(old)}")
s = s.replace(old, new)

old = '''        return runner.run(cfg, prompt, bin_path=bin_path,
                          n_predict=n_predict, timeout=timeout,
                          rlimit_as_mb=cap_mb or None,
                          label=cand.label())
'''
new = '''        return runner.run(cfg, prompt, bin_path=bin_path,
                          n_predict=n_predict, timeout=timeout,
                          rlimit_as_mb=cap_mb or None,
                          working_set_mb=ws_cap_mb,
                          label=cand.label())
'''
if s.count(old) != 1:
    raise SystemExit(f"runner call: {s.count(old)}")
s = s.replace(old, new)

# acceptance: a rung over the ws cap is a reject like any other miss
old = '''        peak = _peak(r)
        fits = r.get("ok") and peak <= cap
'''
new = '''        peak = _peak(r)
        fits = r.get("ok") and peak <= cap
        if ws_cap_mb:
            fits = fits and (r.get("peak_rss_mb") or 0) <= ws_cap_mb
'''
if s.count(old) != 1:
    raise SystemExit(f"accept: {s.count(old)}")
s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("pc_autotune: ws cap in optimize")

p = root / "minerva" / "cli.py"
s = p.read_text(encoding="utf-8")
old = '''    pc.add_argument("--vram-budget-mb", type=float, default=None,
                    help="explicit VRAM budget for --target vram")'''
new = '''    pc.add_argument("--vram-budget-mb", type=float, default=None,
                    help="explicit VRAM budget for --target vram")
    pc.add_argument("--ws-cap", type=int, default=None,
                    help="hard resident-set ceiling (live trim); rungs "
                         "over it are rejected")'''
if s.count(old) != 1:
    raise SystemExit(f"cli: {s.count(old)}")
s = s.replace(old, new)
old = '''        result = pc_autotune.optimize(
            info["path"], bin_path=bin_path, prompt=args.prompt,
            budget_mb=budget, threads=args.threads,
            max_ctx=args.ctx, n_predict=args.n, target=args.target,
        )
'''
new = '''        result = pc_autotune.optimize(
            info["path"], bin_path=bin_path, prompt=args.prompt,
            budget_mb=budget, threads=args.threads,
            max_ctx=args.ctx, n_predict=args.n, target=args.target,
            ws_cap_mb=args.ws_cap,
        )
'''
if s.count(old) != 1:
    raise SystemExit(f"cli call: {s.count(old)}")
s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("cli: --ws-cap")