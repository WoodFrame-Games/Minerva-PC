"""One-shot patch 34: --prefer speed — spend the whole budget ladder, then
pick the fastest accepted rung instead of the first that fits."""
import pathlib

root = pathlib.Path(r"C:\Work\Minerva")

p = root / "minerva" / "pc_autotune.py"
s = p.read_text(encoding="utf-8")

old = '''             max_ctx: int = 2048, target: str = "rss",
             ws_cap_mb: int | None = None,
             verbose: bool = True) -> dict:
'''
new = '''             max_ctx: int = 2048, target: str = "rss",
             ws_cap_mb: int | None = None,
             prefer: str = "budget",
             verbose: bool = True) -> dict:
'''
if s.count(old) != 1:
    raise SystemExit(f"sig: {s.count(old)}")
s = s.replace(old, new)

old = '''        # Accept the first rung that answers AND respects the budget.
        if fits and score in (1, None):
            rec["accepted"] = True
            if verbose:
                print(f"[pc] ACCEPT {cand.label()} "
                      f"target({target})={peak:.0f}MB "
                      f"gen={r.get('gen_tps')}t/s", file=sys.stderr)
            break
'''
new = '''        # Accept the first rung that answers AND respects the budget;
        # with --prefer speed every budget-shaped rung is tried and the
        # fastest accepted one wins.
        if fits and score in (1, None):
            rec["accepted"] = True
            if verbose:
                print(f"[pc] ACCEPT {cand.label()} "
                      f"target({target})={peak:.0f}MB "
                      f"gen={r.get('gen_tps')}t/s", file=sys.stderr)
            if prefer != "speed":
                break
'''
if s.count(old) != 1:
    raise SystemExit(f"accept: {s.count(old)}")
s = s.replace(old, new)

old = '''    result = {
        "model": model, "bin": bin_path, "prompt": prompt,
'''
new = '''    accepted_all = [a for a in attempts if a.get("accepted")]
    if prefer == "speed" and len(accepted_all) > 1:
        best = max(accepted_all, key=lambda a: a.get("gen_tps") or 0)
        for a in accepted_all:
            if a is not best:
                a["accepted"] = False
        accepted_all = [best]
        if verbose:
            print(f"[pc] prefer=speed: {best['label']} "
                  f"{best.get('gen_tps')}t/s", file=sys.stderr)

    result = {
        "model": model, "bin": bin_path, "prompt": prompt,
        "prefer": prefer,
'''
if s.count(old) != 1:
    raise SystemExit(f"result: {s.count(old)}")
s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("pc_autotune: prefer speed")

p = root / "minerva" / "cli.py"
s = p.read_text(encoding="utf-8")
old = '''    pc.add_argument("--target", choices=["rss", "commit", "vram"],
'''
new = '''    pc.add_argument("--prefer", choices=["budget", "speed"],
                    default="budget",
                    help="'speed' tries every budget-shaped rung and "
                         "keeps the fastest that fits")
    pc.add_argument("--target", choices=["rss", "commit", "vram"],
'''
if s.count(old) != 1:
    raise SystemExit(f"cli: {s.count(old)}")
s = s.replace(old, new)
old = '''            budget_mb=budget, threads=args.threads,
            max_ctx=args.ctx, n_predict=args.n, target=args.target,
            ws_cap_mb=args.ws_cap,
'''
new = '''            budget_mb=budget, threads=args.threads,
            max_ctx=args.ctx, n_predict=args.n, target=args.target,
            ws_cap_mb=args.ws_cap, prefer=args.prefer,
'''
if s.count(old) != 1:
    raise SystemExit(f"cli call: {s.count(old)}")
s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("cli: --prefer")