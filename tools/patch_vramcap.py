"""One-shot patch 16: the VRAM budget is not the host job cap.

For --target vram the job cap stays the RAM budget (host commit); the VRAM
bound is enforced by the fitted plan and the measured acceptance.
"""
import pathlib

p = pathlib.Path(r"C:\Work\Minerva\minerva\pc_autotune.py")
s = p.read_text(encoding="utf-8")
old = '''        if target == "vram" and cand.gpu:
            # the VRAM budget also bounds the job cap: the host commit of
            # a partial-offload run must not exceed the same budget
            cap_mb_vram = min(cap, cand.config(info).get("vram_budget_mb", cap))
        else:
            cap_mb_vram = cap
        r = run_bounded(cand, info, bin_path=bin_path, prompt=prompt,
                        n_predict=n_predict, cap_mb=cap_mb_vram)
'''
new = '''        # the VRAM budget bounds the plan (fitted layers, host KV) and the
        # measured acceptance, never the host job cap
        r = run_bounded(cand, info, bin_path=bin_path, prompt=prompt,
                        n_predict=n_predict, cap_mb=cap)
'''
if s.count(old) != 1:
    raise SystemExit(f"patterns: {s.count(old)}")
p.write_text(s.replace(old, new), encoding="utf-8")
print("pc_autotune: vram budget is not the job cap")