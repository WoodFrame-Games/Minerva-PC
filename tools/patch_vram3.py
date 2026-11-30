"""One-shot patch 17: finish the vram target (accept metric + kv_offload)."""
import pathlib

p = pathlib.Path(r"C:\Work\Minerva\minerva\pc_autotune.py")
s = p.read_text(encoding="utf-8")

pairs = [
    # 1. optimize() accepts the vram target
    ('''    if target not in ("rss", "commit"):
        raise ValueError(target)
''',
     '''    if target not in ("rss", "commit", "vram"):
        raise ValueError(target)
'''),
    # 2. the acceptance metric
    ('''    def _peak(r: dict) -> float:
        if target == "commit":
            return r.get("peak_vsize_mb") or 0.0
        return r.get("peak_rss_mb") or 0.0
''',
     '''    def _peak(r: dict) -> float:
        if target == "commit":
            return r.get("peak_vsize_mb") or 0.0
        if target == "vram":
            return r.get("peak_vram_mb") or 0.0
        return r.get("peak_rss_mb") or 0.0
'''),
    # 3. Candidate.config carries kv_offload through to the flags
    ('''        if getattr(self, "kv_offload", None) is not None:
            cfg["kv_offload"] = self.kv_offload
''', None),
]
for old, new in pairs:
    if new is None:
        continue
    if s.count(old) != 1:
        raise SystemExit(f"patterns {s.count(old)}: {old[:50]!r}")
    s = s.replace(old, new)

# kv_offload: add it if absent
if 'cfg["kv_offload"]' not in s:
    old = '''        if getattr(self, "vram_budget", None) is not None:
            cfg["vram_budget_mb"] = self.vram_budget
        return cfg
'''
    new = '''        if getattr(self, "vram_budget", None) is not None:
            cfg["vram_budget_mb"] = self.vram_budget
        if getattr(self, "kv_offload", None) is not None:
            cfg["kv_offload"] = self.kv_offload
        return cfg
'''
    if s.count(old) != 1:
        raise SystemExit(f"config tail: {s.count(old)}")
    s = s.replace(old, new)

# default cap for the vram target: the host RAM budget stays; the vram
# bound comes from the plan. cap default stays probe-derived (RAM).
p.write_text(s, encoding="utf-8")
print("pc_autotune: vram target complete")