"""One-shot patch 23: report the sustained (final) RSS and the trim count -
the peak is taken during load, before the first trim can fire."""
import pathlib

p = pathlib.Path(r"C:\Work\Minerva\minerva\runner.py")
s = p.read_text(encoding="utf-8")
old = '''        "peak_rss_mb": round(stats["max_rss_kb"] / 1024, 1),
'''
new = '''        "peak_rss_mb": round(stats["max_rss_kb"] / 1024, 1),
        "final_rss_mb": round(stats["last_rss_kb"] / 1024, 1),
        "trims": stats.get("trims", 0),
'''
if s.count(old) != 1:
    raise SystemExit(f"peak: {s.count(old)}")
p.write_text(s.replace(old, new), encoding="utf-8")
print("runner: final_rss_mb + trims reported")