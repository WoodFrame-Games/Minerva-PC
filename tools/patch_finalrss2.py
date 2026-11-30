"""One-shot patch 24: the result carries final_rss_mb + trims."""
import pathlib

p = pathlib.Path(r"C:\Work\Minerva\minerva\runner.py")
s = p.read_text(encoding="utf-8")
if '"final_rss_mb"' not in s:
    old = '''        "peak_rss_mb": round(stats["max_rss_kb"] / 1024, 1),
'''
    new = '''        "peak_rss_mb": round(stats["max_rss_kb"] / 1024, 1),
        "final_rss_mb": round(stats["last_rss_kb"] / 1024, 1),
        "trims": stats.get("trims", 0),
'''
    if s.count(old) != 1:
        raise SystemExit(f"peak: {s.count(old)}")
    s = s.replace(old, new)
if '"final_rss_mb"' in s:
    p.write_text(s, encoding="utf-8")
    print("runner: final_rss_mb + trims in result")
else:
    raise SystemExit("failed")