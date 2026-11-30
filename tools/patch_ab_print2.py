"""One-shot: None-safe formatting in the rss A/B print."""
import pathlib

p = pathlib.Path(r"C:\Work\Minerva\tools\rss_cap_ab.py")
s = p.read_text(encoding="utf-8")
old = '''    print(f"ws_cap={str(ws_cap):>6}: peak={r['peak_rss_mb']:>7} "
          f"final={r.get('final_rss_mb'):>7} trims={r.get('trims'):>4} "
          f"commit={r['peak_vsize_mb']:>7} tps={str(r['gen_tps']):>6} "
          f"wall={r['elapsed_s']:>6} ok={r['ok']}", flush=True)
'''
new = '''    print(f"ws_cap={str(ws_cap):>6}: peak={r['peak_rss_mb']:>7} "
          f"final={str(r.get('final_rss_mb')):>7} "
          f"trims={str(r.get('trims')):>4} "
          f"commit={r['peak_vsize_mb']:>7} tps={str(r['gen_tps']):>6} "
          f"wall={r['elapsed_s']:>6} ok={r['ok']}", flush=True)
'''
if s.count(old) != 1:
    raise SystemExit(f"patterns: {s.count(old)}")
p.write_text(s.replace(old, new), encoding="utf-8")
print("None-safe formatting")