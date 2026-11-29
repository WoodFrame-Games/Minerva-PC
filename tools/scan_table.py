"""Extract the pc-scan table from a captured run's output file."""
import json
import sys
import pathlib

txt = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
i = txt.find('{"model"')
data = json.loads(txt[i:txt.rfind("}") + 1])
rows = data["rows"]
print(f"{'ctx':>6} {'kv':>5} {'lm':>5} {'rss':>8} {'t/s':>7} {'q':>4}")
for r in rows:
    lm = "none" if not r["mmap"] else "mmap"
    q = r["quality"]
    print(f"{r['ctx']:>6} {r['kv']:>5} {lm:>5} {r['peak_rss_mb']:>8} "
          f"{r['gen_tps']:>7} {q}")