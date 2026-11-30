"""One-shot patch 21: run() signature + MemoryLimit carry working_set_mb."""
import pathlib

p = pathlib.Path(r"C:\Work\Minerva\minerva\runner.py")
s = p.read_text(encoding="utf-8")

pairs = [
    ('''def run(config: dict, prompt: str, *, bin_path: str, n_predict: int = 64,
        timeout: int = 900, rlimit_as_mb: int | None = None,
        label: str = "") -> dict:
''',
     '''def run(config: dict, prompt: str, *, bin_path: str, n_predict: int = 64,
        timeout: int = 900, rlimit_as_mb: int | None = None,
        working_set_mb: int | None = None,
        label: str = "") -> dict:
'''),
    ('''    limit = sysinfo.MemoryLimit(
        handle=None, limit_mb=rlimit_as_mb or None
    )
''',
     '''    limit = sysinfo.MemoryLimit(
        handle=None, limit_mb=rlimit_as_mb or None,
        working_set_mb=working_set_mb,
    )
'''),
]
for old, new in pairs:
    if s.count(old) != 1:
        raise SystemExit(f"patterns {s.count(old)}: {old[:50]!r}")
    s = s.replace(old, new)
if '"working_set_mb": working_set_mb,' not in s:
    old = '''        "rlimit_as_mb": rlimit_as_mb,
'''
    new = '''        "rlimit_as_mb": rlimit_as_mb,
        "working_set_mb": working_set_mb,
'''
    if s.count(old) != 1:
        raise SystemExit(f"result key: {s.count(old)}")
    s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("runner: signature + limit wired")