"""One-shot patch 20: runner.apply/release honor working_set_mb (indent fix)."""
import pathlib

p = pathlib.Path(r"C:\Work\Minerva\minerva\runner.py")
s = p.read_text(encoding="utf-8")

pairs = [
    ('''    if rlimit_as_mb and sysinfo.IS_WINDOWS:
        limit.handle = int(proc._handle)  # type: ignore[attr-defined]
        limit.apply()
        if limit.error:
            stats["limit_error"] = limit.error
''',
     '''    if (rlimit_as_mb or working_set_mb) and sysinfo.IS_WINDOWS:
        limit.handle = int(proc._handle)  # type: ignore[attr-defined]
        limit.apply()
        if limit.error:
            stats["limit_error"] = limit.error
'''),
    ('''        if rlimit_as_mb and sysinfo.IS_WINDOWS:
            limit.release()
''',
     '''        if (rlimit_as_mb or working_set_mb) and sysinfo.IS_WINDOWS:
            limit.release()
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
print("runner: working_set_mb wired")