"""One-shot patch 25: the hard WS max must be ENABLED (flags=8).

flags=0 makes SetProcessWorkingSetSizeEx ignore the max; on Windows the
enable bit is QUOTA_LIMITS_HARDWS_MAX_ENABLE (0x8).
"""
import pathlib

p = pathlib.Path(r"C:\Work\Minerva\minerva\sysinfo.py")
s = p.read_text(encoding="utf-8")
old = '''        # min = -1 keeps the manager's floor; max is the hard ceiling
        ok = k32.SetProcessWorkingSetSizeEx(
            handle, ctypes.c_size_t(0xFFFFFFFFFFFFFFFF),
            ctypes.c_size_t(max_bytes), 0)
'''
new = '''        # min = -1 keeps the manager's floor; max is the hard ceiling, and
        # it must be ENABLED (QUOTA_LIMITS_HARDWS_MAX_ENABLE = 0x8) or the
        # manager simply ignores it
        ok = k32.SetProcessWorkingSetSizeEx(
            handle, ctypes.c_size_t(0xFFFFFFFFFFFFFFFF),
            ctypes.c_size_t(max_bytes), 0x8)
'''
if s.count(old) != 1:
    raise SystemExit(f"patterns: {s.count(old)}")
p.write_text(s.replace(old, new), encoding="utf-8")
print("sysinfo: hard WS max enabled")