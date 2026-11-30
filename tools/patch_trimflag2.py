"""One-shot patch 26: trim_working_set - declared argtypes, valid min."""
import pathlib

p = pathlib.Path(r"C:\Work\Minerva\minerva\sysinfo.py")
s = p.read_text(encoding="utf-8")
old = '''    k32 = ctypes.windll.kernel32
    handle = k32.OpenProcess(0x0400 | 0x0100, False, pid)  # QUERY|SET_QUOTA
    if not handle:
        return False
    try:
        # min = -1 keeps the manager's floor; max is the hard ceiling, and
        # it must be ENABLED (QUOTA_LIMITS_HARDWS_MAX_ENABLE = 0x8) or the
        # manager simply ignores it
        ok = k32.SetProcessWorkingSetSizeEx(
            handle, ctypes.c_size_t(0xFFFFFFFFFFFFFFFF),
            ctypes.c_size_t(max_bytes), 0x8)
        return bool(ok)
    finally:
        k32.CloseHandle(handle)
'''
new = '''    k32 = ctypes.windll.kernel32
    k32.SetProcessWorkingSetSizeEx.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_ulong]
    k32.SetProcessWorkingSetSizeEx.restype = ctypes.c_int
    handle = k32.OpenProcess(0x0400 | 0x0100, False, pid)  # QUERY|SET_QUOTA
    if not handle:
        return False
    try:
        # min must stay <= max or the call is INVALID_PARAMETER; the hard
        # max must be ENABLED (QUOTA_LIMITS_HARDWS_MAX_ENABLE = 0x8)
        floor = min(max_bytes, 64 * 1024)
        ok = k32.SetProcessWorkingSetSizeEx(
            handle, ctypes.c_size_t(floor), ctypes.c_size_t(max_bytes), 0x8)
        return bool(ok)
    finally:
        k32.CloseHandle(handle)
'''
if s.count(old) != 1:
    raise SystemExit(f"patterns: {s.count(old)}")
p.write_text(s.replace(old, new), encoding="utf-8")
print("sysinfo: trim fixed")