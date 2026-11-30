"""One-shot patch 19: job-object working-set cap - the RSS analog of the
commit cap. JOB_OBJECT_LIMIT_WORKING_SET with MaximumWorkingSetSize makes
the OS trim the process's resident set (clean file pages first) instead of
only failing allocations, so a GPU-offloaded run can be told how much
resident RAM it may hold.
"""
import pathlib

p = pathlib.Path(r"C:\Work\Minerva\minerva\sysinfo.py")
s = p.read_text(encoding="utf-8")

old = '''    def __init__(self, handle=None, limit_mb: int | None = None,
                 limit_bytes: int | None = None):
        self.handle = handle
        self.limit_bytes = (
            int(limit_mb * 1024 * 1024) if limit_mb else int(limit_bytes or 0)
        )
        self._job = None
        self.applied = False
        self.error: str | None = None
'''
new = '''    def __init__(self, handle=None, limit_mb: int | None = None,
                 limit_bytes: int | None = None,
                 working_set_mb: int | None = None):
        self.handle = handle
        self.limit_bytes = (
            int(limit_mb * 1024 * 1024) if limit_mb else int(limit_bytes or 0)
        )
        self.working_set_bytes = (
            int(working_set_mb * 1024 * 1024) if working_set_mb else None)
        self._job = None
        self.applied = False
        self.error: str | None = None
'''
if s.count(old) != 1:
    raise SystemExit(f"init: {s.count(old)}")
s = s.replace(old, new)

old = '''        info = _EXTENDED_LIMITS()
        info.BasicLimitInformation.LimitFlags = 0x00000100  # PROCESS_MEMORY
        info.ProcessMemoryLimit = self.limit_bytes
'''
new = '''        info = _EXTENDED_LIMITS()
        info.BasicLimitInformation.LimitFlags = 0x00000100  # PROCESS_MEMORY
        info.ProcessMemoryLimit = self.limit_bytes
        if self.working_set_bytes:
            # JOB_OBJECT_LIMIT_WORKING_SET: the manager trims the resident
            # set to this ceiling - clean file-backed pages (the mmap'd
            # weights already uploaded to the GPU) leave first
            info.BasicLimitInformation.LimitFlags |= 0x00000002
            info.BasicLimitInformation.MinimumWorkingSetSize = 0
            info.BasicLimitInformation.MaximumWorkingSetSize = (
                self.working_set_bytes)
'''
if s.count(old) != 1:
    raise SystemExit(f"limits: {s.count(old)}")
s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("sysinfo: working-set cap")

# ---- runner: rss_cap_mb parameter ---------------------------------------
p = pathlib.Path(r"C:\Work\Minerva\minerva\runner.py")
s = p.read_text(encoding="utf-8")

old = '''def run(config: dict, prompt: str, *, bin_path: str, n_predict: int = 64,
        timeout: int = 900, rlimit_as_mb: int | None = None,
        label: str = "") -> dict:
'''
new = '''def run(config: dict, prompt: str, *, bin_path: str, n_predict: int = 64,
        timeout: int = 900, rlimit_as_mb: int | None = None,
        working_set_mb: int | None = None,
        label: str = "") -> dict:
'''
if s.count(old) != 1:
    raise SystemExit(f"run sig: {s.count(old)}")
s = s.replace(old, new)

old = '''    limit = sysinfo.MemoryLimit(
        handle=None, limit_mb=rlimit_as_mb or None
    )
'''
new = '''    limit = sysinfo.MemoryLimit(
        handle=None, limit_mb=rlimit_as_mb or None,
        working_set_mb=working_set_mb,
    )
'''
if s.count(old) != 1:
    raise SystemExit(f"limit: {s.count(old)}")
s = s.replace(old, new)

old = '''        if rlimit_as_mb and sysinfo.IS_WINDOWS:
        limit.handle = int(proc._handle)  # type: ignore[attr-defined]
        limit.apply()
        if limit.error:
            stats["limit_error"] = limit.error
'''
new = '''        if (rlimit_as_mb or working_set_mb) and sysinfo.IS_WINDOWS:
        limit.handle = int(proc._handle)  # type: ignore[attr-defined]
        limit.apply()
        if limit.error:
            stats["limit_error"] = limit.error
'''
if s.count(old) != 1:
    raise SystemExit(f"apply: {s.count(old)}")
s = s.replace(old, new)

old = '''        if rlimit_as_mb and sysinfo.IS_WINDOWS:
            limit.release()
'''
new = '''        if (rlimit_as_mb or working_set_mb) and sysinfo.IS_WINDOWS:
            limit.release()
'''
if s.count(old) != 1:
    raise SystemExit(f"release: {s.count(old)}")
s = s.replace(old, new)

old = '''        "rlimit_as_mb": rlimit_as_mb,
'''
new = '''        "rlimit_as_mb": rlimit_as_mb,
        "working_set_mb": working_set_mb,
'''
if s.count(old) != 1:
    raise SystemExit(f"result: {s.count(old)}")
s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("runner: working_set_mb")