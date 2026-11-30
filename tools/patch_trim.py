"""One-shot patch 22: live working-set trimming instead of the job-object WS.

The job-object working-set limit (JOB_OBJECT_LIMIT_WORKING_SET) fails with
ERROR_INVALID_PARAMETER on this host in both information classes - the
right tool is the direct per-process call: SetProcessWorkingSetSizeEx with
a hard max, re-applied by the runner's sampler whenever a sample exceeds
the budget. Clean file-backed pages (the mmap'd weights already uploaded
to the GPU) leave the resident set first.
"""
import pathlib

root = pathlib.Path(r"C:\Work\Minerva")

# ---- sysinfo: trim_working_set + MemoryLimit WS bits removed ------------
p = root / "minerva" / "sysinfo.py"
s = p.read_text(encoding="utf-8")

# remove the WS part of the job limit (it breaks SetInformationJobObject)
old = '''        if self.working_set_bytes:
            # JOB_OBJECT_LIMIT_WORKING_SET: the manager trims the resident
            # set to this ceiling - clean file-backed pages (the mmap'd
            # weights already uploaded to the GPU) leave first
            info.BasicLimitInformation.LimitFlags |= 0x00000002
            info.BasicLimitInformation.MinimumWorkingSetSize = 0
            info.BasicLimitInformation.MaximumWorkingSetSize = (
                self.working_set_bytes)
'''
if s.count(old) == 1:
    s = s.replace(old, "")

anchor = "def gpu_fit_layers(weights_mb: float, per_layer_mb: float,"
helper = '''def trim_working_set(pid: int, max_bytes: int) -> bool:
    """Trim a live process's resident set to a hard maximum (Windows).

    SetProcessWorkingSetSizeEx with a hard max; the memory manager drops
    the least-recently-used pages (clean file pages first - the mmap'd
    weights already on the GPU), faulting them back on demand. Returns
    True when the call was accepted.
    """
    if not IS_WINDOWS or max_bytes <= 0:
        return False
    k32 = ctypes.windll.kernel32
    handle = k32.OpenProcess(0x0400 | 0x0100, False, pid)  # QUERY|SET_QUOTA
    if not handle:
        return False
    try:
        # min = -1 keeps the manager's floor; max is the hard ceiling
        ok = k32.SetProcessWorkingSetSizeEx(
            handle, ctypes.c_size_t(0xFFFFFFFFFFFFFFFF),
            ctypes.c_size_t(max_bytes), 0)
        return bool(ok)
    finally:
        k32.CloseHandle(handle)


'''
if s.count(anchor) != 1:
    raise SystemExit(f"anchor: {s.count(anchor)}")
s = s.replace(anchor, helper + anchor, 1)
p.write_text(s, encoding="utf-8")
print("sysinfo: trim_working_set")

# ---- runner: sampler enforces the ceiling --------------------------------
p = root / "minerva" / "runner.py"
s = p.read_text(encoding="utf-8")

old = '''def _monitor(pid: int, stop: threading.Event, stats: dict) -> None:
    while not stop.is_set():
        mem = sysinfo.process_memory(pid)
        if mem is not None:
            stats["samples"] += 1
'''
new = '''def _monitor(pid: int, stop: threading.Event, stats: dict) -> None:
    trims = 0
    while not stop.is_set():
        mem = sysinfo.process_memory(pid)
        if mem is not None:
            stats["samples"] += 1
            ws_cap = stats.get("working_set_cap_mb")
            if ws_cap and mem["rss_kb"] / 1024 > ws_cap:
                if sysinfo.trim_working_set(
                        pid, int(ws_cap * 1024 * 1024)):
                    trims += 1
                    stats["trims"] = trims
'''
if s.count(old) != 1:
    raise SystemExit(f"monitor: {s.count(old)}")
s = s.replace(old, new)

old = '''        "want_gpu": bool(config.get("n_gpu_layers")),
'''
new = '''        "want_gpu": bool(config.get("n_gpu_layers")),
        "working_set_cap_mb": working_set_mb,
'''
if s.count(old) != 1:
    raise SystemExit(f"stats: {s.count(old)}")
s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("runner: live trim")