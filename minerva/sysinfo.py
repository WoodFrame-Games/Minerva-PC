"""Cross-platform sysinfo: POSIX /proc and native Windows APIs.

One API for both platforms so the rest of MINERVA stays platform-blind:

    memory_mb()                  -> {"total_mb", "available_mb", "free_mb"}
    process_memory(pid)          -> {"rss_kb", "hwm_kb", "vpeak_kb"} or None
    write_pid_status(pid)        -> raw text lines, POSIX-compatible shape
    set_job_memory_limit(h, mb)  -> hard address-space cap for a live process

Windows notes:
  * GlobalMemoryStatusEx gives MemAvailable-equivalent (ullAvailPhys does NOT
    count swap or standby the way Linux MemAvailable does not).
  * GetProcessMemoryInfo: WorkingSetSize ~= VmRSS, PeakWorkingSetSize ~= VmHWM,
    PrivateUsage ~= commit; there is no public peak-virtual API, so vpeak
    reports max(PrivateUsage, PeakPagefileUsage).
  * Job objects cap committed memory the same way RLIMIT_AS caps address
    space from the child's point of view; enforced without root.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import os
import struct
import sys

IS_WINDOWS = os.name == "nt"

_MB = 1024.0 * 1024.0


# --------------------------------------------------------------------------
# memory
# --------------------------------------------------------------------------

if not IS_WINDOWS:

    def memory_mb() -> dict:
        """POSIX: MemAvailable straight from /proc/meminfo (kB -> MB)."""
        total = avail = free = 0
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                key, _, value = line.partition(":")
                parts = value.split()
                if not parts:
                    continue
                try:
                    kb = int(parts[0])
                except ValueError:
                    continue
                key = key.strip()
                if key == "MemTotal":
                    total = kb / 1024.0
                elif key == "MemAvailable":
                    avail = kb / 1024.0
                elif key == "MemFree":
                    free = kb / 1024.0
        return {
            "total_mb": round(total, 1),
            "available_mb": round(avail or free, 1),
            "free_mb": round(free, 1),
        }

else:

    class _MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    def memory_mb() -> dict:
        """Windows: GlobalMemoryStatusEx (ullAvailPhys = available physical)."""
        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(stat)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            raise OSError("GlobalMemoryStatusEx failed")
        return {
            "total_mb": round(stat.ullTotalPhys / _MB, 1),
            "available_mb": round(stat.ullAvailPhys / _MB, 1),
            "free_mb": round(stat.ullAvailPhys / _MB, 1),
        }


# --------------------------------------------------------------------------
# per-process memory sampling
# --------------------------------------------------------------------------

def process_memory(pid: int) -> dict | None:
    """Resident/peak/commit of a process. None if the pid is gone.

    Linux reads /proc/<pid>/status; Windows uses GetProcessMemoryInfo.
    """
    if not IS_WINDOWS:
        vals: dict[str, int] = {}
        try:
            with open(f"/proc/{pid}/status", encoding="utf-8",
                      errors="replace") as fh:
                for line in fh:
                    key, _, value = line.partition(":")
                    parts = value.split()
                    if parts:
                        try:
                            vals[key] = int(parts[0])
                        except ValueError:
                            continue
        except OSError:
            return None
        if not vals:
            return None
        return {
            "rss_kb": float(vals.get("VmRSS", 0)),
            "hwm_kb": float(vals.get("VmHWM", 0)),
            "vpeak_kb": float(vals.get("VmPeak", 0)),
        }

    return _win_process_memory(pid)


if IS_WINDOWS:

    _PROCESS_QUERY_INFORMATION = 0x0400
    _PROCESS_VM_READ = 0x0010

    class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    def _win_process_memory(pid: int) -> dict | None:
        k32 = ctypes.windll.kernel32
        psapi = ctypes.WinDLL("psapi")
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_ulong,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_ulong
        handle = k32.OpenProcess(
            _PROCESS_QUERY_INFORMATION | _PROCESS_VM_READ, False, pid
        )
        if not handle:
            return None
        try:
            pmc = _PROCESS_MEMORY_COUNTERS_EX()
            pmc.cb = ctypes.sizeof(pmc)
            if not psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(pmc), pmc.cb
            ):
                return None
            private = max(pmc.PrivateUsage, pmc.PeakPagefileUsage)
            return {
                "rss_kb": pmc.WorkingSetSize / 1024.0,
                "hwm_kb": pmc.PeakWorkingSetSize / 1024.0,
                "vpeak_kb": private / 1024.0,
            }
        finally:
            k32.CloseHandle(handle)


# --------------------------------------------------------------------------
# hard memory cap for a live child (Windows job objects / POSIX RLIMIT_AS)
# --------------------------------------------------------------------------

class MemoryLimit:
    """Apply, hold and release a hard memory ceiling for one child process.

    POSIX: wrapper around resource.setrlimit applied pre-exec (caller passes
    it to subprocess). Windows: a job object with ProcessMemoryLimit, assigned
    after spawn (job limits survive even without a ChildProcessBreakaway).
    """

    def __init__(self, handle=None, limit_mb: int | None = None,
                 limit_bytes: int | None = None):
        self.handle = handle
        self.limit_bytes = (
            int(limit_mb * 1024 * 1024) if limit_mb else int(limit_bytes or 0)
        )
        self._job = None
        self.applied = False
        self.error: str | None = None

    # -- POSIX path ---------------------------------------------------------

    def preexec(self) -> None:
        """Call in a preexec_fn context (POSIX only)."""
        import resource

        resource.setrlimit(
            resource.RLIMIT_AS,
            (self.limit_bytes, self.limit_bytes),
        )
        self.applied = True

    # -- Windows path --------------------------------------------------------

    def apply(self) -> bool:
        if IS_WINDOWS:
            return self._apply_job()
        self.applied = True  # handled via preexec
        return True

    def _apply_job(self) -> bool:
        if not self.limit_bytes or not self.handle:
            return False
        k32 = ctypes.windll.kernel32

        class _BASIC_LIMITS(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_longlong),
                ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", ctypes.c_ulong),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", ctypes.c_ulong),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", ctypes.c_ulong),
                ("SchedulingClass", ctypes.c_ulong),
            ]

        class _IO_COUNTERS(ctypes.Structure):
            _fields_ = [(n, ctypes.c_ulonglong) for n in (
                "ReadOperationCount", "WriteOperationCount",
                "OtherOperationCount", "ReadTransferCount",
                "WriteTransferCount", "OtherTransferCount")]

        class _EXTENDED_LIMITS(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _BASIC_LIMITS),
                ("IoInfo", _IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        job = k32.CreateJobObjectW(None, None)
        if not job:
            self.error = f"CreateJobObjectW failed: {ctypes.get_last_error()}"
            return False
        info = _EXTENDED_LIMITS()
        info.BasicLimitInformation.LimitFlags = 0x00000100  # PROCESS_MEMORY
        info.ProcessMemoryLimit = self.limit_bytes
        if not k32.SetInformationJobObject(
            job, 9, ctypes.byref(info), ctypes.sizeof(info)
        ):
            self.error = "SetInformationJobObject failed"
            k32.CloseHandle(job)
            return False
        if not k32.AssignProcessToJobObject(job, self.handle):
            self.error = (
                f"AssignProcessToJobObject failed: {ctypes.get_last_error()}"
            )
            k32.CloseHandle(job)
            return False
        self._job = job
        self.applied = True
        return True

    def release(self) -> None:
        if self._job is not None:
            ctypes.windll.kernel32.CloseHandle(self._job)
            self._job = None


# --------------------------------------------------------------------------
# cpu
# --------------------------------------------------------------------------

def cpu_summary() -> dict:
    """Cores + model name. POSIX /proc/cpuinfo or Windows host properties."""
    if not IS_WINDOWS:
        cores = 0
        model = "unknown"
        features: list[str] = []
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                key, _, value = line.partition(":")
                key, value = key.strip(), value.strip()
                if key == "processor":
                    cores += 1
                elif key in ("Processor", "Hardware", "model name"):
                    model = value or model
                elif key == "Features":
                    features = value.split()
        return {
            "cores": cores or (os.cpu_count() or 1),
            "model": model,
            "features": features,
            "has_fp16": "asimdhp" in features or "fphp" in features,
            "has_dotprod": "asimddp" in features,
            "has_sve": "sve" in features,
        }

    import platform

    name = platform.processor() or os.environ.get(
        "PROCESSOR_IDENTIFIER", "unknown"
    )
    return {
        "cores": os.cpu_count() or 1,
        "model": name,
        "features": [],
        "has_fp16": False,
        "has_dotprod": False,
        "has_sve": False,
    }


# --------------------------------------------------------------------------
# cpu times (for load-average style monitors)
# --------------------------------------------------------------------------

def cpu_times() -> tuple[int, int] | None:
    """(total_ticks, idle_ticks) as a POSIX-ish snapshot.

    POSIX: /proc/stat first line. Windows: GetSystemTimes (FILETIME = 100ns).
    """
    if not IS_WINDOWS:
        try:
            with open("/proc/stat", encoding="utf-8") as fh:
                first = fh.readline().split()
            vals = [int(v) for v in first[1:]]
            total = sum(vals)
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            return total, idle
        except (OSError, ValueError, IndexError):
            return None

    class _FILETIME(ctypes.Structure):
        _fields_ = [("dwLowDateTime", ctypes.c_ulong),
                    ("dwHighDateTime", ctypes.c_ulong)]

    def ticks(ft: "_FILETIME") -> int:
        return (ft.dwHighDateTime << 32) | ft.dwLowDateTime

    idle, kernel, user = (_FILETIME() for _ in range(3))
    if not ctypes.windll.kernel32.GetSystemTimes(
        ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
    ):
        return None
    # kernel includes idle; subtract to get busy time
    return ticks(kernel) + ticks(user), ticks(idle)


def process_cpu_time(pid: int) -> float:
    """Total CPU seconds consumed by a process (utime + stime)."""
    if not IS_WINDOWS:
        try:
            with open(f"/proc/{pid}/stat", encoding="utf-8") as fh:
                fields = fh.read().rsplit(")", 1)[1].split()
            ticks = float(fields[11]) + float(fields[12])
            return ticks / (os.sysconf("SC_CLK_TCK") or 100)
        except (OSError, ValueError, IndexError):
            return 0.0

    class _FILETIME(ctypes.Structure):
        _fields_ = [("dwLowDateTime", ctypes.c_ulong),
                    ("dwHighDateTime", ctypes.c_ulong)]

    def ticks(ft: "_FILETIME") -> int:
        return (ft.dwHighDateTime << 32) | ft.dwLowDateTime

    k32 = ctypes.windll.kernel32
    handle = k32.OpenProcess(0x0400, False, pid)
    if not handle:
        return 0.0
    try:
        creation, exit_, kernel, user = (_FILETIME() for _ in range(4))
        ok = k32.GetProcessTimes(
            handle, ctypes.byref(creation), ctypes.byref(exit_),
            ctypes.byref(kernel), ctypes.byref(user),
        )
        if not ok:
            return 0.0
        return (ticks(kernel) + ticks(user)) / 1e7
    finally:
        k32.CloseHandle(handle)


def cpu_count() -> int:
    return cpu_summary()["cores"]


if __name__ == "__main__":  # tiny manual probe
    import json

    print(json.dumps({
        "platform": sys.platform,
        "memory": memory_mb(),
        "cpu": cpu_summary(),
        "self": process_memory(os.getpid()),
    }, indent=2))