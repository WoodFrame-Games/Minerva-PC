"""Cross-platform sysinfo: POSIX /proc and native Windows APIs.

One API for both platforms so the rest of MINERVA stays platform-blind:

    memory_mb()                  -> {"total_mb", "available_mb", "free_mb"}
    process_memory(pid)          -> {"rss_kb", "hwm_kb", "vpeak_kb"} or None
    gpu_nvml_memory()            -> [{"device","total_mb","used_mb"}] (NVML)
    gpu_adapters_registry()      -> [{"name","dedicated_mb"}] (registry)
    MemoryLimit                  -> hard memory cap for a live process

Windows notes:
  * GlobalMemoryStatusEx gives MemAvailable-equivalent (ullAvailPhys does NOT
    count swap or standby the way Linux MemAvailable does not).
  * GetProcessMemoryInfo: WorkingSetSize ~= VmRSS, PeakWorkingSetSize ~= VmHWM,
    PrivateUsage ~= commit; there is no public peak-virtual API, so vpeak
    reports max(PrivateUsage, PeakPagefileUsage).
  * Job objects cap committed memory the same way RLIMIT_AS caps address
    space from the child's point of view; enforced without root.
  * Per-process VRAM is NOT observable per-pid on this Windows: PDH never
    publishes our Vulkan process in "GPU Process Memory", and NVML reports
    usedGpuMemory=NOT_AVAILABLE for graphics processes. The honest metric
    is adapter-level usage (gpu_used_mb) taken as a delta over the run.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import os
import struct
import sys
import time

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


# --------------------------------------------------------------------------
# GPU memory (Windows): adapter total (DXGI) + per-process usage (PDH)
# --------------------------------------------------------------------------

class _PDH_FMT_COUNTERVALUE(ctypes.Structure):
    _fields_ = [("CStatus", ctypes.c_ulong), ("longValue", ctypes.c_long)]


_PDH_FMT_LONG = 0x00000100
_PDH_MORE_DATA = 0x800007D0


def gpu_process_mb(pid: int) -> float | None:
    """Dedicated VRAM used by one process, via the Task-Manager PDH counters.

    The instance name is `pid_<pid>_luid_0x...` (LUID suffix), and PDH does
    NOT accept wildcards in PdhAdd*Counter - the exact instance must be
    enumerated first. Returns None when the process has no GPU context
    yet (or is gone); never raises.
    """
    if not IS_WINDOWS:
        return None
    pdh = ctypes.WinDLL("pdh.dll")

    class _V(ctypes.Structure):
        _fields_ = [("CStatus", ctypes.c_ulong), ("longValue", ctypes.c_long)]

    instances = _pdh_enum_instances(pdh, "GPU Process Memory")
    name = next((i for i in instances if i.startswith(f"pid_{pid}_")), None)
    if name is None:
        # the provider may not know the pid yet - one quick re-enumeration
        time.sleep(0.05)
        name = next((i for i in _pdh_enum_instances(pdh, "GPU Process Memory")
                     if i.startswith(f"pid_{pid}_")), None)
    if name is None:
        return None
    path = f"\\GPU Process Memory({name})\\Dedicated Usage"
    query = ctypes.c_void_p()
    counter = ctypes.c_void_p()
    if pdh.PdhOpenQueryW(None, 0, ctypes.byref(query)) != 0:
        return None
    try:
        if pdh.PdhAddEnglishCounterW(query, path, 0,
                                     ctypes.byref(counter)) != 0:
            return None
        # the instance was just enumerated; one collect registers, another
        # samples (a fresh instance can still answer NO_INSTANCE the first
        # time around)
        val = _PDH_FMT_COUNTERVALUE()
        for attempt in range(2):
            if pdh.PdhCollectQueryData(query) != 0:
                if attempt == 0:
                    time.sleep(0.05)
                    continue
                return None
            status = pdh.PdhGetFormattedCounterValue(
                ctypes.byref(counter), _PDH_FMT_LONG, None, ctypes.byref(val))
            if status in (0, _PDH_MORE_DATA) and val.CStatus == 0:
                return round(val.longValue / _MB, 1)
            time.sleep(0.05)
        return None
    finally:
        if counter:
            pdh.PdhRemoveCounter(counter)
        pdh.PdhCloseQuery(query)


def gpu_adapters_registry() -> list[dict]:
    """Adapters with dedicated VRAM read from the device-class registry.

    DXGI EnumAdapters is unreliable in-process here, and WMI AdapterRAM
    caps at 4 GB (useless on an 8 GB card). The GPU class key carries
    HardwareInformation.qwMemorySize (REG_BINARY, u64 bytes) plus the
    driver-visible name.
    """
    if not IS_WINDOWS:
        return []
    import winreg

    root = (r"SYSTEM\CurrentControlSet\Control\Class"
            r"\{4d36e968-e325-11ce-bfc1-08002be10318}")
    out: list[dict] = []
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, root) as base:
            for i in range(16):
                try:
                    with winreg.OpenKey(base, f"{i:04d}") as sub:
                        try:
                            name = str(winreg.QueryValueEx(sub, "DriverDesc")[0])
                        except OSError:
                            continue
                        try:
                            raw = winreg.QueryValueEx(
                                sub, "HardwareInformation.qwMemorySize")[0]
                            if isinstance(raw, bytes):
                                raw = int.from_bytes(raw[:8], "little")
                            out.append({
                                "name": name,
                                "dedicated_mb": round(int(raw) / _MB, 1),
                            })
                        except OSError:
                            continue
                except OSError:
                    break
    except OSError:
        return []
    return out


def _pdh_enum_instances(pdh, obj: str) -> list[str]:
    """Instance names of a PDH object (multi-sz, two-call sizing dance)."""
    sz = ctypes.c_ulong(0)
    sz2 = ctypes.c_ulong(0)
    # the sizing call reports PDH_INSUFFICIENT_BUFFER together with the
    # sizes it needs - that is success, not failure
    pdh.PdhEnumObjectItemsW(None, None, obj, None, ctypes.byref(sz),
                            None, ctypes.byref(sz2), 0, 0)
    if sz2.value < 2:
        return []
    cbuf = ctypes.create_unicode_buffer(sz.value or 1)
    ibuf = ctypes.create_unicode_buffer(sz2.value)
    pdh.PdhEnumObjectItemsW(None, None, obj, cbuf, ctypes.byref(sz),
                            ibuf, ctypes.byref(sz2), 0, 0)
    raw = ibuf.value.split("\x00")
    return [r for r in raw if r]


def gpu_used_mb() -> float | None:
    """Adapter VRAM currently in use, summed over devices.

    Source: nvidia-smi. It was chosen after the alternatives lied on this
    box: PDH never published our Vulkan process in "GPU Process Memory",
    and NVML's nvmlDeviceGetMemoryInfo answered used=0 while nvidia-smi
    showed 2.5 GB at the same instant (WDDM accounting gap). Returns None
    without nvidia-smi or without an NVIDIA GPU.
    """
    if not IS_WINDOWS:
        return None
    import shutil
    import subprocess

    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.run(
            [smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
    except Exception:
        return None
    if out.returncode != 0:
        return None
    total = 0.0
    got = False
    for line in (out.stdout or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            total += float(line)
            got = True
        except ValueError:
            continue
    return round(total, 1) if got else None


def gpu_nvml_memory() -> list[dict]:
    """Adapter inventory (name + total VRAM) for the host.

    Registry first (HardwareInformation.qwMemorySize is exact; WMI
    AdapterRAM caps at 4 GB and lies on bigger cards).
    """
    return gpu_adapters_registry()


def trim_working_set(pid: int, max_bytes: int,
                     floor_bytes: int | None = None) -> bool:
    """Trim a live process's resident set to a hard maximum (Windows).

    SetProcessWorkingSetSizeEx(min, max): the memory manager evicts the
    pages above the ceiling (clean file pages first - the mmap'd weights
    already on the GPU) and may reclaim down to the floor.

    The floor matters. With min == max the working set is pinned: the
    process holds its pages against any memory pressure, and on a 32 GB
    box a pinned 16 GB server plus a 22 GB model load froze the machine
    (measured 2026-12-01). The floor is a quarter of the ceiling - a warm
    core of the hot pages, the rest reclaimable under pressure.

    Returns True when the call was accepted.
    """
    if not IS_WINDOWS or max_bytes <= 0:
        return False
    k32 = ctypes.windll.kernel32
    k32.SetProcessWorkingSetSizeEx.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_ulong]
    k32.SetProcessWorkingSetSizeEx.restype = ctypes.c_int
    handle = k32.OpenProcess(0x0400 | 0x0100, False, pid)  # QUERY|SET_QUOTA
    if not handle:
        return False
    try:
        # min must not exceed max or the call is INVALID_PARAMETER; the
        # hard max must be ENABLED (QUOTA_LIMITS_HARDWS_MAX_ENABLE = 0x8)
        floor = max_bytes // 4 if floor_bytes is None else int(floor_bytes)
        floor = max(64 * 1024, min(floor, max_bytes))
        ok = k32.SetProcessWorkingSetSizeEx(
            handle, ctypes.c_size_t(floor), ctypes.c_size_t(max_bytes), 0x8)
        return bool(ok)
    finally:
        k32.CloseHandle(handle)


def gpu_fit_layers(weights_mb: float, per_layer_mb: float,
                   reserve_mb: int = 1200) -> int:
    """How many layers fit in the adapter's free VRAM (magnitude's
    device-room planning, self-owned).

    Magnitude places weights per ``device_room_bytes`` (free VRAM minus a
    workspace reserve); llama.cpp's own fitter refuses a user-forced
    ``-ngl 999`` on an over-budget model ("failed to fit params to free
    device memory ... abort"), so MINERVA computes the count itself.
    """
    used = gpu_used_mb()
    rows = gpu_adapters_registry()
    if not rows or used is None:
        return 0
    total = sum(r["dedicated_mb"] for r in rows)
    room = max(0.0, total - used - reserve_mb)
    if room <= 0 or per_layer_mb <= 0:
        return 0
    by_room = int(room / per_layer_mb)
    if weights_mb <= room:
        return 10 ** 9  # everything fits: "99 layers"
    return max(0, by_room)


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