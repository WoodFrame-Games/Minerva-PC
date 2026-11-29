"""Debug PDH against a live llama-cli GPU process."""
import ctypes
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MODEL = r"C:\Work\gguf\Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"
BIN = r"C:\Work\llama.cpp\build-vulkan\bin\llama-cli.exe"

proc = subprocess.Popen(
    [BIN, "-m", MODEL, "-p", "Write a detailed 4000-word essay about trains.",
     "-n", "1500", "-t", "8", "-c", "4096", "--no-warmup", "-lm", "none",
     "--temp", "0", "-s", "42", "-st", "-fa", "on", "-ngl", "999"],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

print("pid:", proc.pid)
time.sleep(9)  # let the GPU context form
print("alive:", proc.poll() is None)

listing = subprocess.run(
    ["typeperf", r"\GPU Process Memory(*)\Dedicated Usage", "-sc", "1"],
    capture_output=True, text=True, timeout=60)
for line in (listing.stdout or "").splitlines():
    if f"pid_{proc.pid}" in line:
        print("instance for our pid:", line.strip()[:200])

pdh = ctypes.WinDLL("pdh.dll")
for path in (f"\\GPU Process Memory(pid_{proc.pid}_*)\\Dedicated Usage",
             f"\\GPU Process Memory(pid_{proc.pid})\\Dedicated Usage",
             "\\GPU Adapter Memory(*)\\Dedicated Usage"):
    query = ctypes.c_void_p()
    counter = ctypes.c_void_p()
    q = pdh.PdhOpenQueryW(None, 0, ctypes.byref(query))
    a = pdh.PdhAddEnglishCounterW(query, path, 0, ctypes.byref(counter))
    c = -1
    if a == 0:
        c = pdh.PdhCollectQueryData(query)          # first: registers
        time.sleep(0.5)
        c = pdh.PdhCollectQueryData(query)          # second: real sample
    class V(ctypes.Structure):
        _fields_ = [("CStatus", ctypes.c_ulong), ("longValue", ctypes.c_long)]
    v = V()
    g = -1
    if c == 0:
        g = pdh.PdhGetFormattedCounterValue(ctypes.byref(counter), 0x100,
                                            None, ctypes.byref(v))
    print(f"path={path!r}\n  open={q} add={a} collect={c} get={g} "
          f"cstatus={v.CStatus} value={v.longValue/1048576:.1f}MB")
    if counter:
        pdh.PdhRemoveCounter(counter)
    pdh.PdhCloseQuery(query)

proc.kill()