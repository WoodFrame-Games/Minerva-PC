"""Windows port tests.

Run anywhere; the Windows-specific behavioral tests only execute on nt
(the job-object memory cap needs WinAPI), while cross-platform checks
(shape of sysinfo/probe output) run everywhere.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minerva import probe as device, sysinfo  # noqa: E402

IS_WIN = os.name == "nt"


class SysInfoTests(unittest.TestCase):
    def test_memory_shapes(self):
        m = sysinfo.memory_mb()
        self.assertGreater(m["total_mb"], 0)
        self.assertGreaterEqual(m["available_mb"], 0)
        self.assertLessEqual(m["available_mb"], m["total_mb"])

    def test_cpu_summary(self):
        c = sysinfo.cpu_summary()
        self.assertGreaterEqual(c["cores"], 1)
        self.assertTrue(c["model"])

    def test_process_memory_self(self):
        mem = sysinfo.process_memory(os.getpid())
        self.assertIsNotNone(mem)
        self.assertGreater(mem["rss_kb"], 0)
        self.assertGreaterEqual(mem["hwm_kb"], mem["rss_kb"])

    def test_process_memory_dead_pid(self):
        # An open handle keeps a zombie queryable on Windows, so close the
        # Popen handle first; then the OS object is truly gone. The pid can
        # also be recycled by another process in the meantime, so the
        # check retries briefly before calling it a failure.
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(0.1)"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        pid = proc.pid
        proc.wait()
        handle = getattr(proc, "_handle", None)
        if handle is not None:
            handle.Close() if not hasattr(handle, "close") else handle.close()
        for _ in range(20):
            if sysinfo.process_memory(pid) is None:
                return
            time.sleep(0.05)
        self.fail("dead pid still queryable (handle not released?)")


class ProbeTests(unittest.TestCase):
    def test_memory_snapshot_budget(self):
        snap = device.memory_snapshot(reserve_mb=256)
        self.assertAlmostEqual(
            snap["ram_budget_mb"],
            max(0.0, snap["available_mb"] - 256), places=1,
        )
        self.assertGreater(snap["total_mb"], 0)

    def test_probe_runs(self):
        p = device.probe()
        self.assertIn("memory", p)
        self.assertIn("cpu", p)
        self.assertEqual(p["memory"]["reserve_mb"], 256)
        self.assertIn("python3", p["tools"])


class StoreLockTests(unittest.TestCase):
    """The old `with connect() as con:` leaked handles and blocked rmtree
    on Windows; _db() must let temp dirs be removed immediately."""

    def test_db_ctx_allows_removal(self):
        tmp = Path(tempfile.mkdtemp())
        db = tmp / "locktest.db"
        try:
            import sqlite3

            from minerva import store

            old = store.DB_PATH
            store.DB_PATH = db
            try:
                store.init_db()
                with store._db() as con:
                    con.execute("SELECT 1")
                store.init_db()  # second open after close
            finally:
                store.DB_PATH = old
            # handle released -> removal must not raise on Windows
            db.unlink(missing_ok=True)
        finally:
            for p in sorted(tmp.rglob("*"), reverse=True):
                p.unlink(missing_ok=True)
            tmp.rmdir()


@unittest.skipUnless(IS_WIN, "job-object memory cap is Windows-only")
class MemoryLimitTests(unittest.TestCase):
    # Touches every page so the commit is real, not a reservation.
    CODE_BIG = ("b = bytearray(320 * 1024 * 1024)\n"
                "for i in range(0, len(b), 4096): b[i] = 1\n"
                "import time; time.sleep(0.2)")
    CODE_OK = "import time; time.sleep(0.2)"

    def _spawn(self, code: str, limit_mb: int | None):
        limit = sysinfo.MemoryLimit(limit_mb=limit_mb)
        proc = subprocess.Popen(
            [sys.executable, "-c", code],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            cwd=tempfile.gettempdir(),
        )
        if limit_mb:
            limit.handle = int(proc._handle)  # type: ignore[attr-defined]
            self.assertTrue(limit.apply(), limit.error)
        return proc, limit

    def test_limit_blocks_allocation(self):
        """A 320MB allocation under a 150MB job cap must fail; free it passes."""
        proc, limit = self._spawn(self.CODE_BIG, 150)
        proc.wait()
        limit.release()
        self.assertNotEqual(proc.returncode, 0)

        proc2, limit2 = self._spawn(self.CODE_OK, 150)
        proc2.wait()
        limit2.release()
        self.assertEqual(proc2.returncode, 0)

    def test_no_limit_allows_allocation(self):
        proc, _ = self._spawn(self.CODE_BIG, None)
        proc.wait()
        self.assertEqual(proc.returncode, 0)


@unittest.skipUnless(IS_WIN, "GPU probing is Windows-only")
class GpuTests(unittest.TestCase):
    def test_registry_adapter(self):
        adapters = sysinfo.gpu_adapters_registry()
        self.assertTrue(adapters)
        self.assertTrue(all(a["dedicated_mb"] > 0 for a in adapters))

    @unittest.skipUnless(shutil.which("nvidia-smi"),
                         "nvidia-smi not on PATH")
    def test_gpu_used_mb(self):
        used = sysinfo.gpu_used_mb()
        self.assertIsNotNone(used)
        self.assertGreater(used, 0)

    def test_no_gpu_functions_never_raise(self):
        # must return None/[] rather than raise on any host
        self.assertTrue(sysinfo.gpu_process_mb(999999) is None
                        or isinstance(sysinfo.gpu_process_mb(999999), float))


if __name__ == "__main__":
    unittest.main()