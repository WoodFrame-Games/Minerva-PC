"""HTTP server runner: exact TTFT / prefill / decode timings.

llama-server reports prompt_ms and predicted_ms in its JSON. Streaming chat
responses also let us timestamp the first content token (TTFT). RSS, VmHWM
and VmPeak are sampled from /proc/<pid>/status for the whole server lifetime.
"""
from __future__ import annotations

import json
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

from . import planner, probe as device


def pick_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


class Server:
    def __init__(self, config: dict, bin_path: str | None = None):
        self.config = config
        self.bin = bin_path or device.llama_bin("llama-server")
        self.port = pick_port()
        self.proc: subprocess.Popen | None = None
        self.stop_event = threading.Event()
        self.watcher: threading.Thread | None = None
        self.stats = {
            "max_rss_kb": 0.0, "max_hwm_kb": 0.0, "max_vpeak_kb": 0.0,
            "max_vram_kb": 0.0,
        }
        self.load_s: float | None = None
        self._cmd: list[str] = []
        self._gpu_baseline: float | None = None

    def start(self, timeout: int = 300) -> None:
        from . import sysinfo
        self._cmd = [self.bin] + planner.to_server_flags(
            self.config, port=self.port
        )
        self._gpu_baseline = (sysinfo.gpu_used_mb()
                              if self.config.get("n_gpu_layers") else None)
        t0 = time.monotonic()
        self.proc = subprocess.Popen(
            self._cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        self.watcher = threading.Thread(target=self._monitor, daemon=True)
        self.watcher.start()
        deadline = t0 + timeout
        while time.monotonic() < deadline:
            try:
                urllib.request.urlopen(
                    f"http://127.0.0.1:{self.port}/health", timeout=1
                ).close()
                self.load_s = round(time.monotonic() - t0, 2)
                return
            except (urllib.error.URLError, OSError):
                if self.proc.poll() is not None:
                    raise RuntimeError(f"server exited: rc={self.proc.returncode}")
                time.sleep(0.1)
        raise TimeoutError("server did not become ready")

    def _monitor(self) -> None:
        from . import sysinfo
        n = 0
        while not self.stop_event.wait(0.02) and self.proc:
            mem = sysinfo.process_memory(self.proc.pid)
            if mem is not None:
                self.stats["max_rss_kb"] = max(self.stats["max_rss_kb"],
                                               mem["rss_kb"])
                self.stats["max_hwm_kb"] = max(self.stats["max_hwm_kb"],
                                               mem["hwm_kb"])
                self.stats["max_vpeak_kb"] = max(self.stats["max_vpeak_kb"],
                                                 mem["vpeak_kb"])
            if n % 50 == 0:
                used = sysinfo.gpu_used_mb()
                if used is not None:
                    self.stats["max_vram_kb"] = max(
                        self.stats["max_vram_kb"], used * 1024)
            n += 1

    def chat(self, prompt: str, n_predict: int = 16, *,
             stream: bool = True, timeout: int = 300) -> dict:
        """Send one chat request. Returns content, timings and TTFT."""
        body = json.dumps({
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": n_predict,
            "temperature": 0,
            "seed": self.config.get("seed", 42),
            "stream": stream,
        }).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        t0 = time.monotonic()
        result: dict = {
            "content": "", "ttft_s": None, "wall_s": None,
            "prompt_ms": None, "predicted_ms": None,
            "prompt_n": None, "predicted_n": None,
        }
        if stream:
            resp = urllib.request.urlopen(req, timeout=timeout)
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    obj = json.loads(payload)
                except ValueError:
                    continue
                delta = obj.get("choices", [{}])[0].get("delta", {})
                chunk = delta.get("content", "")
                if chunk:
                    result["content"] += chunk
                    if result["ttft_s"] is None:
                        result["ttft_s"] = round(time.monotonic() - t0, 4)
                timings = obj.get("timings")
                if timings:
                    result.update(_timings(timings))
        else:
            obj = json.load(urllib.request.urlopen(req, timeout=timeout))
            result["content"] = (
                obj.get("choices", [{}])[0].get("message", {}).get("content", "")
            )
            result.update(_timings(obj.get("timings", {})))
        result["wall_s"] = round(time.monotonic() - t0, 4)
        return result

    def stop(self) -> None:
        self.stop_event.set()
        if self.watcher:
            self.watcher.join(timeout=1)
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)

    def metrics(self) -> dict:
        baseline = self._gpu_baseline or 0.0
        vram = (round(max(0.0, self.stats["max_vram_kb"] / 1024 - baseline), 1)
                if self._gpu_baseline is not None else None)
        return {
            "rss_mb": round(self.stats["max_rss_kb"] / 1024, 1),
            "hwm_mb": round(self.stats["max_hwm_kb"] / 1024, 1),
            "vpeak_mb": round(self.stats["max_vpeak_kb"] / 1024, 1),
            "vram_mb": vram,
        }


def _timings(t: dict) -> dict:
    return {
        "prompt_ms": round(t.get("prompt_ms") or 0, 2),
        "predicted_ms": round(t.get("predicted_ms") or 0, 2),
        "prompt_n": t.get("prompt_n"),
        "predicted_n": t.get("predicted_n"),
    }


def run_batch(config: dict, prompts: list[str], *, n_predict: int = 16,
              repeats: int = 1, stream: bool = True, cold: bool = False,
              bin_path: str | None = None, label: str = "") -> list[dict]:
    """Run prompts with either one warm server or a fresh server per request."""
    rows: list[dict] = []
    if cold:
        for rep in range(repeats):
            for prompt in prompts:
                srv = Server(config, bin_path)
                try:
                    srv.start()
                    r = srv.chat(prompt, n_predict, stream=stream)
                    r.update(srv.metrics())
                    r.update({
                        "load_s": srv.load_s, "cold": True, "repeat": rep,
                        "prompt": prompt, "label": label,
                        "timestamp": datetime.now(timezone.utc).isoformat(
                            timespec="seconds"),
                    })
                    rows.append(r)
                finally:
                    srv.stop()
        return rows

    srv = Server(config, bin_path)
    try:
        srv.start()
        for rep in range(repeats):
            for prompt in prompts:
                r = srv.chat(prompt, n_predict, stream=stream)
                r.update({"load_s": srv.load_s if rep == 0 else 0.0,
                          "cold": False, "repeat": rep, "prompt": prompt,
                          "label": label,
                          "timestamp": datetime.now(timezone.utc).isoformat(
                              timespec="seconds")})
                rows.append(r)
        metrics = srv.metrics()
        for r in rows:
            r.update(metrics)
    finally:
        srv.stop()
    return rows
