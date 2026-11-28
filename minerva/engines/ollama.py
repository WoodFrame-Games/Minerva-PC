"""Optional Ollama adapter. Registers only when the binary is present.

The core never imports this module directly; `registry.py` discovers it.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from .. import config
from .base import EngineAdapter


class OllamaAdapter(EngineAdapter):
    name = "ollama"
    capabilities = {
        "format": "gguf", "persistent": True, "streaming": True,
        "ttft": True, "http_api": True, "runtime_reconfig": False,
        "batch_config": False, "kv_config": False, "load_mode": False,
    }

    def __init__(self, port: int = 11434):
        self.binary = shutil.which("ollama")
        self.port = port
        self.proc: subprocess.Popen | None = None
        self.model_tag: str | None = None
        self._ctx = 2048

    def detect(self) -> bool:
        return self.binary is not None

    def start(self, config: dict) -> None:
        if not self.detect():
            raise RuntimeError("ollama binary not found")
        if self.proc is None:
            self.proc = subprocess.Popen(
                [self.binary, "serve"], stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            for _ in range(100):
                try:
                    urllib.request.urlopen(
                        f"http://127.0.0.1:{self.port}/api/tags", timeout=1
                    ).close()
                    break
                except (urllib.error.URLError, OSError):
                    time.sleep(0.1)
            else:
                raise TimeoutError("ollama did not start")
        model = config["model"]
        self._ctx = int(config.get("ctx", 2048) or 2048)
        self.model_tag = "minerva-" + Path(model).stem
        modelfile = config.HOME / "Modelfile"
        modelfile.write_text(f"FROM {model}\n", encoding="utf-8")
        created = subprocess.run(
            [self.binary, "create", self.model_tag, "-f", str(modelfile)],
            capture_output=True, text=True, timeout=600,
        )
        if created.returncode != 0:
            raise RuntimeError(
                f"ollama create failed ({created.returncode}): "
                f"{(created.stderr or created.stdout).strip()[:300]}"
            )

    def generate(self, prompt: str, n_predict: int = 32,
                 stream: bool = True) -> dict:
        body = json.dumps({
            "model": self.model_tag, "prompt": prompt, "stream": False,
            "options": {"temperature": 0, "num_predict": n_predict,
                        "num_ctx": self._ctx or 2048},
        }).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/generate", data=body,
            headers={"Content-Type": "application/json"},
        )
        t0 = time.monotonic()
        obj = json.load(urllib.request.urlopen(req, timeout=600))
        wall = time.monotonic() - t0
        content = obj.get("response", "")
        eval_count = obj.get("eval_count", 0)
        eval_ms = obj.get("eval_duration", 0) / 1e6
        return {
            "content": content, "ok": True, "ttft_s": None,
            "prefill_ms": obj.get("prompt_eval_duration", 0) / 1e6,
            "decode_ms": round(eval_ms, 2), "predicted_n": eval_count,
            "prompt_n": obj.get("prompt_eval_count"),
            "tps": round(eval_count / max(0.001, eval_ms / 1000), 2),
            "wall_s": round(wall, 3), "load_s": 0.0,
            "rss_mb": None, "hwm_mb": None, "vpeak_mb": None,
        }

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    def engine_overhead_mb(self, config: dict) -> float:
        return 200.0
