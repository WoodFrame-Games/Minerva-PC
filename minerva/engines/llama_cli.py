"""Stateless one-shot adapter around llama-cli."""
from __future__ import annotations

from .. import probe as device, runner
from .base import EngineAdapter


class LlamaCliAdapter(EngineAdapter):
    name = "llama-cli"
    capabilities = {
        "format": "gguf", "persistent": False, "streaming": False,
        "ttft": False, "http_api": False, "runtime_reconfig": True,
        "batch_config": True, "kv_config": True, "load_mode": True,
    }

    def __init__(self):
        self.binary = device.llama_bin("llama-cli")
        self.last: dict = {}

    def start(self, config: dict) -> None:
        self.last = {"config": config}
        return  # stateless: each request is a fresh process

    def generate(self, prompt: str, n_predict: int = 32,
                 stream: bool = True) -> dict:
        cfg = self.last.get("config")
        if not cfg:
            raise RuntimeError("engine not started")
        r = runner.run(cfg, prompt, bin_path=self.binary, n_predict=n_predict)
        return {
            "content": r.get("answer", ""), "ok": bool(r.get("ok")),
            "ttft_s": None,
            # llama-cli does not expose true prefill/decode timings. Never
            # present word-count-derived values as measurements.
            "prefill_ms": None, "decode_ms": None,
            "timings_measured": False,
            "estimate_prompt_tps": r.get("prompt_tps"),
            "predicted_n": None, "prompt_n": None,
            "tps": r.get("gen_tps"), "wall_s": r.get("elapsed_s"),
            "load_s": r.get("elapsed_s"),
            "rss_mb": r.get("peak_rss_mb"), "hwm_mb": r.get("peak_hwm_mb"),
            "vpeak_mb": r.get("peak_vsize_mb"),
            "returncode": r.get("returncode"), "raw": r,
        }

    def stop(self) -> None:
        self.last = {}

    def engine_overhead_mb(self, config: dict) -> float:
        return 0.0  # no resident HTTP/server process
