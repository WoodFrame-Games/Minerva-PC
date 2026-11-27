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
            "prefill_ms": (1000 * (len(prompt.split()) / max(
                0.001, r["prompt_tps"])) if r.get("prompt_tps") else None),
            "decode_ms": (1000 * (n_predict / max(
                0.001, r["gen_tps"])) if r.get("gen_tps") else None),
            "predicted_n": n_predict, "prompt_n": len(prompt.split()),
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
