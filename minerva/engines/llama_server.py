"""Persistent HTTP adapter around llama-server."""
from __future__ import annotations

from .. import probe as device, server_runner
from .base import EngineAdapter


class LlamaServerAdapter(EngineAdapter):
    name = "llama-server"
    capabilities = {
        "format": "gguf", "persistent": True, "streaming": True,
        "ttft": True, "http_api": True, "runtime_reconfig": False,
        "batch_config": True, "kv_config": True, "load_mode": True,
    }

    def __init__(self):
        self.binary = device.llama_bin("llama-server")
        self.server: server_runner.Server | None = None
        self._config_key = None

    @staticmethod
    def _key(config: dict) -> tuple:
        return (config.get("model"), config.get("ctx"), config.get("kv_dtype"),
                config.get("threads"), config.get("mmap"),
                config.get("flash_attn"), config.get("batch"),
                config.get("ubatch"), config.get("seed"))

    def start(self, config: dict) -> None:
        key = self._key(config)
        if self.server is not None and key == self._config_key:
            return
        self.stop()
        self.server = server_runner.Server(config, self.binary)
        self.server.start()
        self._config_key = key

    def generate(self, prompt: str, n_predict: int = 32,
                 stream: bool = True) -> dict:
        if self.server is None:
            raise RuntimeError("engine not started")
        r = self.server.chat(prompt, n_predict, stream=stream)
        m = self.server.metrics()
        predicted_n = r.get("predicted_n") or 0
        decode_ms = r.get("predicted_ms") or 0
        return {
            "content": r.get("content", ""), "ok": True,
            "ttft_s": r.get("ttft_s"), "prefill_ms": r.get("prompt_ms"),
            "decode_ms": decode_ms,
            "predicted_n": predicted_n, "prompt_n": r.get("prompt_n"),
            "tps": round(predicted_n / max(0.001, decode_ms / 1000), 2),
            "wall_s": r.get("wall_s"), "load_s": self.server.load_s,
            "rss_mb": m["rss_mb"], "hwm_mb": m["hwm_mb"],
            "vpeak_mb": m["vpeak_mb"],
        }

    def stop(self) -> None:
        if self.server:
            self.server.stop()
            self.server = None
        self._config_key = None

    def engine_overhead_mb(self, config: dict) -> float:
        # Persistent HTTP server keeps scheduler/HTTP threads and buffers.
        return 48.0 if config.get("threads", 4) >= 4 else 32.0
