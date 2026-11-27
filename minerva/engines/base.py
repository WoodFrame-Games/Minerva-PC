"""Engine abstraction layer: one API, engine-specific logic isolated here."""
from __future__ import annotations

import shutil
import subprocess
from abc import ABC, abstractmethod


class EngineAdapter(ABC):
    name = "base"
    capabilities: dict = {}

    def detect(self) -> bool:
        binary = getattr(self, "binary", None)
        if binary:
            return shutil.which(binary) is not None or self._path_exists(binary)
        return True

    @staticmethod
    def _path_exists(path: str) -> bool:
        import os
        return os.path.isfile(path) and os.access(path, os.X_OK)

    def version(self) -> str:
        binary = getattr(self, "binary", None)
        if not binary:
            return "unknown"
        try:
            out = subprocess.run(
                [binary, "--version"], capture_output=True, text=True, timeout=15
            )
            return (out.stdout or out.stderr).strip().splitlines()[0][:120]
        except Exception:
            return "unknown"

    @abstractmethod
    def start(self, config: dict) -> None:
        """Prepare the engine for requests (may be a no-op for stateless engines)."""

    @abstractmethod
    def generate(self, prompt: str, n_predict: int = 32,
                 stream: bool = True) -> dict:
        """Return unified metrics dict."""

    @abstractmethod
    def stop(self) -> None:
        """Release all engine resources."""

    def supports(self, model: dict) -> bool:
        return model.get("format") == "gguf"

    def engine_overhead_mb(self, config: dict) -> float:
        """Engine-specific fixed overhead used by the cross-engine predictor."""
        return 0.0

    def describe(self) -> dict:
        return {
            "name": self.name,
            "version": self.version(),
            "detected": self.detect(),
            "capabilities": dict(self.capabilities),
        }
