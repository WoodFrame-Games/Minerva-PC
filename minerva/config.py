"""Central paths - override with environment variables, no hardcoded home."""
from __future__ import annotations

import os
from pathlib import Path

HOME = Path(os.getenv("MINERVA_HOME", str(Path.home() / "minerva"))).expanduser()
MODELS_DIR = Path(
    os.getenv("MINERVA_MODELS_DIR", str(Path.home() / "models"))
).expanduser()
BUILD_DIR = HOME / "llama.cpp" / "build"
DB_PATH = HOME / "minerva.db"


def llama_bin(name: str) -> str:
    """llama.cpp binary inside the optional local build."""
    return str(BUILD_DIR / "bin" / name)


# Backward-compatible alias; the old name was a typo (llama, not Claude).
claude_bin = llama_bin
