"""Universal model compatibility layer (format / arch / quant / KV geometry)."""
from __future__ import annotations

from pathlib import Path

from . import engines, gguf


def describe(path: str | Path) -> dict:
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(path)
    with open(path, "rb") as fh:
        magic = fh.read(4)
    fmt = "gguf" if magic == b"GGUF" else "unknown"
    desc = {
        "path": str(path), "format": fmt, "size_mb": round(
            path.stat().st_size / 1024 / 1024, 1),
    }
    if fmt == "gguf":
        info = gguf.analyze(path)
        desc.update({
            "architecture": info["architecture"],
            "quant": info["quant"],
            "params_b": info["params_b"],
            "layers": info["layers"],
            "context_length": info["context_length"],
            "kv_heads": info["kv_heads"],
            "head_dim": info["head_dim"],
            "kv_bytes_per_token_f16": info["kv_per_token_bytes_f16"],
            "kv_bytes_per_token_q8_0": info["kv_per_token_bytes_q8_0"],
        })
    desc["compatible_engines"] = compatible_engines(desc)
    desc["warnings"] = []
    if not desc["compatible_engines"]:
        desc["warnings"].append("no detected engine supports this format")
    if fmt == "gguf" and not desc.get("layers"):
        desc["warnings"].append("missing block_count metadata")
    return desc


def compatible_engines(desc: dict) -> list[str]:
    caps = engines.capabilities()
    fmt = desc.get("format")
    return [name for name, c in caps.items() if c.get("format") == fmt]


def supports(desc: dict, engine: str) -> bool:
    return engine in compatible_engines(desc)
