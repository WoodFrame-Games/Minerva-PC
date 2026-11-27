"""Automatic engine discovery and capability registry."""
from __future__ import annotations

import importlib

from .. import store
from .base import EngineAdapter

ADAPTERS = [
    "minerva.engines.llama_server.LlamaServerAdapter",
    "minerva.engines.llama_cli.LlamaCliAdapter",
    "minerva.engines.ollama.OllamaAdapter",
]


def _load(path: str):
    module, cls = path.rsplit(".", 1)
    return getattr(importlib.import_module(module), cls)


def discover(save: bool = True) -> dict[str, EngineAdapter]:
    found: dict[str, EngineAdapter] = {}
    for path in ADAPTERS:
        try:
            adapter: EngineAdapter = _load(path)()
            if adapter.detect():
                found[adapter.name] = adapter
                if save:
                    store.save_engine(adapter.name, adapter.version(), True,
                                      adapter.capabilities)
        except Exception as exc:
            print(f"[engines] skip {path}: {exc}")
    return found


def get(name: str, save: bool = False) -> EngineAdapter:
    found = discover(save=save)
    if name not in found:
        raise KeyError(f"engine '{name}' not available; found {list(found)}")
    return found[name]


def capabilities(name: str | None = None) -> dict:
    found = discover(save=False)
    if name:
        return found[name].capabilities
    return {n: a.capabilities for n, a in found.items()}
