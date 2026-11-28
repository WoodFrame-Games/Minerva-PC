"""Stage 4: save and restore dialogue context without engine internals."""
from __future__ import annotations

import json
from pathlib import Path


def save(path: str | Path, messages: list[dict],
         extra: dict | None = None) -> Path:
    """Write messages while preserving other top-level fields.

    `extra` is a dict argument (not **kwargs) so a field named `path` cannot
    collide with the file path parameter.
    """
    p = Path(path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(extra or {})
    payload["messages"] = messages
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                 encoding="utf-8")
    return p


def load(path: str | Path) -> list[dict]:
    data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    return data.get("messages", [])


def build_prompt(messages: list[dict], new_prompt: str = "") -> str:
    parts = []
    for m in messages:
        role = "User" if m.get("role") == "user" else "Assistant"
        parts.append(f"{role}: {m.get('content', '')}")
    if new_prompt:
        parts.append(f"User: {new_prompt}")
        parts.append("Assistant:")
    return "\n".join(parts)
