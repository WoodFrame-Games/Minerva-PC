"""Backup opencode.json and register the gigachat-native provider (V1 block)."""
import json
import shutil
import time
from pathlib import Path

CFG = Path(r"C:\Users\USER\.config\opencode\opencode.json")
STAMP = time.strftime("%Y%m%d-%H%M%S")

# two backups, per the guide
bak1 = CFG.with_suffix(f".json.bak-before-gigachat-native-{STAMP}")
shutil.copy2(CFG, bak1)
alt_dir = Path(r"C:\Work\iishko\opencode-backup-20261124")
alt_dir.mkdir(parents=True, exist_ok=True)
shutil.copy2(CFG, alt_dir / f"opencode.json.{STAMP}.bak")
print(f"backups: {bak1} | {alt_dir / (CFG.name + '.' + STAMP + '.bak')}")

data = json.loads(CFG.read_text(encoding="utf-8"))
if "provider" not in data:
    data["provider"] = {}

data["provider"]["gigachat-native"] = {
    "name": "GigaChat4 (MINERVA GPU)",
    "npm": "file:///C:/Work/gigachat-native-provider/index.js",
    "options": {"baseURL": "http://127.0.0.1:8082/v1"},
    "models": {
        "gigachat4": {
            "name": "GigaChat4-37B-A4B Q4_K_M (ngl=9, ctx 262144)",
            "limit": {"context": 262144, "output": 8192},
            "reasoning": True,
            "options": {"chat_template_kwargs": {"enable_thinking": False}},
        }
    },
}

CFG.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
print("provider registered: gigachat-native/gigachat4")
print("models in config:", sum(len(v.get("models", {}))
                               for v in data["provider"].values()))