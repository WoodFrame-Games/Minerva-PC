"""Align the opencode model entries with the served context (32768)."""
import json
import shutil
import time
from pathlib import Path

CFG = Path(r"C:\Users\USER\.config\opencode\opencode.json")
STAMP = time.strftime("%Y%m%d-%H%M%S")
shutil.copy2(CFG, CFG.with_suffix(f".json.bak-before-ctx-{STAMP}"))

data = json.loads(CFG.read_text(encoding="utf-8"))
for name in ("gigachat-native", "llama-native"):
    entry = data.get("provider", {}).get(name)
    if not entry:
        continue
    for mid, model in entry.get("models", {}).items():
        model["limit"] = {"context": 32768, "output": 8192}
        if "262144" in model.get("name", ""):
            model["name"] = model["name"].replace(
                "ctx 262144", "ctx 32768")

CFG.write_text(json.dumps(data, indent=2, ensure_ascii=False),
               encoding="utf-8")
print("model limits aligned to 32768")
print(f"backup: {CFG.with_suffix(f'.json.bak-before-ctx-{STAMP}')}")