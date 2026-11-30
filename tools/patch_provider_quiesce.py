"""Quiesce the GigaChat providers for the benchmark, restore after.

The GUI v2 service keeps respawning the 22GB server, which starves the
box. Move the entries aside (backup first); restore with
patch_provider_restore.py.
"""
import json
import shutil
import sys
import time
from pathlib import Path

CFG = Path(r"C:\Users\USER\.config\opencode\opencode.json")
MODE = sys.argv[1] if len(sys.argv) > 1 else "quiesce"
STAMP = time.strftime("%Y%m%d-%H%M%S")

if MODE == "quiesce":
    shutil.copy2(CFG, Path(r"C:\Work\Minerva") /
                f"opencode.quiesced-{STAMP}.json")
    removed = {}
    data = json.loads(CFG.read_text(encoding="utf-8"))
    for name in ("gigachat-native", "llama-native"):
        entry = data.get("provider", {}).pop(name, None)
        if entry:
            removed[name] = entry
    CFG.write_text(json.dumps(data, indent=2, ensure_ascii=False),
                  encoding="utf-8")
    print(f"quiesced: {list(removed)} -> C:/Work/Minerva/opencode.quiesced-{STAMP}.json")
else:
    quiesced = sorted(Path(r"C:\Work\Minerva").glob("opencode.quiesced-*.json"))
    if not quiesced:
        raise SystemExit("no quiesced backup found")
    src = quiesced[-1]
    data = json.loads(CFG.read_text(encoding="utf-8"))
    saved = json.loads(src.read_text(encoding="utf-8"))
    prov = data.setdefault("provider", {})
    for name in ("gigachat-native", "llama-native"):
        if name in saved.get("provider", {}):
            prov[name] = saved["provider"][name]
    CFG.write_text(json.dumps(data, indent=2, ensure_ascii=False),
                  encoding="utf-8")
    print(f"restored {list(prov)} from {src.name}")