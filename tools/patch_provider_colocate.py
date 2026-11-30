"""Point llama-native at the gigachat-native module: one GigaChat server.

Two 22GB GigaChat servers (CPU llama-native on 8081 + MINERVA on 8082)
cannot co-reside on a 32GB box - the GUI v2 service keeps respawning the
CPU one and both thrash. One entry, one server.
"""
import json
import shutil
import time
from pathlib import Path

CFG = Path(r"C:\Users\USER\.config\opencode\opencode.json")
STAMP = time.strftime("%Y%m%d-%H%M%S")
shutil.copy2(CFG, CFG.with_suffix(f".json.bak-before-colocate-{STAMP}"))

data = json.loads(CFG.read_text(encoding="utf-8"))
llama = data.get("provider", {}).get("llama-native")
if llama is None:
    raise SystemExit("llama-native provider not found")
llama["npm"] = "file:///C:/Work/gigachat-native-provider/index.js"
llama["options"] = {"baseURL": "http://127.0.0.1:8082/v1"}
llama["models"] = {
    "gigachat4": {
        "name": "GigaChat4-37B-A4B Q4_K_M (MINERVA GPU)",
        "limit": {"context": 262144, "output": 8192},
        "reasoning": True,
        "options": {"chat_template_kwargs": {"enable_thinking": False}},
    }
}
CFG.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
print("llama-native now points at the gigachat-native module (port 8082)")
print(f"backup: {CFG.with_suffix(f'.json.bak-before-colocate-{STAMP}')}")