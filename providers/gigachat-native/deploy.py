"""Deploy the tracked provider sources to the live directory.

The provider module OpenCode loads lives outside this repo
(C:/Work/gigachat-native-provider) so it can be addressed by a file://
npm spec. The source of truth is providers/gigachat-native/ inside the
repo; this copies it over and keeps node_modules and the logs in place.

  python providers/gigachat-native/deploy.py [--check]
"""
from __future__ import annotations

import argparse
import filecmp
import shutil
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
LIVE = Path(r"C:\Work\gigachat-native-provider")
FILES = ["index.js", "minerva_serve.py", "package.json"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="only report what differs")
    a = ap.parse_args()
    LIVE.mkdir(parents=True, exist_ok=True)
    changed = []
    for name in FILES:
        src = SRC / name
        dst = LIVE / name
        if not src.is_file():
            print(f"missing source: {src}")
            continue
        same = dst.is_file() and filecmp.cmp(src, dst, shallow=False)
        if same:
            print(f"same:  {name}")
            continue
        changed.append(name)
        if a.check:
            print(f"DIFF:  {name}")
            continue
        shutil.copy2(src, dst)
        print(f"deployed: {name}")
    if not changed:
        print("live copy is in sync")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
