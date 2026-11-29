"""Full-system verification: unit tests + runtime sanity scenarios.

Exit code 0 means everything passed. Used before every publish.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minerva import dialogue, quality, query_analyzer  # noqa: E402

TRUE_TRANSLATIONS = [
    "Переведите это", "Как перевести это на английский?",
    "Помоги перевести текст", "Надо перевести письмо",
    "Можете перевести это?", "Перевести на английский: кот",
    "Перевод на иврит", "Перевод на хинди", "Перевод на латынь",
    "Переведи на английский: у меня нет денег",
    "Переведи это предложение про бабушку",
    "Переведи текст о средствах защиты",
    "Переведи слово переводчик на английский",
    "Дай перевод фразы", "Нужен перевод",
]
FALSE_TRANSLATIONS = [
    "Можешь перевести мне деньги?", "Переведи Пете 500 рублей",
    "Нужно перевести 500 рублей другу", "перевести стрелки часов",
    "Дай перевод денег", "Нужен перевод средств",
    "Перевод на другую работу", "Перевод на удалёнку",
    "перевод на карту",
]
FRACTION_OK = [
    "1/3", "1/3.", "The answer is 1/3", "It is 1/3.",
    "It's 1/3", "Ответ: 1/3",
]
NONSENSE = ["@@@@ the the the", "", "Paris Paris Paris"]
COMMON_FORMS = ["The answer is: 4", "The result is 4", "4\nBecause 2+2=4"]
FRACTION_BAD = [
    "-1/3", "It is not 1/3", "Definitely not 1/3.",
    "I cannot compute 1/3.", "What is 1/3", "1/3 = ?",
    "I don't know what 1/3 is.", "1/3 is 0.5",
]


def main() -> int:
    failures = []
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests"],
        cwd=ROOT, capture_output=True, text=True,
    )
    print(proc.stderr.strip().splitlines()[-3:])
    if proc.returncode != 0:
        failures.append("unit tests")

    for text in TRUE_TRANSLATIONS:
        if query_analyzer.analyze(text, save=False)["task_type"] != "translation":
            failures.append(f"should translate: {text}")
    for text in FALSE_TRANSLATIONS:
        if query_analyzer.analyze(text, save=False)["task_type"] == "translation":
            failures.append(f"false translation: {text}")

    prompt = "What is 1/3? Answer with just the number."
    for answer in FRACTION_OK:
        if quality.score_pair(prompt, answer) != 1.0:
            failures.append(f"fraction should pass: {answer}")
    for answer in FRACTION_BAD:
        if quality.score_pair(prompt, answer) == 1.0:
            failures.append(f"fraction must not pass: {answer}")

    arith = "What is 2+2? Answer with just the number."
    for answer in NONSENSE:
        if quality.score_pair(arith, answer) != 0.0:
            failures.append(f"nonsense not rejected: {answer!r}")
    for answer in COMMON_FORMS:
        if quality.score_pair(arith, answer) != 1.0:
            failures.append(f"common form not accepted: {answer!r}")
    if quality.score_pair("What is the capital of France? Answer with one word.",
                          "It is not Paris") != 0.0:
        failures.append("keyword negation not rejected")

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "ctx.json"
        dialogue.save(p, [], {"path": "keep-me", "title": "t"})
        raw = json.loads(p.read_text(encoding="utf-8"))
        if raw.get("path") != "keep-me" or raw.get("title") != "t":
            failures.append("context extra fields")

    if failures:
        for f in failures[:20]:
            print("FAIL:", f)
        return 1
    print("VERIFY_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
