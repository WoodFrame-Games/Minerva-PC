"""Stage 7.0/1: deterministic pre-inference query analysis (no model calls)."""
from __future__ import annotations

import hashlib
import re


LANG = (r"(английск(?:ий|ого)|русск(?:ий|ого)|французск(?:ий|ого)|"
        r"немецк(?:ий|ого)|испанск(?:ий|ого)|итальянск(?:ий|ого)|"
        r"украинск(?:ий|ого)|китайск(?:ий|ого)|японск(?:ий|ого)|"
        r"корейск(?:ий|ого)|португальск(?:ий|ого)|польск(?:ий|ого)|"
        r"турецк(?:ий|ого))")

PATTERNS = [
    ("coding", [
        r"\b(code|python|function|bug|compile|sql|javascript|class |def |import |implement|regex|api)\b",
        r"(?<!\w)(код|скрипт|функци\w*|ошибк\w*|компил\w*|программ\w*)",
        r"\b(?:fix|error)\b.*\b(code|bug|function|script|program)\b",
        r"\w+\s*=\s*\w+\s*\(",
        r"\bprint\s*\(",
        r"\n\s{2,}",
    ]),
    ("translation", [
        r"\b(translate|translation|translat)\b",
        r"(?<!\w)переведи(?:те)?\b",
        r"(?<!\w)перевести\b",
        r"(?:как|помоги|надо|нужно|можешь|можете)\s+перевести",
        r"нужен перевод", r"дай перевод", r"сделай перевод",
        r"перевод на\s+(?!другую|удалёнку|карту)\w+",
        r"перевод с\s+\w+",
        r"перевод (фразы|текста|слова|предложения)",
    ]),
    ("summarization", [
        r"(?<!\w)(summary|summar|summarize|summarization|tl;dr|outline)",
        r"кратко", r"резюме", r"перескажи",
    ]),
    ("extraction", [
        r"\b(extract|list all|find the|how many|who is|what is the capital)\b",
        r"извлеки", r"найди", r"список",
    ]),
    ("reasoning", [
        r"\b(why|explain|compare|prove|solve|step by step)\b",
        r"почему",
        r"(?<!\w)объясни(?:те|ть)?\b",
        r"(?<!\w)сравни(?:те|ть)?\b",
        r"(?<!\w)реши(?:те|ть)?\b",
        r"(?<!\w)докажи(?:те|ть)?\b",
    ]),
]


def query_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()[:12]


def analyze(text: str, *, save: bool = True) -> dict:
    lower = (text or "").lower()
    task_type = "general_chat"
    for name, patterns in PATTERNS:
        if any(re.search(p, lower) for p in patterns):
            task_type = name
            break
    # Only reject when the *object* of the translation request is money or
    # a non-language action. Words inside the text to translate are fine.
    NON_LANGUAGE_OBJECT = (
        r"переведи(?:те)?(?:\s+(?:мне|пете|другу))?(?:\s+\d+)?\s+"
        r"(?:денег|деньги|рубл\w*|бабушк\w*)",
        r"перевести(?:\s+(?:мне|пете|другу))?(?:\s+\d+)?\s+"
        r"(?:денег|деньги|рубл\w*|бабушк\w*|часы|стрелки)",
        r"можешь\s+перевести\s+мне\s+(?:денег|деньги)",
        r"нужно\s+перевести\s+(?:\d+\s+)?рубл\w*(?:\s+другу)?",
        r"перевод\s+(?:денег|средств|доллар\w*|евро|зарплат\w*|"
        r"крипт\w*|на\s+карту|на\s+другую|на\s+удалёнку)",
        r"нужен\s+перевод\s+(?:денег|средств)",
        r"дай\s+перевод\s+(?:денег|средств)",
    )
    if (task_type == "translation"
            and any(re.search(p, lower) for p in NON_LANGUAGE_OBJECT)):
        task_type = "general_chat"
    words = len(re.findall(r"\w+", text or ""))
    context_tokens = max(1, int(len(text or "") / 4))
    numbers = len(re.findall(r"\d+", text or ""))
    multistep = len(re.findall(r"\band\b|\bthen\b|\n|\?|;", lower))
    complexity = round(min(1.0, 0.12 + words / 220 + numbers * 0.02
                           + multistep * 0.035), 3)
    requirements = {
        "min_quality": {
            "extraction": 0.75, "translation": 0.75, "summarization": 0.7,
            "reasoning": 0.85, "coding": 0.85, "general_chat": 0.6,
        }[task_type],
        "max_latency_s": 8.0 if complexity < 0.5 else 20.0,
        "prefer_low_ram": task_type in ("extraction", "summarization"),
        "needs_steps": task_type == "reasoning",
    }
    result = {
        "query_hash": query_hash(text),
        "task_type": task_type,
        "complexity": complexity,
        "word_count": words,
        "context_tokens": context_tokens,
        "requirements": requirements,
        "method": "deterministic_rules",
        "note": "heuristic analysis; no LLM is called for routing",
    }
    if save:
        from . import store
        store.save_query_metrics(result["query_hash"], result)
    return result
