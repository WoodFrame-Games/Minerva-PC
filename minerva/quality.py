"""Tiny deterministic quality probe for comparing configs/quantization.

It is not a benchmark leaderboard - it only detects *substantial* quality
loss (the criterion in the MINERVA spec). Keywords are checked in the answer
case-insensitively; a case passes if any keyword is present.
"""
from __future__ import annotations

import re
import statistics

CASES: list[tuple[str, list[str]]] = [
    ("What is 2+2? Answer with just the number.", ["4"]),
    ("What is the capital of France? Answer with one word.", ["paris"]),
    ("Explain in one sentence why the sky is blue.",
     ["scatter", "atmosphere", "wavelength"]),
    ("What is H2O commonly called?", ["water"]),
    ("Как называется столица России? Ответь одним словом.", ["москв"]),
    ("Name the planet closest to the Sun.", ["mercury", "меркурий"]),
]


RU_ENDINGS = (
    "а", "о", "е", "и", "ы", "у", "й", "ь", "я", "ю",
    "ой", "ем", "ому", "ого", "ая", "ое", "ые", "ами", "ями",
)
EN_ENDINGS = ("s", "es", "ed", "ing", "tion", "sion", "ment", "ly")


def _has_token(text: str, keyword: str) -> bool:
    """Boundary-aware matching with a *whitelist* of real inflections.

    Numeric answers are compared by value ('4.5' and '-4' are not '4').
    Cyrillic stems accept only common endings, so 'вод' matches 'вода' but
    not 'водород'; English stems accept only -s/-ing/-ed/etc, so 'eight'
    does not match 'eighteen' but 'scatter' matches 'scattering'.
    """
    text = (text or "").lower().replace("ё", "е")
    token = keyword.strip().lower().replace("ё", "е")
    if not token:
        return False

    # Numeric: compare parsed values, not substrings.
    if re.fullmatch(r"-?\d+(?:\.\d+)?", token):
        want = float(token)
        found = re.findall(r"-?\d+(?:[.,]\d+)?", text)
        # A correct short answer contains exactly one number. "12+7 is 20,
        # not 19" and "4,5" contain several and must not be accepted.
        if len(found) != 1:
            return False
        parsed = _parse_number(found[0])
        return parsed is not None and abs(parsed - want) < 1e-9

    cyrillic = any("\u0400" <= c <= "\u04ff" for c in token)
    if cyrillic:
        endings = RU_ENDINGS
    elif len(token) < 4:
        endings = ()
    else:
        endings = EN_ENDINGS
    if endings:
        alternation = "|".join(re.escape(e) for e in sorted(
            endings, key=len, reverse=True))
        pattern = r"(?<!\w)" + re.escape(token) + r"(?:" + alternation + r")?(?!\w)"
    else:
        pattern = r"(?<!\w)" + re.escape(token) + r"(?!\w)"
    return bool(re.search(pattern, text))


def score_answer(answer: str) -> tuple[float, list[bool]]:
    """Deprecated aggregate probe; kept for old experiments only."""
    text = (answer or "").lower()
    hits = [any(_has_token(text, k) for k in keywords)
            for _, keywords in CASES]
    return (sum(hits) / len(hits) if hits else 0.0), hits


_ARITH = re.compile(
    r"(?:what is|what's|сколько будет)\s+(.+?)"
    r"(?:\?|\banswer\b|\bответ\b|$)", re.IGNORECASE
)
_WORD_OPS = (
    (re.compile(r"\btimes\b|\bумножить\b", re.I), "*"),
    (re.compile(r"\bplus\b|\bплюс\b", re.I), "+"),
    (re.compile(r"\bminus\b|\bминус\b", re.I), "-"),
    (re.compile(r"\bdivided by\b|\bразделить на\b", re.I), "/"),
    (re.compile(r"\bx\b", re.I), "*"),
)


def _parse_number(token: str) -> float | None:
    """Parse '4', '-4.5', '4,5', '0,001', '2,000' or '2 000'.

    A comma/space before groups of exactly three digits is a thousands
    separator unless the number starts with 0 ('0,001' is a decimal).
    """
    t = token.strip()
    if re.fullmatch(r"-?[1-9]\d{0,2}(?:([, ])\d{3})(?:\1\d{3})*", t):
        t = re.sub(r"[, ]", "", t)
    elif re.fullmatch(r"-?\d+(?:[.,]\d+)?", t):
        t = t.replace(",", ".")
    else:
        return None
    return float(t)
import ast as _ast


def _safe_expr(expr: str) -> float | None:
    """Evaluate a simple arithmetic expression without eval()."""
    expr = expr.strip()
    if not expr or any(c not in "0123456789+-*/(). " for c in expr):
        return None
    try:
        node = _ast.parse(expr, mode="eval").body
    except SyntaxError:
        return None

    def walk(n):
        if isinstance(n, _ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, _ast.UnaryOp) and isinstance(n.op, (_ast.UAdd, _ast.USub)):
            v = walk(n.operand)
            if v is None:
                return None
            return v if isinstance(n.op, _ast.UAdd) else -v
        if isinstance(n, _ast.BinOp) and isinstance(
                n.op, (_ast.Add, _ast.Sub, _ast.Mult, _ast.Div)):
            a, b = walk(n.left), walk(n.right)
            if a is None or b is None:
                return None
            return {_ast.Add: a + b, _ast.Sub: a - b,
                    _ast.Mult: a * b,
                    _ast.Div: (a / b if b else None)}[type(n.op)]
        return None

    return walk(node)


# Strict answer grammar for arithmetic prompts. Anything outside it is
# "unknown" (None): no attempt to interpret free-form sentences.
_INTRO = re.compile(
    r"^(?:the answer is|answer is|answer|it is|it's|"
    r"the result is|result is|result|ответ)\s*:?\s*"
)
_ANSWER_TO = re.compile(r"^the answer to (.+?) is\s+(.+)$")
_NUMBER = re.compile(
    r"-?(?:[1-9]\d{0,2}(?:,\d{3})+|[1-9]\d{0,2}(?: \d{3})+|\d+(?:[.,]\d+)?)"
)
_FRACTION = re.compile(r"(-?\d+)\s*/\s*(\d+)")


def _normalize_expr(expr: str) -> str:
    for pattern, symbol in _WORD_OPS:
        expr = pattern.sub(symbol, expr)
    expr = re.sub(r"(?<=\d)\s*[x×х]\s*(?=\d)", "*", expr)
    return expr


def _same_expr(left: str, expression: str) -> bool:
    return re.sub(r"\s+", "", _normalize_expr(left)) == expression


def _strict_value(answer: str, expression: str,
                  expected: float) -> float | None:
    """Return the stated number, or None if the answer is not that simple."""
    text = (answer or "").strip().lower()
    text = text.replace("\u2019", "'").replace("\u2212", "-")
    text = text.strip("*` \n").rstrip(".! ").strip("*` ")

    echoed = _ANSWER_TO.match(text)
    if echoed:
        if not _same_expr(echoed.group(1), expression):
            return None
        text = echoed.group(2)
    else:
        text = _INTRO.sub("", text)
        parts = re.split(r"\s*=\s*|\s+is\s+", text)
        if len(parts) == 2 and _same_expr(parts[0], expression):
            text = parts[1]
    text = text.strip("*` ")

    def parse_one(candidate: str):
        candidate = candidate.strip("*` \n").rstrip(".! ").strip("*` ")
        if _NUMBER.fullmatch(candidate):
            return _parse_number(candidate)
        fraction = _FRACTION.fullmatch(candidate)
        # A fraction counts only for non-integer results, so repeating
        # "8/4" is not accepted as the answer to 8/4.
        if fraction and not expected.is_integer() and int(fraction.group(2)):
            return int(fraction.group(1)) / int(fraction.group(2))
        return None

    parsed = parse_one(text)
    if parsed is not None:
        return parsed
    # "4\nThe sky is blue because..." is a normal model answer.
    if "\n" in text:
        for line in text.splitlines():
            parsed = parse_one(line)
            if parsed is not None:
                return parsed
    return None


def score_pair(prompt: str, answer: str) -> float | None:
    """Score ONE prompt against ITS OWN expected tokens.

    Returns None when the prompt is unknown - an unknown prompt must not be
    reported as a failed answer. Arithmetic prompts are evaluated generically.
    """
    text = (answer or "").lower()
    m = _ARITH.search(prompt or "")
    if m:
        normalized = _normalize_expr(m.group(1).strip())
        value = _safe_expr(normalized)
        if value is not None:
            expression = re.sub(r"\s+", "", normalized)
            stated = _strict_value(answer, expression, value)
            if stated is None:
                # No digits at all means the model produced nonsense - a real
                # failure, not merely an unparseable answer. Free-form text
                # containing numbers stays "unknown" to avoid false failures.
                return 0.0 if not re.search(r"\d", answer or "") else None
            return float(abs(stated - value) < 1e-6)
    for case_prompt, keywords in list(CASES) + dataset(300):
        if case_prompt == prompt:
            # Keyword probes are heuristic; at least reject explicit negation.
            if re.search(r"\b(?:not|never)\b|\bне\b", text):
                return 0.0
            return float(any(_has_token(text, k) for k in keywords))
    return None


def label(score: float | None, known: int | None = None,
          total: int | None = None) -> str:
    """Human-readable quality with the number of graded answers."""
    if score is None:
        return f"n/a (0/{total})" if total else "n/a"
    if known is None or total is None:
        return f"{score:g}"
    return f"{score:g} ({known}/{total})"


def median_known(scores) -> float | None:
    """Median of known scores; None when every score is unknown."""
    known = [x for x in scores if x is not None]
    return round(statistics.median(known), 3) if known else None


def score_run(run: dict) -> float | None:
    """Score one run; None means no known expected answer for its prompt."""
    return score_pair(run.get("prompt", ""), run.get("answer", ""))


def prompts() -> list[str]:
    return [case[0] for case in CASES]


COUNTRIES = [
    ("France", "Paris"), ("Germany", "Berlin"), ("Italy", "Rome"),
    ("Spain", "Madrid"), ("Japan", "Tokyo"), ("China", "Beijing"),
    ("India", "New Delhi"), ("Brazil", "Brasilia"), ("Canada", "Ottawa"),
    ("Australia", "Canberra"), ("Russia", "Moscow"), ("Egypt", "Cairo"),
    ("Nigeria", "Abuja"), ("Kenya", "Nairobi"), ("Mexico", "Mexico City"),
    ("Argentina", "Buenos Aires"), ("Chile", "Santiago"),
    ("Peru", "Lima"), ("Colombia", "Bogota"), ("Sweden", "Stockholm"),
    ("Norway", "Oslo"), ("Finland", "Helsinki"), ("Poland", "Warsaw"),
    ("Turkey", "Ankara"), ("Iran", "Tehran"), ("Iraq", "Baghdad"),
    ("Saudi Arabia", "Riyadh"), ("Thailand", "Bangkok"),
    ("Vietnam", "Hanoi"), ("Indonesia", "Jakarta"),
    ("Philippines", "Manila"), ("Malaysia", "Kuala Lumpur"),
    ("Singapore", "Singapore"), ("New Zealand", "Wellington"),
    ("South Africa", "Pretoria"), ("Ghana", "Accra"),
    ("Portugal", "Lisbon"), ("Greece", "Athens"),
    ("Netherlands", "Amsterdam"), ("Belgium", "Brussels"),
]

FACTS = [
    ("What gas do plants absorb from the air?", ["carbon dioxide", "co2"]),
    ("What is the chemical symbol for gold?", ["au", "gold"]),
    ("What is H2O commonly called?", ["water"]),
    ("How many planets are in the Solar System?", ["8", "eight"]),
    ("Which planet is closest to the Sun?", ["mercury"]),
    ("Which planet is known as the Red Planet?", ["mars"]),
    ("What is the largest mammal on Earth?", ["blue whale", "whale"]),
    ("What organ pumps blood through the body?", ["heart"]),
    ("What is the powerhouse of the cell?", ["mitochondria"]),
    ("What do bees produce?", ["honey"]),
    ("What is the freezing point of water in Celsius?", ["0", "zero"]),
    ("What is the boiling point of water in Celsius?", ["100"]),
    ("How many legs does a spider have?", ["8", "eight"]),
    ("How many legs does an insect have?", ["6", "six"]),
    ("What is the opposite of 'hot'?", ["cold"]),
    ("What color is the sky on a clear day?", ["blue"]),
    ("What is the Earth's natural satellite called?", ["moon"]),
    ("What star is at the center of our solar system?", ["sun"]),
    ("What is the largest ocean on Earth?", ["pacific"]),
    ("What language is spoken in Brazil?", ["portuguese"]),
    ("What is 10 divided by 2?", ["5"]),
    ("What is 3 times 3?", ["9"]),
    ("What is 7 minus 2?", ["5"]),
    ("What is 6 plus 4?", ["10"]),
    ("What comes after Monday?", ["tuesday"]),
    ("What is the first letter of the alphabet?", ["a"]),
    ("How many days are in a week?", ["7", "seven"]),
    ("How many hours are in a day?", ["24"]),
    ("How many minutes are in an hour?", ["60"]),
    ("What animal is known as man's best friend?", ["dog"]),
]

RUSSIAN = [
    ("Как называется столица России? Ответь одним словом.", ["москв"]),
    ("Сколько будет 2+2? Ответь числом.", ["4"]),
    ("Какой планете ближе всего к Солнцу?", ["меркурий"]),
    ("Как называется столица Франции?", ["париж"]),
    ("Что такое H2O?", ["вод"]),
    ("Какое животное считается лучшим другом человека?", ["собак"]),
    ("Сколько дней в неделе?", ["7", "семь"]),
    ("Какой цвет неба в ясный день?", ["голуб", "син"]),
    ("Что является спутником Земли?", ["лун"]),
    ("Какой орган качает кровь?", ["сердц"]),
    ("Сколько ног у паука?", ["8", "восемь"]),
    ("Что пчелы производят?", ["мед"]),
    ("Как называется наша планета?", ["земл"]),
    ("Сколько планет в Солнечной системе?", ["8", "восемь"]),
    ("Что растения поглощают из воздуха?", ["углекисл", "co2"]),
    ("Кто живёт в лесу?", ["медвед", "волк"]),
    ("Как называется столица Японии?", ["токио"]),
    ("Сколько будет 5+3?", ["8"]),
    ("Какой зверь живёт в Австралии и прыгает?", ["кенгуру"]),
    ("Что светит ночью?", ["лун", "звезд"]),
]

CONVERSIONS = [
    ("How many meters are in 2 kilometers?", ["2000", "2 000"]),
    ("How many centimeters are in 1 meter?", ["100"]),
    ("How many grams are in 1 kilogram?", ["1000"]),
    ("How many seconds are in 1 minute?", ["60"]),
    ("How many hours are in 2 days?", ["48"]),
    ("How many minutes are in 3 hours?", ["180"]),
    ("How many millimeters are in 1 meter?", ["1000"]),
    ("How many kilograms are in 5 tonnes?", ["5000"]),
    ("How many days are in 2 weeks?", ["14"]),
    ("How many weeks are in a year?", ["52"]),
    ("How many inches are in 1 foot?", ["12"]),
    ("How many feet are in 1 yard?", ["3"]),
    ("How many ounces are in 1 pound?", ["16"]),
    ("How many cups are in 1 pint?", ["2"]),
    ("How many pints are in 1 quart?", ["2"]),
    ("How many quarts are in 1 gallon?", ["4"]),
    ("How many liters are in 1 cubic meter?", ["1000"]),
    ("How many megabytes are in 1 gigabyte?", ["1024", "1000"]),
    ("How many milliseconds are in 1 second?", ["1000"]),
    ("How many microseconds are in 1 second?", ["1000000"]),
]


def dataset(n: int = 200) -> list[tuple[str, list[str]]]:
    """Deterministic prompt set for 100-300 quality tests."""
    cases: list[tuple[str, list[str]]] = []
    for a in range(1, 21):
        for b in range(1, 5):
            cases.append((f"What is {a}+{b}? Answer with just the number.",
                          [str(a + b)]))
    for country, capital in COUNTRIES:
        cases.append((f"What is the capital of {country}? Answer with one word.",
                      [capital.lower()]))
    cases.extend(FACTS)
    cases.extend(RUSSIAN)
    cases.extend(CONVERSIONS)
    if n <= len(cases):
        return cases[:n]
    return (cases * (n // len(cases) + 1))[:n]
