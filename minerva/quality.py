"""Tiny deterministic quality probe for comparing configs/quantization.

It is not a benchmark leaderboard - it only detects *substantial* quality
loss (the criterion in the MINERVA spec). Keywords are checked in the answer
case-insensitively; a case passes if any keyword is present.
"""
from __future__ import annotations

import re

CASES: list[tuple[str, list[str]]] = [
    ("What is 2+2? Answer with just the number.", ["4"]),
    ("What is the capital of France? Answer with one word.", ["paris"]),
    ("Explain in one sentence why the sky is blue.",
     ["scatter", "atmosphere", "wavelength"]),
    ("What is H2O commonly called?", ["water"]),
    ("Как называется столица России? Ответь одним словом.", ["москв"]),
    ("Name the planet closest to the Sun.", ["mercury", "меркурий"]),
]


def _has_token(text: str, keyword: str) -> bool:
    """Match numeric answers exactly, and word stems with inflections.

    '4' must not match '42'; 'москв' must match 'Москва'; 'вод' must match
    'вода'; 'scatter' must match 'scattering'. Short words (<4 chars) keep
    strict boundaries so 'cat' does not match 'catfish'.
    """
    text = (text or "").lower()
    token = keyword.strip().lower()
    if not token:
        return False
    if token.replace(".", "", 1).isdigit():
        pattern = r"(?<!\d)" + re.escape(token) + r"(?!\d)"
    elif len(token) < 4 and not any("\u0400" <= c <= "\u04ff" for c in token):
        pattern = r"(?<!\w)" + re.escape(token) + r"(?!\w)"
    else:
        pattern = r"(?<!\w)" + re.escape(token) + r"\w*"
    return bool(re.search(pattern, text))


def score_answer(answer: str) -> tuple[float, list[bool]]:
    """Deprecated aggregate probe; kept for old experiments only."""
    text = (answer or "").lower()
    hits = [any(_has_token(text, k) for k in keywords)
            for _, keywords in CASES]
    return (sum(hits) / len(hits) if hits else 0.0), hits


_ARITH = re.compile(
    r"what is\s+(-?\d+)\s*([+\-*/])\s*(-?\d+)", re.IGNORECASE
)


def score_pair(prompt: str, answer: str) -> float | None:
    """Score ONE prompt against ITS OWN expected tokens.

    Returns None when the prompt is unknown - an unknown prompt must not be
    reported as a failed answer. Arithmetic prompts are evaluated generically.
    """
    text = (answer or "").lower()
    for case_prompt, keywords in list(CASES) + dataset(300):
        if case_prompt == prompt:
            return float(any(_has_token(text, k) for k in keywords))
    m = _ARITH.search(prompt or "")
    if m:
        a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
        value = {"+": a + b, "-": a - b, "*": a * b,
                 "/": a / b if b else None}[op]
        if value is not None:
            token = str(int(value)) if float(value).is_integer() else str(value)
            return float(_has_token(text, token))
    return None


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
