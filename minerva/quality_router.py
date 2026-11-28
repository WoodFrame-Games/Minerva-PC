"""Stage 7.0/4: quality-aware selection and bounded retry logic."""
from __future__ import annotations

from . import query_analyzer, router, task_matcher


class QualityRouter:
    def __init__(self, *, max_retries: int = 1):
        self.router = router.ModelRouter()
        self.max_retries = max_retries

    @staticmethod
    def threshold(analysis: dict) -> float:
        return float(analysis["requirements"]["min_quality"])

    @staticmethod
    def acceptable(score: float | None, score_kind: str,
                   analysis: dict) -> bool:
        if score is None or score_kind == "unknown":
            # No known expected answer: do not treat this as a failure.
            return True
        threshold = QualityRouter.threshold(analysis)
        # Heuristic keyword scores cannot fully prove quality; require a
        # slightly higher bar before trusting them.
        if score_kind == "heuristic":
            threshold = min(1.0, threshold + 0.15)
        return score >= threshold

    def escalation(self, prompt: str, *, engine: str,
                   analysis: dict | None = None,
                   exclude: list[str] | None = None,
                   attempt: int = 0) -> dict | None:
        if attempt >= self.max_retries:
            return None
        analysis = analysis or query_analyzer.analyze(prompt, save=False)
        candidates = self.router.candidates(analysis, engine=engine,
                                            exclude=exclude or [])
        viable = [c for c in candidates if c["memory"]["allowed"]]
        return (viable or candidates)[0] if candidates else None
