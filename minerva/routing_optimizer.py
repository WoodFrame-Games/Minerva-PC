"""Stage 7.0/7: offline routing policy evaluation before activation."""
from __future__ import annotations

from . import store, task_matcher


class RoutingOptimizer:
    def build_policy(self) -> dict:
        ratings = task_matcher.profiles()
        policy = {}
        for task_type, models in ratings.items():
            ranked = sorted(
                models.items(),
                key=lambda kv: (kv[1]["effective_score"] or 0.0)
                - min(0.1, (kv[1]["rss_mb"] or 0) / 20000.0),
                reverse=True,
            )
            policy[task_type] = ranked[0][0] if ranked else None
        return policy

    def offline_evaluate(self, policy: dict) -> dict:
        rows = store.query("SELECT * FROM task_results")
        current_scores, new_scores = [], []
        for r in rows:
            if r["score"] is None:
                continue
            task_type, model = r["task_type"], r["model"]
            ratings = task_matcher.profiles(task_type).get(task_type, {})
            target = policy.get(task_type)
            if target and target in ratings:
                new_scores.append(ratings[target]["effective_score"] or 0.0)
            else:
                new_scores.append(r["score"])
            current_scores.append(r["score"])
        current = sum(current_scores) / len(current_scores) if current_scores else 0.0
        new = sum(new_scores) / len(new_scores) if new_scores else 0.0
        return {
            "samples": len(current_scores),
            "current_policy_score": round(current, 4),
            "candidate_policy_score": round(new, 4),
            "delta": round(new - current, 4),
            "quality_regression": new + 1e-6 < current,
        }

    def apply(self, name: str = "optimized") -> dict:
        policy = self.build_policy()
        evaluation = self.offline_evaluate(policy)
        active = not evaluation["quality_regression"] and evaluation["samples"] > 0
        store.save_routing_profile(name, policy, evaluation, active)
        return {"policy": policy, "offline": evaluation, "active": active}
