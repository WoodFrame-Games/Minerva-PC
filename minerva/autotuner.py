"""Stage 5.0/6: controlled runtime autotuning (threads / batch / ubatch).

Only configurations that pass the memory guard and quality probe are kept.
Best results are stored per device+model+engine in runtime_profiles.
"""
from __future__ import annotations

import statistics

from . import budget, cpu_manager, gguf, hardware, quality, store
from .unified_controller import UnifiedController


class RuntimeAutotuner:
    def __init__(self, model: str, engine: str = "llama-server"):
        self.model = model
        self.engine = engine
        self.info = gguf.analyze(model)
        self.hw = hardware.detect(save=False)
        self.cpu = cpu_manager.CpuManager(self.hw)
        self.profile_key = f"{self.hw['device']}|{model}|{engine}"

    def candidates(self) -> list[dict]:
        cap = self.cpu.recommend_threads(self.engine)["cap"]
        thread_options = [t for t in (2, 4, 6, 8) if t <= cap] or [2]
        batch_options = (128, 256, 512)
        ubatch_options = (32, 64, 128)
        out = []
        for threads in thread_options:
            for batch in batch_options:
                ubatch = min(max(32, batch // 4), ubatch_options[-1])
                if ubatch > batch:
                    continue
                out.append({
                    "threads": threads, "threads_batch": threads,
                    "batch": batch, "ubatch": ubatch,
                })
        return out

    def search(self, *, n_predict: int = 12, repeats: int = 2,
               ctx: int = 1024, prompts: int = 2,
               max_trials: int = 12) -> dict:
        bm = budget.BudgetManager(self.info, engine=self.engine)
        cases = quality.prompts()[:prompts]
        results = []
        for cand in self.candidates()[:max_trials]:
            cfg = {
                "model": self.model, "ctx": ctx, "kv_dtype": "f16",
                "flash_attn": True, "mmap": False,
                "batch": cand["batch"], "ubatch": cand["ubatch"],
                "threads": cand["threads"],
                "threads_batch": cand["threads_batch"], "seed": 42,
            }
            assessment = bm.assess(cfg)
            if assessment["level"] == "danger":
                results.append({**cand, "ok": False,
                                "reason": "blocked by memory guard"})
                continue
            ctrl = UnifiedController(
                self.model, engine=self.engine, max_restarts=1,
                adapt_enabled=False, lock_config=True
            )
            ctrl.config = cfg
            rows = []
            try:
                for prompt in cases:
                    for _ in range(repeats):
                        r = ctrl.generate(prompt, n_predict=n_predict)
                        if r.get("ok"):
                            rows.append(r["metrics"])
            finally:
                ctrl.close()
            if not rows:
                results.append({**cand, "ok": False,
                                "reason": "no successful generation"})
                continue
            tps = statistics.median(
                [r["tps"] for r in rows if r.get("tps")])
            rss = statistics.median(
                [r["actual_mb"] or r["peak_rss_mb"] for r in rows
                 if r.get("actual_mb") or r.get("peak_rss_mb")])
            known = [r["quality"] for r in rows
                     if r.get("quality") is not None]
            q = statistics.median(known) if known else None
            result = {
                **cand, "full_config": cfg,
                # Unknown quality must not reject a config.
                "ok": q is None or q >= 0.6, "tps": round(tps, 2),
                "rss_mb": round(rss, 1), "quality": q,
                "predicted_mb": assessment["prediction"]["conservative_mb"],
                "ctx": ctx,
            }
            results.append(result)
            print(f"[autotune] t={cand['threads']} b={cand['batch']} "
                  f"ub={cand['ubatch']}: ok={result['ok']} "
                  f"tps={result['tps']} rss={result['rss_mb']} q={q}")
        viable = [r for r in results if r.get("ok")]
        if not viable:
            return {"best": None, "results": results, "samples": len(results)}
        # Prefer speed, but drop configs within 10% of best speed that use
        # materially more RAM.
        top = max(r["tps"] for r in viable)
        near = [r for r in viable if r["tps"] >= 0.9 * top]
        best = min(near, key=lambda r: r["rss_mb"])
        saved_cfg = dict(best.get("full_config") or cfg)
        saved_cfg.update({
            "threads": best["threads"], "threads_batch": best["threads"],
            "batch": best["batch"], "ubatch": best["ubatch"],
            "model": self.model, "ctx": ctx,
        })
        self.cpu.save_profile(self.model, self.engine, saved_cfg, {
            "tps": best["tps"], "rss_mb": best["rss_mb"],
            "quality": best["quality"], "ctx": ctx,
            "device": self.hw["device"], "trials": len(results),
        })
        store.save_validation("autotune", self.engine, self.model,
                              best, {"best": best, "results": results})
        return {"best": best, "results": results, "samples": len(results)}

    @staticmethod
    def best(model: str, engine: str) -> dict | None:
        rows = store.query(
            "SELECT config, metrics FROM runtime_profiles "
            "WHERE model=? AND engine=? ORDER BY id DESC LIMIT 1",
            (model, engine),
        )
        if not rows:
            return None
        import json
        return {"config": json.loads(rows[0]["config"]),
                "metrics": json.loads(rows[0]["metrics"])}
