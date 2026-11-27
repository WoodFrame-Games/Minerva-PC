"""Stage 7 (4.0): controlled cross-engine benchmark."""
from __future__ import annotations

import statistics
import time

from . import engines, model_catalog, quality, store
from .unified_controller import UnifiedController


def _med(xs: list[float]) -> float:
    return round(statistics.median(xs), 3) if xs else 0.0


def cross_benchmark(model: str, *, ctx: int = 1024, prompts: int = 4,
                    repeats: int = 3, engine_names: list[str] | None = None) -> dict:
    desc = model_catalog.describe(model)
    names = engine_names or desc["compatible_engines"]
    cases = quality.prompts()[:prompts]
    results = {}
    for engine in names:
        if engine not in desc["compatible_engines"]:
            print(f"[bench4] {engine} incompatible, skip")
            continue
        ctrl = UnifiedController(model, engine=engine, max_restarts=1)
        rows = []
        for rep in range(repeats):
            for prompt in cases:
                r = ctrl.generate(prompt, n_predict=16, stream=True)
                rows.append(r)
                if r.get("ok"):
                    m = r["metrics"]
                    store.save_run({
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "label": f"bench4/{engine}/r{rep}", "engine": engine,
                        "model": model, "quant": desc.get("quant"),
                        "config": ctrl.config, "prompt": prompt,
                        "answer": r.get("content", ""),
                        "peak_rss_mb": m.get("actual_mb"),
                        "gen_tps": m.get("tps"), "ok": True,
                    }, m.get("quality"))
        ok = [r for r in rows if r.get("ok")]
        summary = {
            "engine": engine, "ctx": ctx, "requests": len(rows),
            "ok": len(ok), "quality": _med([
                r["metrics"]["quality"] for r in ok
                if r["metrics"].get("quality") is not None]),
            "rss_mb": _med([r["metrics"]["actual_mb"] for r in ok
                            if r["metrics"].get("actual_mb")]),
            "hwm_mb": _med([r["metrics"]["vmhwm_mb"] for r in ok
                            if r["metrics"].get("vmhwm_mb")]),
            "vpeak_mb": _med([r["metrics"]["vmpeak_mb"] for r in ok
                              if r["metrics"].get("vmpeak_mb")]),
            "ttft_s": _med([r["metrics"]["ttft_s"] for r in ok
                            if r["metrics"].get("ttft_s") is not None]),
            "prefill_ms": _med([r["metrics"]["prefill_ms"] for r in ok
                                if r["metrics"].get("prefill_ms") is not None]),
            "decode_ms": _med([r["metrics"]["decode_ms"] for r in ok
                               if r["metrics"].get("decode_ms") is not None]),
            "load_s": _med([r["metrics"]["load_s"] for r in ok
                            if r["metrics"].get("load_s") is not None]),
            "tps": _med([r["metrics"]["tps"] for r in ok
                         if r["metrics"].get("tps") is not None]),
            "restarts": ctrl.restarts,
            "errors": len(rows) - len(ok),
        }
        results[engine] = summary
        store.save_validation("cross_engine", engine, model, ctrl.config, summary)
        ctrl.close()
        print(f"[bench4] {engine:<14} ok={len(ok)}/{len(rows)} "
              f"RSS={summary['rss_mb']} HWM={summary['hwm_mb']} "
              f"peak={summary['vpeak_mb']} tps={summary['tps']} "
              f"q={summary['quality']}")
    return results


def report() -> None:
    print(f"{'engine':<14} {'RSS':>9} {'HWM':>9} {'Peak':>9} "
          f"{'TTFT':>8} {'prefill':>9} {'decode':>9} {'load':>7} {'t/s':>7} {'q':>5}")
    for r in store.query(
            "SELECT label, metrics FROM validation "
            "WHERE section='cross_engine' ORDER BY id DESC LIMIT 20"):
        import json
        m = json.loads(r["metrics"])
        print(f"{r['label']:<14} {m.get('rss_mb', 0):>9} {m.get('hwm_mb', 0):>9} "
              f"{m.get('vpeak_mb', 0):>9} {m.get('ttft_s', 0):>8} "
              f"{m.get('prefill_ms', 0):>9} {m.get('decode_ms', 0):>9} "
              f"{m.get('load_s', 0):>7} {m.get('tps', 0):>7} {m.get('quality', 0):>5}")
    print(f"{'engines registry':<14}")
    for r in store.query(
            "SELECT name, version, detected FROM engines ORDER BY id DESC LIMIT 10"):
        print(f"  {r['name']:<14} detected={r['detected']} {r['version'][:50]}")
