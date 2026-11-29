"""Stage 4 experiments: baseline vs MINERVA, quantization, memory pressure."""
from __future__ import annotations

import statistics
from datetime import datetime, timezone

from . import gguf, planner, probe as device, quality, runner, store


def _ts() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _short(path: str) -> str:
    return path.rsplit("/", 1)[-1]


def _aggregate(rows: list[dict]) -> dict:
    ok = [r for r in rows if r.get("ok")]
    if not ok:
        return {"runs": 0, "ok": 0}
    tps = [r["gen_tps"] for r in ok if r.get("gen_tps") is not None]
    return {
        "runs": len(rows),
        "ok": len(ok),
        "rss_mb": round(statistics.median(r["peak_rss_mb"] for r in ok), 1),
        "gen_tps": round(statistics.median(tps), 2) if tps else None,
        "quality": quality.median_known(r["quality"] for r in ok),
        "quality_known": sum(1 for r in ok if r.get("quality") is not None),
        "quality_total": len(ok),
        "elapsed_s": round(statistics.median(r["elapsed_s"] for r in ok), 1),
    }


def _print_table(title: str, groups: dict[str, dict]) -> None:
    print(f"\n=== {title} ===")
    print(f"{'engine/variant':<22} {'RSS MB':>9} {'t/s':>7} {'quality':>8} {'ok':>6}")
    for name, agg in groups.items():
        if not agg.get("ok"):
            print(f"{name:<22} {'--':>9} {'--':>7} {'--':>8} {0:>6}")
            continue
        tps = agg["gen_tps"] if agg["gen_tps"] is not None else 0.0
        q = quality.label(agg["quality"], agg.get("quality_known"),
                          agg.get("quality_total"))
        print(f"{name:<22} {agg['rss_mb']:>9} {tps:>7} "
              f"{q:>8} {agg['ok']:>6}")


def compare_engines(model: str, *, ctx: int = 2048, kv: str = "auto",
                    threads: int | None = None, prompts: int = 4,
                    n_predict: int = 48, seed: int = 42,
                    bin_path: str | None = None) -> dict:
    """Stage 4a: same model, stock llama.cpp vs MINERVA."""
    bin_path = bin_path or device.llama_bin()
    info = gguf.analyze(model)
    mem = device.memory_snapshot()
    cpu = device.cpu_info()
    print(f"model: {_short(model)} ({info['quant']}, {info['params_b']}B, "
          f"ctx={info['context_length']})")
    print(f"RAM available: {mem['available_mb']} MB | "
          f"budget: {mem['ram_budget_mb']} MB | cores: {cpu['cores']}")

    base = planner.baseline_config(info, threads=threads or 4)
    mini = planner.make_plan(info, mem, cpu, ctx_request=ctx, kv_dtype=kv,
                             threads=threads)
    base["seed"] = seed
    mini["seed"] = seed
    for cfg in (base, mini):
        print(f"\n{cfg['engine']} plan: ctx={cfg['ctx']}, kv={cfg['kv_dtype']}, "
              f"threads={cfg['threads']}, fa={cfg['flash_attn']}, "
              f"est RSS={cfg['estimated_rss_mb']} MB")

    cases = quality.prompts()[:prompts]
    results = {"baseline": [], "MINERVA": []}
    for i, prompt in enumerate(cases, 1):
        for cfg in (base, mini):
            r = runner.run(cfg, prompt, bin_path=bin_path, n_predict=n_predict,
                           label=f"engines/{cfg['engine']}/p{i}")
            r["quality"] = quality.score_run(r)
            store.save_run(r, r["quality"])
            results["MINERVA" if cfg["engine"] == "MINERVA" else "baseline"].append(r)
            print(f"  {cfg['engine']:<9} p{i}: RSS={r['peak_rss_mb']} MB, "
                  f"gen={r['gen_tps']} t/s, quality={r['quality']}, "
                  f"rc={r['returncode']}")

    agg = {k: _aggregate(v) for k, v in results.items()}
    _print_table("Stock llama.cpp vs MINERVA", agg)
    b, m = agg.get("baseline", {}), agg.get("MINERVA", {})
    if b.get("ok") and m.get("ok"):
        print(f"\nRAM reduction: {b['rss_mb'] - m['rss_mb']:+.1f} MB "
              f"({(1 - m['rss_mb'] / b['rss_mb']) * 100:+.1f}%)")
        if b.get("gen_tps") and m.get("gen_tps"):
            print(f"Speed change:  {m['gen_tps'] - b['gen_tps']:+.2f} t/s "
                  f"({(m['gen_tps'] / b['gen_tps'] - 1) * 100:+.1f}%)")
        if m["quality"] is None or b["quality"] is None:
            print("Quality delta: n/a (unknown answers)")
        else:
            print(f"Quality delta: {m['quality'] - b['quality']:+.3f}")
    return agg


def compare_quants(models: list[str], *, ctx: int = 1024, prompts: int = 4,
                   n_predict: int = 48, bin_path: str | None = None) -> dict:
    """Stage 4b: quantization levels under the same MINERVA policy."""
    bin_path = bin_path or device.llama_bin()
    mem = device.memory_snapshot()
    cpu = device.cpu_info()
    cases = quality.prompts()[:prompts]
    groups: dict[str, dict] = {}
    for model in models:
        info = gguf.analyze(model)
        cfg = planner.make_plan(info, mem, cpu, ctx_request=ctx, kv_dtype="auto")
        rows = []
        for i, prompt in enumerate(cases, 1):
            r = runner.run(cfg, prompt, bin_path=bin_path, n_predict=n_predict,
                           label=f"quant/{info['quant']}/p{i}")
            r["quality"] = quality.score_run(r)
            store.save_run(r, r["quality"])
            rows.append(r)
            print(f"  {info['quant']:<8} p{i}: RSS={r['peak_rss_mb']} MB, "
                  f"gen={r['gen_tps']} t/s, q={r['quality']}")
        groups[info["quant"]] = _aggregate(rows)
    _print_table("Quantization comparison (MINERVA policy)", groups)
    return groups


def pressure_test(model: str, *, ctx: int = 2048, bin_path: str | None = None,
                  n_predict: int = 24, cap_mb: int | None = None) -> dict:
    """Stage 4c: stability under a hard RAM ceiling via RLIMIT_AS.

    No root and no cgroups: the limit is applied only to the child process.
    Swap is not treated as RAM.
    """
    bin_path = bin_path or device.llama_bin()
    info = gguf.analyze(model)
    mem = device.memory_snapshot()
    cpu = device.cpu_info()
    mini = planner.make_plan(info, mem, cpu, ctx_request=ctx, kv_dtype="auto")
    base = planner.baseline_config(info, threads=4)
    prompt = quality.prompts()[0]

    if cap_mb is None:
        # Calibrate the virtual-memory cap from real runs. RLIMIT_AS limits
        # address space, not RSS, so an RSS estimate would be meaningless.
        cal_mini = runner.run(mini, prompt, bin_path=bin_path, n_predict=8,
                              label="pressure/calibrate/MINERVA")
        cal_base = runner.run(base, prompt, bin_path=bin_path, n_predict=8,
                              label="pressure/calibrate/baseline")
        v_mini = cal_mini.get("peak_vsize_mb") or mini["estimated_rss_mb"]
        v_base = cal_base.get("peak_vsize_mb") or base["estimated_rss_mb"]
        limit = int(min(v_base - 100, v_mini + 200))
        print(f"calibrated VmPeak: MINERVA={v_mini} MB, baseline={v_base} MB")
    else:
        limit = cap_mb

    print(f"model={_short(model)} RLIMIT_AS cap={limit} MB")
    out = {}
    for cfg in (base, mini):
        r = runner.run(cfg, prompt, bin_path=bin_path, n_predict=n_predict,
                       rlimit_as_mb=limit,
                       label=f"pressure/{cfg['engine']}/cap{limit}")
        r["quality"] = quality.score_run(r)
        store.save_run(r, r["quality"])
        out[cfg["engine"]] = r
        print(f"  {cfg['engine']:<9}: ok={r['ok']} rc={r['returncode']} "
              f"RSS={r.get('peak_rss_mb')} MB answer={r.get('answer', '')[:60]!r}")
    return out


def auto_tune(model: str, *, bin_path: str | None = None,
              n_predict: int = 16, ctx: int = 1024) -> dict:
    """Stage 3 auto-tuner: small grid search over KV type / FA / threads.

    Picks the fastest config that stays inside the RAM budget and keeps
    the quality probe passing.
    """
    bin_path = bin_path or device.llama_bin()
    info = gguf.analyze(model)
    mem = device.memory_snapshot()
    cpu = device.cpu_info()
    prompt = quality.prompts()[0]
    candidates = []
    for kv_dtype in ("f16", "q8_0"):
        for fa in (False, True):
            for threads in sorted({2, max(2, cpu["cores"] - 2), cpu["cores"]}):
                candidates.append((kv_dtype, fa, threads))

    best = None
    for kv_dtype, fa, threads in candidates:
        try:
            cfg = planner.make_plan(info, mem, cpu, ctx_request=ctx,
                                    kv_dtype=kv_dtype, threads=threads,
                                    flash_attn=fa)
        except (MemoryError, ValueError):
            continue
        r = runner.run(cfg, prompt, bin_path=bin_path, n_predict=n_predict,
                       label=f"tune/{kv_dtype}/fa{int(fa)}/t{threads}")
        q = quality.score_run(r)
        store.save_run(r, q)
        ok = r["ok"] and q > 0
        print(f"  tune kv={kv_dtype:<4} fa={int(fa)} t={threads}: "
              f"ok={ok} gen={r['gen_tps']} t/s RSS={r['peak_rss_mb']} MB")
        score = (r["gen_tps"] or 0) if ok else -1
        if best is None or score > best[0]:
            best = (score, cfg, r)

    if best is None:
        raise RuntimeError("no viable configuration found")
    cfg = best[1]
    cfg["timestamp"] = _ts()
    store.save_plan(cfg)
    print(f"\nbest: kv={cfg['kv_dtype']} fa={cfg['flash_attn']} "
          f"t={cfg['threads']} ctx={cfg['ctx']} "
          f"({best[2]['gen_tps']} t/s, {best[2]['peak_rss_mb']} MB)")
    return cfg


def report(limit: int = 30) -> None:
    rows = store.latest_summary(limit)
    print(f"{'id':>4} {'label':<28} {'RSS MB':>8} {'t/s':>7} "
          f"{'quality':>8} {'ok':>4}")
    for r in rows:
        print(f"{r['id']:>4} {r['label'][:28]:<28} "
              f"{(r['peak_rss_mb'] or 0):>8} {(r['gen_tps'] or 0):>7} "
              f"{(r['quality'] if r['quality'] is not None else 0):>8} "
              f"{r['ok']:>4}")
