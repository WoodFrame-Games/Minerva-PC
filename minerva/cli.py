"""MINERVA command line interface."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import (__version__, config, ctx_plan, experiments, gguf, pc_autotune,
               planner, probe as device, runner, store, sysinfo)

DEFAULT_MODEL = str(config.MODELS_DIR / "qwen2.5-1.5b-instruct-Q4_K_M.gguf")


def _dump(data: dict) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def _refuse(exc: Exception) -> None:
    reason = str(exc)
    if "weights" in reason or "buffers" in reason:
        advice = ("Модель/буферы не помещаются — контекст не поможет.\n"
                  "  Возьмите квант поменьше: Q2_K или Q4_K_M вместо Q8_0;\n"
                  "  либо закройте другие приложения.")
    else:
        advice = ("Не поместится в доступную RAM.\n"
                  "  Попробуйте --ctx 1024 (или 128) и квант Q4_K_M/Q2_K.")
    print(f"{advice}\n  Причина: {reason}", file=sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="minerva",
        description="MINERVA: low-RAM LLM runtime helper for Android/Termux",
    )
    p.add_argument("--version", action="version", version=f"MINERVA {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("probe", help="profile device (RAM, CPU, tools, disk)")

    a = sub.add_parser("analyze", help="read GGUF metadata + KV cost")
    a.add_argument("model", nargs="?", default=DEFAULT_MODEL)

    pl = sub.add_parser("plan", help="build an adaptive memory plan")
    pl.add_argument("model", nargs="?", default=DEFAULT_MODEL)
    pl.add_argument("--ctx", type=int, default=None)
    pl.add_argument("--kv", choices=planner.KV_CHOICES, default="auto")
    pl.add_argument("--threads", type=int, default=None)
    pl.add_argument("--safety", type=float, default=planner.DEFAULT_SAFETY)
    pl.add_argument("--reserve", type=int, default=planner.DEFAULT_RESERVE_MB)
    pl.add_argument("--no-fa", action="store_true")
    pl.add_argument("--save", action="store_true")

    r = sub.add_parser("run", help="generate once with an auto plan")
    r.add_argument("model", nargs="?", default=DEFAULT_MODEL)
    r.add_argument("-p", "--prompt",
                   default="What is 2+2? Answer with just the number.")
    r.add_argument("--ctx", type=int, default=2048)
    r.add_argument("--kv", choices=planner.KV_CHOICES, default="auto")
    r.add_argument("--threads", type=int, default=None)
    r.add_argument("--n", type=int, default=96)
    r.add_argument("--no-fa", action="store_true")
    r.add_argument("--bin", default=None)

    b = sub.add_parser("bench", help="Stage 4 experiments")
    b.add_argument("mode", choices=["engines", "quants", "tune", "pressure"])
    b.add_argument("models", nargs="*")
    b.add_argument("--ctx", type=int, default=2048)
    b.add_argument("--kv", choices=planner.KV_CHOICES, default="auto")
    b.add_argument("--threads", type=int, default=None)
    b.add_argument("--prompts", type=int, default=4)
    b.add_argument("--n", type=int, default=48)
    b.add_argument("--bin", default=None)
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--cap", type=int, default=None,
                   help="RLIMIT_AS cap in MB for pressure test")

    rp = sub.add_parser("report", help="show stored run results")
    rp.add_argument("--limit", type=int, default=30)

    sv = sub.add_parser("serve", help="start llama-server with selected flags")
    sv.add_argument("model", nargs="?", default=DEFAULT_MODEL)
    sv.add_argument("--ctx", type=int, default=2048)
    sv.add_argument("--port", type=int, default=8080)
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--kv", choices=planner.KV_CHOICES, default="auto")
    sv.add_argument("--threads", type=int, default=None)

    sub.add_parser("doctor", help="check local setup and explain fixes")

    ctx = sub.add_parser("context", help="save/restore dialogue context")
    ctx.add_argument("action", choices=["save", "load", "prompt"])
    ctx.add_argument("file", nargs="?", default=str(config.HOME / "dialogue.json"))
    ctx.add_argument("-p", "--prompt", default="")
    ctx.add_argument("--role", choices=["user", "assistant"], default="user")

    sub.add_parser("share", help="create a sanitized measurements report")

    cf = sub.add_parser("ctxfit",
                         help="fit a long-context plan (ctx, KV codec, "
                              "placement) to the measured VRAM/RAM budget")
    cf.add_argument("model", nargs="?", default=DEFAULT_MODEL)
    cf.add_argument("--vram-budget-mb", type=float, default=None,
                    help="VRAM the KV cache may use; default = free VRAM "
                         "minus the model's own buffers")
    cf.add_argument("--ctx", type=int, default=None,
                    help="wanted context; default = the model's own ceiling")
    cf.add_argument("--prefer", choices=["context", "quality"],
                    default="context")
    cf.add_argument("--bin", default=None,
                    help="llama-cli path, for the geometry probe")
    cf.add_argument("--host-kv", action="store_true",
                    help="put the cache in host RAM instead of VRAM")

    pc = sub.add_parser("pc", help="PC auto-tuning under a hard memory bound")
    pc.add_argument("mode", choices=["tune", "scan", "run"])
    pc.add_argument("model", nargs="?", default=DEFAULT_MODEL)
    pc.add_argument("-p", "--prompt",
                    default="What is 2+2? Answer with just the number.")
    pc.add_argument("--budget-mb", type=int, default=None,
                    help="hard cap (job object); default = probe-derived")
    pc.add_argument("--threads", type=int, default=None)
    pc.add_argument("--ctx", type=int, default=2048,
                    help="top-of-ladder context")
    pc.add_argument("--n", type=int, default=48)
    pc.add_argument("--bin", default=None)
    pc.add_argument("--prefer", choices=["budget", "speed"],
                    default="budget",
                    help="'speed' tries every budget-shaped rung and "
                         "keeps the fastest that fits")
    pc.add_argument("--target", choices=["rss", "commit", "vram"],
                    default="rss",
                    help="budget metric: resident RAM, commit charge or VRAM")
    pc.add_argument("--vram-budget-mb", type=float, default=None,
                    help="explicit VRAM budget for --target vram")
    pc.add_argument("--ws-cap", type=int, default=None,
                    help="hard resident-set ceiling (live trim); rungs "
                         "over it are rejected")
    pc.add_argument("--speed-slack", type=float, default=0.05,
                    help="--prefer speed: stop once a rung is this far "
                         "behind the best accepted speed")
    pc.add_argument("--ctx-ladder", action="store_true",
                    help="grow the context: try 32k...1M rungs, biggest "
                         "first, each co-solved with the expert split")
    pc.add_argument("--ctx-max", type=int, default=None,
                    help="cap for --ctx-ladder")
    pc.add_argument("--ctx-prefer", choices=["context", "quality"],
                    default="context",
                    help="--ctx-ladder: biggest context, or finest codec")
    pc.add_argument("--allow-oversubscribe", action="store_true",
                    help="run rungs even when they do not fit the free RAM "
                         "(deliberate stress test; the host guard is skipped)")

    v = sub.add_parser("validate", help="MINERVA 2.0 validation suite")
    v.add_argument("mode", choices=["samectx", "models", "quality",
                                    "timings", "soak", "predict",
                                    "safe-ctx", "select", "report"])
    v.add_argument("--model", default=DEFAULT_MODEL)
    v.add_argument("--models", nargs="*")
    v.add_argument("--ctx", type=int, default=1024)
    v.add_argument("--repeats", type=int, default=5)
    v.add_argument("--prompts", type=int, default=4)
    v.add_argument("--n", type=int, default=200)
    v.add_argument("--duration", type=int, default=120)
    v.add_argument("--limit", type=int, default=50)
    v3 = sub.add_parser("v3", help="experimental (MINERVA_EXPERIMENTAL=1)")
    v3.add_argument("mode", choices=["monitor", "budget", "preflight",
                                     "run", "predict-eval", "unfamiliar",
                                     "stress", "compare", "report"])
    v3.add_argument("--model", default=DEFAULT_MODEL)
    v3.add_argument("--models", nargs="*")
    v3.add_argument("-p", "--prompt", default="What is 2+2? Answer briefly.")
    v3.add_argument("--n", type=int, default=20)
    v3.add_argument("--ctx", type=int, default=2048)
    v3.add_argument("--prompts", type=int, default=4)
    v3.add_argument("--repeats", type=int, default=3)
    v3.add_argument("--duration", type=int, default=1800)
    v3.add_argument("--limit", type=int, default=40)

    v4 = sub.add_parser("v4", help="experimental (MINERVA_EXPERIMENTAL=1)")
    v4.add_argument("mode", choices=["engines", "model", "budget", "select",
                                     "run", "bench", "predict-eval", "report"])
    v4.add_argument("--model", default=DEFAULT_MODEL)
    v4.add_argument("--engine", default="llama-server")
    v4.add_argument("-p", "--prompt", default="What is 2+2? Answer briefly.")
    v4.add_argument("--ctx", type=int, default=1024)
    v4.add_argument("--prompts", type=int, default=4)
    v4.add_argument("--repeats", type=int, default=3)
    v4.add_argument("--n", type=int, default=20)

    v5 = sub.add_parser("v5", help="experimental (MINERVA_EXPERIMENTAL=1)")
    v5.add_argument("mode", choices=["hardware", "cpu", "thermal", "run",
                                     "predict-perf", "autotune", "efficiency",
                                     "soak", "compare", "report"])
    v5.add_argument("--model", default=DEFAULT_MODEL)
    v5.add_argument("--engine", default="llama-server")
    v5.add_argument("-p", "--prompt", default="What is 2+2? Answer briefly.")
    v5.add_argument("--n", type=int, default=16)
    v5.add_argument("--ctx", type=int, default=1024)
    v5.add_argument("--prompts", type=int, default=2)
    v5.add_argument("--repeats", type=int, default=2)
    v5.add_argument("--trials", type=int, default=12)
    v5.add_argument("--duration", type=int, default=600)
    v5.add_argument("--limit", type=int, default=40)

    v6 = sub.add_parser("v6", help="experimental (MINERVA_EXPERIMENTAL=1)")
    v6.add_argument("mode", choices=["models", "status", "load", "unload",
                                     "run", "switch", "schedule", "shared",
                                     "validate", "eviction", "soak",
                                     "report"])
    v6.add_argument("--model", default=DEFAULT_MODEL)
    v6.add_argument("--models", nargs="*")
    v6.add_argument("--engine", default="llama-server")
    v6.add_argument("-p", "--prompt", default="What is 2+2? Answer briefly.")
    v6.add_argument("--ctx", type=int, default=512)
    v6.add_argument("--n", type=int, default=16)
    v6.add_argument("--strategy", choices=["lru", "usage", "memory"],
                    default="lru")
    v6.add_argument("--duration", type=int, default=300)
    v6.add_argument("--limit", type=int, default=40)

    v7 = sub.add_parser("v7", help="experimental (MINERVA_EXPERIMENTAL=1)")
    v7.add_argument("mode", choices=["analyze", "route", "run", "optimize",
                                     "compare", "report"])
    v7.add_argument("-p", "--prompt", default="What is 12+7? Answer briefly.")
    v7.add_argument("--engine", default="llama-server")
    v7.add_argument("--mode", dest="run_mode", default="routed",
                    choices=["direct", "routed", "cascade"])
    v7.add_argument("--limit", type=int, default=40)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    store.init_db()
    cmd = args.cmd

    if cmd == "probe":
        data = device.probe()
        store.save_probe(data)
        _dump(data)
        return 0

    if cmd == "analyze":
        try:
            info = gguf.analyze(args.model)
        except (FileNotFoundError, ValueError) as exc:
            print(f"[error] модель недоступна: {exc}", file=sys.stderr)
            return 2
        info["kv_table"] = planner.kv_cache_table(info)
        _dump(info)
        return 0

    if cmd == "ctxfit":
        try:
            info = gguf.analyze(args.model)
        except (FileNotFoundError, ValueError) as exc:
            print(f"[error] модель недоступна: {exc}", file=sys.stderr)
            return 2
        bin_path = args.bin or device.llama_bin("llama-cli")
        geometry = None
        if bin_path and Path(bin_path).exists():
            geometry = gguf.probe_kv_geometry(args.model, bin_path)
            if geometry:
                gguf.apply_kv_geometry(info, geometry)
        total_vram = sum(a["dedicated_mb"]
                         for a in sysinfo.gpu_adapters_registry())
        used_vram = sysinfo.gpu_used_mb() or 0.0
        # the model's own VRAM bill: dense + the experts that fit
        dense_mb = info.get("dense_per_layer_mb", 0.0) * info.get("layers", 0)
        model_vram = dense_mb + 1200.0
        free = max(0.0, total_vram - used_vram)
        budget = args.vram_budget_mb
        if budget is None:
            budget = max(0.0, free - model_vram) if not args.host_kv \
                else max(0.0, free - model_vram)
        plan = ctx_plan.plan_context(
            info, free_vram_mb=free,
            model_ctx=args.ctx or info.get("context_length"),
            want_ctx=args.ctx, prefer=args.prefer)
        plan.update({
            "model": args.model,
            "placement": "host" if args.host_kv else "device",
            "vram_free_mb": round(free, 1),
            "model_vram_mb": round(model_vram, 1),
            "kv_geometry": geometry,
        })
        _dump(plan)
        return 0

    if cmd == "plan":
        info = gguf.analyze(args.model)
        data = device.probe()
        try:
            cfg = planner.make_plan(
                info, data["memory"], data["cpu"], ctx_request=args.ctx,
                kv_dtype=args.kv, threads=args.threads,
                flash_attn=not args.no_fa, safety=args.safety,
                reserve_mb=args.reserve,
            )
        except (MemoryError, ValueError) as exc:
            _refuse(exc)
            return 2
        cfg["timestamp"] = data["timestamp"]
        cfg["kv_table"] = planner.kv_cache_table(info)
        if args.save:
            store.save_plan(cfg)
        _dump(cfg)
        return 0

    if cmd == "run":
        info = gguf.analyze(args.model)
        data = device.probe()
        try:
            cfg = planner.make_plan(
                info, data["memory"], data["cpu"], ctx_request=args.ctx,
                kv_dtype=args.kv, threads=args.threads,
                flash_attn=not args.no_fa,
            )
        except (MemoryError, ValueError) as exc:
            _refuse(exc)
            return 2
        print(f"[MINERVA] ctx={cfg['ctx']} kv={cfg['kv_dtype']} "
              f"t={cfg['threads']} est_rss={cfg['estimated_rss_mb']} MB",
              file=sys.stderr)
        bin_path = args.bin or device.llama_bin()
        result = runner.run(cfg, args.prompt, bin_path=bin_path, n_predict=args.n)
        if not result["ok"] and cfg["kv_dtype"] != "f16":
            print("[MINERVA] q8_0 KV failed, retrying with f16", file=sys.stderr)
            cfg = planner.make_plan(
                info, data["memory"], data["cpu"], ctx_request=args.ctx,
                kv_dtype="f16", threads=args.threads,
                flash_attn=not args.no_fa,
            )
            result = runner.run(cfg, args.prompt, bin_path=bin_path,
                                n_predict=args.n)
        print(result.get("answer") or result.get("content") or "")
        if result.get("ok"):
            print(f"[metrics] gen={result.get('gen_tps')} t/s "
                  f"peak_rss={result.get('peak_rss_mb')} MB "
                  f"elapsed={result.get('elapsed_s')} s", file=sys.stderr)
            store.save_run(result)
        else:
            print(f"[error] {result.get('error') or 'engine failed'}",
                  file=sys.stderr)
        return 0 if result.get("ok") else 1

    if cmd == "pc":
        try:
            info = gguf.analyze(args.model)
        except (FileNotFoundError, ValueError) as exc:
            print(f"[error] модель недоступна: {exc}", file=sys.stderr)
            return 2
        bin_path = args.bin or device.llama_bin("llama-cli")
        if args.mode == "scan":
            rows = pc_autotune.scan(info["path"], bin_path=bin_path,
                                    prompt=args.prompt, n_predict=args.n,
                                    threads=args.threads)
            _dump({"model": info["path"], "rows": rows})
            return 0
        budget = args.budget_mb
        if budget is None and args.target == "vram":
            # under --target vram the vram budget is THE budget: it bounds
            # the fitted plan and the measured acceptance
            budget = args.vram_budget_mb
        result = pc_autotune.optimize(
            info["path"], bin_path=bin_path, prompt=args.prompt,
            budget_mb=budget, threads=args.threads,
            max_ctx=args.ctx, n_predict=args.n, target=args.target,
            ws_cap_mb=args.ws_cap, prefer=args.prefer,
            speed_slack=args.speed_slack,
            ctx_ladder=args.ctx_ladder, ctx_max=args.ctx_max,
            ctx_prefer=args.ctx_prefer,
            allow_oversubscribe=args.allow_oversubscribe,
        )
        if result["accepted"]:
            a = result["accepted"]
            print(f"[pc] budget {result['cap_mb']}MB ({a['target']}) -> "
                  f"{a['label']} peak={a['peak_rss_mb']}MB "
                  f"commit={a['peak_vsize_mb']}MB t/s={a['gen_tps']} "
                  f"quality={a['quality']}")
            print(a["answer"])
            return 0
        print(f"[pc] не поместилось даже на полу ({result['floor_predicted_mb']}"
              f"MB predicted). {result.get('advice', '')}", file=sys.stderr)
        return 1

    if cmd == "bench":
        mode = args.mode
        models = args.models or [DEFAULT_MODEL]
        bin_path = args.bin or device.llama_bin()
        if mode == "engines":
            experiments.compare_engines(
                models[0], ctx=args.ctx, kv=args.kv, threads=args.threads,
                prompts=args.prompts, n_predict=args.n, seed=args.seed,
                bin_path=bin_path)
        elif mode == "quants":
            experiments.compare_quants(
                models, ctx=args.ctx, prompts=args.prompts,
                n_predict=args.n, bin_path=bin_path)
        elif mode == "tune":
            experiments.auto_tune(models[0], ctx=args.ctx,
                                  n_predict=args.n, bin_path=bin_path)
        elif mode == "pressure":
            experiments.pressure_test(
                models[0], ctx=args.ctx, n_predict=args.n, bin_path=bin_path,
                cap_mb=args.cap)
        return 0

    if cmd == "report":
        experiments.report(args.limit)
        return 0

    if cmd == "validate":
        from . import validation
        mode = args.mode
        if mode == "samectx":
            validation.same_context(args.model, ctx=args.ctx,
                                    repeats=args.repeats, prompts=args.prompts)
        elif mode == "models":
            validation.models_sweep(args.models, ctx=args.ctx,
                                    repeats=args.repeats, prompts=args.prompts)
        elif mode == "quality":
            validation.quality_sweep(args.model, n=args.n,
                                     repeats=args.repeats, ctx=args.ctx)
        elif mode == "timings":
            validation.timings_detail(args.model, repeats=args.repeats,
                                      ctx=args.ctx)
        elif mode == "soak":
            validation.soak(args.model, duration_s=args.duration, ctx=args.ctx)
        elif mode == "predict":
            validation.fit_peak_model()
        elif mode == "safe-ctx":
            validation.safe_context(args.model)
        elif mode == "select":
            validation.select_mode(args.model)
        elif mode == "report":
            validation.report(args.limit)
        return 0

    if cmd == "context":
        from . import dialogue
        if args.action == "save":
            from . import dialogue
            existing = []
            extra: dict = {}
            path = Path(args.file)
            if path.is_file():
                valid = False
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    if (isinstance(raw, dict)
                            and isinstance(raw.get("messages"), list)
                            and all(
                                isinstance(m, dict) and "role" in m
                                and "content" in m
                                for m in raw["messages"])):
                        existing = raw["messages"]
                        extra = {k: v for k, v in raw.items()
                                 if k != "messages"}
                        valid = True
                except Exception as exc:
                    print(f"[warning] файл контекста не читается: {exc}",
                          file=sys.stderr)
                if not valid:
                    backup = path.with_name(path.name + ".bak")
                    if backup.exists():
                        backup = path.with_name(
                            f"{path.name}.bak.{int(time.time())}")
                    path.replace(backup)
                    print(f"[warning] чужой/повреждённый файл сохранён как "
                          f"{backup}", file=sys.stderr)
            existing.append({"role": args.role, "content": args.prompt})
            saved = dialogue.save(args.file, existing, extra)
            print(f"[MINERVA] saved {saved} ({len(existing)} messages)")
        else:
            path = Path(args.file)
            if not path.is_file():
                print(f"[error] файл контекста не найден: {path}\n"
                      "  Сначала: minerva context save <file> -p \"...\"",
                      file=sys.stderr)
                return 2
            try:
                messages = dialogue.load(path)
            except Exception as exc:
                print(f"[error] файл контекста повреждён: {exc}\n"
                      "  Старый файл не изменён; создайте новый через save",
                      file=sys.stderr)
                return 2
            if args.action == "load":
                _dump(messages)
            else:
                print(dialogue.build_prompt(messages, args.prompt))
        return 0

    if cmd == "share":
        rows = store.query(
            "SELECT engine, gen_tps, peak_rss_mb, quality FROM runs "
            "ORDER BY id DESC LIMIT 50"
        )
        safe = []
        for r in rows:
            safe.append({
                "engine": r.get("engine") or "unknown",
                "tps": r.get("gen_tps"), "rss_mb": r.get("peak_rss_mb"),
                "quality": r.get("quality"),
            })
        _dump({
            "note": "sanitized: no paths, no device model, no phone number",
            "samples": len(safe), "runs": safe,
        })
        return 0

    if cmd == "serve":
        info = gguf.analyze(args.model)
        data = device.probe()
        try:
            cfg = planner.make_plan(
                info, data["memory"], data["cpu"], ctx_request=args.ctx,
                kv_dtype=args.kv, threads=args.threads,
            )
        except (MemoryError, ValueError) as exc:
            _refuse(exc)
            return 2
        binary = device.llama_bin("llama-server")
        if not Path(binary).is_file():
            print(f"[error] llama-server не найден: {binary}\n"
                  "  Установите: bash ~/minerva/build_llama.sh "
                  "или pkg install llama-cpp", file=sys.stderr)
            return 2
        if args.host not in ("127.0.0.1", "localhost", "::1"):
            print("[warning] сервер слушает не только loopback: "
                  "убедитесь, что порт не доступен из общего Wi-Fi",
                  file=sys.stderr)
        flags = planner.to_server_flags(cfg, port=args.port, host=args.host)
        cmd = [binary] + flags
        print(f"[MINERVA] chat endpoint: http://{args.host}:{args.port}/v1/chat/completions",
              file=sys.stderr)
        print(f"[MINERVA] flags: {' '.join(flags)}", file=sys.stderr)
        proc = subprocess.Popen(cmd)
        try:
            return proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            return proc.wait()

    if cmd == "doctor":
        checks = [{
            "item": "python", "ok": sys.version_info >= (3, 11),
            "fix": "pkg install python",
        }]
        for name, path in (
            ("llama-server", device.llama_bin("llama-server")),
            ("llama-cli", device.llama_bin("llama-cli")),
        ):
            checks.append({
                "item": name, "ok": Path(path).is_file(),
                "fix": "bash ~/minerva/build_llama.sh (или pkg install llama-cpp)",
            })
        for name in ("clang", "cmake"):
            found = device.tools().get(name, {}).get("path")
            checks.append({
                "item": name, "ok": bool(found),
                "fix": f"pkg install {name}",
            })
        checks.append({
            "item": "models directory", "ok": config.MODELS_DIR.is_dir(),
            "fix": f"создайте {config.MODELS_DIR} и положите туда GGUF",
        })
        checks.append({
            "item": "writable home", "ok": os.access(config.HOME, os.W_OK),
            "fix": "проверьте права на ~/minerva",
        })
        for c in checks:
            print(f"{'[OK]' if c['ok'] else '[MISSING]'} {c['item']}"
                  + ("" if c["ok"] else f" -> {c['fix']}"))
        return 0 if all(c["ok"] for c in checks) else 1

    if cmd in ("v3", "v4", "v5", "v6", "v7"):
        if os.getenv("MINERVA_EXPERIMENTAL") != "1":
            print("Команды v3-v7 экспериментальны. "
                  "Установите MINERVA_EXPERIMENTAL=1, чтобы их использовать.",
                  file=sys.stderr)
            return 2

    if cmd == "v3":
        from . import budget as bmod, monitor as mmod, predictor, validation3
        mode = args.mode
        if mode == "monitor":
            _dump(mmod.monitor_command())
        elif mode == "budget":
            info = gguf.analyze(args.model)
            bm = bmod.BudgetManager(info)
            assessment = bm.assess({
                "model": args.model, "ctx": args.ctx, "kv_dtype": "auto",
                "flash_attn": True, "mmap": False, "threads": 4,
                "batch": 512, "ubatch": 128,
            })
            rec = bm.recommend()
            safe = bm.safe_context({
                "model": args.model, "kv_dtype": "f16", "flash_attn": True,
                "mmap": False, "threads": 4, "batch": 512, "ubatch": 128,
            })
            _dump({"assessment": assessment, "recommendation": rec,
                   "safe_context": safe})
        elif mode == "preflight":
            from .controller import AdaptiveController
            ctrl = AdaptiveController(args.model)
            allowed = ctrl.preflight()
            print(f"preflight={allowed} config={json.dumps(ctrl.config)}")
            ctrl.close()
        elif mode == "run":
            from . import controller
            ctrl = controller.AdaptiveController(args.model)
            result = ctrl.generate(args.prompt, n_predict=args.n)
            print(result.get("content") or result.get("answer") or result.get("error"))
            if result.get("ok"):
                print(f"[metrics] {json.dumps(result['metrics'])}", file=sys.stderr)
            ctrl.close()
            return 0 if result.get("ok") else 1
        elif mode == "predict-eval":
            _dump(predictor.evaluate())
        elif mode == "unfamiliar":
            validation3.unfamiliar(args.models or None,
                                   prompts=args.prompts, repeats=args.repeats)
        elif mode == "stress":
            validation3.stress(args.model, duration_s=args.duration)
        elif mode == "compare":
            validation3.compare_tuned(args.model, ctx=args.ctx,
                                      prompts=args.prompts, repeats=args.repeats)
        elif mode == "report":
            validation3.report(args.limit)
        return 0

    if cmd == "v4":
        from . import bench4, engines, model_catalog, predictor, selector
        from .unified_controller import UnifiedController
        mode = args.mode
        if mode == "engines":
            _dump({n: a.describe() for n, a in engines.discover().items()})
        elif mode == "model":
            _dump(model_catalog.describe(args.model))
        elif mode == "budget":
            from . import budget as bmod
            info = gguf.analyze(args.model)
            bm = bmod.BudgetManager(info, engine=args.engine)
            cfg = {"model": args.model, "ctx": args.ctx, "kv_dtype": "f16",
                   "flash_attn": True, "mmap": False, "threads": 4,
                   "batch": 512, "ubatch": 128}
            _dump({"engine": args.engine, "assessment": bm.assess(cfg),
                   "recommendation": bm.recommend()})
        elif mode == "select":
            _dump(selector.select(args.model))
        elif mode == "run":
            ctrl = UnifiedController(args.model, engine=args.engine)
            r = ctrl.generate(args.prompt, n_predict=args.n)
            print(r.get("content") or r.get("answer") or r.get("error"))
            if r.get("ok"):
                print(f"[engine={r['engine']}] {json.dumps(r['metrics'])}",
                      file=sys.stderr)
            ctrl.close()
            return 0 if r.get("ok") else 1
        elif mode == "bench":
            bench4.cross_benchmark(args.model, ctx=args.ctx,
                                   prompts=args.prompts, repeats=args.repeats)
        elif mode == "predict-eval":
            _dump(predictor.evaluate())
        elif mode == "report":
            bench4.report()
        return 0

    if cmd == "v5":
        from . import (autotuner, cpu_manager, efficiency, hardware,
                       predictor, thermal)
        from .unified_controller import UnifiedController
        mode = args.mode
        if mode == "hardware":
            _dump(hardware.detect(save=True))
        elif mode == "cpu":
            _dump(cpu_manager.describe())
        elif mode == "thermal":
            _dump({"read": thermal.read(), "sensors": thermal.sensors()})
        elif mode == "run":
            ctrl = UnifiedController(args.model, engine=args.engine)
            r = ctrl.generate(args.prompt, n_predict=args.n)
            print(r.get("content") or r.get("answer") or r.get("error"))
            if r.get("ok"):
                print(f"[engine={r['engine']}] {json.dumps(r['metrics'])}",
                      file=sys.stderr)
            ctrl.close()
            return 0 if r.get("ok") else 1
        elif mode == "predict-perf":
            info = gguf.analyze(args.model)
            ev = predictor.evaluate_performance()
            pred = predictor.predict_performance(info, {
                "model": args.model, "ctx": args.ctx, "kv_dtype": "f16",
                "mmap": False, "flash_attn": True, "threads": 4,
                "batch": 512, "ubatch": 128,
            }, engine=args.engine)
            _dump({"evaluation": ev, "prediction": pred})
        elif mode == "autotune":
            result = autotuner.RuntimeAutotuner(
                args.model, args.engine
            ).search(n_predict=args.n, repeats=args.repeats,
                     ctx=args.ctx, prompts=args.prompts,
                     max_trials=args.trials)
            _dump(result)
        elif mode == "efficiency":
            rows = store.query(
                "SELECT efficiency FROM metrics3 WHERE efficiency!='' "
                "ORDER BY id DESC LIMIT ?", (args.limit,))
            parsed = [json.loads(r["efficiency"]) for r in rows if r["efficiency"]]
            _dump(efficiency.report(parsed))
        elif mode == "soak":
            from . import validation5
            validation5.soak(args.model, engine=args.engine,
                             duration_s=args.duration, ctx=args.ctx)
        elif mode == "compare":
            from . import validation5
            validation5.compare_static_adaptive(
                args.model, engine=args.engine, ctx=args.ctx,
                prompts=args.prompts, repeats=args.repeats)
        elif mode == "report":
            from . import validation5
            validation5.report(args.limit)
            for table in ("hardware_profiles", "thermal_metrics",
                          "runtime_profiles"):
                print(f"--- {table} ---")
                for r in store.query(
                        f"SELECT * FROM {table} ORDER BY id DESC LIMIT ?",
                        (args.limit,)):
                    print(json.dumps(r, ensure_ascii=False)[:240])
        return 0

    if cmd == "v6":
        from . import (lifecycle, memory_scheduler, model_catalog,
                       model_registry, task_scheduler)
        mode = args.mode
        manager = lifecycle.LifecycleManager(strategy=args.strategy)
        if mode == "models":
            _dump(model_registry.list_models())
        elif mode == "status":
            _dump(manager.status())
        elif mode == "load":
            h = manager.load(args.model, engine=args.engine, ctx=args.ctx)
            _dump({"model": h.path, "state": h.state,
                   "load_s": h.load_s, "rss_mb": h.rss_mb})
        elif mode == "unload":
            ok = manager.unload(args.model, reason="cli")
            _dump({"model": args.model, "unloaded": ok,
                   "status": manager.status()})
        elif mode == "run":
            r = manager.generate(args.model, args.prompt, n_predict=args.n,
                                 engine=args.engine, ctx=args.ctx)
            print(r.get("content") or r.get("answer") or r.get("error"))
            _dump(manager.status())
            manager.close_all()
            return 0 if r.get("ok") else 1
        elif mode == "switch":
            h = manager.switch_to(args.model, engine=args.engine,
                                  ctx=args.ctx)
            _dump({"model": h.path, "state": h.state,
                   "status": manager.status()})
        elif mode == "schedule":
            desc = model_catalog.describe(args.model)
            cfg = model_registry.recommended_config(
                args.model, args.engine, ctx=args.ctx)
            plan = manager.scheduler.schedule(
                desc, cfg, args.engine, list(manager.handles.values()),
                strategy=args.strategy)
            _dump({"plan": {k: v for k, v in plan.items() if k != "check"},
                   "check": plan["check"]})
        elif mode == "shared":
            _dump(manager.shared_resources())
        elif mode == "validate":
            from . import validation6
            validation6.single_vs_multi()
        elif mode == "eviction":
            from . import validation6
            validation6.eviction_test()
        elif mode == "soak":
            from . import validation6
            validation6.soak(duration_s=args.duration)
        elif mode == "report":
            for table in ("lifecycle_events", "model_usage",
                          "memory_schedule", "model_registry"):
                print(f"--- {table} ---")
                for r in store.query(
                        f"SELECT * FROM {table} ORDER BY id DESC LIMIT ?",
                        (args.limit,)):
                    print(json.dumps(r, ensure_ascii=False)[:240])
        manager.close_all()
        return 0

    if cmd == "v7":
        from . import (orchestrator, query_analyzer, routing_optimizer,
                       router, validation7)
        mode = args.mode
        if mode == "analyze":
            _dump(query_analyzer.analyze(args.prompt))
        elif mode == "route":
            analysis = query_analyzer.analyze(args.prompt)
            try:
                r = router.ModelRouter().route(args.prompt, engine=args.engine,
                                               analysis=analysis)
            except (RuntimeError, FileNotFoundError) as exc:
                print(f"[error] маршрутизация невозможна: {exc}",
                      file=sys.stderr)
                return 2
            _dump({"selected": r["selected"]["model"],
                   "score": r["selected"]["score"],
                   "analysis": analysis,
                   "alternatives": r["alternatives"]})
        elif mode == "run":
            orch = orchestrator.Orchestrator()
            result = orch.run(args.prompt, mode=args.run_mode,
                              engine=args.engine)
            print(result.get("content") or result.get("answer")
                  or result.get("error"))
            _dump({k: result.get(k) for k in
                   ("mode", "model", "score", "attempts", "latency_s",
                    "fallback_rate")})
            orch.close()
            return 0 if result.get("ok") else 1
        elif mode == "optimize":
            _dump(routing_optimizer.RoutingOptimizer().apply())
        elif mode == "compare":
            validation7.compare()
        elif mode == "report":
            validation7.report(args.limit)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
