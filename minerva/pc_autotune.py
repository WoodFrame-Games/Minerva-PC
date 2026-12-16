"""PC auto-tuning: minimal-RAM config selection under a hard memory bound.

The host decides, not a hardcoded number. Given a GGUF and a budget:

  1. probe the machine (sysinfo: available RAM, cores)
  2. build a quality-first ladder of llama-cli configs, cheapest first
     (context 2048 -> 1024 -> 512, f16 KV -> q8_0, `-lm none` -> mmap)
  3. run each candidate LIVE with a job-object memory cap
     (Windows ProcessMemoryLimit; RLIMIT_AS on POSIX) applied to the child
  4. accept the first config that answers correctly AND whose measured
     peak RSS fits the budget; every rejection shrinks the next attempt

If even the floor does not fit, MINERVA says so - context cannot fix that,
only a smaller quantization can.

CLI: `minerva pc tune --model M --budget-mb N`
     `minerva pc scan --model M`            (measured RAM curve)
     `minerva pc run  --model M --budget-mb N -p "..."`
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone

from . import (ctx_plan, gguf, planner, probe as device, quality, runner,
               store, sysinfo)

# RAM kept free for the desktop and everything else while a rung runs.
HOST_GUARD_MB = 4096


class Candidate:
    """One rung of the ladder. Predicted RAM decides the order."""

    def __init__(self, ctx: int, kv: str, *, mmap: bool, batch: int,
                 ubatch: int, threads: int, why: str, gpu: int = 0,
                 cpu_moe: int = 0):
        self.ctx = ctx
        self.kv = kv
        self.mmap = mmap
        self.batch = batch
        self.ubatch = ubatch
        self.threads = threads
        self.why = why
        self.gpu = gpu
        self.cpu_moe = cpu_moe

    def predicted_host_mb(self, info: dict) -> float:
        """Weights that actually become host RSS, not the whole file.

        - mmap: only touched pages are resident (measured 0.57-0.76 of the
          file on the heavy MoE runs);
        - MoE split (`-ncmoe`): the dense/attention part lives in VRAM, so
          only the expert tensors stay host-side;
        - `-ngl N`: the offloaded layers leave the host.
        """
        fraction = planner.MMAP_RESIDENT if self.mmap else 1.0
        base_mb = float(info.get("resident_mb") or info["size_mb"])
        share = 1.0
        if self.cpu_moe:
            share = info.get("expert_share") or 1.0
        elif self.gpu:
            layers = max(1, int(info.get("layers") or 1))
            share = max(0.0, 1.0 - min(layers, self.gpu) / layers)
        return base_mb * share * fraction

    def predicted_rss(self, info: dict) -> float:
        weights = self.predicted_host_mb(info)
        if self.kv == "k8v4":
            kv_mb = planner.kv_mb_mixed(info, self.ctx, "k8v4")
        else:
            kv_mb = gguf.kv_mb(info, self.ctx, self.kv)
        state = 0.0 if getattr(self, "kv_offload", None) is True else \
            float(info.get("kv_state_mb") or 0.0)
        return round(weights + kv_mb + state + planner.HOST_COMPUTE_MB, 1)

    def vram_request_mb(self, info: dict) -> float:
        """What this rung asks the card for, before the card says no.

        The spill detector compares this with the free VRAM: a rung that
        asks for more than the card has and then decodes at a fraction of
        the best speed is the one that silently fell back to shared
        memory (measured: 512k q8_0 with 30 expert layers on the host -
        it loads, and decodes at 1.8 t/s instead of 10.1).
        """
        layers = int(info.get("layers") or 0)
        compute = 1200.0
        if self.cpu_moe:
            dense = (info.get("dense_per_layer_mb") or 0.0) * layers
            expert = info.get("expert_per_layer_mb") or 0.0
            gpu_experts = max(0, layers - self.cpu_moe)
            model_vram = dense + gpu_experts * expert
        elif self.gpu:
            model_vram = info["size_mb"] * min(self.gpu, layers) / max(1, layers)
        else:
            model_vram = 0.0
        kv = 0.0
        if getattr(self, "kv_offload", None) is not False:
            kv = (planner.kv_codec_mb(info, self.ctx, self.kv)
                  + float(info.get("kv_state_mb") or 0.0))
        return round(model_vram + kv + compute, 1)

    def config(self, info: dict) -> dict:
        kv_k, kv_v = planner.kv_split_mode(self.kv)
        cfg = {
            "engine": "MINERVA",
            "model": info["path"],
            "quant": info["quant"],
            "kv_dtype": self.kv,
            "kv_dtype_k": kv_k,
            "kv_dtype_v": kv_v,
            "ctx": self.ctx,
            "threads": self.threads,
            "threads_batch": self.threads,
            "batch": self.batch,
            "ubatch": self.ubatch,
            "flash_attn": True,
            "mmap": self.mmap,
            "n_gpu_layers": self.gpu,
            "cpu_moe": self.cpu_moe or None,
            "safety": planner.DEFAULT_SAFETY,
            "reserve_mb": planner.DEFAULT_RESERVE_MB,
            "overhead_mb": planner.HOST_COMPUTE_MB,
            "estimated_rss_mb": self.predicted_rss(info),
        }
        if getattr(self, "kv_offload", None) is not None:
            cfg["kv_offload"] = self.kv_offload
        if getattr(self, "vram_budget", None) is not None:
            cfg["vram_budget_mb"] = self.vram_budget
        return cfg

    def label(self) -> str:
        g = f" gpu={self.gpu:>3}" if self.gpu else " gpu=  0"
        moe = f" moe=cpu{self.cpu_moe}" if self.cpu_moe else ""
        return (f"ctx={self.ctx:>5} kv={self.kv:>4} "
                f"b={self.batch:>3}/{self.ubatch:>3} t={self.threads:>2}{g}{moe} "
                f"lm={'mmap' if self.mmap else 'none'} ({self.why})")


def cached_candidate(model: str) -> Candidate | None:
    """The measured plan for this model on this host, if one is stored
    (magnitude's tuning records, one row per model+host)."""
    try:
        rows = store.query(
            "SELECT config FROM runtime_profiles WHERE model = ? AND "
            "device = 'windows-pc' ORDER BY id DESC LIMIT 1", (model,))
    except Exception:
        return None
    if not rows:
        return None
    cfg = rows[0].get("config")
    if not isinstance(cfg, dict):
        return None
    accepted = cfg.get("accepted") or {}
    label = accepted.get("label", "")
    ctx = accepted.get("ctx")
    if not ctx:
        return None
    kv = accepted.get("kv", "f16")
    threads = accepted.get("threads") or 8
    return Candidate(
        ctx, kv, mmap=bool(accepted.get("mmap", False)),
        batch=accepted.get("batch") or min(512, ctx),
        ubatch=accepted.get("ubatch") or min(128, max(32, ctx // 4)),
        threads=threads, gpu=accepted.get("gpu_layers") or 0,
        cpu_moe=accepted.get("cpu_moe") or 0,
        why=f"cached plan ({label})")


def _moe_candidates(info: dict, max_ctx: int, threads: int,
                    room_mb: float | None) -> list[Candidate]:
    """Expert-offload rungs for a MoE file (-ncmoe), ordered by VRAM room.

    The GGUF's tensor names give the split: expert tensors are ~93% of a
    GigaChat4 file and ~86% of a 35B-A3B file, dense/attention the rest.
    Dense goes to the device whole (it is small), experts fill whatever
    VRAM remains, layer by layer, and the rest stay in host RAM behind
    mmap.

    `room_mb` is the RAW free VRAM; the helper reserves the compute
    buffer (1200 MB) and the dense tensors itself.
    """
    layers = int(info.get("layers") or 0)
    expert_mb = info.get("expert_per_layer_mb") or 0.0
    dense_mb = info.get("dense_per_layer_mb") or 0.0
    if not (info.get("expert_count") and layers and expert_mb > 0):
        return []
    room = room_mb if room_mb is not None else 0.0
    if room <= 0:
        return []
    spare = max(0.0, room - 1200.0 - dense_mb * layers)
    fit = int(spare / expert_mb)
    fit = max(0, min(layers, fit))
    rungs = []
    for n_cpu in (layers - fit, layers - fit // 2, layers):
        n_cpu = max(0, min(layers, n_cpu))
        if any(r.cpu_moe == n_cpu for r in rungs):
            continue
        for ctx in (max_ctx, max(128, max_ctx // 4)):
            rungs.append(Candidate(
                ctx, "f16", mmap=True, batch=min(512, ctx),
                ubatch=min(128, max(32, ctx // 4)), threads=threads,
                gpu=layers, cpu_moe=n_cpu,
                why=f"moe split: experts of {n_cpu}/{layers} layers on host"))
    return rungs


def ctx_candidates(info: dict, *, free_vram_mb: float, threads: int,
                   contexts: tuple[int, ...] = (32768, 65536, 131072, 262144,
                                                524288, 1048576),
                   prefer: str = "context") -> list[Candidate]:
    """Context-ladder rungs: the biggest context that fits, then smaller.

    Each rung is co-solved with the expert split (ctx_plan.plan_context):
    the cache and the experts compete for the same card, so a bigger
    context can mean fewer expert layers on the device. The batch shrinks
    with the context for the same reason - the prefill workspace lives in
    VRAM too (measured: 256k needs ub <= 256, 1M needs ub <= 128).
    """
    rows = []
    layers = int(info.get("layers") or 0)
    for want in contexts:
        plan = ctx_plan.plan_context(
            info, free_vram_mb=free_vram_mb,
            model_ctx=info.get("context_length"), want_ctx=want,
            prefer=prefer)
        if not plan or plan["ctx"] <= 0:
            continue
        ctx = plan["ctx"]
        if ctx > (info.get("context_length") or ctx):
            continue
        ubatch = (2048 if ctx <= 65536 else 1024 if ctx <= 131072
                  else 512 if ctx <= 262144 else 256 if ctx <= 524288 else 128)
        batch = min(4096, ubatch * 4)
        cand = Candidate(
            ctx, plan["codec"], mmap=True, batch=batch, ubatch=ubatch,
            threads=threads, gpu=layers, cpu_moe=plan["cpu_moe"],
            why=(f"ctx ladder {ctx} ({plan['codec']}, "
                 f"{plan['expert_layers_gpu']}/{layers} expert layers on GPU, "
                 f"KV {plan['cache_mb']:.0f}MB)"))
        cand.kv_offload = True
        rows.append(cand)
    rows.sort(key=lambda c: c.ctx, reverse=True)
    return rows


def host_guard(pred_mb: float, avail_mb: float) -> tuple[bool, str]:
    """May this rung run on the host right now?

    A rung that does not fit the RAM this box has right now is skipped,
    not attempted: attempting it thrashes the whole machine - on
    2026-12-01 a 1M-context GigaChat4 rung (22 GB file) ran while the
    serve path held 16 GB and the box froze.
    """
    need = pred_mb + HOST_GUARD_MB
    if need >= avail_mb:
        return False, (f"host RAM: needs ~{need:.0f}MB, "
                       f"{avail_mb:.0f}MB free")
    return True, ""


def build_ladder(info: dict, cores: int, *, threads: int | None = None,
                 max_ctx: int = 2048, gpu: bool = False,
                 vram_budget_mb: float | None = None,
                 commit_budget_mb: float | None = None) -> list[Candidate]:
    """Quality-first ladder: cheapest-RAM first, floor last.

    Order matters twice - it is both the search order (first success wins)
    and the shrink path when the cap kills a run.
    """
    t = threads or max(2, min(cores - 2, 8))
    ladder: list[Candidate] = []
    if gpu:
        # Offload leaves system RAM almost untouched - first rungs when a
        # discrete GPU exists. Layer count fits the adapter's FREE VRAM
        # (magnitude's device-room planning; this llama.cpp build refuses
        # a user-forced -ngl 999 over budget), so the GPU branch spans
        # full, fitted and zero offload instead of a fixed 999.
        free_vram = None
        raw_vram = None
        used = sysinfo.gpu_used_mb()
        adapters = sysinfo.gpu_adapters_registry()
        if used is not None and adapters:
            raw_vram = max(0.0, sum(a["dedicated_mb"] for a in adapters)
                           - used)
            free_vram = max(0.0, raw_vram - 1200)
        layers_fit = None
        if info.get("layers") and free_vram:
            layers_fit = int(free_vram / (info["size_mb"]
                                          / max(1, info["layers"])))
        if vram_budget_mb is not None:
            # an explicit VRAM budget: three legal allocations per ctx -
            # KV-first (cache on the device, fewer layers), layers-first
            # (MoE expert layers on the device, host KV) and a tight
            # layers-first (matching stock packing - measured 22 layers +
            # f16 KV on Qwen3.6-35B-A3B at 6943MB). The tuner measures
            # all three; the budget decides.
            for ctx in (max_ctx, max(128, max_ctx // 4)):
                for label, kwargs in (
                        ("kv-first", {}),
                        ("layers-first", {"kv_first": False}),
                        ("layers-tight", {"kv_first": False,
                                          "reserve_mb": 300})):
                    plan = planner.vram_plan(info, ctx, "f16",
                                             vram_budget_mb=vram_budget_mb,
                                             **kwargs)
                    cand = Candidate(ctx, plan["kv_codec"], mmap=True,
                                     batch=min(512, ctx),
                                     ubatch=min(128, max(32, ctx // 4)),
                                     threads=t,
                                     gpu=plan["n_gpu_layers"],
                                     why=f"vram {vram_budget_mb}MB {label} "
                                         f"({plan['reason']}, kv_offload="
                                         f"{plan['kv_offload']})")
                    cand.kv_offload = plan["kv_offload"]
                    cand.vram_budget = vram_budget_mb
                    ladder.append(cand)
            return ladder
        variants = [(999, False), (0, False)]
        if layers_fit:
            # fitted offload two ways: staged (RSS-cheap, commit-heavy)
            # and mmap'd (survives a hard commit cap; measured 8.5 t/s on
            # GigaChat4 under 21.5GB vs 4.2 for mmap-only)
            variants.append((max(1, layers_fit), False))
            variants.append((max(1, layers_fit), True))
        for gpu_layers, mmap in variants:
            for ctx in (max_ctx, max(128, max_ctx // 4)):
                kv = "f16" if gpu_layers else "k8v4"
                why = (f"gpu offload x{gpu_layers}"
                       + (" mmap" if mmap else "") if gpu_layers
                       else "cpu fallback")
                ladder.append(Candidate(
                    ctx, kv, mmap=mmap, batch=min(512, ctx),
                    ubatch=min(128, max(32, ctx // 4)), threads=t,
                    gpu=gpu_layers, why=why))
        # MoE tensor-role split goes ahead of the layer split: -ngl splits
        # every tensor of a layer (attention AND experts), so an 8-of-256
        # expert layer bills its whole 230 MB against VRAM; -ncmoe keeps
        # the experts host-side and offloads only the dense part.
        # Measured, Qwen3.6-35B-A3B ctx 4096: -ngl 18 -> 16.9 t/s at
        # 8443 MB RSS / 4994 MB VRAM; -ngl 99 -ncmoe 30 -> 24.6 t/s at
        # 6334 MB RSS / 4136 MB VRAM.
        moe = _moe_candidates(info, max_ctx, t, raw_vram)
        if moe:
            ladder[0:0] = moe
        # Let the engine's own fitter decide (no -ngl at all). Its placement
        # is greedy by real VRAM and beats explicit prefixes on files larger
        # than RAM: measured on DeepSeek-V4-Flash (82.5 GB, 32 GB RAM),
        # auto-fit + big batch 2.7 t/s vs 0.5-0.6 for our fixed rungs.
        ladder.insert(0, Candidate(
            max_ctx, "f16", mmap=True, batch=min(2048, max_ctx),
            ubatch=min(2048, max_ctx), threads=t,
            why="engine auto-fit (no -ngl)"))
    if commit_budget_mb is not None:
        # the commit plan first: mmap, device KV, host KV by codec fit,
        # then the shrunk-context fallback of the same shape
        vram_free = None
        if gpu:
            used = sysinfo.gpu_used_mb()
            adapters = sysinfo.gpu_adapters_registry()
            if used is not None and adapters:
                vram_free = max(0.0, sum(a["dedicated_mb"]
                                         for a in adapters) - used)
        for ctx in (max_ctx, max(128, max_ctx // 4)):
            plan = planner.commit_plan(info, ctx, budget_mb=commit_budget_mb,
                                       vram_free_mb=vram_free)
            kv = (plan["kv_codec"] if plan["kv_placement"] == "host"
                  else "f16")
            cand = Candidate(
                ctx, kv, mmap=plan["load_mode"] == "mmap",
                batch=min(512, ctx), ubatch=min(128, max(32, ctx // 4)),
                threads=t, gpu=(planner.per_layer_mb(info) and
                                (0 if plan["kv_placement"] == "host" else 999)),
                why=f"commit {commit_budget_mb:.0f}MB ({plan['kv_placement']} "
                    f"KV {plan['kv_codec']}, lm {plan['load_mode']}, "
                    f"est {plan['est_commit_mb']:.0f}MB)")
            cand.kv_offload = plan["kv_placement"] == "device"
            cand.vram_budget = None
            ladder.append(cand)
        return ladder
    for ctx in (max_ctx, max_ctx // 2, max(128, max_ctx // 4)):
        for kv in ("f16", "k8v4", "q8_0"):
            ladder.append(Candidate(
                ctx, kv, mmap=False, batch=min(512, ctx),
                ubatch=min(128, max(32, ctx // 4)), threads=t,
                why="-lm none, RSS-minimal"))
    # Commit-friendly branch: job caps hit commit, and mmap keeps the
    # weights file-backed (commit < RSS-surrogate of -lm none).
    ladder.append(Candidate(max_ctx // 2, "f16", mmap=True,
                            batch=min(512, max_ctx // 2), ubatch=128,
                            threads=t, why="mmap, low commit"))
    ladder.append(Candidate(max(128, max_ctx // 4), "q8_0", mmap=True,
                            batch=256, ubatch=64, threads=t,
                            why="floor: mmap + q8_0 KV"))
    return ladder


def run_bounded(cand: Candidate, info: dict, *, bin_path: str,
                prompt: str, n_predict: int, cap_mb: int | None,
                ws_cap_mb: int | None = None,
                timeout: int = 300) -> dict:
    """One live attempt under the hard cap. Never raises."""
    cfg = cand.config(info)
    try:
        return runner.run(cfg, prompt, bin_path=bin_path,
                          n_predict=n_predict, timeout=timeout,
                          rlimit_as_mb=cap_mb or None,
                          working_set_mb=ws_cap_mb,
                          label=cand.label())
    except Exception as exc:  # defensive: engine hates a config
        return {"ok": False, "error": str(exc), "peak_rss_mb": 0.0,
                "answer": "", "label": cand.label()}


def optimize(model: str, *, bin_path: str, prompt: str,
             budget_mb: int | None = None, reserve_mb: int = 256,
             n_predict: int = 48, threads: int | None = None,
             max_ctx: int = 2048, target: str = "rss",
             ws_cap_mb: int | None = None,
             prefer: str = "budget",
             kv_probe: bool = True,
             speed_slack: float = 0.05,
             repeat_accept: bool = True,
             ctx_ladder: bool = False,
             ctx_max: int | None = None,
             ctx_prefer: str = "context",
             allow_oversubscribe: bool = False,
             verbose: bool = True) -> dict:
    """Select the cheapest config that answers within the budget.

    target "rss"    -> budget bound on resident set (default; what RAM
                      the process actually occupies)
    target "commit" -> budget bound on commit charge (what RLIMIT_AS /
                      job-object ProcessMemoryLimit / pagefile charge);
                      mmap wins there, `-lm none` loses its edge
    """
    if target not in ("rss", "commit", "vram"):
        raise ValueError(target)
    info = gguf.analyze(model)
    # Hybrid stacks (DeltaNet/SSM/MLA) do not cache every layer, and MLA
    # keeps no V at all: the metadata formula over-charged GigaChat4's KV
    # 8x (297 MB predicted vs 36 MiB real at ctx 4096) and capped its
    # context at 22k where the live engine runs 262k. One tiny verbose
    # load reads the truth from the engine.
    if kv_probe and bin_path and (info.get("has_ssm")
                                  or info.get("full_attention_interval")
                                  or (info.get("kv_layers") or 0)
                                  < info.get("layers", 0)):
        geometry = gguf.probe_kv_geometry(model, bin_path)
        if geometry:
            gguf.apply_kv_geometry(info, geometry)
            if verbose:
                print(f"[pc] measured KV geometry: {geometry['kv_layers']} "
                      f"layers, {geometry['kv_per_token_f16'] / 1024:.1f} "
                      f"KB/token f16, state {geometry['kv_state_mb']:.0f}MB",
                      file=sys.stderr)
    probed = device.probe()
    cores = probed["cpu"]["cores"]
    avail = probed["memory"]["available_mb"]
    cap = budget_mb or max(0, int((avail - reserve_mb)
                                  * planner.DEFAULT_SAFETY))
    has_gpu = bool(sysinfo.gpu_adapters_registry())
    free_vram = 0.0
    if has_gpu:
        used = sysinfo.gpu_used_mb() or 0.0
        free_vram = max(0.0, sum(a["dedicated_mb"]
                                  for a in sysinfo.gpu_adapters_registry())
                        - used)
    ladder = build_ladder(info, cores, threads=threads, max_ctx=max_ctx,
                          gpu=has_gpu, vram_budget_mb=budget_mb
                          if target == "vram" else None,
                          commit_budget_mb=budget_mb
                          if target == "commit" else None)
    if ctx_ladder and has_gpu:
        # Phase C: grow the context, biggest first, each rung co-solved
        # with the expert split and the batch (they share one VRAM pool).
        contexts = tuple(c for c in (32768, 65536, 131072, 262144, 524288,
                                     1048576)
                         if not ctx_max or c <= ctx_max)
        grown = ctx_candidates(info, free_vram_mb=free_vram,
                               threads=threads or max(2, min(cores - 2, 8)),
                               contexts=contexts, prefer=ctx_prefer)
        ladder = grown + ladder
        if verbose:
            print(f"[pc] ctx ladder: {len(grown)} rungs, biggest "
                  f"{grown[0].ctx if grown else 0}", file=sys.stderr)
    cached = cached_candidate(model)
    if cached is not None:
        ladder.insert(0, cached)
        if verbose:
            print(f"[pc] cached plan found: {cached.label()}", file=sys.stderr)

    def _peak(r: dict) -> float:
        if target == "commit":
            return r.get("peak_vsize_mb") or 0.0
        if target == "vram":
            return r.get("peak_vram_mb") or 0.0
        return r.get("peak_rss_mb") or 0.0

    if verbose:
        print(f"[pc] host: cores={cores} avail={avail:.0f}MB "
              f"weights={info['size_mb']:.0f}MB -> cap={cap}MB "
              f"target={target}", file=sys.stderr)

    attempts: list[dict] = []
    floor_predicted = None
    best_speed = 0.0
    accepted_count = 0
    for cand in ladder:
        pred = cand.predicted_rss(info)
        if floor_predicted is None:
            floor_predicted = pred
        # Host guard: a rung that cannot fit the RAM this box has right now
        # is skipped, not attempted. Attempting it thrashes the whole
        # machine - on 2026-12-01 a 1M-context GigaChat4 rung (22 GB file)
        # ran while the serve path held 16 GB and the box froze.
        need_mb = pred + HOST_GUARD_MB
        avail_now = sysinfo.memory_mb()["available_mb"]
        allowed, why = host_guard(pred, avail_now)
        if allow_oversubscribe and not allowed:
            # a deliberate stress test: the caller knows the model is bigger
            # than RAM and wants the mmap run anyway
            allowed, why = True, why + " (oversubscribe allowed)"
        if not allowed:
            attempts.append({
                "label": cand.label(), "predicted_mb": round(pred, 1),
                "ok": False, "fits": False, "skipped": True,
                "reason": why,
                "ctx": cand.ctx, "kv": cand.kv, "mmap": cand.mmap,
                "gpu_layers": cand.gpu, "cpu_moe": cand.cpu_moe,
            })
            if verbose:
                print(f"[pc] skip {cand.label()} - {why}", file=sys.stderr)
            continue
        if verbose:
            print(f"[pc] try {cand.label()} pred~{pred:.0f}MB "
                  f"cap={cap}MB", file=sys.stderr)
        r = run_bounded(cand, info, bin_path=bin_path, prompt=prompt,
                        n_predict=n_predict, cap_mb=cap,
                        ws_cap_mb=ws_cap_mb)
        score = quality.score_pair(prompt, r.get("answer", ""))
        peak = _peak(r)
        fits = r.get("ok") and peak <= cap
        if ws_cap_mb:
            fits = fits and (r.get("peak_rss_mb") or 0) <= ws_cap_mb
        rec = {
            "label": cand.label(), "predicted_mb": round(pred, 1),
            "ok": bool(r.get("ok")), "fits": bool(fits),
            "returncode": r.get("returncode"),
            "peak_rss_mb": r.get("peak_rss_mb"),
            "peak_hwm_mb": r.get("peak_hwm_mb"),
            "peak_vsize_mb": r.get("peak_vsize_mb"),
            "peak_vram_mb": r.get("peak_vram_mb"),
            "gpu_layers": cand.gpu,
            "target": target, "target_peak_mb": round(peak, 1),
            "cap_error": r.get("cap_error"),
            "gen_tps": r.get("gen_tps"),
            "elapsed_s": r.get("elapsed_s"),
            "quality": score,
            "answer": r.get("answer", ""),
            "ctx": cand.ctx, "kv": cand.kv, "mmap": cand.mmap,
            "gpu_layers": cand.gpu,
            "cpu_moe": cand.cpu_moe,
            "batch": cand.batch, "ubatch": cand.ubatch,
            "threads": cand.threads,
            "vram_request_mb": cand.vram_request_mb(info),
            "vram_free_mb": round(free_vram, 1) if free_vram else None,
        }
        attempts.append(rec)
        # Accept the first rung that answers AND respects the budget;
        # with --prefer speed every budget-shaped rung is tried and the
        # fastest accepted one wins - but not to the end: once two rungs
        # are in and a new one falls `speed_slack` behind the best, the
        # rest of the ladder is a downhill walk. (25 candidates on the
        # 35B, ~10 of them expensive runs.)
        if fits and score in (1, None):
            # The first rung pays the page-in of the weights; the engine's
            # own t/s does not, so a cold first rung loses against warm
            # later ones by 2x on an 11 GB MoE (10.1 vs 22.3 t/s measured).
            # Under --prefer speed the accepted rung is re-run once and the
            # better timing wins; peaks keep the worse of the two so the
            # budget stays honest.
            if prefer == "speed" and repeat_accept:
                again = run_bounded(cand, info, bin_path=bin_path,
                                    prompt=prompt, n_predict=n_predict,
                                    cap_mb=cap, ws_cap_mb=ws_cap_mb)
                if again.get("ok"):
                    rec["warm_gen_tps"] = again.get("gen_tps")
                    rec["gen_tps"] = max(rec.get("gen_tps") or 0.0,
                                         again.get("gen_tps") or 0.0)
                    for key in ("peak_rss_mb", "peak_vsize_mb",
                                "peak_vram_mb", "peak_hwm_mb"):
                        rec[key] = max(rec.get(key) or 0.0,
                                       again.get(key) or 0.0)
                    peak = max(peak, _peak(again))
                    rec["target_peak_mb"] = round(peak, 1)
            speed = rec.get("gen_tps") or 0.0
            # Spill detector (Phase B): a rung that asks the card for more
            # than it has, and then decodes at a fraction of the best
            # speed, is the one that silently fell back to shared memory.
            # nvidia-smi cannot see it - both states read ~3800MB - so the
            # speed is the evidence (measured: 512k q8_0 with 30 expert
            # layers on the host loads and decodes at 1.8 t/s instead of
            # 10.1).
            if (speed and best_speed and cand.gpu and free_vram
                    and rec["vram_request_mb"] > free_vram
                    and speed < best_speed * 0.6):
                rec["spill"] = True
                rec["accepted"] = False
                rec["reject_reason"] = (
                    f"VRAM spill: asked {rec['vram_request_mb']:.0f}MB of a "
                    f"{free_vram:.0f}MB card, decode {speed:.1f} t/s vs best "
                    f"{best_speed:.1f} t/s")
                if verbose:
                    print(f"[pc] reject: {rec['reject_reason']}",
                          file=sys.stderr)
                continue
            rec["accepted"] = True
            if verbose:
                print(f"[pc] ACCEPT {cand.label()} "
                      f"target({target})={peak:.0f}MB "
                      f"gen={rec.get('gen_tps')}t/s", file=sys.stderr)
            if prefer != "speed":
                break
            if speed:
                best_speed = max(best_speed, speed)
                accepted_count += 1
            if (accepted_count >= 2 and speed
                    and speed < best_speed * (1.0 - speed_slack)):
                if verbose:
                    print(f"[pc] stop: {speed:.1f} t/s is below "
                          f"{100 * speed_slack:.0f}% of the best "
                          f"{best_speed:.1f} t/s", file=sys.stderr)
                break
            continue
        if verbose:
            if not r.get("ok"):
                why = ("killed by the memory bound (job object)"
                       if cap else "engine refused the config")
            elif not fits:
                why = (f"over budget: peak {r.get('peak_rss_mb'):.0f} "
                       f"> cap {cap}MB")
            else:
                why = f"quality failed ({score})"
            print(f"[pc] reject: {why} "
                  f"(rss={r.get('peak_rss_mb')} quality={score})",
                  file=sys.stderr)

    accepted_all = [a for a in attempts if a.get("accepted")]
    if prefer == "speed" and len(accepted_all) > 1:
        best = max(accepted_all, key=lambda a: a.get("gen_tps") or 0)
        for a in accepted_all:
            if a is not best:
                a["accepted"] = False
        accepted_all = [best]
        if verbose:
            print(f"[pc] prefer=speed: {best['label']} "
                  f"{best.get('gen_tps')}t/s", file=sys.stderr)

    result = {
        "model": model, "bin": bin_path, "prompt": prompt,
        "prefer": prefer,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": {"cores": cores, "available_mb": avail,
                 "gpu": sysinfo.gpu_adapters_registry()},
        "cap_mb": cap, "budget_source": "flag" if budget_mb else "probe",
        "target": target,
        "speed_slack": speed_slack,
        "vram_free_mb": round(free_vram, 1) if free_vram else None,
        "ctx_ladder": ctx_ladder,
        "kv_geometry": {k: info[k] for k in (
            "kv_layers", "kv_measured_at_ctx", "kv_per_token_f16",
            "kv_state_mb", "kv_k_only", "expert_share",
            "dense_per_layer_mb", "expert_per_layer_mb") if k in info},
        "attempts": attempts,
        "accepted": next((a for a in attempts if a.get("accepted")), None),
        "floor_predicted_mb": round(floor_predicted or 0, 1),
        "fits": any(a.get("accepted") for a in attempts),
    }
    if result["accepted"] is None:
        result["advice"] = (
            "Ни один конфиг не поместился. Контекст больше не помогает - "
            "нужен квант поменьше (Q2_K/Q3_K_M) или освободите RAM.")
    try:
        store.save_runtime_profile(
            "windows-pc", model, "llama-cli",
            {"cap_mb": cap, "cores": cores, "host_avail_mb": avail},
            {"attempts": attempts, "accepted": result["accepted"]},
        )
    except Exception:
        pass  # store schema drift must never break the run
    return result


def scan(model: str, *, bin_path: str, prompt: str, n_predict: int = 32,
         ctx_list: tuple[int, ...] = (2048, 1024, 512, 256),
         threads: int | None = None) -> list[dict]:
    """Measured RAM curve across ctx x KV x load-mode. No caps applied."""
    info = gguf.analyze(model)
    probed = device.probe()
    cores = probed["cpu"]["cores"]
    t = threads or max(2, min(cores - 2, 8))
    rows: list[dict] = []
    for ctx in ctx_list:
        for kv in ("f16", "k8v4", "q8_0"):
            for mmap in (False, True):
                cand = Candidate(ctx, kv, mmap=mmap, batch=min(512, ctx),
                                 ubatch=min(128, max(32, ctx // 4)),
                                 threads=t, why="scan")
                r = run_bounded(cand, info, bin_path=bin_path, prompt=prompt,
                                n_predict=n_predict, cap_mb=None)
                rows.append({
                    "ctx": ctx, "kv": kv, "mmap": mmap,
                    "peak_rss_mb": r.get("peak_rss_mb"),
                    "peak_hwm_mb": r.get("peak_hwm_mb"),
                    "peak_vsize_mb": r.get("peak_vsize_mb"),
                    "gen_tps": r.get("gen_tps"),
                    "ok": bool(r.get("ok")),
                    "quality": quality.score_pair(prompt, r.get("answer", "")),
                    "answer": r.get("answer", "")[:120],
                })
                print(f"[scan] ctx={ctx:>5} kv={kv:>4} "
                      f"lm={'mmap' if mmap else 'none'} "
                      f"rss={r.get('peak_rss_mb'):>7} "
                      f"commit={r.get('peak_vsize_mb'):>7} "
                      f"t/s={r.get('gen_tps')} q={r.get('answer', '')[:40]!r}",
                      file=sys.stderr)
    return rows