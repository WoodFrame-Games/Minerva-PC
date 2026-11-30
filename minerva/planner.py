"""Memory optimizer + adaptive parameter chooser.

Core idea: keep the model mmap'd (only touched pages become RSS), quantize
the KV cache to q8_0, cap the context to what the *available RAM* can really
hold (swap is never counted), and pick thread/batch sizes from the CPU probe.
"""
from __future__ import annotations

from . import gguf

HOST_COMPUTE_MB = 32      # measured: "Vulkan_Host compute buffer size = 20-30 MiB"
DEVICE_COMPUTE_MB = 410   # measured: "Vulkan0 compute buffer size = 262-401 MiB"
COMPUTE_OVERHEAD_MB = HOST_COMPUTE_MB  # alias: the host-side graph charge
# Resident share of a memory-mapped file after a run. Measured on this box
# (20 ms sampler, ctx 4096, warm): GigaChat4 -ncmoe 30 14777/22176 = 0.67,
# Qwen3.6-35B -ncmoe 30 6234/10989 = 0.57, -ngl 18 8343/10989 = 0.76.
# Pages nobody touches never become RSS; the spread is which experts the
# token stream happened to route through.
MMAP_RESIDENT = 0.70
MIN_CONTEXT = 128
DEFAULT_RESERVE_MB = 256
DEFAULT_SAFETY = 0.90
KV_CHOICES = ("auto",) + tuple(gguf.KV_BYTES_PER_ELEM) + ("k8v4",)


def kv_split_mode(kv: str) -> tuple[str, str]:
    """A KV choice names K's dtype; V follows it unless mixed.

    "k8v4" is magnitude's affine codec transplanted: K q8_0, V q4_0.
    """
    if kv == "k8v4":
        return "q8_0", "q4_0"
    if kv in gguf.KV_BYTES_PER_ELEM:
        return kv, kv
    return "f16", "f16"


def kv_mb_mixed(info: dict, ctx: int, kv: str) -> float:
    kv_k, kv_v = kv_split_mode(kv)
    return round(gguf.kv_bytes_mixed(info, ctx, kv_k, kv_v) / 1024 / 1024, 1)


def estimate_rss_mb(info: dict, ctx: int, kv_dtype: str = "q8_0",
                    overhead_mb: int | None = None, *,
                    mmap: bool = False,
                    resident: float | None = None,
                    kv_on_host: bool = True) -> float:
    """Predicted host RSS.

    `mmap` prices the weights at their measured resident share instead of
    the whole file: a 22 GB MoE reports 23170 MB by file size and sits at
    14172 MB live, which is why its context used to be capped 12x early.
    `-lm none` (mmap=False) keeps the full file charge - staged weights are
    anonymous memory, all of it resident.
    """
    fraction = (MMAP_RESIDENT if resident is None else resident) if mmap else 1.0
    weights_mb = info["size_mb"] * fraction
    if kv_dtype == "k8v4":
        kv_mb = kv_mb_mixed(info, ctx, "k8v4")
    else:
        kv_mb = gguf.kv_mb(info, ctx, kv_dtype)
    state_mb = (info.get("kv_state_mb") or 0.0) if kv_on_host else 0.0
    overhead = COMPUTE_OVERHEAD_MB if overhead_mb is None else overhead_mb
    return round(weights_mb + kv_mb + state_mb + overhead, 1)


def kv_cache_table(info: dict, ctx_list: tuple[int, ...] = (512, 1024, 2048, 4096, 8192)) -> list[dict]:
    """KV-cache management report: how much each context really costs."""
    return [
        {
            "ctx": c,
            "f16_mb": gguf.kv_mb(info, c, "f16"),
            "q8_0_mb": gguf.kv_mb(info, c, "q8_0"),
            "q4_0_mb": gguf.kv_mb(info, c, "q4_0"),
        }
        for c in ctx_list
        if c <= info.get("context_length", c)
    ]


def per_layer_mb(info: dict) -> float:
    """Average weight MB per block (the device-room planning unit)."""
    return info["size_mb"] / max(1, info.get("layers") or 1)


KV_CODEC_LADDER = ("f16", "q8_0", "k8v4", "q4_0")


def kv_codec_mb(info: dict, ctx: int, codec: str) -> float:
    """KV cache size in MB for a codec ('k8v4' = K q8_0, V q4_0)."""
    if codec == "k8v4":
        return kv_mb_mixed(info, ctx, "k8v4")
    return gguf.kv_mb(info, ctx, codec)


def fit_kv_codec(info: dict, ctx: int, room_mb: float) -> str:
    """The most precise KV codec whose cache fits `room_mb`.

    Measured on Qwen2.5-1.5B at ctx 262144 (model offloaded): f16 dies
    (7.2GB cache > room), q8_0 fits at 3.6GB, k8v4 at 2.7GB, q4_0 at
    1.8GB. Quality-first: take the first that fits.
    """
    for codec in KV_CODEC_LADDER:
        if kv_codec_mb(info, ctx, codec) <= room_mb:
            return codec
    return "q4_0"  # the floor: the smallest cache we speak


def vram_plan(info: dict, ctx: int, kv: str, *, vram_budget_mb: float,
              kv_offload: bool = True, reserve_mb: int = 1200,
              kv_first: bool = True) -> dict:
    """Fit the offload layer count and the KV placement to a VRAM budget.

    Layers fit the budget after a workspace reserve; the KV cache moves
    to the host (`-nkvo`) when it does not fit beside the layers, so a
    small VRAM budget degrades weights first, KV last.
    """
    from . import sysinfo

    rows = sysinfo.gpu_adapters_registry()
    if not rows:
        return {"n_gpu_layers": 0, "kv_offload": False,
                "est_vram_mb": 0.0, "reason": "no adapter"}
    total = sum(a["dedicated_mb"] for a in rows)
    used = sysinfo.gpu_used_mb() or 0.0
    room = max(0.0, min(vram_budget_mb, total - used) - reserve_mb)
    # the recurrent state (DeltaNet/SSM) rides with the cache: 50 MB on
    # GigaChat4, 63 MB on qwen35moe, constant in context length
    state_mb = float(info.get("kv_state_mb") or 0.0)
    per_layer = per_layer_mb(info)
    if kv_first:
        # The cache is the context's price and belongs on the fastest
        # memory; the layers take the remainder.
        kv = fit_kv_codec(info, ctx, max(0.0, room - state_mb))
        kv_mb = kv_codec_mb(info, ctx, kv)
        if kv_mb + state_mb > room:
            kv_offload = False
            layers = int(room / per_layer) if per_layer else 0
        else:
            room -= kv_mb + state_mb
            layers = int(room / per_layer) if per_layer else 0
    else:
        # Layers first, cache in the remainder: on MoE the expert layers
        # are the speed, and the cache is cheap per token; measured 22.2
        # vs 18 layers on Qwen3.6-35B-A3B -> 18.9 vs 5.7 t/s.
        layers = int(room / per_layer) if per_layer else 0
        kv = fit_kv_codec(info, ctx,
                          max(0.0, room - layers * per_layer - state_mb))
        kv_mb = kv_codec_mb(info, ctx, kv)
        if kv_mb + state_mb > room - layers * per_layer:
            kv_offload = False
            kv = "q4_0"
            kv_mb = 0.0
            state_mb = 0.0
    if layers <= 0:
        kv_offload = False  # no room for anything: KV follows to the host
        state_mb = 0.0
    return {
        "n_gpu_layers": max(0, layers),
        "kv_offload": kv_offload,
        "kv_codec": kv if kv_offload else "q4_0",
        "est_vram_mb": round(max(0.0, layers * per_layer)
                              + (kv_mb + state_mb if kv_offload else 0), 1),
        "budget_mb": vram_budget_mb,
        "reason": f"{max(0, layers)} layers x {per_layer:.0f}MB"
                  + (f" + KV {kv}" if kv_offload else " (KV on host)"),
    }


WORKSPACE_MB = 700  # measured compute-graph reservation at ub<=128


def commit_plan(info: dict, ctx: int, *, budget_mb: float,
                vram_free_mb: float | None = None) -> dict:
    """Plan for a commit budget: nothing anonymous unless it must be.

    Returns the load mode, KV codec and placement that keep the host's
    private charge inside `budget_mb`.
    """
    # 1. weights: mmap first (file pages are not commit); -lm none only
    #    when the budget still has room for the staging copy. The staging
    #    copy is anonymous and fully charged, so it is priced at full size.
    plan = {"kv_placement": "device", "kv_codec": "f16",
            "load_mode": "mmap", "est_commit_mb": WORKSPACE_MB,
            "est_workspace_mb": WORKSPACE_MB}
    room = budget_mb - WORKSPACE_MB
    # 2. KV on the device if the adapter has room beside the compute
    #    buffer (measured 262-401 MB); else host by codec
    kv_on_device = False
    if vram_free_mb is not None:
        for codec in ("f16", "q8_0", "k8v4", "q4_0"):
            if kv_codec_mb(info, ctx, codec) <= max(
                    0.0, vram_free_mb - DEVICE_COMPUTE_MB):
                plan.update(kv_placement="device", kv_codec=codec,
                            est_commit_mb=WORKSPACE_MB)
                kv_on_device = True
                break
    if not kv_on_device:
        # host KV: the smallest codec that fits the commit budget
        chosen = "q4_0"
        for codec in ("q8_0", "k8v4", "q4_0"):
            if kv_codec_mb(info, ctx, codec) <= room:
                chosen = codec
                break
        state_mb = float(info.get("kv_state_mb") or 0.0)
        plan.update(kv_placement="host", kv_codec=chosen,
                    est_commit_mb=round(WORKSPACE_MB + state_mb
                                        + kv_codec_mb(info, ctx, chosen), 1))
    # 3. staged loading only if the budget explicitly absorbs it
    if budget_mb >= info["size_mb"] * 2 and room > info["size_mb"]:
        plan["load_mode"] = "none"  # -lm none when the budget is generous
        plan["est_commit_mb"] = round(plan["est_commit_mb"]
                                      + info["size_mb"], 1)
    return plan


def make_plan(info: dict, mem: dict, cpu: dict, *,
              ctx_request: int | None = None,
              kv_dtype: str = "q8_0",
              threads: int | None = None,
              flash_attn: bool = True,
              mmap: bool = False,
              safety: float = DEFAULT_SAFETY,
              reserve_mb: int = DEFAULT_RESERVE_MB,
              overhead_mb: int = COMPUTE_OVERHEAD_MB) -> dict:
    """Build an adaptive llama.cpp configuration for the current RAM state."""
    usable_mb = max(0.0, (mem.get("available_mb", 0) - reserve_mb) * safety)
    weights_mb = info["size_mb"] * (MMAP_RESIDENT if mmap else 1.0)
    budget_for_kv_mb = usable_mb - weights_mb - overhead_mb
    if weights_mb >= usable_mb:
        raise MemoryError(
            f"weights {weights_mb:.0f} MB alone exceed usable "
            f"{usable_mb:.0f} MB: context size cannot help"
        )
    if budget_for_kv_mb <= 0:
        raise MemoryError(
            f"buffers/overhead do not fit: {usable_mb:.0f} MB usable after "
            f"{weights_mb:.0f} MB weights; context reduction will not help"
        )

    model_ctx = info.get("context_length", 0) or 4096
    wanted = ctx_request or model_ctx

    # Quality-first policy: keep f16 KV; fall back to magnitude's mixed
    # codec (k8v4) before plain q8_0, then drop the context.
    if kv_dtype == "auto":
        f16_per_token_mb = gguf.kv_bytes(info, 1, "f16") / 1024 / 1024
        if wanted * f16_per_token_mb <= budget_for_kv_mb:
            kv_dtype = "f16"
        elif kv_mb_mixed(info, wanted, "k8v4") < (
                gguf.kv_mb(info, wanted, "q8_0") - 64.0):
            # the mixed codec's absolute KV saving clears 64 MB: worth its
            # slower q4_0 V path (large-ctx, large-KV-per-token models)
            kv_dtype = "k8v4"
        else:
            kv_dtype = "q8_0"
    kv_k, kv_v = kv_split_mode(kv_dtype)
    if kv_dtype == "k8v4" or kv_k in gguf.KV_BYTES_PER_ELEM:
        pass  # a known mode
    else:
        raise ValueError(f"unsupported kv dtype {kv_dtype}")

    per_token_mb = gguf.kv_bytes(info, 1, kv_dtype) / 1024 / 1024
    if per_token_mb <= 0:
        raise ValueError("model has unusable KV geometry")
    max_ctx = int(budget_for_kv_mb / per_token_mb)
    ctx = max(MIN_CONTEXT, min(wanted, model_ctx, max_ctx))

    cores = max(1, int(cpu.get("cores", 4)))
    # Leave a core or two for Android/Termux housekeeping.
    thread_cap = max(2, cores - 2) if cores > 2 else cores
    chosen_threads = min(threads or thread_cap, cores)

    batch = min(512, max(128, ctx // 4))
    ubatch = min(128, batch)

    return {
        "engine": "MINERVA",
        "model": info["path"],
        "quant": info["quant"],
        "kv_dtype": kv_dtype,
        "kv_dtype_k": kv_k,
        "kv_dtype_v": kv_v,
        "ctx": ctx,
        "max_ctx_allowed": max_ctx,
        "model_ctx": model_ctx,
        "threads": chosen_threads,
        "threads_batch": chosen_threads,
        "batch": batch,
        "ubatch": ubatch,
        "flash_attn": flash_attn,
        "mmap": mmap,
        "safety": safety,
        "reserve_mb": reserve_mb,
        "overhead_mb": overhead_mb,
        "estimated_rss_mb": estimate_rss_mb(info, ctx, kv_dtype, overhead_mb,
                                            mmap=mmap),
        "estimated_kv_mb": gguf.kv_mb(info, ctx, kv_dtype),
        "estimated_kv_state_mb": round(info.get("kv_state_mb") or 0.0, 1),
        "ram_budget_mb": round(usable_mb, 1),
        "warnings": [] if ctx >= wanted else [
            f"context reduced {wanted} -> {ctx} to fit {usable_mb:.0f} MB budget"
        ],
    }


def baseline_config(info: dict, *, threads: int = 4) -> dict:
    """Stock-style llama.cpp settings used as the comparison baseline."""
    return {
        "engine": "baseline",
        "model": info["path"],
        "quant": info["quant"],
        "kv_dtype": "f16",
        "ctx": info.get("context_length", 4096),
        "threads": threads,
        "threads_batch": threads,
        "batch": 512,
        "ubatch": 512,
        "flash_attn": False,
        "mmap": True,
        "estimated_rss_mb": estimate_rss_mb(
            info, info.get("context_length", 4096), "f16", mmap=True
        ),
        "warnings": [],
    }


def _moe_flags(config: dict) -> list[str]:
    """MoE placement: experts stay on the host, dense/attention go to the
    device. Layer-splitting (-ngl N) partitions *every* tensor of a layer,
    including its experts, so a 274 MB/layer MoE wastes VRAM on expert rows
    it uses 8 of; -ncmoe splits by tensor role instead.

    Measured on Qwen3.6-35B-A3B IQ2_M (ctx 4096): -ngl 18 -> 16.9 t/s at
    8443 MB RSS / 4994 MB VRAM; -ngl 99 -ncmoe 24 -> 28.9 t/s at 8358 MB
    RSS / 5487 MB VRAM. GigaChat4-37B-A4B: -ngl 9 -> 9.5 t/s, -cmoe ->
    11.8 t/s at 54% less commit, -ncmoe 30 -> 13.2 t/s.
    """
    if config.get("cpu_moe"):
        return ["-cmoe"] if config["cpu_moe"] is True \
            else ["-ncmoe", str(int(config["cpu_moe"]))]
    return []


def to_flags(config: dict, *, prompt: str, n_predict: int = 64,
             single_turn: bool = True) -> list[str]:
    """Translate a plan into llama-cli arguments."""
    flags = [
        "-m", config["model"],
        "-p", prompt,
        "-n", str(n_predict),
        "-t", str(config.get("threads", 4)),
        "-tb", str(config.get("threads_batch", config.get("threads", 4))),
        "-c", str(config["ctx"]),
        "-b", str(config.get("batch", 512)),
        "-ub", str(config.get("ubatch", 128)),
        "--no-warmup",
        "-lm", "mmap" if config.get("mmap", True) else "none",
        "--temp", "0",
        "-s", str(config.get("seed", 42)),
    ]
    if single_turn:
        flags.append("-st")
    flags += ["-fa", "on" if config.get("flash_attn") else "off"]
    # mixed KV codec (magnitude's affine-k8v4 idea, llama.cpp as
    # separate -ctk/-ctv): K keeps more precision than V
    kv_k = config.get("kv_dtype_k", "f16")
    kv_v = config.get("kv_dtype_v", "f16")
    if kv_k != "f16":
        flags += ["--cache-type-k", kv_k]
    if kv_v != "f16":
        flags += ["--cache-type-v", kv_v]
    if config.get("n_gpu_layers"):
        flags += ["-ngl", str(config["n_gpu_layers"])]
    flags += _moe_flags(config)
    if config.get("no_thinking"):
        # newer Qwen MoE models spend the budget in a reasoning block by
        # default; disable it for the run
        flags += ["--chat-template-kwargs", "enable_thinking=false"]
    if config.get("kv_offload") is False:
        flags += ["-nkvo"]
    return flags


def to_server_flags(config: dict, *, port: int, host: str = "127.0.0.1") -> list[str]:
    """Translate a plan into llama-server arguments."""
    flags = [
        "-m", config["model"],
        "-c", str(config["ctx"]),
        "-t", str(config.get("threads", 4)),
        "-tb", str(config.get("threads_batch", config.get("threads", 4))),
        "-b", str(config.get("batch", 512)),
        "-ub", str(config.get("ubatch", 128)),
        "-np", "1",
        "--host", host,
        "--port", str(port),
        "--no-webui",
        "-lm", "mmap" if config.get("mmap", True) else "none",
        "-fa", "on" if config.get("flash_attn") else "off",
        "--temp", "0",
        "-s", str(config.get("seed", 42)),
    ]
    kv = config.get("kv_dtype", "f16")
    if kv not in ("f16", "auto"):
        flags += ["-ctk", kv, "-ctv", kv]
    if config.get("n_gpu_layers"):
        flags += ["-ngl", str(config["n_gpu_layers"])]
    flags += _moe_flags(config)
    if config.get("kv_offload") is False:
        flags += ["-nkvo"]
    return flags
