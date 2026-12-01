"""Context cost model and fitter for long-context plans.

The context ladder is not a guess: the engine prints its own cache
geometry (``llama_kv_cache: size = 36.00 MiB (4096 cells, 8 layers), K
(f16): 36.00 MiB, V (f16): 0.00 MiB``) and MINERVA reads it before it
plans. For GigaChat4 that says 8 of 33 layers carry a cache, MLA keeps
K only, and the price is 9216 bytes per token f16 plus a 50 MB constant
recurrent state - the metadata formula charged 74 KB/token and was 8x
wrong.

What this module answers:

    * what a context costs, in host RAM, VRAM and commit;
    * which codec and placement fit a budget;
    * which contexts are worth trying, largest first.

Placement matters as much as the codec: the KV cache follows the device
that owns its layer, so a layer split puts part of the cache in VRAM and
the rest in host RAM - the only way to spend both pools at once.
"""
from __future__ import annotations

from . import gguf

# measured on this box (2026-11-30, RTX 5060 8 GB, 32 GB RAM):
#   GigaChat4  9216 B/token f16 (K-only, 8 of 33 layers) + 50 MB state
#   Qwen3.6-35B  20480 B/token f16 (10 of 40 layers, K+V) + 63 MB state
STATE_FLOOR_MB = 0.0


def bytes_per_token(info: dict, codec: str = "f16") -> float:
    """Price of one token of context, from the measured geometry."""
    measured = info.get("kv_per_token_f16")
    if measured:
        ratio = {"f16": 2.0, "bf16": 2.0, "q8_0": 1.0, "q4_0": 0.5}.get(codec, 2.0)
        return measured * ratio / 2.0
    return float(gguf.kv_bytes(info, 1, codec))


def cache_mb(info: dict, ctx: int, codec: str = "f16") -> float:
    """KV cache size for a context, without the constant state."""
    return round(bytes_per_token(info, codec) * ctx / 1024 / 1024, 1)


def state_mb(info: dict) -> float:
    return round(float(info.get("kv_state_mb") or STATE_FLOOR_MB), 1)


def total_kv_mb(info: dict, ctx: int, codec: str = "f16") -> float:
    return round(cache_mb(info, ctx, codec) + state_mb(info), 1)


def ctx_affordable(info: dict, budget_mb: float, codec: str = "f16") -> int:
    """Largest context whose cache fits a byte budget."""
    per_token = bytes_per_token(info, codec)
    if per_token <= 0:
        return 0
    room = budget_mb - state_mb(info)
    if room <= 0:
        return 0
    return int(room * 1024 * 1024 / per_token)


def fit_context(info: dict, *, vram_budget_mb: float,
                commit_budget_mb: float | None = None,
                host_budget_mb: float | None = None,
                model_ctx: int | None = None,
                want_ctx: int | None = None,
                prefer: str = "context",
                codecs: tuple[str, ...] = ("f16", "q8_0", "q4_0")) -> dict:
    """Pick the context, codec and placement that fit the budget.

    want_ctx given: the context is fixed and the finest codec that fits
        it wins (interactive mode: f16 at 32k over q4_0 at 1M). If even
        the coarsest codec does not fit, the context shrinks to what it
        does.
    prefer "context": the largest context wins, then the finest codec
        that reaches it (a 1M context at q4_0 beats a 700k context at
        q8_0 when the user asked for a 1M context).
    prefer "quality": the finest codec wins, then the largest context
        it still fits.
    """
    ceiling = int(model_ctx or info.get("context_length") or 0)
    if want_ctx:
        ceiling = min(ceiling, int(want_ctx))
    best: dict | None = None
    for codec in codecs:
        budget = vram_budget_mb
        if commit_budget_mb is not None:
            budget = min(budget, commit_budget_mb)
        if host_budget_mb is not None:
            budget = min(budget, host_budget_mb)
        ctx = min(ceiling, ctx_affordable(info, budget, codec))
        if ctx <= 0:
            continue
        cand = {
            "ctx": ctx,
            "codec": codec,
            "cache_mb": cache_mb(info, ctx, codec),
            "state_mb": state_mb(info),
            "total_kv_mb": total_kv_mb(info, ctx, codec),
            "bytes_per_token": bytes_per_token(info, codec),
            "vram_budget_mb": vram_budget_mb,
        }
        if best is None:
            best = cand
            continue
        if prefer == "quality":
            better = (codecs.index(codec) < codecs.index(best["codec"])
                      or (codec == best["codec"] and cand["ctx"] > best["ctx"]))
        else:
            better = (cand["ctx"] > best["ctx"]
                      or (cand["ctx"] == best["ctx"]
                          and codecs.index(codec) < codecs.index(best["codec"])))
        if better:
            best = cand
    return best or {"ctx": 0, "codec": codecs[-1], "cache_mb": 0.0,
                    "state_mb": state_mb(info), "total_kv_mb": state_mb(info),
                    "bytes_per_token": bytes_per_token(info, codecs[-1]),
                    "vram_budget_mb": vram_budget_mb}


def ctx_ladder(info: dict, contexts: tuple[int, ...] = (32768, 65536,
                                                         131072, 262144,
                                                         524288, 1048576),
               codec: str = "q8_0") -> list[dict]:
    """Contexts worth trying, largest first, with their measured price."""
    rows = []
    for ctx in sorted(contexts, reverse=True):
        rows.append({
            "ctx": ctx,
            "codec": codec,
            "cache_mb": cache_mb(info, ctx, codec),
            "total_kv_mb": total_kv_mb(info, ctx, codec),
            "bytes_per_token": bytes_per_token(info, codec),
        })
    return rows


def plan_context(info: dict, *, free_vram_mb: float, reserve_mb: float = 1200.0,
                 model_ctx: int | None = None, want_ctx: int | None = None,
                 prefer: str = "context",
                 codecs: tuple[str, ...] = ("f16", "q8_0", "q4_0")) -> dict:
    """Co-solve the cache size and the expert split against one VRAM pool.

    The cache and the experts compete for the same card: the KV lives
    where its layer lives, and the expert layers are what make a MoE
    fast. For a given context the plan says how many expert layers can
    stay on the device at all - measured on GigaChat4: 512k at q8_0 with
    30 expert layers on the host loads, but the card spills and decode
    drops from 10.1 to 1.8 t/s; with every expert on the host (cmoe) the
    same context runs at 10.1 t/s.
    """
    layers = int(info.get("layers") or 0)
    dense_total = (info.get("dense_per_layer_mb") or 0.0) * layers
    expert_per = info.get("expert_per_layer_mb") or 0.0
    ceiling = int(model_ctx or info.get("context_length") or 0)
    if want_ctx:
        ceiling = min(ceiling, int(want_ctx))
    best: dict | None = None
    for codec in codecs:
        budget = max(0.0, free_vram_mb - reserve_mb - dense_total)
        ctx = min(ceiling, ctx_affordable(info, budget, codec))
        if ctx <= 0:
            continue
        kv_mb = total_kv_mb(info, ctx, codec)
        room = free_vram_mb - reserve_mb - dense_total - kv_mb
        x = int(room / expert_per) if expert_per > 0 else 0
        x = max(0, min(layers, x))
        cand = {
            "ctx": ctx,
            "codec": codec,
            "cache_mb": kv_mb,
            "state_mb": state_mb(info),
            "bytes_per_token": bytes_per_token(info, codec),
            "expert_layers_gpu": x,
            "cpu_moe": layers - x,
            "vram_needed_mb": round(reserve_mb + dense_total + kv_mb
                                    + x * expert_per, 1),
            "free_vram_mb": round(free_vram_mb, 1),
        }
        if best is None:
            best = cand
            continue
        if prefer == "quality":
            better = (codecs.index(codec) < codecs.index(best["codec"])
                      or (codec == best["codec"] and cand["ctx"] > best["ctx"]))
        else:
            better = (cand["ctx"] > best["ctx"]
                      or (cand["ctx"] == best["ctx"]
                          and codecs.index(codec) < codecs.index(best["codec"])))
        if better:
            best = cand
    return best or {"ctx": 0, "codec": codecs[-1], "cache_mb": 0.0,
                    "state_mb": state_mb(info), "bytes_per_token":
                    bytes_per_token(info, codecs[-1]),
                    "expert_layers_gpu": 0, "cpu_moe": layers,
                    "vram_needed_mb": round(free_vram_mb, 1),
                    "free_vram_mb": round(free_vram_mb, 1)}
