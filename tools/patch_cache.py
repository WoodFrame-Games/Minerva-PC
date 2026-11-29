"""One-shot patch 6: cached-plan rung (magnitude's tuning records).

The second run of a model on a host reuses the measured plan instead of
re-deriving one: the cached config becomes the first ladder rung and is
validated live under the cap like any other.
"""
import pathlib

p = pathlib.Path(r"C:\Work\Minerva\minerva\pc_autotune.py")
s = p.read_text(encoding="utf-8")

anchor = "def build_ladder(info: dict, cores: int, *, threads: int | None = None,"
helper = '''def cached_candidate(model: str) -> Candidate | None:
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
        why=f"cached plan ({label})")


'''
if s.count(anchor) != 1:
    raise SystemExit(f"anchor: {s.count(anchor)}")
s = s.replace(anchor, helper + anchor)

# prepend the cached rung in optimize()
old = '''    has_gpu = bool(sysinfo.gpu_adapters_registry())
    ladder = build_ladder(info, cores, threads=threads, max_ctx=max_ctx,
                          gpu=has_gpu)
'''
new = '''    has_gpu = bool(sysinfo.gpu_adapters_registry())
    ladder = build_ladder(info, cores, threads=threads, max_ctx=max_ctx,
                          gpu=has_gpu)
    cached = cached_candidate(model)
    if cached is not None:
        ladder.insert(0, cached)
        if verbose:
            print(f"[pc] cached plan found: {cached.label()}", file=sys.stderr)
'''
if s.count(old) != 1:
    raise SystemExit(f"ladder build: {s.count(old)}")

s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("pc_autotune patched: cached-plan rung")