"""One-shot patch: transplant magnitude's mixed KV codec into planner."""
import pathlib

p = pathlib.Path(r"C:\Work\Minerva\minerva\planner.py")
s = p.read_text(encoding="utf-8")

old = ('KV_CHOICES = ("auto",) + tuple(gguf.KV_BYTES_PER_ELEM)\n'
       '\n'
       '\n'
       'def estimate_rss_mb(info: dict, ctx: int, kv_dtype: str = "q8_0",\n'
       '                    overhead_mb: int = COMPUTE_OVERHEAD_MB) -> float:\n'
       '    return round(info["size_mb"] + gguf.kv_mb(info, ctx, kv_dtype) + overhead_mb, 1)\n')

new = '''KV_CHOICES = ("auto",) + tuple(gguf.KV_BYTES_PER_ELEM) + ("k8v4",)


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
    return round((gguf.kv_bytes(info, ctx, kv_k)
                  + gguf.kv_bytes(info, ctx, kv_v)) / 2 / 1024 / 1024, 1)


def estimate_rss_mb(info: dict, ctx: int, kv_dtype: str = "q8_0",
                    overhead_mb: int = COMPUTE_OVERHEAD_MB) -> float:
    if kv_dtype == "k8v4":
        kv_mb = kv_mb_mixed(info, ctx, "k8v4")
    else:
        kv_mb = gguf.kv_mb(info, ctx, kv_dtype)
    return round(info["size_mb"] + kv_mb + overhead_mb, 1)
'''

if s.count(old) != 1:
    raise SystemExit(f"pattern count = {s.count(old)}")
p.write_text(s.replace(old, new), encoding="utf-8")
print("planner patched: mixed KV codec")