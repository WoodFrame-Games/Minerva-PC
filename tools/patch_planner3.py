"""One-shot patch 3: auto policy falls back to k8v4 (not plain q8_0)."""
import pathlib

p = pathlib.Path(r"C:\Work\Minerva\minerva\planner.py")
s = p.read_text(encoding="utf-8")

old = '''    # Quality-first policy: keep f16 KV unless the wanted context does not fit.
    if kv_dtype == "auto":
        f16_per_token_mb = gguf.kv_bytes(info, 1, "f16") / 1024 / 1024
        if wanted * f16_per_token_mb <= budget_for_kv_mb:
            kv_dtype = "f16"
        else:
            kv_dtype = "q8_0"
'''
new = '''    # Quality-first policy: keep f16 KV; fall back to magnitude's mixed
    # codec (k8v4) before plain q8_0, then drop the context.
    if kv_dtype == "auto":
        f16_per_token_mb = gguf.kv_bytes(info, 1, "f16") / 1024 / 1024
        if wanted * f16_per_token_mb <= budget_for_kv_mb:
            kv_dtype = "f16"
        else:
            kv_dtype = "k8v4"
'''
if s.count(old) != 1:
    raise SystemExit(f"auto branch: {s.count(old)}")
p.write_text(s.replace(old, new), encoding="utf-8")
print("planner patched: auto KV falls back to k8v4")