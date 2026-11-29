"""One-shot patch 7: k8v4 fallback only when KV is a real budget share.

Measured on Qwen2.5-1.5B (ctx 8192): q8_0 839MB / k8v4 1001MB /
f16 981MB - at that KV size the mixed codec is inside the noise and its
q4_0 V-cache halves decode speed, so the auto policy falls back to it
only when the KV cache is a meaningful share of the RAM budget (the
big-KV case it exists for: GigaChat4 at 76 KB/token).
"""
import pathlib

p = pathlib.Path(r"C:\Work\Minerva\minerva\planner.py")
s = p.read_text(encoding="utf-8")

old = '''        if wanted * f16_per_token_mb <= budget_for_kv_mb:
            kv_dtype = "f16"
        else:
            kv_dtype = "k8v4"
'''
new = '''        if wanted * f16_per_token_mb <= budget_for_kv_mb:
            kv_dtype = "f16"
        elif (wanted * gguf.kv_bytes(info, 1, "q8_0") / 1024 / 1024
              > 0.05 * info["size_mb"]):
            # KV is a real share of the budget: the mixed codec's saving
            # beats its speed cost (GigaChat4-class models)
            kv_dtype = "k8v4"
        else:
            kv_dtype = "q8_0"
'''
if s.count(old) != 1:
    raise SystemExit(f"auto branch: {s.count(old)}")
p.write_text(s.replace(old, new), encoding="utf-8")
print("planner patched: k8v4 only when KV is a real budget share")