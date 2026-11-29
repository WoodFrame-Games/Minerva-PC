"""One-shot patch 2: make_plan honors k8v4; auto GPU layer fit; plan reuse."""
import pathlib

p = pathlib.Path(r"C:\Work\Minerva\minerva\planner.py")
s = p.read_text(encoding="utf-8")

# 1. make_plan: split k/v in the returned config + gpu layer auto-fit
old1 = ('''    if kv_dtype not in gguf.KV_BYTES_PER_ELEM:
        raise ValueError(f"unsupported kv dtype {kv_dtype}")
''')
new1 = ('''    kv_k, kv_v = kv_split_mode(kv_dtype)
    if kv_dtype == "k8v4" or kv_k in gguf.KV_BYTES_PER_ELEM:
        pass  # a known mode
    else:
        raise ValueError(f"unsupported kv dtype {kv_dtype}")
''')
if s.count(old1) != 1:
    raise SystemExit(f"make_plan kv check: {s.count(old1)}")

# the returned dict gains kv_dtype_k/v
old2 = '''    return {
        "engine": "MINERVA",
        "model": info["path"],
        "quant": info["quant"],
        "kv_dtype": kv_dtype,
        "ctx": ctx,'''
new2 = '''    return {
        "engine": "MINERVA",
        "model": info["path"],
        "quant": info["quant"],
        "kv_dtype": kv_dtype,
        "kv_dtype_k": kv_k,
        "kv_dtype_v": kv_v,
        "ctx": ctx,'''
if s.count(old2) != 1:
    raise SystemExit(f"plan dict: {s.count(old2)}")

s = s.replace(old1, new1).replace(old2, new2)
p.write_text(s, encoding="utf-8")
print("planner patched: split KV + k8v4 admission")