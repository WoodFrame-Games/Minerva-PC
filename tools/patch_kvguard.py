"""One-shot patch 28: the q4_0 V-cache is unsupported on the GPU path in
this llama.cpp build (gigachat4 hybrid: common_fit_params cannot create a
context -> hard exit). The planner must never propose k8v4 when offloading.
"""
import pathlib

p = pathlib.Path(r"C:\Work\Minerva\minerva\planner.py")
s = p.read_text(encoding="utf-8")
old = '''    # Quality-first policy: keep f16 KV; fall back to magnitude's mixed
    # codec (k8v4) before plain q8_0, then drop the context.
    if kv_dtype == "auto":
'''
new = '''    # Quality-first policy: keep f16 KV; fall back to magnitude's mixed
    # codec (k8v4) before plain q8_0, then drop the context. k8v4 puts a
    # q4_0 V-cache on the GPU path, which this llama.cpp build rejects for
    # gigachat4-class hybrids (common_fit_params fails to create a context),
    # so it is CPU-only.
    if kv_dtype == "auto" and n_gpu_layers:
        pass  # fall through to the q8_0 branch below
    elif kv_dtype == "auto":
'''
if s.count(old) != 1:
    raise SystemExit(f"auto: {s.count(old)}")
s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("planner: k8v4 kept off the GPU path")