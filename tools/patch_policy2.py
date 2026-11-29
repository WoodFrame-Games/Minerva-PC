"""One-shot patch 8: k8v4 engages when its absolute saving clears a floor."""
import pathlib

p = pathlib.Path(r"C:\Work\Minerva\minerva\planner.py")
s = p.read_text(encoding="utf-8")

old = '''        elif (wanted * gguf.kv_bytes(info, 1, "q8_0") / 1024 / 1024
              > 0.05 * info["size_mb"]):
            # KV is a real share of the budget: the mixed codec's saving
            # beats its speed cost (GigaChat4-class models)
            kv_dtype = "k8v4"
        else:
            kv_dtype = "q8_0"
'''
new = '''        elif kv_mb_mixed(info, wanted, "k8v4") < (
                gguf.kv_mb(info, wanted, "q8_0") - 64.0):
            # the mixed codec's absolute KV saving clears 64 MB: worth its
            # slower q4_0 V path (large-ctx, large-KV-per-token models)
            kv_dtype = "k8v4"
        else:
            kv_dtype = "q8_0"
'''
if s.count(old) != 1:
    raise SystemExit(f"guard: {s.count(old)}")
p.write_text(s.replace(old, new), encoding="utf-8")
print("planner patched: k8v4 engages past a 64MB absolute saving")