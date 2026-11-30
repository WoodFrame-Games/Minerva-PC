"""One-shot patch 10: the tri harness lets the llama legs use any binary."""
import pathlib

p = pathlib.Path(r"C:\Work\Minerva\tools\gpu_probe_shared_tri.py")
s = p.read_text(encoding="utf-8")

pairs = [
    ('def run_llama_cli(flags, n, gpu=False):\n    cmd = [BIN_CPU] + flags',
     'def run_llama_cli(flags, n, gpu=False, binary=None):\n'
     '    cmd = [binary or BIN_CPU] + flags'),
    ('            rows["stock"] = run_llama_cli(\n'
     '                ["-m", args.model, "-p", PROMPT, "-n", str(args.n),\n'
     '                 "-c", "2048"], args.n)',
     '            rows["stock"] = run_llama_cli(\n'
     '                ["-m", args.model, "-p", PROMPT, "-n", str(args.n),\n'
     '                 "-c", "2048"], args.n, binary=args.bin)'),
    ('                rows["minerva"] = run_llama_cli(\n'
     '                    planner.to_flags(cfg, prompt=PROMPT, n_predict=args.n),\n'
     '                    args.n)',
     '                rows["minerva"] = run_llama_cli(\n'
     '                    planner.to_flags(cfg, prompt=PROMPT, n_predict=args.n),\n'
     '                    args.n, binary=args.bin)'),
    ('    ap.add_argument("--device", default="vulkan"',
     '    ap.add_argument("--bin", default=None,\n'
     '                    help="llama-cli binary for the stock/minerva legs "\n'
     '                         "(default: the CPU build)")\n'
     '    ap.add_argument("--device", default="vulkan"'),
]
for old, new in pairs:
    if s.count(old) != 1:
        raise SystemExit(f"pattern {s.count(old)}: {old[:60]!r}")
    s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("harness patched: --bin for llama legs")