# MINERVA

Low-RAM LLM runtime helper for **Android / Termux (ARM64, no root)**.

Goal: run the same GGUF model with **less RAM** than stock llama.cpp,
without losing material quality or speed. Swap is never counted as RAM.
No cgroups, no root, no CUDA/NVIDIA assumptions.

## Device profile (Stage 1)

- POCO X6 Pro (24095PCADG), Android 14 / SDK 34, Termux, no root
- ARM64, 5-8 CPUs online depending on hotplug; features: `asimdhp`, `asimddp`,
  `aes`, `pmull`, `sha2`, `crc32`, `lrcpc` (no SVE)
- RAM ~7.3 GB total, `MemAvailable` 2.1-3.5 GB during tests, swap 6 GB
  (excluded from the budget)
- clang 21.1.8, cmake 4.5.1, Python 3.14.10, Git 2.56.1
- llama.cpp built locally with `-march=armv8.2-a+fp16+dotprod`
  (`Clang 21.1.8 for Android aarch64`, version 1.1.0-dev)
- Local launcher uses `_exit()` to avoid a bionic static-destructor segfault
  on exit (patch lives in `patches/llama_cli_exit.patch`, applied by `build_llama.sh`)

## Modules

| Module | Role |
|--------|------|
| `minerva/probe.py` | Device profiler: RAM (`MemAvailable`), ARM features, tools, disk, RLIMITs |
| `minerva/gguf.py` | GGUF header/KV/tensor analyzer; exact parameter count, `llama_ftype`, KV geometry |
| `minerva/planner.py` | Memory optimizer + adaptive params: context cap, KV mode (`auto`/`f16`/`q8_0`), flash attention, `-lm none`, threads, batches |
| `minerva/runner.py` | Runs `llama-cli`; samples real `VmRSS`/`VmHWM`/`VmPeak`; parses throughput; optional `RLIMIT_AS` cap |
| `minerva/store.py` | SQLite results (`probes`, `plans`, `runs`) |
| `minerva/quality.py` | Keyword probe per prompt, detects substantial quality loss |
| `minerva/experiments.py` | Stage 4: engine comparison, quantization, auto-tune, memory-pressure test |
| `minerva/cli.py` | CLI |

## Quality probe

A rough smoke test, not a benchmark. Two different paths:

- **Arithmetic prompts:** strict answer grammar. A bare number/fraction,
  optionally with a short intro ("The answer is:", "The result is", "Ответ:")
  or the echoed expression, is graded 1/0. Free-form text that contains
  numbers but is not parseable returns `None` (unknown); an answer with no
  digits at all is graded 0 (broken model/quantization). Thousands and
  decimals: "2,000" is 2000, "0,001" is 0.001.
- **All other prompts:** keyword matching, heuristic only. Explicit negation
  ("It is not Paris") is graded 0, but false positives are still possible —
  this is not a measure of intelligence.

`None` does not trigger a retry or reject a config. Reports show how many
answers were actually graded, e.g. `1 (1/4)`.

## Simple product commands

```bash
~/minerva/bin/minerva run ~/models/model.gguf            # no flags needed
~/minerva/bin/minerva serve ~/models/model.gguf --port 8080   # слушает только 127.0.0.1
~/minerva/bin/minerva doctor
~/minerva/bin/minerva context save dialogue.json -p "hello"
~/minerva/bin/minerva context prompt dialogue.json -p "next"
~/minerva/bin/minerva share        # sanitized measurements (no paths)
```

`v3`-`v7` are experimental: set `MINERVA_EXPERIMENTAL=1` to use them.
If a model does not fit, MINERVA says so and suggests `--ctx 1024` or a
smaller quantization.

Raw evidence: `evidence/single_param.csv` (5 repeats, one flag changed) and
`evidence/long_dialogue.csv` (memory pressure + process kill/restart).
Regenerate with `python3 tools/evidence_single_param.py` and
`python3 tools/long_dialogue.py`.

## Tests

```bash
cd ~/minerva
python3 -m unittest discover -s tests -v
```

No model files or network are required; tests use synthetic GGUF files in a
temporary directory and an isolated SQLite database.

## Install / build

```bash
bash ~/minerva/build_llama.sh      # clang + cmake, ARM64 fp16/dotprod
chmod +x ~/minerva/bin/minerva
~/minerva/bin/minerva --version
```

The locally built binary in `~/minerva/llama.cpp/build/bin/llama-cli` is
preferred over the Termux `llama-cpp` package.

## Usage

```bash
M=~/minerva/bin/minerva
MODEL=~/models/qwen2.5-1.5b-instruct-Q4_K_M.gguf

$M probe
$M analyze $MODEL
$M plan $MODEL --ctx 2048 --kv auto
$M run $MODEL -p "Explain why the sky is blue" --ctx 2048

# Stage 4
$M bench engines $MODEL --ctx 2048 --threads 4 --prompts 6
$M bench quants ~/models/qwen2.5-1.5b-instruct-q2_k.gguf \
                ~/models/qwen2.5-1.5b-instruct-Q4_K_M.gguf \
                ~/models/qwen2.5-1.5b-instruct-q5_k_m.gguf \
                ~/models/qwen2.5-1.5b-instruct-q8_0.gguf
$M bench tune $MODEL
$M bench pressure $MODEL
$M report
```

## How RAM is saved

1. **`-lm none`** — avoids keeping both a file mapping and a weight buffer.
   On Qwen2.5-1.5B this alone cut RSS by ~850 MB (2065 -> 1190 MB).
2. **Context cap from real `MemAvailable`** — no swap, no cgroups.
   Baseline default context is 32768; MINERVA uses 2048.
3. **Quality-first KV policy (`auto`)** — keep `f16` KV if it fits; only fall
   back to `q8_0` when the requested context cannot fit. Testing showed
   `q8_0` KV changed one answer ("H2O" -> "universal solvent"), so it is
   no longer the default.
4. **Flash attention** (`-fa on`) and tuned `-b`/`-ub`.
5. **Adaptive thread count** from the CPU probe; auto-tuner can search
   `KV x FA x threads` and save the winning plan.

## Results (Qwen2.5-1.5B-Instruct Q4_K_M, 6 prompts, seed 42, temp 0)

| Engine | median RSS | median gen t/s | quality |
|--------|-----------:|---------------:|--------:|
| Stock llama.cpp (ctx 32768, f16 KV, mmap) | 2680.1 MB | 7.25 | 1.00 |
| MINERVA (ctx 2048, f16 KV, `-lm none`, FA) | **1189.2 MB** | **8.15** | **1.00** |

- **RAM: -1490.9 MB (-55.6%)** in this run
- Speed: +0.90 t/s (+12.4%) in this run; across runs the delta ranged
  **-32% … +38%** (CPU hotplug/thermal), so this is NOT a guaranteed speedup
- Quality: unchanged (6/6)

Caveat: the RAM saving mixes two effects - `-lm none` (removes duplicate
weight mapping) and the context reduction 32768 → 2048 (smaller KV cache).
They must not be attributed to a single flag. The 0.85 mmap surcharge in the
analytic predictor was calibrated on Qwen2.5 measurements only and is a
conservative heuristic, not a universal constant.

Architecture note: MINERVA has accumulated several orchestration layers on top
of a core win that mostly comes from one flag (`-lm none`) plus context sizing.
The layers are optional; `minerva run` / `analyze` remain the simple path.

Quantization comparison under the MINERVA policy (4 prompts):

| Quant | model file | median RSS | median t/s | quality |
|-------|-----------:|-----------:|-----------:|--------:|
| Q2_K | 718 MB | 812.7 MB | 7.05 | 1.00 |
| Q4_K_M | 1066 MB | 1158.2 MB | 5.85 | 1.00 |
| Q5_K_M | 1226 MB | 1320.6 MB | 6.55 | 1.00 |
| Q8_0 | 1807 MB | 1899.8 MB | 3.70 | 1.00 |

Auto-tune best on this device: `f16`, FA off, 2 threads, ctx 1024
(10.4 t/s, ~2060 MB before applying `-lm none`).

Memory-pressure test via child-only `RLIMIT_AS`: calibrated cap 4636 MB
(MINERVA VmPeak 4436 MB, baseline VmPeak 8541 MB). Baseline failed to
start; MINERVA answered correctly.

## MINERVA 2.0 validation

Full protocol and results (same-context comparison, 200 quality tests x 5
repeats, TTFT/prefill/decode, cold vs warm, 5 GGUF models, 120 s soak,
peak-RAM predictor, safe-context detection and mode selection):
see `VALIDATION.md`.

```bash
~/minerva/bin/minerva validate samectx --ctx 2048 --repeats 5
~/minerva/bin/minerva validate models --ctx 1024 --repeats 5 --prompts 3
~/minerva/bin/minerva validate quality --model ~/models/SmolLM2-135M-Instruct-Q4_K_M.gguf --n 200
~/minerva/bin/minerva validate timings --model ~/models/qwen2.5-1.5b-instruct-Q4_K_M.gguf --repeats 5
~/minerva/bin/minerva validate soak --duration 120
~/minerva/bin/minerva validate predict
~/minerva/bin/minerva validate safe-ctx
~/minerva/bin/minerva validate select
~/minerva/bin/minerva validate report
```

## MINERVA 3.0 — adaptive inference

Dynamic resource monitoring, RAM budget recalculation, bounded-restart OOM
guard, leakage-free peak-RAM predictor, unfamiliar-model checks and a long-run
stability suite. See `VALIDATION3.md`.

```bash
M=~/minerva/bin/minerva
$M v3 monitor
$M v3 budget --model ~/models/qwen2.5-1.5b-instruct-Q4_K_M.gguf
$M v3 preflight
$M v3 run --model ~/models/qwen2.5-1.5b-instruct-Q4_K_M.gguf -p "What is 2+2?"
$M v3 predict-eval
$M v3 unfamiliar --prompts 2 --repeats 1
$M v3 compare --model ~/models/qwen2.5-1.5b-instruct-Q4_K_M.gguf --ctx 2048 --prompts 3 --repeats 5
$M v3 stress --model ~/models/SmolLM2-135M-Instruct-Q4_K_M.gguf --duration 600
$M v3 report
```

New modules: `monitor.py`, `predictor.py`, `budget.py`, `controller.py`,
`validation3.py`. New SQLite tables: `metrics3`, `events`.

## MINERVA 4.0 — engine independence

Unified `EngineAdapter` API, engine registry with auto-detection, universal
GGUF compatibility checks, cross-engine predictor, engine-aware budget and
engine selection, cross-engine benchmark and an engine-independent controller.
See `VALIDATION4.md`.

```bash
M=~/minerva/bin/minerva
$M v4 engines
$M v4 model --model ~/models/qwen2.5-1.5b-instruct-Q4_K_M.gguf
$M v4 run --model ~/models/SmolLM2-135M-Instruct-Q4_K_M.gguf --engine llama-server -p "What is 2+2?"
$M v4 run --model ~/models/SmolLM2-135M-Instruct-Q4_K_M.gguf --engine llama-cli -p "What is 2+2?"
$M v4 bench --model ~/models/qwen2.5-1.5b-instruct-Q4_K_M.gguf --ctx 1024
$M v4 select --model ~/models/qwen2.5-1.5b-instruct-Q4_K_M.gguf
$M v4 predict-eval
$M v4 report
```

New modules: `engines/` (base, registry, llama-server, llama-cli, ollama),
`model_catalog.py`, `selector.py`, `unified_controller.py`, `bench4.py`.

## MINERVA 5.0 — hardware & runtime intelligence

Hardware discovery (big.LITTLE, ARM features, cpufreq, telemetry limits),
CPU thread/batch management, inferred thermal monitoring, runtime autotuning
and hardware-aware predictors. See `VALIDATION5.md`.

```bash
M=~/minerva/bin/minerva
$M v5 hardware
$M v5 cpu
$M v5 thermal
$M v5 run --model ~/models/SmolLM2-135M-Instruct-Q4_K_M.gguf -p "What is 2+2?"
$M v5 predict-perf
$M v5 autotune --model ~/models/SmolLM2-135M-Instruct-Q4_K_M.gguf --trials 6
$M v5 efficiency
$M v5 compare --model ~/models/SmolLM2-135M-Instruct-Q4_K_M.gguf
$M v5 soak --model ~/models/SmolLM2-135M-Instruct-Q4_K_M.gguf --duration 600
$M v5 report
```

New modules: `hardware.py`, `cpu_manager.py`, `thermal.py`, `efficiency.py`,
`autotuner.py`, `validation5.py`. New SQLite tables: `hardware_profiles`,
`thermal_metrics`, `runtime_profiles`; `runs`/`metrics3` also carry
`cores`, `freq_mhz`, `thermal_status`, `efficiency`.

## MINERVA 6.0 — model lifecycle

Centralized state machine, model catalog, memory-aware scheduling, eviction,
switching/reuse and priority scheduling for several resident GGUF models.
See `VALIDATION6.md`.

```bash
M=~/minerva/bin/minerva
$M v6 models
$M v6 status
$M v6 schedule --model ~/models/SmolLM2-135M-Instruct-Q4_K_M.gguf --ctx 512
$M v6 run --model ~/models/SmolLM2-135M-Instruct-Q4_K_M.gguf -p "What is 2+2?"
$M v6 eviction
$M v6 validate
$M v6 soak --duration 300
$M v6 shared
$M v6 report
```

New modules: `lifecycle.py`, `model_registry.py`, `memory_scheduler.py`,
`task_scheduler.py`, `validation6.py`. New SQLite tables: `lifecycle_events`,
`model_usage`, `memory_schedule`, `model_registry`.

All raw results are in `~/minerva/minerva.db` (`probes`, `plans`, `runs`,
`validation`, `metrics3`, `events`, `engines`, `cross_runs`,
`hardware_profiles`, `thermal_metrics`, `runtime_profiles`,
`lifecycle_events`, `model_usage`, `memory_schedule`, `model_registry`).

## Windows edition

The same codebase runs on Windows x64 (tested on AMD64 / Python 3.14).
All platform access goes through `minerva/sysinfo.py` - the Termux /proc
path and the WinAPI path yield the same JSON shapes:

| Concept | Linux / Termux | Windows |
|---------|----------------|---------|
| memory | `/proc/meminfo` (`MemAvailable`) | `GlobalMemoryStatusEx` (`ullAvailPhys`) |
| CPU | `/proc/cpuinfo` features | host properties (`platform.processor`) |
| process RSS / HWM / VmPeak | `/proc/<pid>/status` | `GetProcessMemoryInfo` (`WorkingSetSize`, `PeakWorkingSetSize`, `PrivateUsage`) |
| hard memory cap | `RLIMIT_AS` via `preexec_fn` | job object, `ProcessMemoryLimit`, assigned post-spawn |
| CPU load | `/proc/stat` | `GetSystemTimes` |
| process CPU | `/proc/<pid>/stat` | `GetProcessTimes` |

Notes:
* `sysinfo.process_memory(pid)` returns `rss_kb` / `hwm_kb` / `vpeak_kb` on
  every platform; on Windows `vpeak_kb` is commit
  (`max(PrivateUsage, PeakPagefileUsage)`), the closest public analog.
* Swap is still excluded from the RAM budget on Windows.
* ARM-specific reporting (fp16/dotprod/SVE, big.LITTLE clusters) stays empty
  on x86 - reported, never faked.
* `store.py` connections now close deterministically (`store._db()`):
  the old `with connect() as con:` idiom leaks the handle, and on Windows
  the live file lock breaks temp-dir cleanup and re-open.
* The `llama-cli` binary: build from source
  (`cmake --build build --target llama-cli`, Ninja/VS generator both fine)
  or take a prebuilt CPU x64 build. `probe.llama_bin()` prefers a local
  build in `MINERVA_HOME/llama.cpp/build/bin`, `PATH` second.

```powershell
$env:PYTHONPATH = "C:\path\to\minerva"
python -m minerva.cli probe
python -m minerva.cli analyze C:\models\Qwen2.5-1.5B-Instruct-Q4_K_M.gguf
python tools/win_bench.py --model C:\models\Qwen2.5-1.5B-Instruct-Q4_K_M.gguf `
    --bin llama-cli.exe --threads 12 --ctx 2048 --repeats 3
```

`tools/win_bench.py` is the A/B benchmark: `baseline` (stock flags, model
context, mmap), `baseline_2k` (same but ctx 2048) and `minerva`
(ctx 2048, `-lm none`, FA on), interleaved, RAM measured live.

Measured on Windows 11 x64, i5-13400F, 12 threads, llama-cli 1.0.0-dev,
Qwen2.5-1.5B-Instruct-Q4_K_M (940 MB), 6 prompts x 3 repeats
(`bench_windows.csv`, 2026-11-29):

| config | flags | peak RSS | commit | gen t/s |
|--------|-------|---------:|-------:|--------:|
| baseline | ctx 32768, f16 KV, mmap, FA off | 2505.2 MB | 2468.2 MB | 26.2 |
| baseline_2k | ctx 2048, rest identical | 1664.1 MB | 845.4 MB | 26.9 |
| minerva | ctx 2048, f16 KV, `-lm none`, FA on | **1066.2 MB** | 1127.0 MB | **27.7** |

Attribution (the README's Android caveat, resolved on this machine): the
context reduction 32768 -> 2048 removes the f16 KV cache (~840 MB of the
saving); `-lm none` takes another ~600 MB off RSS but *raises* commit by
~280 MB, because the weights stop being file-backed pages and become
anonymous memory. RSS is what MINERVA budgets against; commit is only
charged against the system commit limit (pagefile / job object /
`RLIMIT_AS` analog). On a system with a tight commit ceiling, mmap
survives where `-lm none` gets rejected.

Cross-platform tests: `python -m unittest discover -s tests`.

## PC auto-tuning under a hard memory bound (`minerva pc`)

The host decides, not a hardcoded number. Given a GGUF and a budget
flag:

```powershell
python -m minerva.cli pc tune  M.gguf --budget-mb 1200           # RSS budget
python -m minerva.cli pc tune  M.gguf --budget-mb 800 --target commit
python -m minerva.cli pc scan  M.gguf                             # measured RAM curve
python -m minerva.cli pc run   M.gguf --budget-mb 1100 -p "..."
```

1. probe the machine (cores, available RAM via sysinfo)
2. build a quality-first ladder - ctx 2048/1024/512, f16 KV then q8_0,
   `-lm none` then mmap - cheapest first
3. run every rung LIVE with a **job-object memory cap**
   (`ProcessMemoryLimit`; `RLIMIT_AS` on POSIX) applied to the child only
4. accept the first rung that answers correctly **and** whose measured
   peak fits the budget; every rejection shrinks the next attempt

Two budgets exist and they disagree - pick with `--target`:

| target | bound | winner at the floor | measured floor |
|--------|-------|---------------------|----------------|
| `rss` (default) | resident RAM | `-lm none` | **1015 MB** (ctx 256, f16 KV) |
| `commit` | commit charge (job cap / RLIMIT_AS analog / pagefile) | `mmap` | **730 MB** (ctx 256, q8_0, mmap) |

Measured on this machine (Qwen2.5-1.5B-Instruct-Q4_K_M, 940 MB,
8 threads, `pc scan`, n=32, all answers correct):

| ctx | KV | load | peak RSS | commit | t/s |
|----:|---|------|---------:|-------:|----:|
| 2048 | f16 | -lm none | 1064.1 | 1124.6 | 26.5 |
| 1024 | f16 | -lm none | 1036.2 | 1096.8 | 27.5 |
| 512 | f16 | -lm none | 1022.2 | 1082.7 | 27.8 |
| 256 | f16 | -lm none | **1014.9** | 1067.1 | 28.3 |
| 2048 | q8_0 | -lm none | 1041.1 | 1101.3 | 25.7 |
| 1024 | q8_0 | -lm none | 1026.2 | 1085.9 | 26.7 |
| 512 | q8_0 | -lm none | 1018.8 | 1078.5 | 25.2 |
| 2048 | f16 | mmap | 1661.3 | **787.9** | 25.8 |
| 1024 | f16 | mmap | 1632.3 | 758.9 | 27.1 |
| 512 | q8_0 | mmap | 1615.1 | 741.2 | 26.7 |
| 256 | q8_0 | mmap | 1610.7 | **728.7** | 27.9 |

Live shrink behavior under a cap (same model):
* `--budget-mb 1200` (rss): first rung accepted, 1064 MB, answer 4,
  27.4 t/s.
* `--budget-mb 1080` (rss): six rungs killed by the job object, the
  ladder walked down and accepted ctx 512 + q8_0 at 1018 MB - q8_0 KV
  engaged only under pressure, exactly the quality-first intent.
* `--budget-mb 800 --target commit`: every `-lm none` rung died at load;
  mmap ctx 1024 accepted at 759 MB commit (RSS 1633 MB - the honest
  price of a commit-only budget).
* `--budget-mb 1000` (rss): nothing fits. Weights are 940 MB; the floor
  for this quant is ~1.0 GB and MINERVA says so instead of lying.
  Advice printed: smaller quantization (Q2_K/Q3_K_M).

## GPU offload (NVIDIA/Vulkan) - RAM floor goes lower, speed goes 5-10x

A discrete GPU changes the RAM answer: offloaded weights stop living in
system RAM. `pc tune` detects the adapter (registry: exact VRAM size,
not the 4 GB-capped WMI value) and puts GPU rungs FIRST on the ladder.

Build a GPU-capable engine (this box: Vulkan via msys2, CUDA not
installed; CPU build in `build/` stays untouched):

```bash
pacman -S --needed mingw-w64-ucrt-x86_64-shaderc \
    mingw-w64-ucrt-x86_64-spirv-headers mingw-w64-ucrt-x86_64-spirv-tools
cmake -S llama.cpp -B build-vulkan -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DGGML_VULKAN=ON -DGGML_CPU=ON -DLLAMA_BUILD_SERVER=ON \
      -DCMAKE_C_COMPILER=C:/msys64/ucrt64/bin/gcc.exe \
      -DCMAKE_CXX_COMPILER=C:/msys64/ucrt64/bin/g++.exe
cmake --build build-vulkan --target llama-cli llama-server
```

Measured (RTX 5060 8 GB, Qwen2.5-1.5B Q4_K_M, ctx 2048, FA on, 8
threads; llama-cli for the first row, llama-server for the other two,
VRAM via nvidia-smi over the server lifetime):

| config | peak RSS | commit | engine VRAM | gen t/s |
|--------|---------:|-------:|------------:|--------:|
| stock baseline (ctx 32768, mmap, f16 KV) | 2505 MB | 2468 MB | - | 26.2 |
| MINERVA CPU floor (ctx 2048, `-lm none`) | 1066 MB | 1125 MB | - | 27.7 |
| MINERVA GPU, `-lm none` (llama-cli) | **923 MB** | 1382 MB | ~2.5 GB abs | 123.1 |
| MINERVA GPU, `-lm none` (llama-server) | **863 MB** | 1450 MB | ~1069 MB over background | 150-250 |
| MINERVA GPU, mmap (llama-server) | 1246 MB | 1265 MB | ~1080 MB over background | 150-300 |

* Auto-tune with no explicit budget picks the GPU rung immediately:
  `--budget-mb` unset -> probe cap 14291 MB -> ACCEPT gpu=999 at
  923 MB RSS, quality 1.0.
* With `-lm none` the host only holds the staging copy during load; after
  upload the weights live on the GPU alone - that is the RAM floor win.
* VRAM accounting honesty (documented, not worked around): on this box
  per-process VRAM is NOT observable - PDH never publishes the Vulkan
  process under "GPU Process Memory", NVML `usedGpuMemory` answers
  NOT_AVAILABLE for graphics processes, and `nvmlDeviceGetMemoryInfo`
  reports used=0 while `nvidia-smi` shows 2.5 GB at the same instant.
  MINERVA samples `nvidia-smi` (1 Hz, VRAM plateaus) and reports the
  absolute value plus the delta over the pre-run baseline.
* The job-object cap still applies to system commit; under an explicit
  tight `--budget-mb` the GPU staging copy (transient ~1.1 GB commit)
  dies like every other rung, and the ladder falls back to CPU mmap
  floor logic - bounds stay honest across CPUs.

## Big MoE on a small box: GigaChat4-37B-A4B Q4_K_M vs Ollama

The 22.2 GB MoE from `ollama`'s era (found in `C:\Work\gguf`) is a
concrete engine comparison on this 8 GB VRAM / 32 GB RAM machine
(`tools/gigachat_compare.py`, prompts with `num_predict=64`):

| engine | loads? | RSS | VRAM | gen t/s |
|--------|--------|----:|-----:|--------:|
| MINERVA (llama.cpp b12430, Vulkan, `-ngl auto`) | **yes** | 18.8 GB peak (22 GB file mmap'd, RAMOversubscribed; pagefile-backed) | 7.8 GB abs | **16.5** warm |
| Ollama 0.40.19 | **no** | - | - | - |

Ollama side, verbatim: `ollama create` from the local GGUF succeeds,
the first generate fails with HTTP 500 -
`llama-server process has terminated: exit status 1: error loading
model: unknown model architecture: 'gigachat4'`. Its bundled llama.cpp
predates gigachat4 support, and the registry has no gigachat model.
MINERVA is only able to run it because the engine build is tracked to
the current tree - the portability point of this menu.

Engine-vs-engine on a model BOTH run (Qwen2.5-1.5B, same box, same
prompts): MINERVA GPU 863-923 MB RSS / ~2.5 GB VRAM / 150-250 t/s;
Ollama 654 MB process RSS / ~1.5 GB VRAM / 36.4 t/s. Ollama keeps its
weights GPU-resident with a smaller process footprint, MINERVA is
4-7x faster per token - the llama.cpp flag surface (`-lm none`,
controlled offload, tuned batches) is not reachable through Ollama's
fixed defaults.

## Magnitude (magnitudedev/magnitude) on this box

Cloned to `C:\Work\magnitude`, built from source on Windows x64 (Rust
1.91.1 **gnu** target + msys2 gcc - the repo's `rust-toolchain.toml`
pins 1.91.1 but resolves to the missing MSVC linker on this box, so
`RUSTUP_TOOLCHAIN=1.91.1-x86_64-pc-windows-gnu` is required).
`magnitude-engine --model <gguf>` (serve binary) **builds and loads real
GGUFs**: it correctly reports `no registered model family recognizes
architecture "qwen2"` / `"gigachat4"` - the family registry is the gate.

Its family DSL (`magnitude-family-contracts`, ~250 KB of decoder.rs +
lib.rs) already covers 90% of GigaChat4: MLA-absorbed attention
(deepseek41), GatedDelta recurrent layers (qwen4exp), sigmoid-plus-bias
expert routing with clamped swiglu (GluLimit), shared experts, the DSA
lightning indexer, RoPE NORM with yarn. The missing 10% is ONE
primitive: GigaChat4 wraps **every** norm in a low-rank gate -

```
n   = RMS(x) * w                 # attn_norm / ffn_norm / post-norms /
gate = sigmoid(down * silu(up * n))   # q_a_norm / kv_a_norm / output_norm
y   = 2.0 * n * gate             # layernorm_gating_weight = 2.0
```

and the contracts cannot express it from existing forms: `Parallel`
branches only add (dense beside routed), `ScaledPostNorm` is a constant
scale, `LowRankGatedSite` gates the residual *streams* (hyper
connections), not the operator input. So the port is: one new contracts
type (`GatedNorm { norm, up, down, rank, scale }`) + four sites
(`InputNorm::Gated`, `OutputForm::GatedPostNorm`, `ExitNorm::Gated`, the
`QueryProjection::LowRank` norm), its lowering in the executor's
`sublayer_source`/`SublayerInput` path (five existing seismic ops, no
new kernels), a `magnitude-family-gigachat4` crate following
deepseek41/qwen4exp, registry + catalog wiring, and their `mrig`
verification. That is real surgery in a 75-crate workspace we cannot
fully verify without their rig, so it is documented here as the port
plan rather than landed half-checked.

### Running magnitude-engine on this box (verified)

```powershell
# build (gnu target: the pinned 1.91.1 resolves to the missing MSVC
# linker on this host, so force the gnu toolchain + msys2 gcc)
rustup toolchain install 1.91.1-x86_64-pc-windows-gnu --profile minimal
$env:RUSTUP_TOOLCHAIN = "1.91.1-x86_64-pc-windows-gnu"
$env:CC = "gcc"; $env:CXX = "g++"
cd C:\Work\magnitude\inference
cargo build --release -p magnitude-engine-cli     # ~22 min cold

# run: --device auto picks CUDA and fails (nvrtc64_120_0.dll absent);
# --device vulkan works on the RTX 5060, --device cpu too. The FIRST
# load compiles the seismic kernels (~4 min, then cached in target/).
$env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"
.\target\release\magnitude-engine.exe --model M.gguf --device vulkan `
    --host 127.0.0.1 --port 8231 --context-tokens 4096
# -> serving http://127.0.0.1:8231/v1/chat/completions
```

Qwen3.5-4B Q4_K_M measured on the vulkan path: 2.7 GB of weights placed
to the device (~4 GB VRAM allocated), host RSS ~4.9 GB after import,
load-to-serving 251 s first run / ~160 s on cpu / cached after that.

## Borrowed from Magnitude (2026-11-29)

Four ideas crossed the fence from Magnitude's engine into MINERVA:

1. **Mixed KV codec (`k8v4`)** - Magnitude's `affine-k8v4` KV codec:
   K at q8_0, V at q4_0. llama.cpp already speaks both as separate
   `--cache-type-k/-v`, so the planner now models K and V independently
   (`kv_dtype_k` / `kv_dtype_v`), and the auto-tuner's ladder carries
   it. Measured on Qwen2.5-1.5B (ctx 8192, `-lm none`): q8_0 **839 MB /
   87 t/s**, k8v4 1001 MB / 45 t/s, f16 981 MB / 128 t/s - at small KV
   the mixed codec buys nothing (its saving is 28 MB, inside run noise)
   and its q4_0 V path halves decode, so `auto` engages `k8v4` only when
   the absolute KV saving clears 64 MB - the large-KV case it exists for
   (GigaChat4-class: 76 KB/token).
2. **Device-room layer fit** - Magnitude places weights per
   `device_room_bytes`; this llama.cpp build *refuses* a forced
   `-ngl 999` over budget ("failed to fit params to free device memory,
   abort"), so MINERVA computes the offload count itself from the
   adapter's free VRAM minus a workspace reserve
   (`sysinfo.gpu_fit_layers`), and the GPU ladder spans full / fitted /
   zero offload instead of a fixed 999. Measured on GigaChat4-37B-A4B
   under a 21.5 GB cap: fitted 8-of-33 layers on the 5060, mmap'd ->
   **8.5 t/s, commit 6.0 GB, RSS 17.1 GB, VRAM 5.0 GB** - 2x the
   mmap-only rung and 7.7x stock (the staged `-lm none` copy is what a
   hard commit cap kills, so the fitted rung now ships both ways).
3. **Cached plans (tuning records)** - Magnitude stores per-shape tuning
   records so the second load is fast; MINERVA's auto-tuner now stores its
   accepted plan (`runtime_profiles`) and offers it as the first ladder
   rung on the next run of the same model on the same host, validated
   live under the cap like any other rung.
4. **Phased memory record** - Magnitude accounts host/device memory per
   load phase; MINERVA's samplers already cover RSS/commit/VRAM, and the
   per-attempt records now carry the target metric and the plan, so a
   run reads like the engine's own accounting.

## VRAM budgeting (`pc tune --target vram --vram-budget-mb N`)

The VRAM analogue of the RAM budget: layers are fitted to the adapter's
free space, the KV cache moves to the host (`-nkvo`) when it does not fit
beside them (weights degrade first, KV last), and acceptance reads the
measured adapter usage. Measured on Qwen3.5-4B (ctx 2048, vulkan;
desktop baseline ~1.25 GB of the absolute figures):

| config | VRAM abs | engine VRAM | gen t/s |
|--------|---------:|------------:|--------:|
| full offload (`-ngl 999`) | 2743 MB | ~1480 MB | 65-92 |
| `--vram-budget-mb 2500` (16 layers, KV on host) | **1536 MB** | ~280 MB | 13.4 |
| `--vram-budget-mb 1500` (3 layers, KV on host) | **682 MB** | ~0 MB | 10.4 |

Two budgets, one honesty: cutting VRAM 5x costs tokens/s because the
CPU-side layers take over - the tuner picks the rung that fits the stated
budget, and the trade is the operator's to make.

### The speed/VRAM frontier (sweep, Qwen3.5-4B, ctx 2048, vulkan)

| config | engine VRAM | gen t/s | t/s per GB |
|--------|------------:|--------:|-----------:|
| full offload, ubatch 128 | 1625 MB | 86.7 | 53 |
| full offload, ubatch 64 | 1610 MB | 85.3 | 53 |
| **full offload, ubatch 32** | **1564 MB** | **89.5** | **57** |
| 28/32 layers, ubatch 64 | 1265 MB | 35.8 | 28 |
| 24/32 layers, ubatch 64 | 1018 MB | 26.0 | 26 |
| 16/32 layers, ubatch 64 | 475 MB | 16.1 | 34 |

The knee is a cliff, not a slope: full offload is **both** the fastest
**and** the leanest per token, and ubatch 32 beats 128 on both axes
(smaller GPU workspace, no sync tax). Below ~1.6 GB of engine VRAM the
curve falls off: the next usable point is 16 layers / 475 MB / 16 t/s.
Recommendation for this box: keep every layer on the GPU and shrink the
workspace (ubatch 32) - VRAM minimization that costs nothing.

## GigaChat4-37B-A4B: the full CPU/GPU matrix (ctx 2048, job cap 22.5GB)

22.2 GB MoE, 33 layers (24 GatedDeltaNet + 9 MLA), 192 experts,
~672 MB per layer, and a cache of **9 KB f16 per token** - measured, not
estimated: 8 of 33 layers carry a cache and MLA keeps K only, so the
metadata formula (74 KB/token) over-charged this model 8x and capped its
context 12 times too early (22k planned, 262k live). `tools/gigachat_matrix.py`,
every config a fresh process, live RSS/commit/VRAM sampling:

| config | peak RSS | commit | VRAM (engine) | gen t/s | wall |
|--------|---------:|-------:|-------------:|--------:|-----:|
| cpu mmap kv=f16 | 24121 MB | 17531 MB | - | 1.4 | 214 s |
| cpu mmap kv=k8v4 | 25239 MB | 17531 MB | - | 1.1 | 263 s |
| cpu mmap kv=q8_0 | 25149 MB | 17531 MB | - | 1.0 | 197 s |
| cpu mmap kv=k8v4 t=4 | 25370 MB | 17529 MB | - | 1.0 | 242 s |
| cpu mmap kv=k8v4 t=16 | 25539 MB | 17536 MB | - | 0.5 | 290 s |
| cpu mmap kv=k8v4 ctx=8192 | 25837 MB | 17599 MB | - | 1.2 | 132 s |
| cpu `-lm none` q8_0 | 21870 MB | 22044 MB | - | **rc=0xC0000409** | 70 s |
| gpu mmap ngl=4 | 16345 MB | 3264 MB | 939 MB | 2.4 | 83 s |
| gpu mmap ngl=8 | 17104 MB | 6045 MB | 3689 MB | 10.0 | 15 s |
| **gpu mmap ngl=9** | 17219 MB | 6652 MB | 4343 MB | **10.8** | **13 s** |
| gpu mmap ngl=8 ub32 | 17050 MB | 6005 MB | 3685 MB | 10.1 | 13 s |
| gpu mmap ngl=8 `-nkvo` | 17121 MB | 6043 MB | 3665 MB | 9.2 | 38 s |
| gpu `-lm none` ngl=8 (no cap) | 16693 MB | 23275 MB | 4683 MB | 0.2 | 494 s |

Readings:
* **Every CPU config thrashes**: RSS 24-25 GB against 20 GB available -
  this model wants a GPU path, period. KV codec barely matters (MoE
  dominates), 16 threads is *worse* than 8 (contention on the swap path).
* `-lm none` without a GPU is fatal: the 22 GB staging copy dies on the
  cap (`0xC0000409`), and without a cap it thrashes to 0.2 t/s.
* **The knee on GPU: ngl=9 (10.8 t/s, VRAM 4.3 GB)** - one MLA layer more
  than the room-fit's 8 buys +8% for +654 MB. ub32 changes nothing here
  (CPU-bound remainder), and `-nkvo` costs 3x the wall (host KV sync).

## RSS budget for the GPU path (live working-set trim)

Cutting resident RAM on a GPU-offloaded run: the job-object working-set
limit (`JOB_OBJECT_LIMIT_WORKING_SET`) fails with ERROR_INVALID_PARAMETER
on this host, so MINERVA trims directly - `SetProcessWorkingSetSizeEx`
with a **hard max** (flag `QUOTA_LIMITS_HARDWS_MAX_ENABLE`), re-applied by
the runner's sampler whenever a sample exceeds the ceiling. Clean
file-backed pages (the mmap'd weights already uploaded to the GPU) leave
the resident set first and are re-faulted from the page cache on demand,
so the cost is small. Self-check: 317 MB process trimmed to 102 MB under a
100 MB cap.

`pc tune --target rss --budget-mb N --ws-cap M` enforces it end-to-end:
every rung runs under the resident ceiling, a rung whose measured peak
exceeds it is rejected like any other miss.

Measured on GigaChat4-37B-A4B (GPU path, ngl=9, ctx 2048, cap 22.5GB):

| ws-cap | peak RSS | trims | gen t/s | wall |
|--------|---------:|------:|--------:|-----:|
| none | 17268 MB | 0 | 5.8-11.0 | 13-29 s |
| 16000 | 16027 MB | 20 | 10.4 | 13.0 s |
| 14000 | 14067 MB | 46 | 10.1 | 13.1 s |
| 12000 | 12142 MB | 79 | 9.7 | 13.3 s |
| **9000** | **9296 MB (-46%)** | 86 | 9.0 (-13%) | 14.1 s |

The resident track follows the ceiling within ~3%; the speed cost is
~1 t/s per 3 GB reclaimed. The tuner's own ladder run under
`--ws-cap 12000` was observed holding the process at 12.5 GB WS when the
run was cut short (the box was needed back).

## Huge context without the RSS price (Qwen2.5-1.5B, ctx 262144)

The KV cache is the context's whole memory price. Measured at ctx 262144
with full GPU offload (Vulkan, `-lm none`, mmap off):

| KV codec | peak RSS | commit | VRAM (engine) | gen t/s |
|----------|---------:|-------:|-------------:|--------:|
| f16 | **fails** (7.2GB cache > room) | 7390 MB | 3001 MB | - |
| q8_0 | 1223 MB | 5286 MB | 3747 MB | 75.2 |
| **k8v4** (K q8_0, V q4_0) | **1155 MB** | 4388 MB | 947 MB | 98.6 |
| q4_0 | 1220 MB | 3595 MB | 3053 MB | **122.8** |

RSS is **flat ~1.2 GB across every working codec** - the cache lives in
VRAM, the host keeps only weights + workspace. The codec is a speed/commit
choice, not an RSS choice: q4_0 is fastest and has the smallest commit.
This is also what the GigaChat sweep showed at 512k (RSS 9.7 GB flat
across 8k-512k) and it generalizes: **huge context on the GPU path costs
host RSS nothing; on the CPU path it costs linearly.**

### Automatic selection (KV-first joint fit)

`vram_plan` now fits the **KV cache to the VRAM room first** (it is the
context's price and belongs on the device), then fills what remains with
layers - the old order pushed the cache to host RAM and capped the
context. Auto result on Qwen at `--ctx 262144 --target vram
--vram-budget-mb 7000`:

| rung | verdict |
|------|---------|
| ctx 262144, q8_0 KV on device | rejected: commit spike over the 7000MB job cap (honest) |
| **ctx 65536, q8_0 KV on device, gpu=65** | **accepted: RSS 2030 MB, 136.9 t/s** |

The tuner finds the largest context that survives the budget and keeps
the cache on the device, not in host RSS.

## Commit budgeting (`pc tune --target commit --budget-mb N`)

Commit is the private (anonymous) charge - the OS's reservation that
cannot be dropped without swap. The levers, in the order they pay:

1. **Load mode**: `mmap` keeps the weights file-backed (0 commit);
   `-lm none` stages the whole file (GigaChat: 22.0 GB -> 7.1 GB commit).
2. **KV placement**: device KV costs host commit nothing; host KV is
   sized by the codec (Qwen at 262144: q8_0 5286 / k8v4 4388 / q4_0 3595 MB).
3. **Workspace**: smaller ubatch = smaller compute graph.

`planner.commit_plan` picks (load mode, KV placement, codec, ubatch)
against the budget; the tuner runs each rung under the job-object cap
and accepts on measured commit. Measured on Qwen2.5-1.5B at
`--ctx 262144 --target commit --budget-mb 3500`:

| rung | verdict |
|------|---------|
| ctx 262144, full offload, f16 KV | rejected: commit would reach ~8300MB (job cap) |
| **ctx 65536, full offload, f16 KV** | **accepted: commit 3155MB, RSS 1205MB, 117.8 t/s** |

Huge context, f16 KV, full offload - inside a 3.5 GB commit budget.
The ladder prefers quality (f16 first, smaller codecs and shrunk
context only when the budget demands it).

## Three engines, one box (measured 2026-11-29, RTX 5060, 12 threads)

GigaChat4-37B-A4B Q4_K_M (22.2 GB, 33 hybrid layers: 24 GatedDeltaNet +
9 MLA + DSA indexer, 192 experts, gated norms):

| engine | loads? | peak RSS | commit | gen t/s | wall |
|--------|--------|---------:|-------:|--------:|-----:|
| stock llama-cli (mmap, f16 KV, auto FA) | yes | 25622 MB | 17615 MB | **0.8** | 213 s |
| MINERVA (ctx 2048, q8_0 KV, -lm none, FA, t=14) | yes | 21991 MB | 22717 MB | **8.3** | 87 s |
| Magnitude (repo master, 0.1.0) | **no** | - | - | - | - |

Magnitude verbatim: `no registered model family recognizes architecture
"gigachat4"` - the port plan above.

Qwen3.5-4B-Instruct-Q4_K_M (the model all three engines load):

| engine | peak RSS | commit | gen t/s |
|--------|---------:|-------:|--------:|
| stock llama-cli (ctx 2048, mmap, f16 KV) | 4413 MB | 2205 MB | 8.5 |
| MINERVA (ctx 2048, q8_0 KV, -lm none, FA, t=12) | **2816 MB** | 3116 MB | 7.8 |
| Magnitude (vulkan, ctx 4096) | **599.9 MB** | 4655 MB | 5728 MB abs | **100.5** |

\* Magnitude on the shared model: vulkan backend, weights in device storage
(5.7 GB VRAM incl. workspace), host RSS 600 MB, commit 4655 MB,
load 14.5 s warmed (251 s cold), **100.5 t/s** gen (329 t/s prompt). It is
the only engine of the three that keeps the host side this lean - the
weights never enter system RAM. Harness lessons recorded in
`tools/gpu_probe_shared_tri.py`: magnitude needs `--context-tokens` (the
native 262144 ctx fails its budget), a non-empty `model` name in the
request body, readiness read from its log line `serving http://...`, and
continuous stdout draining (a 64 KB pipe deadlocks the process).

Readings:
* MINERVA's planner predicted 2903 MB for the Qwen plan and measured 2816 MB - the RAM model holds.
* On GigaChat4 MINERVA is 10x stock per token with ~3.6 GB less peak RAM:
  `-lm none` + `q8_0 KV` + 14 threads + tuned batches, chosen by the
  planner from the probe (26 GB available at plan time).

## MINERVA 7.0 — inference intelligence

Deterministic query analysis, model routing from measured results,
quality-aware retries, bounded cascade inference and offline routing-policy
evaluation. See `VALIDATION7.md`.

```bash
M=~/minerva/bin/minerva
$M v7 analyze -p "Explain why the sky is blue step by step"
$M v7 route -p "What is 12+7? Answer with just the number."
$M v7 run --mode routed -p "What is 12+7? Answer with just the number."
$M v7 run --mode cascade -p "What is 12+7? Answer with just the number."
$M v7 optimize
$M v7 compare
$M v7 report
```

New modules: `query_analyzer.py`, `router.py`, `task_matcher.py`,
`quality_router.py`, `cascade.py`, `orchestrator.py`, `routing_optimizer.py`,
`validation7.py`. New SQLite tables: `query_metrics`, `routing_decisions`,
`task_results`, `routing_profiles`.

## Memory optimization points, measured (2026-11-30)

Five levers were put on the bench on this box (RTX 5060 8 GB, 16 threads,
26 GB free). Every number below is a live process: RSS/commit from
GetProcessMemoryInfo at 20 ms, VRAM as an nvidia-smi delta, t/s from the
engine. Warm runs - the first touch of an 11-22 GB file is disk, not engine.

### 1. The expert split beats the layer split (implemented)

-ngl N splits *every* tensor of a layer, experts included; a 35B-A3B
layer bills 255 MB of experts of which 8 of 256 rows are used per token.
-ncmoe N (or -cmoe) keeps the experts host-side and puts all
dense/attention on the device. Same VRAM, different partitioning:

Qwen3.6-35B-A3B IQ2_M, ctx 4096, 8 threads:

| placement | RSS MB | commit MB | VRAM MB | gen t/s |
|---|---:|---:|---:|---:|
| -ngl 18 (old planner point) | 8443 | 5850 | 4994 | 16.9 |
| -ngl 99 -ncmoe 30 | 6334 | 4964 | 4136 | 24.6 |
| -ngl 99 -ncmoe 28 | 7996 | 5527 | 4681 | 24.3 |
| -ngl 99 -ncmoe 24 | 8358 | 6350 | 5487 | **28.9** |
| -ngl 99 -ncmoe 22 | 9241 | 6855 | 5317 | 24.3 |
| -ngl 99 -ncmoe 20 | 9763 | 7314 | 5532 | 21.8 |
| -ngl 99 -ncmoe 16 | 11302 | 8281 | 5444 | 19.3 |
| -ngl 99 -ncmoe 8 | - | - | - | load refused |

GigaChat4-37B-A4B Q4_K_M, ctx 4096, 48 tokens:

| placement | RSS MB | commit MB | VRAM MB | gen t/s |
|---|---:|---:|---:|---:|
| -ngl 9 (old point) | 16665 | 6799 | 5322 | 9.5 |
| -ngl 99 -cmoe | 14171 | 3150 | 2112 | 11.8 |
| -ngl 99 -ncmoe 30 | 14813 | 4568 | 3535 | **13.2** |
| -ngl 99 -ncmoe 26 | 16693 | 7282 | 5526 | 12.7 |

pc_autotune.build_ladder now derives -ncmoe rungs from the GGUF tensor
names (gguf.analyze reports expert_share, expert_per_layer_mb,
dense_per_layer_mb): dense goes to the device whole, experts fill the
remaining VRAM layer by layer. pc tune --prefer speed on the 35B moved
from 16.9 t/s @ 8443 MB RSS to **27.0 t/s @ 7731 MB RSS / 5434 MB commit**
- +60% speed at less memory. planner.to_flags/	o_server_flags emit
-cmoe / -ncmoe N.

### 2. KV accounting was 4x-8x wrong on hybrid stacks (implemented)

gguf.kv_bytes charged every layer for K+V. The engine's own line for the
35B says llama_kv_cache: size = 80.00 MiB (4096 cells, 10 layers) - one
layer in four caches, so 20 KB/token, not 80 KB. GigaChat4: 36 MiB and
8 layers, K only - 9 KB/token, not 74 KB, plus a 50 MB constant recurrent
state (DeltaNet). Live proof of the consequence, ctx 4096 -> 32768 on the
35B (ncmoe 30): commit +618 MB, VRAM +588 MB, where the old formula
predicted +2240 MB.

gguf.analyze now reads ull_attention_interval / ttention.layer_types
and gguf.probe_kv_geometry reads the engine's printed geometry from one
-v -n 0 load, which is exact for cases metadata cannot express (MLA keeps
no V; GigaChat4's attention map is not in the GGUF). Planner result for
GigaChat4 at --ctx 262144: **22112 -> 182431 tokens**, and the live engine
runs 262144 at 9.8 t/s (RSS 14172, commit 8136, VRAM 5155) where the old
plan refused it.

### 3. Working-set trim buys RSS with speed, and nothing else

Same config (35B, ncmoe 30, ctx 8192) through 
unner.run with and without
a working-set cap:

| cap | peak RSS MB | commit MB | trims | gen t/s |
|---|---:|---:|---:|---:|
| none | 7430 | 5069 | 0 | 24.3 |
| 6000 MB | 6055 | 5060 | 51 | 21.1 |
| 4500 MB | 4664 | 5056 | 73 | 16.9 |

Three GB of RSS for a third of the speed, and **commit does not move at
all** (5069 -> 5056): the pages are file-backed, so trimming them converts
resident memory into page faults, not into freed commit. Consequences for
the tuner: apply the cap only when the budget is on RSS, never when
--target commit; and the 20 ms trim loop is 51 calls in 7 s - one trim per
rung at the RSS plateau would land near the same RSS with fewer refaults.

### 4. Batch/ubatch: no effect on host memory here (measured, not assumed)

35B, ctx 4096: -b 512 -ub 128 8443 MB / 16.9 t/s vs -b 128 -ub 32
8447 MB / 15.8 t/s - inside noise. The batch size prices the *compute*
buffers, which live in VRAM here (sched_reserve: Vulkan0 compute buffer
size = 262.00 MiB, GigaChat4 401.07 MiB) and only scale with prefill
length. Do not spend ladder rungs on ubatch for a short-prompt host-RAM
target; do keep -ub in the VRAM plan for long prompts.

### 5. What the plan now charges, and what it still does not

Implemented in this pass:

* **Resident weights.** estimate_rss_mb prices mmap weights at
  planner.MMAP_RESIDENT = 0.70 of the file (measured 0.57-0.76 across the
  heavy runs) instead of the whole file; -lm none still pays full size.
  Candidate.predicted_host_mb narrows it further for offload: with a MoE
  split only the expert tensors stay host-side, with -ngl N the
  offloaded layers leave. Prediction error on the 35B went from +36%
  (11501 MB predicted / 8443 measured) to +3% (7324 / 7526).
* **Measured graph charges.** COMPUTE_OVERHEAD_MB is now the measured
  host buffer (32 MB, was 192), and DEVICE_COMPUTE_MB = 410 MB is
  subtracted from free VRAM before any KV placement decision.
* **Recurrent state.** kv_state_mb (50 MB GigaChat4 / 63 MB 35B) is
  carried through estimate_rss_mb, vram_plan (device side) and
  commit_plan, and drops out of host RSS when the KV is on the device.
* **k8v4 without the K==V assumption.** kv_bytes_mixed splits the
  measured per-token figure into its K and V halves and, when the engine
  reports a K-only cache (MLA), stops pretending V can be quantized.
* **Context caps.** GigaChat4 at --ctx 262144 with mmap: 22112 before,
  262144 now (estimated RSS 16757 MB against 14172 measured, i.e. still
  conservative), and the 35B keeps 262144 with 2560 MB of q8_0 cache.
* **Tuning cost.** --prefer speed stops when an accepted rung falls
  --speed-slack (5%) behind the best (25 candidates -> 2-3 live runs),
  and each accepted rung is re-run once so a cold first rung is not
  judged at half speed (10.1 vs 22.3 t/s on the 35B). Measured result of
  the whole pass: pc tune --prefer speed picks ctx 4096, moe=cpu29,
  **25.7 t/s at 7526 MB RSS / 5188 MB commit**.

Still open:

* **VRAM overshoot spills silently.** -ncmoe below the fit point pushes
  WDDM to shared memory: ncmoe 16 ran at 11302 MB RSS / 19.3 t/s instead
  of failing. A VRAM check between rungs would name it instead of letting
  it look like a bad config.
* **WORKSPACE_MB = 700 is unattributed.** Measured commit with mmap and
  device KV is ~5000 MB on an 11 GB file; the split between graph, Vulkan
  host allocations and WDDM bookkeeping is not broken down yet.
* **-nkvo is a straight trade, not a plan.** At ctx 262144 on GigaChat4
  it costs +1159 MB RSS / +604 MB commit for -561 MB VRAM (9.8 -> 8.6
  t/s); the planner still places KV all-or-nothing.
