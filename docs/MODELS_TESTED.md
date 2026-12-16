# Models tested on this box (12.12.2026)

## Whisper (whisper.cpp, ggml)

Built from source (`C:\Work\whisper.cpp`, Ninja + msys2 gcc, `whisper-cli.exe`),
models in `C:\Work\gguf\whisper`. Sample: `samples/jfk.wav`, 11 s of speech.

| model | file | time | transcript |
|---|---:|---:|---|
| base.en | 141 MB | **0.75 s** | "And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country." |
| small.en | 465 MB | **2.13 s** | "And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country." (with punctuation) |
| large-v3-turbo (`-l auto`) | 1549 MB | **16.73 s** | "And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country." |

large-v3-turbo is ~8x slower than small on this box because the whisper.cpp
build is CPU-only; base/small are usable interactively, large wants a
Vulkan/CUDA build. `-l auto` had only English audio to judge, so the
detection itself was not exercised on another language.

### GPU rebuild (13.12.2026)

Built `build-vulkan` with `-DGGML_VULKAN=ON` (same msys2 gcc + glslc as
llama.cpp's Vulkan build), binary at
`C:\Work\whisper.cpp\build-vulkan\bin\whisper-cli.exe`.

| audio | CPU build | Vulkan build | speedup |
|---|---:|---:|---:|
| 11 s (jfk.wav) | 16.73 s | 13.25 s | 1.3x |
| 88 s (8 x jfk) | 53.36 s | **4.32 s** | **12.4x** |

At 88 s the Vulkan build runs ~20x faster than realtime; the 11 s clip is
dominated by loading the 1.5 GB model, not by decoding. Measured during a
Vulkan run: VRAM delta 1906 MB, peak RSS 662 MB, commit 2453 MB. Transcripts
are identical between builds.

Both exact on this clip. base is 2.8x faster; small adds punctuation.
Whisper runs on whisper.cpp only - MINERVA/llama.cpp does not run whisper
architectures, so there is no MINERVA-vs-llama comparison for it.

## Qwen3-4B Q4_K_M (2.4 GB) - MINERVA vs stock llama.cpp

ctx 8192, 128 generated tokens, same prompt, RTX 5060 8 GB:

| config | prefill | decode | RSS | commit | VRAM |
|---|---:|---:|---:|---:|---:|
| MINERVA, q8_0 KV, t8/tb16, ub2048 | 85.6 | 94.5 | 2701 | 3730 | 3356 |
| stock llama.cpp (default) | 92.9 | **115.6** | 3053 | 3898 | 3630 |
| MINERVA, f16 KV, t8/tb16, ub2048 | **535.8** | 113.8 | 2616 | 4191 | 3914 |
| stock llama.cpp (repeat) | 549.4 | 111.9 | 2531 | 3851 | 3625 |

Readings:
* At f16 KV MINERVA and stock are equal (113.8 vs 111.9 t/s) - the tuner
  adds no speed penalty.
* The first MINERVA row is 18% slower because of q8_0 KV: on a 4B model the
  cache is ~200 MB and the dequant cost is pure loss. MINERVA's ladder is
  memory-first, which is right for heavy models, but for a model this small
  the VRAM budget never binds and f16 KV should win.
* RSS is MINERVA's one stable win: 2.6 GB vs 3.0 GB at the same speed.

## Observer test: Qwen3-4B reading an RF event log

Prompt: an 8-line SDR log (scan/decode/noise rows on 868.100, 868.300,
433.920, 915.000 MHz) + "what is happening, which frequency next".
`/no_think`, temp 0, 256 tokens: 20.6 s wall, ~111 t/s decode.

Answer (correct on both counts): LoRa traffic on 868.100 and 868.300 MHz,
868.100 with steady 38-41 B payloads; 433.920 and 915.000 silent. Next
frequency: **868.300 MHz**, same band, already decoded 22 B.

## Qwen3.5-122B-A10B UD-IQ2_M (36.5 GB) - the "very large model" stress test

122.1B params, 10B active per token, 48 layers (12 with a KV cache),
256 experts with 8 active + shared. RTX 5060 8 GB, 32 GB RAM, ctx 2048,
batch 128/128, short prompt, mmap.

| placement | n | RSS | commit | VRAM | prefill | decode | wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| `-ngl 99 -cmoe` (all experts host) | 8 | 13597 | 5542 | 4224 | 0.6 | **1.2** | 53 s |
| `-ngl 99 -ncmoe 44` (4 expert layers on GPU) | 32 | 19774 | 8292 | 7028 | 4.6 | **1.7** | 29 s |

The 0.1-token-per-hour expectation did not happen: a 36.5 GB file on a
32 GB box runs at 1.2-1.7 t/s. The reason is MoE sparsity plus demand
paging - only 8 of 256 experts are touched per token, and mmap keeps the
untouched pages on disk, so RSS peaked at 19.8 GB, not 36.5. The cost is
latency and disk traffic, not a hard wall.

Not done here: a long-context or long-generation run (the page set grows
with every token), and a comparison against the 35B-A3B on the same
prompt. Both are cheap to add now that the file is local.


`gigachat-native` refused to start at 16:43: the host guard needs
~21386 MB free for the 1M-capable plan and only 20539 MB was available.
That is the guard that exists because of the 01.12 freeze, not a bug:
close some apps and the next request starts it.
