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

## Provider state

`gigachat-native` refused to start at 16:43: the host guard needs
~21386 MB free for the 1M-capable plan and only 20539 MB was available.
That is the guard that exists because of the 01.12 freeze, not a bug:
close some apps and the next request starts it.
