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

## DeepSeek-V4-Flash (291B): the light one

`deepseek-ai/DeepSeek-V4-Flash`: **290,944,616,402 parameters** (291B),
`deepseek_v4`, 43 layers, 256 routed experts with 6 active, hidden 4096,
MLA with 1 KV head, 1M context. FP8 release with FP4 experts, repo
storage 159.6 GB.

| quant | size |
|---|---:|
| UD-IQ1_S | **82.5 GB** |
| UD-IQ1_M | 86.9 GB |
| UD-IQ2_M / IQ2_XXS | 90.9 GB |
| UD-IQ3_XXS | 104.2 GB |
| UD-IQ3_S | 116.1 GB |
| UD-IQ4_XL | 136.7 GB |
| Q4_K | 164.6 GB |

The whole V4 family on one scale (smallest GGUF):

| model | params | min quant | vs this box (40 GB) |
|---|---:|---:|---:|
| V4-Flash | 291B | 82.5 GB | 2.1x |
| V4.1-Flash | 763B | 233 GB | 5.8x |
| V4-Pro | 1599B | 569 GB | 14x |

V4-Flash is the only one that is even arguable here: 82.5 GB on a 233 GB
disk, streamed through mmap against 32 GB of page cache (39% hit rate).
Per token it touches 6 of 256 experts across 43 layers, about 1.9 GB of
expert reads, of which roughly 1.1 GB would come from disk - fractions of a
token per second, but not zero. UD-IQ1_S is the file to try if it is ever
tried.

### Measured: ran it

UD-IQ1_S downloaded (82.5 GB, 3 shards) and run at ctx 2048, short prompt:

| run | placement | RSS | commit | VRAM | decode |
|---|---|---:|---:|---:|---:|
| `llama-cli` CPU | `-ngl 0 -lm mmap`, b32/ub32, 16 out | 22554 | 3234 | 1952 | **0.5 t/s** |
| `llama-cli` auto | auto-fit, q8_0 KV, 8 out | 21001 | 7522 | 6082 | 0.9 t/s |
| MINERVA `pc tune` (budget) | ctx 256, f16, CPU, mmap, 4 out | 18911 | 7424 | 1952 | **0.6 t/s** |
| MINERVA `-ngl 99 -cmoe` | b64/ub64 | - | - | - | VRAM allocation failed |

It runs: 82.5 GB of weights against 32 GB of RAM, ~2 s per token, RSS
peaking at 22.5 GB - the untouched expert pages stay on disk. Not 0.1 token
per hour; about 1800 tokens per hour.

`pc tune` tried 19 rungs, rejected 18 (job-object cap or VRAM), accepted
the last: ctx 256, f16 KV, no GPU, mmap, 0.6 t/s, 18.9 GB peak RSS. The GPU
rungs died allocating compute buffers - the dense part plus a prefill batch
does not fit an 8 GB card.

**Bug found and fixed in that run**: the tuner printed `weights=5MB`,
because `gguf.analyze` read only the shard it was given (the 5 MB metadata
shard) and every memory decision was built on that. `gguf.analyze` now sums
the sibling shards (`total_size_mb`): 76.9 GiB for this model. With the
honest size the host guard refuses such rungs by default;
`pc tune --allow-oversubscribe` exists for deliberate stress runs.

### Making it faster: the speed sweep

| config | VRAM | decode |
|---|---:|---:|
| CPU only, t8/tb16, b32/ub32 | 1952 | 0.5 |
| CPU only, **t16**, b32/ub32 | 1910 | 0.5 |
| `-ngl 99 -cmoe`, b32/ub32 | - | fails: compute buffers |
| `-ngl 99 -ncmoe 38`, b32/ub32 | - | fails: compute buffers |
| engine auto-fit, b512/ub512 | 6089 | 2.1 |
| engine auto-fit, repeat | 6077 | 2.2 |
| engine auto-fit, **b2048/ub2048, tb16** | 6087 | **2.7** |
| engine auto-fit, t12/tb12 | 6228 | 2.4 |

5.4x over the first CPU point. The winner is letting llama.cpp's own
fitter place layers by real VRAM with a large prefill batch: 2.7 t/s,
RSS ~21 GB, ~9700 tokens/hour.

Why MINERVA did not find it: its ladder always passed an explicit `-ngl`,
and a user-set `-ngl` makes the engine's fitter abort, after which the
layers spill and the job-object cap kills the run. `build_ladder` now
starts with an auto-fit rung (no `-ngl` at all).


`deepseek-ai/DeepSeek-V4-Pro`: **1,598,839,674,782 parameters** (1.6T),
`deepseek_v4`, 61 layers, 384 routed experts with 6 active, hidden 7168,
MLA with 1 KV head, 1M context. HF release is FP8 with FP4 experts; repo
storage 864.8 GB.

| quant | size | repo |
|---|---:|---|
| Q2_K | **569.4 GB** | DevQuasar |
| Q2_K-XL | 574.1 GB | teamblobfish |
| Q3_K_M | 748.4 GB | DevQuasar |
| UD-Q4_K_XL | 849.7 GB | unsloth (0813) |
| Q4_K_M | 950.9 GB | DevQuasar |
| Q5_K_M | 1115.6 GB | DevQuasar |
| Q8_0 | **1671.8 GB** | teamblobfish |

The smallest quant is 569 GB, about 14x what this box has in RAM+VRAM
(40 GB) and 2.4x the free disk (233 GB). Not a slow run - a different
machine class: Q2_K wants ~640 GB of memory to hold the weights.


`deepseek-ai/DeepSeek-V4.1-Flash` (also the -1017 / -1214 snapshots):
**763,205,315,794 parameters**, `deepseek_v41`, 40 layers, 384 routed experts
with 6 active + 1 shared, MLA with 1 KV head, 1M context. The HF release is
FP8 with FP4 experts; repo storage 510 GB.

GGUF quants (unsloth, 1214 snapshot):

| quant | size |
|---|---:|
| UD-IQ1_S | 233.0 GB |
| UD-IQ1_M | 250.4 GB |
| UD-IQ2_XXS | 300.5 GB |
| UD-Q2_K_XL | 334.8 GB |
| UD-IQ3_XXS | 394.7 GB |
| UD-IQ3_S | 423.6 GB |
| UD-Q3_K_XL | 491.2 GB |
| UD-Q4_K_XL | 506.9 GB |
| Q8_0 | 514.5 GB |
| BF16 | 698.8 GB |

Our llama.cpp lists `deepseek41`, so the file would load - but the smallest
quant is 233 GB against 40 GB of RAM+VRAM here, and 233 GB is exactly what the
disk has free. Per token, 6 of 384 experts across 40 layers are touched, about
3.6 GB of random reads; with a 32 GB page cache over a 233 GB working set the
hit rate is ~13%, so the honest expectation is seconds per token, not tokens
per second. This is the model class where "0.1 token per hour" finally becomes
plausible.


122.1B params, 10B active per token, 48 layers (12 with a KV cache),
256 experts with 8 active + shared. RTX 5060 8 GB, 32 GB RAM, ctx 2048,
short prompt, mmap. All n=32 unless noted.

| config | batch/ub, threads | RSS | commit | VRAM | prefill | decode |
|---|---|---:|---:|---:|---:|---:|
| stock llama.cpp, auto-fit, f16 KV | 512/512, 8/8 | 18881 | 7339 | 6099 | 8.3 | **7.8** |
| stock llama.cpp, repeat | 512/512, 8/8 | 18847 | 7340 | 6173 | 9.7 | **8.3** |
| MINERVA flags, auto-fit, q8_0 KV | 512/512, 8/8 | 19300 | 7431 | 6102 | 8.6 | 3.7 |
| MINERVA `-ncmoe 44`, q8_0 KV | 128/128, 8/16 | 19774 | 8292 | 7028 | 4.6 | 1.7 |
| MINERVA `-ncmoe 44`, f16 KV | 128/128, 8/16 | 20053 | 8233 | 6681 | 7.0 | 5.3 |
| MINERVA `-cmoe` (all experts host), q8_0 KV | 128/128, 8/16 | **13597** | **5542** | **4224** | 0.6 | 1.2 (n=8) |

Readings:
* The 0.1-token-per-hour expectation did not happen: a 36.5 GB file on a
  32 GB box runs at 1.2-8.3 t/s. MoE sparsity plus demand paging - only 8 of
  256 experts are touched per token, and mmap keeps the untouched pages on
  disk, so RSS peaked at 20.1 GB, not 36.5. The cost is latency and disk
  traffic, not a hard wall.
* **q8_0 KV is expensive on this model**: at identical placement it costs
  2.2x decode (8.3 -> 3.7), and with the manual split 3.1x (5.3 -> 1.7).
  Unlike Qwen4, where the cache is K-only and small, here the attention path
  with quantized KV is on the critical path. Do not use it here.
* Stock auto-fit beat the manual layer split (8.3 vs 5.3 at f16 KV):
  the fitter packs expert layers better than a prefix split on this file.
* MINERVA's win on this model is memory, not speed: the `-cmoe` point runs
  at 13.6 GB RSS / 5.5 GB commit against stock's 18.8 / 7.3.

Magnitude could not be compared: its CLI only runs models from its own or
Ollama's model store (`models list/show` take IDs, not a local GGUF path),
so our 122B file would have to be re-downloaded into it.


`gigachat-native` refused to start at 16:43: the host guard needs
~21386 MB free for the 1M-capable plan and only 20539 MB was available.
That is the guard that exists because of the 01.12 freeze, not a bug:
close some apps and the next request starts it.
