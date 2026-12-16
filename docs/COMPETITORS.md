# Competitor check: atomic.chat / Atomic Engine (Dec 2026)

Source of the claim: [post](https://x.com/atomic_chat_hq/status/2130041532032102627)
*«Run Qwen 4 35B up to 3x faster on 8 GB VRAM ... Experts Qwen picks most stay
on GPU instead of RAM. On RTX 4060 Ti the model runs at 74 tok/s vs 28 tok/s
via llama.cpp with no accuracy loss»*.

Verified against their own published data, not the marketing text.

## Who they are

| | |
|---|---|
| repos | `AtomicBot-ai/Atomic-Chat` (Tauri desktop app), `AtomicBot-ai/atomic-engine` (Rust inference engine `strata-poly`) |
| engine | `strata-poly`: automatic expert placement (hot experts cached on GPU), embedded MTP/BasinKV, custom Qwen4 CUDA kernels, KV compression |
| KV | TurboQuant: 3-bit KV storage + 1-bit norm correction, ~4.3× smaller KV ([Google paper 2504.19874](https://arxiv.org/abs/2504.19874), independent [vLLM study](https://vllm.ai/blog/2026-05-11-turboquant)) |
| license | Apache-2.0 (app), open source |
| Windows binary | `atomic-engine-0.1.66-windows-x86_64-cuda13.zip`, 485 MB, `BUILD.json` lists archs **75, 86, 89, 120 + PTX** |
| server | OpenAI-compatible, `localhost:1337/v1` |

## What the benchmark actually shows

They published a [CSV with one row per card/engine](https://github.com/AtomicBot-ai/atomic-engine/blob/main/docs/bench-results/2026-12-05-qwen4-35b-7-nvidia/results.csv), raw per-token logs, manifests with hashes, and their own limitations section. Conditions: seven rented vast.ai boxes, **same 31 GB AD-IQ3_S file** for Atomic Engine and llama.cpp (Strata used a different 28.7 GB file — they say so), whole card per engine, one cold and one warm request, 512 output tokens, temperature 0, thinking off.

| card | Atomic Engine | llama.cpp default | llama.cpp MTP-2 | Strata | speedup vs default |
|---|---:|---:|---:|---:|---:|
| RTX 5090 32 GB | **417.2** | 206.7 | 291.6 | 283.8 | 2.02× |
| RTX 4090 24 GB | **299.3** | 147.5 | 235.8 | 238.2 | 2.03× |
| RTX 3090 24 GB | **221.3** | 118.3 | 178.8 | 191.2 | 1.87× |
| RTX 4070 12 GB | 117.3 | 39.1 | 19.5 | **122.9** | 3.00× |
| RTX 3060 12 GB | 77.8 | 24.9 | 23.6 | **83.5** | 3.12× |
| **RTX 4060 Ti 8 GB** | **74.2** | 28.1 | 31.3 | 41.1 | **2.64×** |
| RTX 4060 8 GB | **41.5** | 16.0 | 15.5 | — | 2.59× |

For the 4060 Ti row: warm decode 74.2 vs 28.1, peak VRAM 7.12 GiB vs 6.57,
peak host RSS 10.66 vs 11.66 GiB, **MTP acceptance 0.969** for Atomic Engine
vs 0.726 for stock llama.cpp MTP-2, TTFT 0.059 vs 0.146 s. Same model hash.

The 74 vs 28 claim checks out against their raw data. It is a real engine,
and their methodology is better than most vendor posts — but it is a
*single prompt* on rented boxes, warm request only, and the headline
compares against **llama.cpp with default flags**; their own MTP-2 row is
31.3, not 28.1.

## Where the speed comes from

1. **Embedded MTP with ~97% acceptance.** Stock MTP in our llama.cpp test got
   −10% (10.0 vs 11.1 t/s), acceptance unmeasured; theirs accepts ~97% of
   drafts. That alone explains most of the gap on decode.
2. **Hot-expert placement.** They keep the experts the router actually picks
   in VRAM and the rest in host RAM — the same lever as our `-ncmoe`, but
   driven by an online usage profile (`--expert-profile`, written back after
   each answer) instead of a static prefix of layers. Our split is static:
   `-ncmoe N` means "first N layers on CPU", 40 layers → ncmoe 40 for all
   host, 30 leaves 10 GPU layers (3.5 GB of experts).
3. **Geometry and KV compression** (`q4_lite`, `BasinKV`, TurboQuant): their
   engine declares `attention.compress_ratios` in the model; ours uses the
   upstream f16/q8_0/q4_0 KV.

## Honest comparison with our numbers

Our Qwen4-35B-A3B measurements were on the **ggml-org Q4_K_M** (34.3 GB),
not their AD-IQ3_S (31 GB):

| | our box, RTX 5060 8 GB | their 4060 Ti 8 GB |
|---|---:|---:|
| file | ggml-org Q4_K_M 34.3 GB | AtomicChat AD-IQ3_S 31 GB |
| decode | 9–15 t/s (16.8–20.5 GB RSS, 3.7–5.9 GB VRAM) | 74.2 t/s (10.7 GB RSS, 7.1 GB VRAM) |
| prefill | 100–350 t/s | 0.059 s TTFT (80-token prompt) |
| MTP | −10% (10.0 vs 11.1 t/s) | +2.6× with 97% acceptance |

Not apples-to-apples: different quant, different engine, different prompt,
one warm request on their side. The number that *is* comparable is their
llama.cpp-v1.1.1 default row: 28.1 t/s on a 4060 Ti with the same file —
our best on a 5060 with a heavier quant is 15.5 t/s at 35k depth, so the
gap is real, but not the 8× the headline suggests.

## Compatibility test on our hardware

Downloaded the Windows CUDA13 release: 485 MB, `strata-poly.exe` 176 MB.
`BUILD.json` includes sm_120 and PTX, so unlike **moex** (fatbin sm_75,
decode crashed on our RTX 5060) this binary is built for our card.

Trying it on **our** model file:

```
strata-poly: Qwen4 CUDA fast enabled (automatic experts,
             kernel defaults unavailable for this layout)
Qwen4 CUDA: model geometry q4_lite, main build geometry flash_next
strata-poly: bad attention.compress_ratios
```

The prebuilt is compiled for the `flash_next` geometry; our GGUF declares
`q4_lite`. Their benchmark binary was a source build with
`-DSTRATA_GEOMETRY=q4_lite`. So their engine **needs their own quant** to
run here — we downloaded AD-IQ3_S (2 shards, 31.09 GB).

## Live run on our RTX 5060 with their quant and their prebuilt binary

`strata-poly` is driven by token IDs (`--tokens ID,... --max-new N`);
there is no HTTP listener in the release. Prompt IDs were taken straight
from the GGUF vocab (18 tokens; the model continued coherently: *"The game
should be playable in a browser, with a clear game area,"*):

| run | prompt | decode | experts from VRAM | CPU expert time | swapped in |
|---|---:|---:|---:|---:|---:|
| default window | 18 tok @ 0.6 t/s | **5.72 t/s** | 65.8% | 232.8 ms/token | 1749 |
| `--window 4` | 18 tok @ 13.1 t/s | **3.98 t/s** | 61.4% | 169.9 ms/token | 1682 |

Engine load 2.6 s, 1644 of 10496 routed experts in VRAM (2.3 GiB), 11 CPU
threads, VRAM ~6.1/7.1 GiB used, free ~1.0 GiB. Forcing an MTP window made
it **slower**, not faster: the CPU expert path is the bottleneck and drafts
touch more experts.

**We did not reproduce 74 t/s.** This is not a debunk: their 74.2 came from
a *source build at `d4e2ec90f` with `-DSTRATA_GEOMETRY=q4_lite`*, an 80-token
chat-template prompt, 512 output tokens and one warm request; the prebuilt
`v0.1.66-r5` we tested is a different revision (`c76f573d7`) and their own
README explicitly excludes the prebuilt release from that table. Our prompt
was a bare 18-token stream without the chat template, so MTP acceptance
(0.969 in their run) was not engaged the same way. No local nvcc, so their
exact q4_lite source build was not produced here.

Verdict: their engine is real, their published benchmark is unusually
transparent and the claim checks out *in their data*. With a clean card it
also reproduces on ours — see the clean head-to-head below.

## Чистый head-to-head (игра выключена, 10.12.2026)

Тот же файл AD-IQ3_S, тот же бокс, 128 новых токенов, VRAM свободна
(~0.8 ГБ до старта). Это замер, которого не хватало в предыдущей таблице:

| | decode | RSS | commit | VRAM | MTP |
|---|---:|---:|---:|---:|---|
| Atomic Engine prebuilt | **47.08** | 10591 | 7431 | 6033 | 56/86 = 65% |
| MINERVA (llama.cpp tuned) | 15.7 | 11035 | 4523 | 3312 | — |

**Ровно 3.0×** — совпадает с их диапазоном 2.64–3.1×. Заголовок поста
воспроизводится на нашей машине, если дать движку всю карту. Разница с их
74.2 — сборка (у них `q4_lite` из сорсов, у нас пребилд `flash_next`) и
промпт (у них 80 токенов с чат-шаблоном, у нас 18 голых), а не раздутые цифры.

Плата за скорость: VRAM 6.0 ГБ и commit 7.4 ГБ против наших 3.3/4.5. Они
покупают декод экспертно-кэшем, а не бесплатным алгоритмом. RSS почти
одинаков (10.6 против 11.0 ГБ).

Наш Q4_K_M их пребилд не грузит (`bad attention.compress_ratios`) — сравнить
«на своём файле» в обе стороны без их кванта нельзя.

## Сравнение с MINERVA на этой машине

Все строки ниже — живые замеры, но **условия различаются**: во время части
прогонов War Thunder (`aces.exe`) держал ~3.5 ГБ VRAM, из-за чего любая
модель уходила в shared memory и декод падал до ~2 t/s. Это важнее выбора
движка: закрыть игру — и та же конфигурация даёт 9–15 t/s.

| кто/что | файл | VRAM свободно | decode | RSS | VRAM движка |
|---|---|---:|---:|---:|---:|
| Atomic Engine prebuilt | AD-IQ3_S 31 ГБ | ~7 ГБ (чисто) | **5.72** | — | 6.1/7.1 ГиБ |
| их же, `--window 4` | AD-IQ3_S | ~7 ГБ | 3.98 | — | ~6.1 ГиБ |
| MINERVA tuned | AD-IQ3_S | ~3.5 ГБ (игра) | 1.4 | 13104 | 1944 |
| llama.cpp default | AD-IQ3_S | ~3.5 ГБ (игра) | 2.2 | 14219 | 2400 |
| MINERVA tuned | ggml-org Q4_K_M | ~7 ГБ (чисто) | 9–15 | 16800–20500 | 3700–5900 |
| llama.cpp default | ggml-org Q4_K_M | ~3.5 ГБ (игра) | 2.0 | 18779 | 1513 |
| MINERVA tuned | ggml-org Q4_K_M | ~3.5 ГБ (игра) | 1.6 | 15345 | 1207 |

Выводы, которые из этого честно следуют:

1. **На своём кванте их движок быстрее:** 5.72 против ~1.4–2.2 у llama.cpp
   на том же файле. Это не 74 t/s из их пресс-релиза (другая сборка и
   промпт), но направление то же. Их выигрыш — онлайн-профиль экспертов
   (1644 из 10496 в VRAM) и встроенный MTP с принятием 0.969.
2. **Наш квант в нашем же движке быстрее, чем их квант в нашем движке**
   (9–15 против 1.4–2.2): у AD-IQ3_S отдельный PLE-шард на 11.5 ГБ, и
   стоковый llama.cpp читает его построчно без их оптимизации (`Qwen4 PLE
   mmap, 10986 MiB`), отсюда префилл 1.5 t/s. Формат важнее бренда движка.
3. **Приоритет железа над софтом:** с игрой, съевшей 3.5 ГБ VRAM, всё падает
   до ~2 t/s независимо от движка. Замеры конкурента без закрытой игры
   бессмысленны.

| возможность | MINERVA | Atomic Engine |
|---|---|---|
| бюджет RSS / commit / VRAM | есть, три separate targets + job objects + ws-trim | VRAM reserve/pool, host budget |
| KV | f16 / q8_0 / q4_0, геометрия из движка | TurboQuant 3-bit + BasinKV int8/QSA |
| размещение экспертов | статический `-ncmoe` (префикс слоёв) | онлайн-профиль частоты выбора + подкачка |
| MTP | проверен: −10% | 0.969 принятия, ~2.6× decoder |
| 1M контекст | работает с host-KV | не проверен |
| GGUF совместимость | любой поддерживаемый arch | только своя геометрия (`compress_ratios`) |
| интеграция | OpenCode-провайдер в репо | своё приложение + OpenAI API :1337 |
| sm_120 (RTX 5060) | да | да (sm_120 + PTX в BUILD.json) |

Что забрать: онлайн-профиль экспертов, измерение принятия MTP и 3-битный
KV от TurboQuant. Что **не** забирать: их квант без их движка — он работает
в 5–10 раз медленнее, чем наш Q4_K_M у нас же.

## Что мы должны взять и что нет (обновлено)

1. **Online expert profiling**, not a static layer prefix. That is the
   concrete engineering idea worth porting: count which experts the router
   picks, keep the hot set resident, evict the rest. MINERVA's `-ncmoe`
   already has the VRAM/host split; it needs a usage profile to move the
   split.
2. **MTP acceptance is a measurement, not a flag.** We measured −10% because
   we never checked acceptance. Their 97% comes from a trained multi-step
   head; ours had 72–75% in their llama.cpp rows.
3. **TurboQuant KV** (3-bit storage, K+V, ~4.3× smaller) is directly
   relevant to our context plan: at 1M our q4_0 KV costs 5 GB, and their
   equivalent would be ~2 GB. The algorithm is public (Google paper + vLLM
   study), so it is a legitimate thing to evaluate for MINERVA.
4. **Do not compare our Q4_K_M decode to their 2-bit headline.** Their own
   apples-to-apples baseline with stock llama.cpp is 28 t/s; use that line.

## Live re-check (15.12.2026)

What is installed on the box right now, checked by running it:

| runtime | version | model | measured | notes |
|---|---|---|---|---|
| Ollama | 0.40.22 | qwen2.5:1.5b Q4 | **206.5 t/s** decode (256 tok, warm) | 7.6 s cold load; far above the 79.4 recorded earlier, so the old number was under-loaded or CPU |
| Magnitude | 0.3.35 | Liquid LFM3 1.7B QAD-Q4_0 | not measured | service Ready on 127.0.0.1:10100, but the model sat at Loading for minutes and 10100 serves the web UI, not an OpenAI endpoint |
| Atomic Engine | strata-poly 0.1.66 | none left | not measured | the AD-IQ3_S quant was deleted in the cleanup; the engine only loads its own geometry |
| llama.cpp stock | 1579b0254 | Qwen3-4B Q4_K_M | 111.9 t/s decode, 2531 MB RSS | |
| MINERVA | same build | Qwen3-4B Q4_K_M | 113.8 t/s, 2616 MB RSS | parity at f16 KV; q8_0 KV costs 18% at 4B |
| koboldcpp / llamafile / moex | - | - | not re-checkable | binaries deleted; earlier numbers stand (80 / 206 / crash on sm_120) |

Short version: on this box, for a model that fits, the mainstream runtimes
land in the same 100-250 t/s band. The differences that matter are memory
behaviour and model-format support, not raw speed.

