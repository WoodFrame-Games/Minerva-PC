# MINERVA 2.0 — VALIDATION

Device: POCO X6 Pro, Android 14, Termux, ARM64, no root.
Engine: locally built llama.cpp 1.1.0-dev (clang 21, `-march=armv8.2-a+fp16+dotprod`).
All numbers are medians over measured runs; raw data: `~/minerva/minerva.db`
(tables `runs`, `validation`), reproducible via `~/minerva/bin/minerva validate ...`.

## 1. Одинаковый context size + 3/4. Повторы и RSS/VmHWM/VmPeak

Qwen2.5-1.5B Q4_K_M, ctx=2048 для обоих, 5 повторов x 4 промпта = 20 запросов/режим.

| Режим | RSS | VmHWM | VmPeak | gen t/s | quality |
|-------|----:|------:|-------:|--------:|--------:|
| Стоковый llama.cpp (mmap, f16 KV, FA off) | 2054.4 MB | 2066.2 MB | 5178.2 MB | 10.4 | 1.00 |
| MINERVA (`-lm none`, f16 KV, FA on) | **1186.1 MB** | **1186.4 MB** | **4368.0 MB** | 10.0 | 1.00 |

Экономия **868.2 MB (-42.3%)** при том же ctx, скорость -3.8% (в пределах шума),
качество одинаковое. То есть выигранная память — не только за счёт урезания ctx.

## 2. 100-300 тестов качества + 3/5/6. Холодный/прогретый запуск

SmolLM2-135M-Instruct Q4_K_M, 200 уникальных промптов (арифметика, столицы,
факты, единицы, русский), 5 повторов = **1000 запросов/режим** в прогретом режиме.
Холодный режим: 20 промптов x 2 повтора = 40 запросов/режим
(5 повторов холодного старта дополнительно проверены в п.5).

| Режим | запросов | quality | TTFT | prefill | decode | load |
|-------|---------:|--------:|-----:|--------:|-------:|-----:|
| baseline / cold | 40 | 1.00 | 0.270 s | 258.1 ms | 133.9 ms | 0.44 s |
| MINERVA / cold | 40 | 1.00 | 0.241 s | 233.7 ms | 154.4 ms | 0.645 s |
| baseline / warm | 1000 | 0.59 | 0.108 s | 99.1 ms | 172.0 ms | 0 |
| MINERVA / warm | 1000 | **0.61** | **0.074 s** | **66.0 ms** | **124.7 ms** | 0 |

Качество не ухудшилось (0.61 против 0.59 — в пределах шума и скорее лучше).
Прогретый TTFT лучше на 31%, prefill на 33%, decode на 27%.
Холодная загрузка у MINERVA на 0.2 s медленнее (плата за `-lm none`).

## 5. TTFT / prefill / decode отдельно (Qwen2.5-1.5B, 5 повторов)

| Режим | load | TTFT | prefill | decode | RSS | VmPeak |
|-------|-----:|-----:|--------:|-------:|----:|-------:|
| baseline / cold | 2.765 s | 0.900 s | 890.9 ms | 1174.2 ms | - | - |
| MINERVA / cold | 3.215 s | 0.806 s | 796.2 ms | 1123.2 ms | - | - |
| baseline / warm | 0 | 0.144 s | 131.6 ms | 1155.0 ms | - | - |
| MINERVA / warm | 0 | **0.114 s** | **103.4 ms** | **1082.5 ms** | - | - |

## 7. Несколько GGUF-моделей (ctx=1024, 5 повторов x 3 промпта)

| Модель | Режим | RSS | VmPeak | quality |
|--------|-------|----:|-------:|--------:|
| Q2_K (718 MB) | baseline | 958.1 MB | 3854.5 MB | 1.00 |
| Q2_K | MINERVA | 815.9 MB | 4470.7 MB | 1.00 |
| Q4_K_M (1066 MB) | baseline | 1960.8 MB | 5157.0 MB | 1.00 |
| Q4_K_M | MINERVA | 1162.0 MB | 4438.7 MB | 1.00 |
| Q5_K_M (1226 MB) | baseline | 2349.9 MB | 5517.3 MB | 1.00 |
| Q5_K_M | MINERVA | 1323.1 MB | 4590.7 MB | 1.00 |
| Q8_0 (1807 MB) | baseline | 3201.0 MB | 6600.2 MB | 1.00 |
| Q8_0 | MINERVA | 1905.5 MB | 7826.7 MB | 1.00 |
| SmolLM2-135M | baseline | 217.6 MB | 3195.1 MB | 1.00 |
| SmolLM2-135M | MINERVA | 197.1 MB | 3126.2 MB | 1.00 |

RSS всегда ниже; VmPeak (виртуальное адресное пространство) иногда выше —
на него `RLIMIT_AS` реагирует, но реальная RAM — RSS/VmHWM.

## 8. Стабильность при длительной нагрузке

SmolLM2-135M, 120 с непрерывной генерации, прогретый сервер:
**353 запроса**, RSS 192.5 -> 190.1 MB (рост -2.4 MB), максимум 193.4 MB,
падений нет. Утечки памяти не обнаружено.

## 11. Предсказание пикового RAM

Линейная модель, обученная на 153 реальных замерах:

```
peak_rss = 799.22
         + 1.2491 * model_mb
         + 0.732  * kv_mb
         - 837.44  * no_mmap
         - 29.78   * flash_attn
         - 27.66   * threads
```

MAE **66.0 MB**, RMSE **124.4 MB**, R² **0.9548**.
Пример: для выбранного режима Q4_K_M предсказано 1193.4 MB, измерено 1186.15 MB
(ошибка 7 MB).

## 10. Автоматическое определение безопасного context

Бинарный поиск по предсказанному пику под текущий бюджет (`MemAvailable - 256 MB`, safety 0.9):

| Модель | Бюджет | Безопасный ctx | Предсказанный пик |
|--------|-------:|---------------:|------------------:|
| Q4_K_M | 2556 MB | 32768 (макс. модели) | 1808 MB |
| Q8_0 | 2548 MB | 23458 | 2548 MB |

## 9/12. Адаптивное управление и выбор оптимального режима

`validate select` ранжирует все конфигурации из БД по предсказанному пику,
затем среди вариантов со скоростью >= 90% от лучшей выбирает минимальный RSS.
Для текущего устройства и Q4_K_M выбран:

```
kv=f16, flash_attn=on, load_mode=none, threads=4, ctx=2048
predicted RSS = 1193.4 MB | measured = 1186.2 MB | 9.6 t/s | quality=1.0
```

## Воспроизведение

```bash
M=~/minerva/bin/minerva
$M validate samectx  --ctx 2048 --repeats 5
$M validate models   --ctx 1024 --repeats 5 --prompts 3
$M validate quality  --model ~/models/SmolLM2-135M-Instruct-Q4_K_M.gguf --n 200 --repeats 5
$M validate timings  --model ~/models/qwen2.5-1.5b-instruct-Q4_K_M.gguf --repeats 5
$M validate soak     --model ~/models/SmolLM2-135M-Instruct-Q4_K_M.gguf --duration 120
$M validate predict
$M validate safe-ctx --model ~/models/qwen2.5-1.5b-instruct-Q8_0.gguf
$M validate select   --model ~/models/qwen2.5-1.5b-instruct-Q4_K_M.gguf
$M validate report
```
