# MINERVA 6.0 — Intelligent Memory & Model Lifecycle

Управление не отдельным запуском, а набором локальных моделей: каталог,
жизненный цикл, memory-aware планировщик, eviction, переключение и приоритеты.
Android / Termux / ARM64, без root, без cgroups/CUDA, swap не считается RAM.

Новые модули: `lifecycle.py`, `model_registry.py`, `memory_scheduler.py`,
`task_scheduler.py`, `validation6.py`. Новые таблицы SQLite:
`lifecycle_events`, `model_usage`, `memory_schedule`, `model_registry`.

## 1. Model Lifecycle Manager

Состояния: `unloaded → loading → ready ↔ busy → unloading → unloaded`,
незаконные переходы блокируются. Все операции сериализуются `RLock`:
дублирующий `load` для уже `ready`/`busy` модели просто возвращает существующий
handle, а `unload` для `busy` отклоняется с записью в журнал.

Проверено в `lifecycle_events`: 444 события, включая корректные цепочки
`ready→unloading→unloaded` при shutdown. `_transition` и `load/unload` не
допускают конфликтующих операций.

## 2. Model Registry

`model_registry.discover()` автоматически находит `~/models/*.gguf`, определяет
формат, архитектуру, quant, размер, KV-геометрию и совместимые engines через
`model_catalog`. В `model_usage` пишутся загрузки, генерации и выгрузки;
`usage()` считает частоту и медианное время загрузки. В каталоге, например,
Llama-3.2-1B: `llama`, `Q4_K_M`, 770.3 МБ, 1.236B, kv_heads=8, head_dim=64,
ctx=131072, engines `[llama-server, llama-cli]`.

## 3. Memory-Aware Scheduling

`MemoryScheduler` считает бюджет `(MemAvailable − 256) × 0.9`, оценку пика через
`predictor.predict_peak` и headroom относительно уже резидентных моделей.
`shared`/reclaimable память **не** вычитается из RSS и не считается свободной.

Проверка для SmolLM2 ctx 512: нужно 694.9 МБ при бюджете 1823.5 МБ → `load`.
Планы сохраняются в `memory_schedule`.

## 4–5. Eviction, caching и переключение

При попытке загрузить Qwen2.5-1.5B после двух маленьких моделей планировщик
выбрал:

```
unload SmolLM2-135M, unload Qwen3-0.6B, load Qwen2.5-1.5B
Освобождено 860.1 МБ; большая модель загружена; после состояния:
[unloaded, unloaded, ready]
```

При повторном обращении к уже готовой модели перезапуска нет — используется
готовый engine process. Runtime profile из `runtime_profiles` переиспользуется
через `model_registry.recommended_config`.

## 6. Shared resources

`v6 shared` честно сообщает `confirmed_weight_sharing=false`: общие `.so`
мapped OS, но не гарантированно свободная RAM; mmap-страницы reclaimable, но
не доступны как физическая память; кросс-модельного разделения тензоров в llama.cpp
без явной поддержки нет.

## 7. Приоритеты и starvation

`TaskScheduler` выбирает задачу по `priority + (now − created) × aging`, то есть
ожидание повышает приоритет. Повтор после ошибки ограничен `max_retries=2`,
бесконечного ожидания нет. В multi-model soak было 192 задачи без ошибок.

## 8. Валидация

### Single vs multi

| Режим | switch latency | load time | суммарный RSS | t/s | ошибок |
|-------|---------------:|----------:|--------------:|----:|-------:|
| single (SmolLM2) | 1.29 s | 0.46 s | 183.3 МБ | 102.93 | 0 |
| multi (SmolLM2 + Qwen3-0.6B) | 1.69 s | 1.34 s | 860.4 МБ | 37.10 | 0 |

Мультимодельный режим держит обе модели готовыми; задержка переключения
выше на 0.4 с из-за дополнительных затрат на смешанные запросы, но перезапуска второй модели
при чередовании нет. **Наборы моделей различны** (single — одна маленькая модель,
multi — маленькая + средняя), поэтому `t/s` напрямую несравнимы: в multi
попадают запросы к более медленной модели. Корректно сравнивать только
latency/RSS/errors, не скорость.

### Multi-model soak

300.7 с, 192 запроса, **0 ошибок**, RSS 851.1 → 857.3 МБ (**+6.2 МБ**),
максимум 857.3 МБ. В журнале зафиксирован реальный переход
`thermal_throttling_inferred` и адаптация `threads=3` с последующим
возвратом к `threads=4` — то есть ветка перегрева сработала на настоящей
нагрузке, а не только в имитации.

### Обратная совместимость

`analyze`, `v4 engines`, `v5 efficiency`, `v3/v4/v5` CLI проверены после
добавления 6.0 — работают.

## Критерии завершения

- [x] Централизованное управление жизненным циклом
- [x] Автоматический каталог моделей
- [x] Memory-aware scheduling
- [x] Автоматическая выгрузка и eviction (-busy guard)
- [x] Интеллектуальное переключение и reuse engine process
- [x] Несколько моделей в ограниченной RAM
- [x] Сохранение/переиспользование runtime profiles
- [x] Multi-model stress и soak validation
- [x] Нет неконтролируемого роста памяти (+6.2 МБ за 300 с)
- [x] MINERVA 1–5 без регрессий

## Воспроизведение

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
