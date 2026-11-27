# MINERVA 5.0 — Hardware & Runtime Intelligence

Android / Termux / ARM64, без root, без cgroups/CUDA. Swap не считается
физической RAM. MINERVA теперь понимает состояние железа и сама решает,
как выполнять inference, не выходя за безопасные ресурсы.

Новые модули: `hardware.py`, `cpu_manager.py`, `thermal.py`, `efficiency.py`,
`autotuner.py`, `validation5.py`. Новые таблицы SQLite: `hardware_profiles`,
`thermal_metrics`, `runtime_profiles`; в `runs`/`metrics3` добавлены
`cores`, `freq_mhz`, `thermal_status`, `efficiency`.

## 1. Hardware Intelligence

Обнаружено (`minerva v5 hardware`):

| Параметр | Значение |
|----------|----------|
| Архитектура | aarch64, ARMv8-A, Features: `asimdhp`, `asimddp`, `aes`, `pmull`, `sha2`, `crc32`, `lrcpc` |
| Ядра | 8 онлайн / 8 possible, offline нет |
| Кластеры | `0xd41` Cortex-A78 [4,5,6,7] (big), `0xd05` Cortex-A55 [0,1,2,3] (little) |
| Частоты | `scaling_cur/min/max_freq` читаются; `cpuinfo_cur_freq` — Permission denied |
| Thermal sysfs | 0 зон; `init.svc.thermald=running`, но числовой температуры нет |
| Ускорители | `/dev/dri/card0` есть, но Vulkan/OpenCL бэкенды не собраны → `usable_backends=[]`, CUDA нет |
| Ограничения | нет root, нет cgroups, affinity только read, telemetry частично недоступна |

Никакие системные настройки не меняются; всё недоступное явно помечено как limitation.

## 2. CPU Runtime Management

`CpuManager` определяет big.LITTLE по ARM part (не по частоте — частота
динамически меняется и может перепутать кластеры), читает affinity через
`taskset -p` и `os.sched_getaffinity`, но **не** пытается её менять.

Рекомендация для этого устройства: `threads=4` (число big-ядер), `cap=6`
для `llama-server` и `cap=7` для `llama-cli`. Batch/ubatch подбираются по
памяти: `batch=512`, `ubatch=128`, при дефиците RAM — `128/32`.

## 3. Thermal & Performance Monitoring

`thermal.py` честно сообщает `source=inferred`, `temp_c=null`: датчиков нет.
`ThermalTracker` различает:
- `memory_pressure` — при падении `MemAvailable` ниже 85% бюджета;
- `cpu_contention` — при падении t/s и высоком CPU без роста температуры;
- `thermal_throttling(_inferred)` — при падении частоты/throughput вместе с
  температурным сигналом (если он есть).

Во всех soak-прогонах 5.0 статус был `stable` на 100% запросов — ложных
«перегревов» не зафиксировано.

## 4. Adaptive Runtime Controller

`UnifiedController` после каждого запроса:
- обновляет hardware snapshot и thermal status;
- пересчитывает threads по big.LITTLE и реальным замерам;
- пересчитывает batch/ubatch по доступной RAM;
- при изменении конфигурации делает **перезапуск между запросами**, никогда не внутри запроса;
- соблюдает лимит рестартов на запрос и на сессию.

При искусственном постоянном риске 10 запросов дали ровно 3 рестарта
при `max_session_restarts=3`, дальше — журнал отказов без перезапуска.

## 5. Hardware-Aware Predictor

Признаки предсказателя теперь включают: модель, quant, ctx, KV, `mmap`, FA,
threads, batch, engine, **cores, freq_mhz, thermal_hot**.

| Модель | MAE, МБ | R² |
|--------|--------:|---:|
| Линейная | 953.7 | −4.62 |
| Линейная + взаимодействия | 707.1 | −3.52 |
| **kNN (выбрана)** | **227.6** | **0.699** |
| Константа | 770.4 | −1.10 |

Предсказание throughput (`evaluate_performance`, 192 замера, holdout по
модель×движок): **MAE 3.3 t/s, RMSE 4.6, R² 0.207** — слабое, но обучено
только на реальных данных; на устройстве с одним типом железа ожидать
большего нельзя.

## 6. Runtime Autotuning

`RuntimeAutotuner` перебирает threads × batch × ubatch, отбрасывает risky и
quality-failing конфигурации и сохраняет лучшую в `runtime_profiles`.

Для SmolLM2-135M, ctx 512, `llama-server`, 6 trials:

```
threads=4, batch=512, ubatch=128 -> 104.09 t/s, RSS 183.4 MB, quality 1.0
```

## 7. Energy & Efficiency

Прямых ватт-датчиков нет, поэтому все energy-показатели — косвенные и явно
помечены как `energy_proxy` (tokens/sec per CPU percent). По 40 последним
замерам:

| Метрика | Медиана |
|---------|--------:|
| tokens/sec | 87.13 |
| ms/token | 11.48 |
| MB/token | 15.42 |
| cpu%/token | 0.0 (телеметрия процесса недоступна) |
| efficiency_score | 0.786 |

Баланс скорости, нагрева и памяти оценивается через `efficiency_score`;
температурный риск берётся из `ThermalTracker`.

## 8. Database и валидация

### Статический vs адаптивный режим

Одинаковая модель, ctx=512, промпты, seed, 3 повтора:

| Режим | RSS | t/s | quality | restarts |
|-------|----:|----:|--------:|---------:|
| static (best autotune config) | 177.1 MB | 58.76 | 1.00 | 2 |
| adaptive (5.0 runtime controller) | 178.8 MB | 60.76 | 1.00 | 1 |

Адаптивный режим не ухудшил качество и немного улучшил скорость.

### Soak

- 601.5 с, 516 запросов, 0 ошибок, RSS 178.4 → 179.3 МБ (**+0.9 МБ**),
  t/s медиана 79.0, thermal `stable` на всех запросах, 1 рестарт.
- 180.6 с, 162 запроса, 0 ошибок, RSS 183.6 → 185.0 МБ (**+1.4 МБ**),
  quality 1.0, thermal `stable`, 1 рестарт.

Утечек памяти и деградации качества нет.

### Обратная совместимость

`minerva analyze`, `v3 run`, `v4 engines`, `v4 budget`, `v4 report` проверены
после всех изменений 5.0 — работают. Найденная и исправленная регрессия:
локальный `gguf` в `v5` ветке `cli.py` снова затенял глобальный импорт;
удалено.

## Критерии завершения

- [x] Автоматическое обнаружение аппаратных возможностей
- [x] Мониторинг доступных CPU и thermal metrics (inferred, без выдуманных градусов)
- [x] Hardware-aware prediction (cores/freq/thermal в признаках)
- [x] Автоматический подбор CPU threads и batch
- [x] Адаптация к изменению нагрузки и thermal throttling
- [x] Runtime autotuning с сохранением результатов
- [x] Сравнение производительности и эффективности
- [x] Проверка на длительных нагрузках (601 с + 180 с; плюс 63 мин в 3.0)
- [x] MINERVA 1–4 продолжают работать без регрессий

## Воспроизведение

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
