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
| Кластеры | `0xd41` Cortex-A78 [4,5,6,7] (big), `0xd05` Cortex-A55 [0,1,2,3] (little); коды A715/A510/X3 исправлены на `0xd4d`/`0xd46`/`0xd4e` |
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
- `memory_pressure` — при падении `MemAvailable` ниже 85% **базового** значения
  сессии (старая формула с текущим бюджетом была математически недостижима);
- `cpu_contention` — при падении t/s и cpu_pct > 30 (раньше порог был 70 и
  метрика бралась как медиана, из-за чего ветка никогда не срабатывала);
- `thermal_throttling(_inferred)` — при падении частоты ≥10% и throughput,
  либо при росте температуры.

Проверено на управляемых входах: `cpu_pct=85` + t/s 80→50 даёт
`cpu_contention`; частота 2500→2000 МГц + t/s 80→70 даёт
`thermal_throttling_inferred`; `MemAvailable` 2000→1500 даёт
`memory_pressure`. Все три ветки достижимы и журналируются с detail.
В реальных soak-прогонах статус оставался `stable` — но это не «доказательство
отсутствия перегрева», а следствие отсутствия датчиков.

## 4. Adaptive Runtime Controller

`UnifiedController` после каждого запроса:
- обновляет hardware snapshot и thermal status;
- пересчитывает threads по big.LITTLE и реальным замерам;
- пересчитывает batch/ubatch по доступной RAM;
- при изменении конфигурации делает **перезапуск между запросами**, никогда не внутри запроса;
- соблюдает лимит рестартов на запрос и на сессию;
- сессионный лимит восстанавливается на 1 после `restart_cooldown_s` (минимум 5 с) спокойствия.

Исправлено: `_adapt_runtime` больше **не применяет** конфигурацию, которую
бюджет пометил как `danger` — вместо этого берётся безопасная удешевлённая
или адаптация пропускается. При искусственном постоянном риске 4 запроса дали
ровно 2 рестарта при `max_session_restarts=2`, дальше — отказы; после
имитации 10 с спокойствия счётчик восстановился с 2 до 1.

## 5. Hardware-Aware Predictor

Признаки предсказателя теперь включают: модель, quant, ctx, KV, `mmap`, FA,
threads, batch, engine, **cores, freq_mhz, thermal_hot, hw_known**. Старые
строки без телеметрии помечаются `hw_known=0`, новые получают реальные
`cores/freq_mhz/thermal_status` (проверено: в `runs` появились строки с
`cores=8`, `freq_mhz=600/1225`, `thermal_status=normal`). Для моделей крупнее
максимальной в истории (>1.3×) kNN больше не экстраполирует: включается
аналитическая формула. Модель 3000 МБ теперь получает прогноз 3296 МБ
(`mmap=false`) / 5846 МБ (`mmap=true`) вместо аномально низких 230 МБ.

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

Для SmolLM2-135M, ctx 512, `llama-server`, 6 trials. Автонастройка теперь
запирает конфиг (`adapt_enabled=False, lock_config=True`), поэтому каждый
замер действительно относится к перебираемой конфигурации. Со stub-движком
проверено: три последовательных запроса с `threads=8, batch=128` ушли с
одинаковыми значениями.

Лучший результат:

```
threads=2, batch=512, ubatch=128 -> 94.9 t/s, RSS 183.2 MB, quality 1.0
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
| cpu%/token | 0.0 (мгновенный cpu_pct процесса в старых записях) |
| efficiency_score | 0.786 |

Бонус за стабильное состояние теперь начисляется и для `normal`/`unknown`;
раньше проверялся только `stable`, поэтому бонус не давался никогда.
Мгновенный `process_cpu_pct` берётся из монитора, а не из медианы по всему
запросу.

Баланс скорости, нагрева и памяти оценивается через `efficiency_score`;
температурный риск берётся из `ThermalTracker`.

## 8. Database и валидация

### Статический vs адаптивный режим

Одинаковая модель, **один и тот же проверенный конфиг** `ctx=512, kv=f16,
threads=4, batch=512, ubatch=128` у обоих режимов (фактические конфиги
записываются в `used_configs` для каждого запроса). Раньше static молча
подменялся на `ctx=256/q8_0`, поэтому сравнение было недействительным.

Два прогона по 3 промпта × 3 повтора:

| Прогон | static t/s | adaptive t/s | RSS static/adaptive | quality | restarts |
|--------|-----------:|-------------:|--------------------:|--------:|---------:|
| 1 | 86.06 | 63.75 | 184.2 / 184.1 МБ | 1.00 / 1.00 | 0 / 0 |
| 2 | 54.00 | 79.55 | 181.3 / 182.0 МБ | 1.00 / 1.00 | 0 / 2 |

Медианы: static ~70.0 t/s, adaptive ~71.7 t/s — разница в пределах шума
(троттлинг/переключение ядер). Качество одинаковое, RSS одинаковый.
Вывод: при одинаковом стартовом конфиге адаптивный режим не деградирует
качество и не даёт стабильного выигрыша по скорости на этом маленьком
тесте; его ценность — в адаптации при изменении условий.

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
