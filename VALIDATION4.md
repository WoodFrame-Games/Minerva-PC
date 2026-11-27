# MINERVA 4.0 — Engine Independence

Развитие MINERVA в универсальный управляющий слой: ядро не знает, какой
inference engine запускает модель. Android / Termux / ARM64, без root,
без cgroups/CUDA, swap не считается RAM.

## 1. Engine Abstraction Layer

- `engines/base.py` — единый контракт `EngineAdapter`: `detect()`, `version()`,
  `describe()`, `supports(model)`, `start()`, `generate()`, `stop()`,
  `engine_overhead_mb()`.
- `engines/registry.py` — автоматическое обнаружение адаптеров без импорта их в ядро;
  в `ADAPTERS` достаточно добавить путь к классу, чтобы подключить новый engine.
Таблица capabilities сохраняется в SQLite (`engines`).

Обнаружено и зарегистрировано:

| Engine | persistent | streaming | TTFT | HTTP API | runtime reconfig | batch/KV config |
|--------|-----------|-----------|------|----------|------------------|-----------------|
| `llama-server` | да | да | да | да | нет (перезапуск) | да |
| `llama-cli` | нет | нет | нет | нет | да (новый процесс) | да |
| `ollama` | адаптер есть | да | нет | да | нет | нет |

`ollama` в текущем Termux не установлен (бинарник не найден), поэтому не
активируется; подключение не требует изменений в ядре.

## 2. Multi-Engine Support

Работают два engine-адаптера с унифицированным API запуска, генерации,
мониторинга и завершения:
- `llama-server` — постоянный HTTP-процесс, стриминг, точный TTFT;
- `llama-cli` — одноразовый процесс на запрос, без стриминга.

Оба используют одну GGUF-модель и одинаковый конфиг-словарь MINERVA
(`ctx`, `kv_dtype`, `flash_attn`, `mmap`, `threads`, `batch`, `ubatch`, `seed`).
Проверено: `minerva v4 run --engine llama-server` и `--engine llama-cli` — оба
вернули корректный ответ и записали метрики в `metrics3` / `cross_runs`.

## 3. Universal Model Compatibility

`model_catalog.describe()` определяет формат по magic-байтам, читает GGUF-метаданные
(архитектура, quant, число параметров, layers, KV-геометрия, ctx) и сопоставляет
их с `capabilities` движков.

Пример для Qwen2.5-1.5B Q4_K_M:

```
format=gguf, arch=qwen2, quant=Q4_K_M, params_b=1.777,
layers=28, kv_heads=2, head_dim=128, ctx=32768,
compatible_engines=[llama-server, llama-cli], warnings=[]
```

## 4. Cross-Engine Predictor

`predictor.py` расширен признаками движка (`engine_cli`, `engine_ollama`) и
оценкой нагруженных комбинаций модель×engine. Holdout: **leave-one-group-out**
(ни одна группа модель×движок не участвует в обучении). 200 замеров, 10 групп.

| Модель | MAE, МБ | RMSE, МБ | R² |
|--------|--------:|---------:|---:|
| Линейная | 958.2 | 1552.8 | −4.78 |
| Линейная + взаимодействия | 699.1 | 1368.0 | −3.49 |
| **kNN (выбрана)** | **227.7** | **358.4** | **0.692** |
| Константа | 764.7 | 940.8 | −1.12 |

Статистические линейные модели не переносятся на новые движки; kNN остаётся
лучшей и используется во всех расчётах бюджета.

## 5. Universal Budget & Safety

`BudgetManager` теперь принимает `engine=` и использует engine-специфичный
прогноз; `UnifiedController` наследует защиту MINERVA 3.0:
- предварительная оценка `danger / warn / ok`;
- блокировка заведомо рискованных конфигураций;
- журнал событий (`events`), лимит рестартов = 2;
- graceful stop + перезапуск с более дешёвой конфигурацией.

Проверка: Q8_0 ctx 32768 → `danger`, `risk 1.40`, прогноз 3619 МБ > бюджет
2585 МБ; безопасный ctx 1024 с `-lm none` → `ok`, `risk 0.52`.

## 6. Adaptive Engine Selection

`selector.py` ранжирует совместимые движки по реальным измерениям
(`cross_runs`, `runs`), а не только по прогнозу: stability, t/s, quality и
фактический RSS. Среди движков со скоростью ≥90% от лучшей выбирается
движок с **минимальным измеренным RSS**.

Результат для Qwen2.5-1.5B: выбран `llama-server` (RSS 1158.9 МБ) вместо
`llama-cli` (2051.4 МБ), quality 1.0 у обоих.

## 7. Cross-Engine Benchmark

Одинаковая модель, ctx=1024, 4 промпта × 5 повторов (12 запросов/движок
в финальном прогоне), seed 42, temp 0, `-lm none`, `-fa on`, f16 KV.

| Движок | RSS | VmHWM | VmPeak | TTFT | prefill | decode | load | t/s | quality |
|--------|----:|------:|-------:|-----:|--------:|-------:|-----:|----:|--------:|
| llama-server | **1158.9** | **1159.7** | **4474.8** | 0.355 s | 344 мс | 1032 мс | 4.74 s | 9.465 | 1.00 |
| llama-cli | 2051.4 | 2065.9 | 5203.2 | — | 231 мс | 1531 мс | 4.57 s | 10.45 | 1.00 |

`llama-server` экономит 892.5 МБ RSS (−43.5%) при сопоставимой скорости.
TTFT у CLI недоступен по определению адаптера (нет стриминга).

## 8. Unified Controller

`unified_controller.UnifiedController` расширяет `AdaptiveController`:
- проверяет совместимость модели через `model_catalog`;
- держит `EngineAdapter` вместо прямого вызова `llama-server`;
- мониторинг подключается к PID реального процесса движка;
- engine-specific метрики пишутся в `metrics3` и `cross_runs` с полем `engine`;
- переключение движка/конфигурации происходит только между запросами.

Проверено: `minerva v4 run` на обоих движках и `minerva v3 run` (обратная
совместимость) — работают, quality 1.0.

## 9. Database & Backward Compatibility

Миграции **аддитивные**, старые данные не тронуты:
- `runs`, `metrics3`: добавлено поле `engine` (default `llama-server`);
- новые таблицы `engines`, `cross_runs`;
- `store.save_run/save_metrics3` сохранили прежние сигнатуры (новый аргумент
  с default-значением);
- старые CLI `probe`, `analyze`, `plan`, `run`, `bench`, `validate`, `v3` работают.

Состояние БД после валидации: `runs=204`, `metrics3=3779`, `events=5247`,
`cross_runs=26`, `engines=4`, `validation=402`.

## Критерии завершения

- [x] Минимум 2 работающих engines — llama-server + llama-cli
- [x] Независимость ядра от движка — только `EngineAdapter` / `registry`
- [x] Автоматический выбор engine и конфигурации — `selector.select()`
- [x] Cross-engine resource prediction и validation — MAE 227.7 МБ, R² 0.692
- [x] Рабочие safety, monitor и recovery — унаследованы от 3.0
- [x] Сравнительные тесты в SQLite — `cross_runs`, `validation`, `metrics3`
- [x] MINERVA 3.0 функциональность не сломана — `v3 run/report` проверены

## Исправления после публикации

- `cli.py`: локальный `from . import ... gguf` в ветке `v4 budget` делал имя
  `gguf` локальным для всей `main()` — `analyze`, `plan`, `run`, `v3/v4 budget`
  падали с `UnboundLocalError`. Импорт убран, используется модульный `gguf`.
- `predictor.py`: на пустой БД предсказатель больше не бросает `RuntimeError`.
  `evaluate()` возвращает пустой отчёт, а `fit_final()` переключается на
  аналитическую модель `model_mb + KV + overhead (+ engine overhead)` с
  консервативной поправкой 256 МБ. Бюджет и контроллеры работают без истории.
- `controller.py`: `preflight()` проверяет все `max_restarts+1` кандидатов,
  включая вторую удешевлённую конфигурацию; `restarts` сбрасывается на каждый
  запрос, а `total_restarts` ведёт суммарный журнал.
- `unified_controller.py`: `generate()` перехватывает ошибки старта/генерации
  движка, журналирует их, делает не более `max_restarts` рестартов с более
  дешёвой конфигурацией и сохраняет неудачный запуск в SQLite.

### Второй раунд (после проверки пользователя)

- Из рабочей БД удалены записи, созданные имитациями: `cross_runs` id 27,
  `metrics3` id 3780, а также все события сессий `20261127T202811-b5f774`
  (`simulated engine crash`) и `20261127T202737-223bc4` (`predicted 99999 MB`).
  Реальные замеры не тронуты. `selector` больше не видит поддельных данных.
- `predictor.py`: исправлен `ValueError: min() arg is an empty sequence` —
  если все holdout-группы слишком малы (например, 2 группы по 2 замера),
  `evaluate()` возвращает отчёт с `best=analytic` вместо падения.
- Аналитическая формула стала консервативной при `mmap`: добавлена надбавка
  `0.85 * model_mb`, так как llama.cpp держит и маппинг файла, и буфер весов
  (по замерам VALIDATION.md: 2059 МБ с mmap против 1160 МБ с `-lm none`).
- `controller.py` / `unified_controller.py`: `_restart_if_needed()` вынесен
  из `try` — после успешного ответа запрос больше не отправляется повторно,
  даже если пост-обработка упала (ошибка только журналируется).
- Введен `max_session_restarts` (по умолчанию `2 * max_restarts`, минимум 2):
  лимит рестартов действует не только в рамках одного запроса, но и за всю
  сессию. `total_restarts` — счётчик журнала, `restarts` — на запрос.

## Воспроизведение

```bash
M=~/minerva/bin/minerva
$M v4 engines
$M v4 model --model ~/models/qwen2.5-1.5b-instruct-Q4_K_M.gguf
$M v4 budget --model ~/models/qwen2.5-1.5b-instruct-Q4_K_M.gguf --engine llama-server
$M v4 run --model ~/models/SmolLM2-135M-Instruct-Q4_K_M.gguf --engine llama-server -p "What is 2+2?"
$M v4 run --model ~/models/SmolLM2-135M-Instruct-Q4_K_M.gguf --engine llama-cli -p "What is 2+2?"
$M v4 bench --model ~/models/qwen2.5-1.5b-instruct-Q4_K_M.gguf --ctx 1024 --prompts 4 --repeats 3
$M v4 select --model ~/models/qwen2.5-1.5b-instruct-Q4_K_M.gguf
$M v4 predict-eval
$M v4 report
```
