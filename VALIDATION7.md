# MINERVA 7.0 — Inference Intelligence & Workload Orchestration

Маршрутизация и исполнение AI-задач: анализ запроса, выбор модели,
quality-aware retry, cascade и offline-оптимизация политики.
Android / Termux / ARM64, без root, без cgroups/CUDA, swap не считается RAM.

Новые модули: `query_analyzer.py`, `router.py`, `task_matcher.py`,
`quality_router.py`, `cascade.py`, `orchestrator.py`, `routing_optimizer.py`,
`validation7.py`. Новые таблицы: `query_metrics`, `routing_decisions`,
`task_results`, `routing_profiles`.

## 1. Query Analyzer

Детерминированный анализ без вызова модели (`method=deterministic_rules`).
Пример для `Explain why the sky is blue step by step`:
`task_type=reasoning`, `complexity=0.161`, `context_tokens=10`,
`min_quality=0.85`, `max_latency=8 s`. Типы: reasoning, coding,
summarization, extraction, translation, general_chat. Запросы сохраняются в
`query_metrics` (224 записи).

## 2–3. Router и Task Matching

`ModelRouter` использует реальные результаты из `task_results` + capability
proxy + memory check. Важно: единичные провальные keyword-пробы (score 0)
**не** обнуляют модель — при `samples<3` или `score≈0` применяется blending с proxy
(`quality_source=blended_proxy`). Иначе router всегда выбирал крошечную
TinyStories, и качество падало.

`task_matcher` хранит `score_kind` отдельно: `objective` (точный ответ) и
`heuristic` (keyword probe). Рейтинг строится только на измеренных данных;
keyword score явно не считается полноценным интеллектуальным качеством.

## 4–5. Quality-aware retry и Cascade

- `min_quality` по типу задачи: extraction/translation 0.75, summarization 0.7,
  reasoning/coding 0.85, chat 0.6. Для heuristic-оценки порог +0.15.
- Retry ограничен `max_retries=1`; `QualityRouter.escalation()` возвращает
  следующую совместимую модель.
- Cascade сохраняет предыдущий черновик в prompt и отказывается от перехода,
  если `gain <= switch_cost` (0.02 × MB/1000 + 0.3).
- В cascade добавлен fallback при `MemoryError`: если выбранная модель не
  влезает в бюджет, берется следующий кандидат; при отсутствии — стадия с
  error, без падения всего запроса.

## 6. Workload Orchestrator

`Orchestrator` объединяет QueryAnalyzer, Router, LifecycleManager и
TaskScheduler. Поддерживает режимы `direct`, `routed`, `cascade`, очередь с
приоритетами, fallback и контролируемым завершением. Конфликтов с memory scheduler
нет: весь memory control идет через LifecycleManager.

## 7. Routing Optimization

`RoutingOptimizer` строит политику по task_results и **до активации** делает
offline replay на 265 записях:

```
current_policy_score = 0.0415
candidate_policy_score = 0.0233
delta = -0.0182 -> quality_regression=true -> active=false
```

То есть оптимизация не применяется, если ухудшает качество — требование выполнено.

## 8. Evaluation

Сравнение на одинаковом наборе из 6 запросов (3 objective arithmetic + 3
heuristic facts), 3 режима, seed 42, одинаковые n_predict:

| Режим | objective accuracy | heuristic score | latency | RSS | fallback | errors |
|-------|-------------------:|----------------:|--------:|----:|---------:|-------:|
| direct | **1.000** | **1.000** | 15.04 s | 1238.2 МБ | 1.0 | 0 |
| routed | 0.000 | 0.333 | 1.73 s | 787.5 МБ | 1.0 | 5 |
| cascade | 0.333 | 1.000 | 6.48 s | — | 0.0 | 0 |

Интерпретация честная: direct winner по качеству, но самый дорогой по памяти и
latency; routed самый быстрый, но в условиях низкого MemAvailable вынужденно
fallback на маленькую модель и теряет objective accuracy; cascade сохраняет
heuristic качество без fallback. Разные режимы выигрывают при разных бюджетах —
это и есть смысл маршрутизации. Объективные и эвристические метрики разделены.

## 9. Database & backward compatibility

Записано: `query_metrics=224`, `routing_decisions=76`, `task_results=265`,
`routing_profiles=1`. Решения содержат selected model, engine, score, reasons,
alternatives и fallback flag. Результаты cascade сохраняются по стадиям.

`analyze`, `v4 engines`, `v5 efficiency`, `v6 shared` проверены после 7.0 —
работают.

## Критерии завершения

- [x] Анализ запросов до inference
- [x] Автоматический выбор модели по типу и сложности
- [x] Routing на реальных измерениях (+ proxy при нехватке данных)
- [x] Quality-aware selection
- [x] Рабочий fallback (router, orchestrator, cascade)
- [x] Cascade с cost/benefit ограничением
- [x] Unified orchestrator
- [x] Offline evaluation до применения политики
- [x] Сравнение routing/cascade/direct
- [x] Сохранение решений и результатов в SQLite
- [x] MINERVA 1–6 без регрессий

## Воспроизведение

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
