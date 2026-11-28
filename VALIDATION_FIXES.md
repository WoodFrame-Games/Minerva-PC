# MINERVA 7.0 — разбор 37 замечаний

Статусы: `fixed` — исправлено кодом, `documented` — честно отражено в отчёте,
`partial` — улучшено частично, `not-fixed` — оставлено как есть.

| # | Замечание | Статус | Что сделано |
|---|-----------|--------|-------------|
| 1 | scoring по чужим промптам | fixed | `quality.score_pair(prompt, answer)` в orchestrator/cascade; boundary-aware матчинг |
| 2 | профили на плохих оценках | fixed | старые heuristic-строки помечены `invalidated` миграцией `user_version=7` |
| 3 | locked config подменяется | fixed | при `lock_config` отказ от удешевления в обоих контроллерах |
| 4 | модель в `loading` после падения конструктора | fixed | конструктор перенесён внутрь `try`, переход в `failed` |
| 5 | двойной вычет памяти | fixed | `headroom = budget`; резидентные RSS уже учтены в MemAvailable |
| 6 | нижняя граница < весов | fixed | `floor = size_mb + kv_mb + 32` |
| 7 | memory_pressure от до-загрузки | fixed | baseline пересчитывается после успешной загрузки модели |
| 8 | recovery лимита на запрос позже | fixed | `_can_restart()` в начале `generate()` |
| 9 | только MemoryError/RuntimeError | fixed | `except Exception` в cascade/orchestrator |
| 10 | Summarize/Переведи, fix/скобки | fixed | паттерны переписаны |
| 11 | used_configs после адаптации | fixed | снимок конфига до `generate()` |
| 12 | KeyError 'answer' | fixed | `.get('answer') or .get('content') or ''` |
| 13 | мнимые prefill/decode в cli | fixed | `None` + `timings_measured=false` |
| 14 | quant -1025 | fixed | отсутствующий `general.file_type` → `unknown` |
| 15 | head_dim/value/sliding | fixed | `value_length`, `sliding_window` в анализе |
| 16 | ollama create без проверки | fixed | проверка returncode |
| 17 | коды X4/X925 | fixed | `0xd82`, `0xd85` |
| 18 | выдуманный thermal_status | fixed | пустая строка, если не измерялось |
| 19 | "42" как ответ на 2+2 | fixed | boundary regex `(?<!\d)4(?!\d)` |
| 20 | holdout по модель+движок | fixed | группировка только по модели |
| 21 | один прогон вместо нескольких | documented | VALIDATION7 медианы по 8/4/3 прогонам |
| 22 | 6 запросов вместо 15 | documented | явно указано 15 по умолчанию |
| 23 | unfamiliar в профилях | fixed | строки удаляются после unfamiliar-запросов |
| 24 | разброс автонастройки | documented | VALIDATION5/README: число повторов мало, разброс велик |
| 25 | single/multi разные модели | documented | VALIDATION6: t/s напрямую несравнимы |
| 26 | экономия смешивает флаги | documented | README: -lm none + ctx 2048 раздельно |
| 27 | выигрыш по скорости нестабилен | documented | README: диапазон −32% … +38% |
| 28 | поправка 0.85 по одной модели | documented | README: эвристика, не константа |
| 29 | нет тестов | fixed | `tests/test_core.py`, 11 unittest-тестов |
| 30 | нет LICENSE | fixed | MIT, WoodFrame-Games |
| 31 | нет описания пакета | fixed | `pyproject.toml` |
| 32 | БД и локальные пути в git | fixed | `minerva.db` удалён из git, добавлен .gitignore |
| 33 | llama.cpp без pin | fixed | `LLAMA_CPP_COMMIT=e087c6c` в build_llama.sh |
| 34 | перезапись main.cpp | fixed | отдельный patch-файл `patches/llama_cli_exit.patch` |
| 35 | хардкод путей | partial | `minerva/config.py` с env-оверрайдами; часть модулей переведена |
| 36 | прокси без аутентификации | fixed | `connect_proxy.py` удалён из репозитория |
| 37 | сложность > выигрыша | documented | README: слои опциональны, базовый путь `analyze`/`run` |

## Второй раунд (после повторного разбора)

| Пункт | Статус | Исправление |
|-------|--------|-------------|
| build_llama.sh короткий хеш | fixed | полный 40-значный `e087c6c4e7bf6b773a6d3cf6c5bdd41fa6d9e2c1` |
| Сломанные основы qualitatively | fixed | `_has_token`: кириллица и слова ≥4 символов сопоставляются по префиксу; «Москва», «вода», «Голубой», «scattering» проходят |
| Неизвестный запрос = 0 | fixed | `score_pair()` возвращает `None`, `score_kind=unknown` не вызывает retry |
| 6 арифметических запросов роутера | fixed | generic arithmetic fallback в `score_pair` |
| Тесты на чистой машине | fixed | 14 тестов, синтетические GGUF во временной директории, никаких `~/models` или рабочей БД |
| test_missing_file_type | fixed | теперь парсит реально созданный минимальный GGUF без `general.file_type` |
| test_floor | fixed | statistical branch с 2×8 записями; проверяет физический floor |
| summary/Summarization/код | fixed | PATTERNS переписаны, `x = foo(1); print(x)` → coding |
| memory_pressure у прямого контроллера | fixed | baseline пересчитывается в `_start()` после загрузки движка |
| obsolete scores штрафуют | fixed | `task_matcher.profiles()` пропускает `invalidated` и `score=None` |
| VALIDATION7 старые цифры | documented | старые медианы объявлены невалидными, добавлен свежий прогон после исправления |

## Проверка

```bash
python3 -m unittest discover -s tests -v   # 11 tests, OK
~/minerva/bin/minerva analyze ~/models/SmolLM2-135M-Instruct-Q4_K_M.gguf
~/minerva/bin/minerva v7 analyze -p "Summarize this"
~/minerva/bin/minerva v7 run --mode routed -p "What is 12+7? Answer with just the number."
```
