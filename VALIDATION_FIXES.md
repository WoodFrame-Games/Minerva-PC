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

## Третий раунд — честная корректировка статусов

| Пункт | Статус | Что реально |
|-------|--------|-------------|
| 1 `minerva run` KeyError gen_tps | fixed | метрики печатаются только при `ok`; при ошибке — `[error]` |
| 2–4 качество | fixed | whitelist окончаний, сравнение чисел по значению, AST для выражений |
| 5 тест нижней границы | fixed | отдельный тест с принудительно низким предсказанием |
| 6–7 анализатор | fixed | перевод/решил классифицируются правильно |
| 8 sliding_window | fixed | учитывается в KV-оценке предсказателя |
| 9–13 пути/патч/кэп | fixed | MINERVA_HOME в ollama/validation, безопасный checkout+fail patch, capability из метаданных, `llama_bin` |
| 14 v7 compare 15 vs 6 | documented | в VALIDATION7 добавлен точный short-run snippet |
| 15 ошибки в сравнении | documented | часть запросов завершилась ошибками; вывод не претендует на стабильный выигрыш |
| 16 точность предсказателя | partially remeasured | после holdout по модели: best=interaction, MAE 229.4 МБ, RMSE 279.5, R² 0.826 (170/203 записей) |
| 17 завышение прогноза | documented | SmolLM2: прогноз 411 МБ против ~183 МБ замера; консервативная поправка 256 МБ |
| 18 мало повторов | documented | автонастройка и static/adaptive остаются с малым числом повторов |
| 19 база не в git | documented | воспроизведение только локально |
| 20 unknown quality | documented | повторы/cascade по качеству на неизвестных промптах не работают по дизайну |
| 21 CI | not-fixed | тесты нужно запускать вручную |
| 22 история git | not-fixed | старый `minerva.db` остался в прошлых коммитах; удалён только из HEAD |
| 23 завышенные статусы | fixed | этот раздел явно отличает fixed / documented / not-fixed |
| 24 один телефон | not-fixed | все замеры с одного устройства |
| 25 слои > пользы | documented | базовая экономия по-прежнему в основном от `-lm none` и ctx |

Итог: не «всё исправлено», а «критичные функциональные баги исправлены,
ограничения измерений названы прямо».

## Четвёртый раунд (после последнего разбора)

| Пункт | Статус | Что реально |
|-------|--------|-------------|
| 1 sliding window OOM-риск | fixed | KV для Gemma 3 считается по полному ctx; window больше не уменьшает бюджет |
| 2 planner/predictor согласованы | fixed | оба используют `gguf.kv_mb(info, ctx, dtype)` без window |
| 3 русские глаголы reasoning | fixed | `объясни(те|ть)`, `сравни(те|ть)`, `реши(те|ть)`, `докажи(те|ть)` |
| 4 ложный translation | fixed | убраны `перевод`/`перевед` как общие подстроки |
| 5 «12+7 is 20, not 19» | fixed | требуется ровно одно число в ответе |
| 6 «4,5» | fixed | два числа → отказ |
| 7 1/3 и 0.33 | fixed | дробь принимается как `1/3` или decimal с точностью 1e-6 |
| 8 quality 1.00 мало значит | documented | score — keyword probe, не objective intelligence |
| 9 unknown quality | documented | повторы/cascade на неизвестных промптах не срабатывают |
| 10 capability >=2B | fixed | логарифм параметров × quantization factor из метаданных |
| 11 bin/minerva MINERVA_HOME | fixed | launcher читает `MINERVA_HOME` |
| 12 README | fixed | патч в `patches/`, добавлен раздел Tests |
| 13 index.html | fixed | кнопки для всех VALIDATION*.md |
| 14–20 достоверность | documented | в VALIDATION7/FIXES прямо указаны ограничения; ничего не «доказано сверх меры» |
| 21 CI | fixed | `.github/workflows/tests.yml`: compileall + bash -n + unittest |
| 22 история git | not-fixed | старый db остался в прошлых коммитах |
| 23 статус sliding window | fixed | исправленный статус записан здесь |
| 24 слои/команды | documented | базовая экономия по-прежнему `-lm none` + ctx; v3–v7 — исторические имена |

## Пятый раунд (последний разбор)

| Пункт | Статус | Исправление |
|-------|--------|-------------|
| 1 serve слушал 0.0.0.0 | fixed | по умолчанию `127.0.0.1`; явное предупреждение при другом host |
| 2 tps в long_dialogue.csv | fixed | отдельные колонки `predicted_n` и настоящий `tps`; CSV пересоздан |
| 3 верные ответы отклонялись | fixed | эхо-выражение вычитается: `2+2=4` и `The answer to 2+2 is 4.` = 1 |
| 4 бесполезный совет | fixed | если не помещаются сами веса, советуем только меньший quant |
| 5 serve без бинарника | fixed | проверка файла + понятная ошибка вместо traceback |
| 6 context save перезаписывал | fixed | append сообщений, `--role user/assistant` |
| 7 перевод | fixed | `Нужен перевод`/`Можешь перевести` работают, `перевод на карту` — нет |
| 8 калибровка simple | fixed | пересчитывается из текущей БД на каждом прогнозе |
| 9 убийство процесса | fixed | добавлен controller-level тест с мертвым процессом и рестартом с меньшим ctx |
| 10 давление 200 МБ | documented | это легкая имитация, не реальная нехватка RAM на 7 ГБ |
| 11 тест согласованности | fixed | теперь сравнивает KV-член planner/predictor по формуле |
| 12 CI | fixed | статус исправлен: workflow добавлен |

## Шестой раунд

| Пункт | Статус | Исправление |
|-------|--------|-------------|
| 1 тест восстановления требует llama-server | fixed | в `UnifiedController` добавлен `adapter=`; тест инъецирует stub до конструктора, движок не нужен. 29/29 тестов проходят без llama.cpp |
| 2 повтор вопроса = верный ответ | fixed | эхо без числа теперь оценивается 0 (`2+2`, `2+2 = ?`, `I don't know…`) |
| 3 совет при нехватке буферов | fixed | отдельная ветка `buffers` → только квант/закрыть приложения |
| 4 перевод | fixed | языковые шаблоны для `Перевод на/с …`; убраны `перевести деньги`, `перевод на карту` |
| 5 калибровка simple | fixed | база считается одной формулой `_simple_base` и при обучении, и при прогнозе |
| 6 context save на битом файле | fixed | предупреждение и новый файл вместо traceback |

## Седьмой раунд

| Пункт | Статус | Исправление |
|-------|--------|-------------|
| 1 context save терял данные | fixed | нечитаемый/чужой JSON переименовывается в `.bak` (или `.bak.<ts>`) до записи |
| 2 калибровка simple | fixed | в `predict_peak` убрана формула `+200`; используется `s["base"]` как при обучении |
| 3 повтор дроби | fixed | `1/3 = ?` и `I don't know what 1/3 is.` → 0; голое `1/3` → 1 |
| 4 перевод | fixed | открытый список языков; защита от денег/бабушки/карты; `Дай перевод фразы` работает |
| 5 context prompt без файла | fixed | понятная ошибка и подсказка вместо traceback |

## Восьмой раунд

| Пункт | Статус | Исправление |
|-------|--------|-------------|
| 1 чужой JSON context save | fixed | любой файл без валидного `messages` переименовывается в `.bak`; дополнительные поля валидного файла сохраняются |
| 2 базовые просьбы о переводе | fixed | шаблоны не требуют пробела после слова; `Переведи.`/`Переведи:` работают |
| 3 фразовые дроби | fixed | `The answer is 1/3`, `It is 1/3.` принимаются; эхо по-прежнему нет |
| 4 деньги | fixed | exclusion-list расширен (`денег`, `рубл`, `средств`, `на карту`, `бабушк`) |
| 5 открытый список языков | fixed | шаблон `перевод на\s+\w+` принимает любой язык, включая арабский |

## Девятый раунд (шестикратная перепроверка)

| Пункт | Статус | Исправление |
|-------|--------|-------------|
| 1 «Переведите это» | fixed | шаблон `переведи(?:те)?\b` |
| 2 настоящие просьбы с «деньгами» внутри текста | fixed | глобальный фильтр заменён на exclusion только для объекта просьбы |
| 3 ложные переводы | fixed | перевод на язык требует `-ский/-ского`; `перевести часы` исключён |
| 4 `path` в контексте | fixed | `dialogue.save(path, messages, extra: dict)` — коллизии нет, поля сохранены |
| 5 произвольные вступления дроби | fixed | дробь принимается как последний числовой токен (`It's 1/3`, `Ответ: 1/3`) |

Перепроверка: `unittest discover` **6/6 запусков OK (35 тестов)**; ручные проверки классификации/scoring/контекста **6/6 OK**.

## Проверка

```bash
python3 -m unittest discover -s tests -v   # 11 tests, OK
~/minerva/bin/minerva analyze ~/models/SmolLM2-135M-Instruct-Q4_K_M.gguf
~/minerva/bin/minerva v7 analyze -p "Summarize this"
~/minerva/bin/minerva v7 run --mode routed -p "What is 12+7? Answer with just the number."
```
