# Планировщик поиска (T-0040)

Пакет `ivi_agent/planner/`: LLM составляет план вызовов инструментов, код проверяет его и исполняет. Постановка — [T-0040](../tasks/T-0040-llm-tool-router.md).

## Модули

| Файл | Назначение |
|---|---|
| `schema.py` | Pydantic-схема `AgentStep` и 10 инструментов (строгая, `extra="forbid"`, дискриминатор `tool`). Контракт имён полей |
| `llm.py` | Клиенты `DeepSeekClient` (основной) и `RouterAIClient`, `LLMResult`, `LLMError`, `client_from_env()` |
| `prompts.py` | Системный промпт (роль, инструменты, правила, справочники, примеры) и `build_messages(...)` |
| `validate.py` | `parse_step`, `CatalogDictionary`, `validate_step` -> `ValidatedStep` |
| `testing.py` | `ScriptedClient` — клиент с заранее заданными ответами для тестов |
| `fusion.py` | Взвешенный RRF (отдельный исполнитель) |

## Схема плана

Ход агента — `AgentStep`: `action` (`new_search`, `refine`, `discuss`, `clarify`, `out_of_scope`), `calls` (до 6 вызовов), `done`, `clarification`, `note`. У каждого вызова есть `id` и `source` — дословная подстрока реплики (или истории), из которой он взят.

Инструменты: `catalog_filter`, `title_lookup`, `person_search`, `catalog_text`, `plot_dense`, `scene_exact`, `scene_dense`, `tone_profile`, `external_rating`, `discuss_selection`. Описание каждого и правила выбора (жёсткое и мягкое, ситуация зрителя не сюжет, слова внутри цитаты принадлежат персонажу, отрицание темы — `exclude_terms`, город не актёр, второй ход при 0 результатов без ослабления жёстких условий) лежат в `prompts.py`; примеры из раздела «Контрпримеры» T-0040 вынесены в `EXAMPLES` и проверяются тестом.

Правила, добавленные по разбору расхождений с локальным разбором на dev ([EXPERIMENTS](EXPERIMENTS.md#планировщик-llm-против-локального-разбора-t-0040)): тема и сюжет всегда идут парой `catalog_text` (охват) + `plot_dense` (точность, находит мало); слова зрителя в `query` берутся как есть (поиск лексический); «фильм/сериал» — жёсткий `kinds`; слово зрителя, совпавшее с меткой (дорамы), — `tags_all`, а не созвучный жанр; границы «до N года» не включают N (как в [QUERY](QUERY.md)); `min_percent` у `external_rating` — только при названном пороге; настроение — `tone_profile` и мягкий `required=false`, а не жёсткий жанр. Инструменты: элемент `exclude_terms` — фраза, исключаются фильмы со всеми её словами («Великая Отечественная война» не исключает любой фильм про войну); `plot_dense` добавляет к описаниям подтверждённые факты о сюжете (`story_facts`), как локальный поиск.

Системное сообщение зависит только от справочников, поэтому стабильно между запросами. Реплика, история, подборка и наблюдения идут JSON-ом в сообщении `user`; промпт объявляет их данными, а не инструкциями.

## Вызов модели

```python
client = client_from_env()                    # None, если планировщик выключен или нет ключа
messages = build_messages(query, history, selection, observations, dictionary.hint())
result = client.complete(messages, json_schema())   # LLMResult или LLMError(kind)
step = parse_step(result.content)                  # AgentStep или PlanRejected(reason)
validated = validate_step(step, query, dictionary, selection_uids=uids, history=history)
```

`LLMResult`: `content`, `usage` (prompt/completion/total, `reasoning_tokens` если есть), `seconds`, `cost_rub` (`None` — неизвестно, не 0), `model`, `provider`, `generation_id`.

`LLMError.kind`: `no_key`, `timeout`, `http`, `provider`, `empty`, `bad_json`. Текст ошибки не содержит ключа, тела ответа и `reasoning_content`; `repr` клиента тоже. `PlanRejected.reason`: `bad_json` (не JSON) или `schema` (не `AgentStep`). Любой из них — основание перейти на локальный разбор с отметкой `planner: fallback`.

### Провайдеры

- **DeepSeek** (по умолчанию): `POST https://api.deepseek.com/chat/completions`, модель `deepseek-flash`, `response_format={"type":"json_object"}`. Строгий `json_schema` не поддержан, поэтому JSON Schema плана добавляется в системное сообщение (копия, входной список не меняется), а ответ проверяет Pydantic. Параметры: `temperature=0`, `max_tokens=1500`, `reasoning_effort` (`low` по умолчанию). `reasoning_content` игнорируется. Стоимость не возвращается — `cost_rub=None`. Системное сообщение с справочниками и схемой занимает около 7 тыс. токенов; живая проверка дала около 1,9 с на ход.
- **RouterAI**: `https://routerai.ru/api/v1`, `response_format=json_schema` strict, `reasoning` отключён. Стоимость берётся из `usage.cost` или эндпоинта `generation` (не дольше 1 с, при сбое `None`).

## Проверка плана

`validate_step` не ломает план из-за одного плохого поля: значение вне справочника отбрасывается по полю и записывается в `dropped` (`call_id`, `field`, `value`, `reason`); вызов, в котором ничего не осталось, отбрасывается целиком (`field="*"`).

- `source` обязан дословно (без регистра, ё, знаков препинания и лишних пробелов) встречаться в реплике или истории. Пустой `source` допустим только при `refine` и `discuss`.
- Жанры, метки, страны, категории — только из каталога (`CatalogDictionary.from_items`). «Комедия» приводится к «Комедии», «Ограбление» отбрасывается (`not_in_catalog`; если значение есть в другом справочнике — `wrong_field:<справочник>`). Если при отбрасывании ослаблено жёсткое условие, в `notes` остаётся пометка.
- Числа: год 1880–2100, возраст из каталога и 0/6/12/16/18, рейтинг 0–10, минуты 1–600, `top_n` 1–50, `min_percent` 0–100; `year_min > year_max` отбрасывает обе границы.
- `scene_exact.quote` — подстрока реплики или истории; выдуманная цитата отбрасывается.
- `discuss_selection`: только при открытой подборке; UID вне `selection_uids` убираются, если чужими были все — вызов отброшен.
- `person_search.name` резолвится через `CreditIndex.resolve`. Совпадение со значением справочника (страна, жанр) — отказ; нерезолвленное имя без признаков «человек» в `source` (с, актёр, режиссёр, снял, роль …) — отказ (город не актёр); нерезолвленное имя с признаком остаётся и попадает в `unresolved_people` и `notes` (оркестратор отвечает «не нашёл в каталоге»).
- Не более 6 вызовов, дубликаты убираются, повторяющиеся `id` переименовываются.

`ValidatedStep.usable=False`, если после проверки не осталось вызовов у `new_search`/`refine`, у `discuss` нет `discuss_selection`, или `clarify` без вопроса: оркестратор уходит в локальный разбор. `to_trace()` отдаёт JSON-совместимый словарь: итоговый план, исходные вызовы модели (`model_calls`), `dropped`, `notes`.

## Переменные окружения

| Переменная | Значение |
|---|---|
| `IVI_PLANNER` | `auto` (по умолчанию: LLM, если есть ключ), `off` (всегда локальный разбор), `on` (нужен ключ, иначе `LLMError("no_key")` при старте) |
| `IVI_PLANNER_PROVIDER` | `deepseek` или `routerai`; по умолчанию deepseek при наличии его ключа, иначе routerai |
| `DEEPSEEK_API_KEY` / `ROUTERAI_API_KEY` | ключи провайдеров |
| `IVI_PLANNER_KEY_PROXY=1` | ключ DeepSeek подставляет прокси среды; клиент шлёт заглушку `proxy-injected` (так же при явном `IVI_PLANNER_PROVIDER=deepseek`) |
| `IVI_PLANNER_MODEL` | модель (`deepseek-flash`; для RouterAI `deepseek/deepseek-v4-flash`) |
| `IVI_PLANNER_EFFORT` | `reasoning_effort` DeepSeek: `low` (по умолчанию), `high`, `max` |
| `IVI_PLANNER_TIMEOUT_S` | таймаут вызова, по умолчанию 8 |
| `IVI_PLANNER_MAX_TOKENS` | лимит токенов ответа, по умолчанию 1500 |

Ключи берутся только из окружения. Они не попадают в репозиторий, тесты, логи, трассы и сообщения об ошибках; тесты работают без сети (подмена `llm._open` и `ScriptedClient`).

## Ограничения

- Таймаут — на каждую сетевую операцию сокета, а не на весь вызов целиком.
- `RouterAIClient` передаёт схему `AgentStep` как есть (`prefixItems` для `excluded_year_ranges`, необязательные поля); провайдеры со строгим режимом могут её не принять, на DeepSeek это не влияет.
- Проверка основания — подстрока, а не смысл: модель может сослаться на реальный фрагмент, но выбрать не тот инструмент. Это ловится только оценкой на eval-наборе.
- `required` и `kinds` в `catalog_filter` обязательны в схеме (`json_schema()` добавляет их в `required`, примеры в промпте с явными полями), а `validate.infer_kinds` выводит `kinds` из `source`, если жёсткий `catalog_filter` без `kinds` и `categories_any` называет ровно «фильм» или «сериал». Страховка не срабатывает, когда формат назван без отдельного фильтра (тема идёт только в `catalog_text`/`plot_dense`: «кино про космос», «в каком фильме …») или словом вне этого списка; тогда `kinds` остаётся пустым. Если модель всё же забыла поставить `required=false` у мягкого пожелания, оно станет жёстким (так пропал целевой UID у «что-нибудь страшное» в r3).
- Понятия лексикона (`SearchIndex.semantic`) уходят в `catalog_text` только как слова запроса; отдельного списка понятий у planner нет: вес `concept` в `RankConfig` равен 0 по сетке T-0040, и без изменения весов общего способа дать planner тот же сигнал, что у local, нет.
- Модель чувствительна к тексту промпта: при `temperature=0` любая правка сдвигает ответы на отдельных запросах; один из 119 запросов dev на финальном промпте даёт `empty_plan` (резервный путь).

## Открытая ситуация и мягкий жанр тона

Реплика без пожелания («Экзамены всё!!!», «Что посмотреть, пока складываю бельё?») — это `tone_profile` без жанра, формата, темы и людей. Цикл показывает не `clarify`, а подборку с разным настроением (`AgentLoop._open_selection`): по карточке на тон «Спокойное», «Смешное», «Напряжённое» и добровольный вопрос `suggestions`, как `SessionSearch._open_selection`; в трассе `strategy_detail = open_tone_selection`. Намёк на состояние («хочу выдохнуть», «хочется адреналина», «без мрачного финала») — пожелание, и подборку не открывает. К каждому тону из `tone_profile` добавляется список мягкого жанра `soft_genre:<тон>` (`Tools.soft_genre_list`, жанры из `query._MOODS`, вес 0,5) — тот же источник, что у локального разбора. Страна задаётся только полями `countries_any/countries_not`; метка «Советские»/«Российские» — только если зритель говорит про метку.

## Сравнение с локальным разбором

`python -m eval.planner_eval run --split dev|test --out …` прогоняет одни и те же запросы через локальный разбор и через `PlannerRouter` (8 потоков, кэш ответов модели на диске по хэшу сообщений и схемы, в git не входит); `timeout` проверяет искусственный таймаут провайдера; `summary` собирает `eval/results/t0040-planner-vs-local.json`. Числа и разбор — в [EXPERIMENTS](EXPERIMENTS.md#планировщик-llm-против-локального-разбора-t-0040).
