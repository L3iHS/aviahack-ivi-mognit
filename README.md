# «Сеанс» — поиск кино по каталогу Иви

Зритель описывает, что хочет посмотреть, и получает подборку из каталога Иви. В одной строке можно объединить название, актёра, сцену, настроение и фильтры. На карточке видно, почему фильм подошёл и чем это подтверждается. [Продукт](docs/PRODUCT.md) · [Бриф Иви](ivi-hackathon-agent.pdf)

`baseline` хранит контрольную версию: фильтры и поиск по синопсисам на Python, SQLite, BM25F, LSA и словаре понятий. На `develop` работают React-витрина, диалоговый поиск, актёрский индекс, поиск по репликам субтитров, текстовые профили тона, строгие условия по длительности, рейтингу и году, поиск BGE-M3, агентский цикл с ответами по источникам (`ivi_agent/agent_loop.py`) и LLM-планировщик `ivi_agent/planner` (T-0040). [Как это устроено](docs/ARCHITECTURE.md) · [Что исследуем дальше](docs/ROADMAP.md)

## Запуск

[Техническая основа «Сеанса»](docs/FOUNDATION.md) описывает данные, эмбеддинги, приёмку и команды аудита.

Из корня репозитория запустите демо через Docker Compose.

```bash
docker compose up --build
```

Сборка готовит React и SQLite-индекс реплик. Compose резервирует для распаковки индекса временную файловую систему размером до 700 МиБ. При первом поиске Python загружает каталог и строит индекс описаний в памяти. Контейнер слушает порт 8000, на хосте он доступен как `127.0.0.1:${IVI_PORT:-8765}`. [«Сеанс» на порту 8765](http://127.0.0.1:8765/)

Для поиска по смыслу с готовым индексом `build/bge-m3/full.sqlite` и весами `build/bge-m3/model` используйте тот же порт. Профиль монтирует локальные данные только для чтения и выполняет модель на CPU внутри Docker. Сборка для индексации на Apple Silicon использует Metal на хосте.

```bash
docker compose -f compose.yaml -f compose.bge.yaml up -d --build --wait seans
python3 -m eval.bge_http --url http://127.0.0.1:8765
```

Запись `COMPOSE_FILE=compose.yaml:compose.bge.yaml` в локальном `.env` выбирает этот профиль для следующих обычных `docker compose up`. Готовность подтверждает `modes.bge_m3=active` в `/api/health`. Команды подготовки и проверки корпуса приведены в описании пилота. [Полный индекс и измерения](tasks/T-0023-semantic-retrieval-comparison.md) · [Поиск в браузере](http://127.0.0.1:8765/)

Базовый образ включает `data/film_songs.jsonl`: заполненные хэши доступны общему поиску без текстов песен. Чтобы подключить локальный индекс из `build/song-index/` (или `IVI_SONGS_DIR`) без пересборки образа, добавьте профиль песен:

```bash
docker compose -f compose.yaml -f compose.songs.yaml up -d --wait seans
```

Каталог должен уже существовать и содержать `film_songs.jsonl`; необязательные `song_lyrics/` и `film_songs.vectors.npz` лежат рядом. Он монтируется только для чтения. Для векторного поиска добавьте также `-f compose.bge.yaml`. [Подготовка данных песен](docs/SONGS_DATA.md#подключение-к-docker)

LLM-провайдер проекта — официальный API DeepSeek (`https://api.deepseek.com`, решение [D15](docs/DECISIONS.md#d15-llm-провайдер--официальный-deepseek-api)). Чтобы включить планировщик, создайте локальный `.env` по [примеру](.env.example) и укажите `DEEPSEEK_API_KEY`. В среде, где ключ подставляет прокси, вместо ключа задайте `IVI_PLANNER_KEY_PROXY=1`. Затем пересоздайте контейнер командой выше. Агентский цикл с ответами по источникам (`IVI_LLM_ENABLED=1`) в текущем коде ещё вызывает RouterAI и требует `ROUTERAI_API_KEY`. Перенос цикла на DeepSeek — [T-0049](tasks/T-0049-agent-loop-deepseek-official.md). `IVI_LLM_MODEL` и `IVI_LLM_PROVIDER` задают маршрут цикла. Режим и маршрут видны в поле `assistant` ответа `/api/health`. В каждом ответе `/api/search` поле `assistant_mode` показывает фактически использованный режим.

Ключ читает только сервер. В режиме модели провайдер получает текущий запрос, недавние реплики той же подборки и короткие фрагменты выбранных источников. Поиск по каталогу, векторам и дорожкам выполняется локально. При `IVI_LLM_ENABLED=0` или недоступности модели работают локальный поиск и ответы по карточкам. Обычный запуск и тесты не требуют ключа. [Агентский цикл](docs/ARCHITECTURE.md#агентский-цикл-и-ответы-по-источникам)

Для дополнительной переоценки верхних результатов установите локальные веса кросс-энкодера. Загрузчик проверяет SHA‑256 каждого файла закреплённой ревизии. Профиль монтирует готовую модель только для чтения и использует тот же Python-образ, что и BGE-M3. В профиле по умолчанию действует `IVI_RERANK=off`.

```bash
python3.12 scripts/download_reranker.py --output build/bge-reranker/model
python3.12 scripts/download_reranker.py --output build/bge-reranker/model --verify-only
IVI_RERANK=auto docker compose -f compose.yaml -f compose.rerank.yaml up -d --build --wait seans
```

Чтобы использовать оба слоя, добавьте `-f compose.bge.yaml` перед `-f compose.rerank.yaml`. `/api/health` показывает состояние `rerank` и модель. [Слияние с реранкером](docs/SEARCH.md#второй-этап-rrf-t-0044)

Локальный запуск с Python 3.12+ и Node.js 22.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
npm ci --prefix frontend
npm run build --prefix frontend
python -m ivi_agent.scene_search build --output data/scenes.db
python -m ivi_agent.server --port 8765
```

После изменений React выполните `npm run build --prefix frontend`. Сервер отдаёт собранный интерфейс из `frontend/dist` и API по одному адресу `http://127.0.0.1:8765/`. Для разработки интерфейса `npm run dev --prefix frontend` запускает Vite и проксирует `/api` на `IVI_API_ORIGIN` (по умолчанию `http://127.0.0.1:8765`). Флаг `--stub` включает контрольную витрину `web/` с заглушкой по подстроке. [Воспроизведение экспериментов](docs/EXPERIMENTS.md)

Флаги сервера `ivi_agent.server`.

| Флаг | Назначение |
|---|---|
| `--host`, `--port` | Адрес и порт, по умолчанию `127.0.0.1:8765` |
| `--scene-index` | Путь к индексу субтитров FTS5, по умолчанию `data/scenes.db` |
| `--require-scenes` | Готовность сервера требует рабочего FTS5 (в Docker включён) |
| `--scene-vectors`, `--plot-vectors`, `--scene-model` | Необязательные индексы E5 и каталог локальной модели. Модель указывается вместе с одним из индексов |
| `--bge-index`, `--bge-model`, `--bge-device` | Индекс и модель BGE-M3, устройство `cpu`, `mps` или `cuda` |
| `--trace-log` | JSONL с локальной трассой каждого поиска |
| `--stub`, `-v` | Заглушка `DummyAgent` и подробный журнал |

Переменные окружения.

| Переменная | Где используется |
|---|---|
| `IVI_PORT` | Порт на хосте для Compose, по умолчанию `8765` |
| `IVI_BGE_INDEX`, `IVI_BGE_MODEL`, `IVI_BGE_DEVICE` | Значения по умолчанию для флагов BGE. Профиль `compose.bge.yaml` задаёт их сам, а `IVI_BGE_DIR` указывает каталог с индексом и моделью на хосте |
| `IVI_RERANK`, `IVI_RERANK_MODEL`, `IVI_RERANK_DEVICE` | `auto` использует локальную модель, `off` выключает слой, `on` сообщает об отсутствующих весах. Для запуска сервера вне Compose укажите каталог модели в `IVI_RERANK_MODEL`. Устройство по умолчанию `cpu`. `IVI_RERANK_DIR` задаёт каталог хоста для профиля |
| `IVI_RERANK_TOP`, `IVI_RERANK_DOC_TOKENS`, `IVI_RERANK_BATCH`, `IVI_RERANK_TIMEOUT_S` | Верхние 8 кандидатов, предел документа 128 токенов, пакет 4 пары, бюджет 0,9 с. Настройки фиксируются в манифесте сборки |
| `IVI_LANGFUSE_ENABLED`, `IVI_LANGFUSE_HOST`, `IVI_LANGFUSE_PUBLIC_KEY`, `IVI_LANGFUSE_SECRET_KEY` | Необязательные метрики в локальном Langfuse. [Подробности](docs/LANGFUSE_LOCAL.md) |
| `IVI_LANGFUSE_CONTENT=1` | Содержательная трасса планировщика на локальном стенде. По умолчанию выключена. [Режим разработки](docs/LANGFUSE_LOCAL.md#содержательные-трассы-планировщика) |
| `IVI_RATING_PRIOR` | `catalog` (по умолчанию) или `bayes`. Режим сглаженного рейтинга. [Подробности](docs/SEARCH.md) |
| `IVI_LLM_ENABLED`, `IVI_LLM_MODEL`, `IVI_LLM_PROVIDER` | Агентский цикл, по умолчанию выключен (`0`). Пока работает через RouterAI, перенос на DeepSeek — T-0049. [Агентский цикл](docs/ARCHITECTURE.md#агентский-цикл-и-ответы-по-источникам) |
| `IVI_PLANNER`, `IVI_PLANNER_*`, `DEEPSEEK_API_KEY` | Планировщик на LLM, провайдер DeepSeek (`IVI_PLANNER_KEY_PROXY=1` при подстановке ключа прокси). [Подробности](docs/PLANNER.md) |
| `IVI_SONGS_DIR` | Каталог хоста для `compose.songs.yaml`, по умолчанию `./build/song-index`; должен содержать `film_songs.jsonl` |
| `IVI_SONGS_PATH`, `IVI_SONG_LYRICS_DIR`, `IVI_SONG_VECTORS` | Индекс песен (`data/film_songs.jsonl`), тексты `<id>.md` или `<id>.txt` (`data/song_lyrics/`) и векторы BGE-M3 (`data/film_songs.vectors.npz`). Без файлов поиск по песням не срабатывает. [Поиск по песням](docs/ARCHITECTURE.md#поиск-по-песням) |
| `IVI_EVAL_SCENES` | Путь к индексу FTS5 для прогона `eval.seans:SeansAgent`, по умолчанию `data/scenes.db` |
| `IVI_ENRICH_EXTERNAL` | Разрешает сеть внешнему коннектору обогащения. По умолчанию выключен |
| `ROUTERAI_API_KEY` | Запасной провайдер: агентский цикл до T-0049, планировщик только при `IVI_PLANNER_PROVIDER=routerai`, профили `research` в `compose.yaml` (`embedding-probe`, `router-pilot`). Шаблон — `.env.example` |

Проверки.

```bash
python -m pytest -q
python -m ivi_agent.validate_data
python -m eval.run_eval --split dev --out eval/results/my-exp.json
python -m eval.run_eval --split dev --agent eval.seans:SeansAgent --out eval/results/my-seans.json
```

`pytest` собирает 1 458 тестов. Тесты и `eval.run_eval` работают без сети и без внешних ключей. Прогон бенчмарка с `eval.seans:SeansAgent` требует собранный индекс FTS5 (`data/scenes.db` или путь из `IVI_EVAL_SCENES`). Сквозные сценарии по HTTP: `python -m eval.foundation_smoke --url http://127.0.0.1:8765`. Браузерные сценарии `frontend/tests/*.mjs` запускаются `node` на собранной витрине и требуют Playwright (`PLAYWRIGHT_PATH`) и Chrome (`CHROME_PATH`).

### Кадры и эмоциональная дуга

Опциональный поиск по описаниям кадров рассчитан на три демофильма. Для запуска с локальными весами и индексом BGE:

```bash
IVI_STILLS=on docker compose -f compose.yaml -f compose.bge.yaml up -d --build --wait seans
```

В поиске по кадрам действуют `IVI_STILLS_MIN_SIM=0.56` и `IVI_STILLS_MARGIN=0.02`. В профиле по умолчанию `IVI_STILLS=off`. Дуги доступны у трёх проверенных дорожек. `IVI_EMOTION_ARCS=off` выключает этот сигнал и график. Состояние доступно в `/api/health`. [Результаты T-0045](docs/EXPERIMENTS.md#кадры-и-эмоциональная-дуга-t-0045)

### Планировщик LLM

В репозитории два независимо включаемых LLM-слоя. Агентский цикл (`IVI_LLM_ENABLED=1`, раздел «Запуск») выбирает действие и источник и проверяет ответ по найденным фактам. Когда он выключен, не дал плана или передаёт ход локальному поиску, реплика попадает в `SessionSearch.search`, где её разбирает планировщик T-0040 (`IVI_PLANNER`). Чтобы оставить только агентский цикл, задайте `IVI_PLANNER=off`.

Диалоговый поиск разбирает реплику моделью DeepSeek через официальный API (RouterAI — запасной клиент): модель составляет план (до трёх ходов), код проверяет его по справочникам каталога, исполняет инструменты и ранжирует взвешенным RRF. Без ключа, при отказе или таймауте модели сервер использует прежний локальный разбор. Ключ берётся только из окружения или локального `.env`, который исключён из Git. Критерий приёмки T-0040 достигнут частично ([результаты](docs/EXPERIMENTS.md#планировщик-llm-против-локального-разбора-t-0040)). [Маршрут запроса](docs/ARCHITECTURE.md#маршрут-запроса-через-планировщик-llm-t-0040) · [Схема, проверка и ограничения](docs/PLANNER.md)

| Переменная | Значение |
|---|---|
| `IVI_PLANNER` | `auto` по умолчанию: LLM при наличии ключа. `off` — только локальный разбор. `on` — без ключа каждый запрос уходит в локальный разбор с причиной `no_api_key` |
| `DEEPSEEK_API_KEY` | ключ DeepSeek, основного провайдера. `ROUTERAI_API_KEY` с `IVI_PLANNER_PROVIDER=routerai` включает запасной клиент; без явного выбора DeepSeek берётся при наличии его ключа или `IVI_PLANNER_KEY_PROXY=1` |
| `IVI_PLANNER_KEY_PROXY=1` | ключ DeepSeek подставляет прокси среды; клиент шлёт заглушку `proxy-injected` |
| `IVI_PLANNER_MODEL` | модель, по умолчанию `deepseek-flash` для DeepSeek и `deepseek/deepseek-v4-flash` для RouterAI |
| `IVI_PLANNER_EFFORT`, `IVI_PLANNER_MAX_TOKENS` | `reasoning_effort` DeepSeek (`low` по умолчанию) и лимит токенов ответа (1500) |
| `IVI_PLANNER_TIMEOUT_S` | таймаут одного вызова модели, по умолчанию 8 с |
| `IVI_PLANNER_BUDGET_S` | бюджет агентского цикла на реплику (до трёх ходов), по умолчанию 20 с |

В контейнер `compose.yaml` передаёт `IVI_PLANNER`, `IVI_PLANNER_PROVIDER`, `IVI_PLANNER_MODEL`, `IVI_PLANNER_TIMEOUT_S`, `IVI_PLANNER_BUDGET_S` и оба ключа (шаблон — `.env.example`); остальные переменные в Docker остаются значениями по умолчанию.

`/api/health` показывает `planner` (`llm`, `fallback` — запросы идут через локальный разбор, или `off`) и `planner_model`. Ответ планировщика содержит в `trace` метку `planner` (`llm` или `fallback`), `fallback_reason` и полную трассу хода; `--trace-log` пишет её в JSONL. Тесты по умолчанию выключают планировщик (`tests/conftest.py`) и проверяют цикл на скриптовой модели. Сравнение с локальным разбором: `python -m eval.planner_eval run --split dev|test` (нужен ключ или прокси ключа).

### Стадия намерений

При `IVI_INTENT=on` диалоговый поиск по умолчанию использует вариант B3. Первый вызов модели выделяет условия и изменения к предыдущей реплике, второй составляет план инструментов. Кнопка «Как я понял запрос» показывает дословные основания и условия, которые нельзя проверить в доступных данных. При отказе первой стадии поиск пытается построить план прежним способом.

| Переменная | Значение |
|---|---|
| `IVI_INTENT` | `off` по умолчанию. `on` и `auto` запускают стадию при доступном планировщике LLM |
| `IVI_INTENT_MODEL` | Модель первой стадии. Пустое значение использует модель и провайдера планировщика |
| `IVI_INTENT_TIMEOUT_S` | До 5 с на стадию в общем бюджете реплики |
| `IVI_INTENT_MAX_TOKENS` | До 600 выходных токенов на вызов первой стадии |
| `IVI_INTENT_VARIANT` | `B3` по умолчанию. Для оценки доступны `B1`, `B2`, `E`, `F` |

Быстрая проверка настройки — поле `intent` в `/api/health`. Переменные передаются через `compose.yaml`. [Устройство двух стадий](docs/PLANNER.md#стадия-намерений-t-0043) · [Результаты оценки](docs/EXPERIMENTS.md#разбор-намерений-перед-планированием-t-0043)

### Повод просмотра

`IVI_OCCASION=on` включает экспериментальный подбор по контексту просмотра. Например, «что под пиво» добавляет мягкие предпочтения к выдаче, а «советское под пиво» сохраняет жёсткое условие СССР. Агент объясняет трактовку в чате и предлагает кнопки уточнения. При `IVI_PLANNER=off` работает локальный разбор по справочнику. В `compose.yaml` и `.env.example` по умолчанию действует `IVI_OCCASION=off`. [Разбор](docs/QUERY.md#повод-просмотра-t-0046) · [Сравнение режимов](docs/EXPERIMENTS.md#поводы-просмотра-t-0046)

## Карта репозитория

| Путь | Что |
|---|---|
| `ivi_agent/types.py` | контракт данных (Item, Constraints, QueryPlan, Hit, Response) |
| `ivi_agent/data.py`, `title_parts.py` | загрузка и нормализация каталога, проверка нумерованных частей → `docs/DATA.md` |
| `ivi_agent/text.py`, `lexicon.py` | стемминг, лексикон понятий (178) → `docs/LEXICON.md` |
| `ivi_agent/query.py` | разбор запроса и роутер стратегии → `docs/QUERY.md` |
| `ivi_agent/index.py`, `rank.py` | фильтры, BM25F+LSA, пороги отказа → `docs/SEARCH.md` |
| `ivi_agent/agent.py` | контрольный агент: разбор → поиск → причины → `Response` |
| `ivi_agent/enrich.py`, `enrich_external.py` | обогащение каталога, выключенный внешний коннектор → `docs/ENRICHMENT.md` |
| `ivi_agent/session_search.py` | диалог, строгие условия, поиск по нескольким источникам |
| `ivi_agent/viewer_intent.py`, `discussion.py` | ситуация зрителя и пожелания к тону; реплики чата, не меняющие подборку → `docs/VIEWER_TONE.md` |
| `ivi_agent/occasions.py`, `data/viewing-occasions-v1.json` | справочник поводов, мягкие предпочтения и объяснения → `docs/QUERY.md` |
| `ivi_agent/mood.py`, `film_tone.py`, `emotion_model.py` | профили тона `mood-text-v2` для 5 000 позиций, подробные профили 14 фильмов, необязательная модель RuBERT-tiny2 |
| `ivi_agent/credits.py`, `cast_runtime.py` | индекс актёров и длительности, сборка `data/cast_runtime.ivi.jsonl.gz` → `docs/CAST_ENRICHMENT.md` |
| `ivi_agent/scene_search.py`, `scene_vectors.py`, `plot_search.py` | FTS5 по репликам, необязательные индексы E5 для сцен и синопсисов |
| `ivi_agent/songs.py`, `songs_hash.py` | поиск фильма по строке песни: полный текст `data/song_lyrics/`, хэши `data/film_songs.jsonl`, необязательные векторы → `docs/ARCHITECTURE.md#поиск-по-песням` |
| `ivi_agent/bge_retrieval.py` | кандидаты BGE-M3 с источником и пометкой «по смыслу» (индекс — `eval/bge_index.py`) |
| `ivi_agent/rating_prior.py`, `rotten_tomatoes.py` | сглаженный рейтинг Иви, оценки Rotten Tomatoes → `docs/SEARCH.md` |
| `ivi_agent/ivi_scrape.py`, `validate_data.py`, `validate_records.py` | чтение снимка Иви, аудит локальных данных, схемы runtime-файлов |
| `ivi_agent/agent_loop.py`, `router_client.py` | агентский цикл: план действия, проверка источников, один повтор поиска, клиент RouterAI (`IVI_LLM_ENABLED`, перенос на DeepSeek — T-0049) |
| `ivi_agent/planner/` | LLM-планировщик: `schema`, `prompts`, `llm`, `validate`, `tools`, `loop` (цикл до трёх ходов), `router` (резервный путь), `fusion` и `ranking` (взвешенный RRF), `testing` → `docs/PLANNER.md` |
| `ivi_agent/server.py`, `deployment.py`, `langfuse_local.py` | HTTP API, отпечаток сборки и готовность, локальные метрики → `docs/LANGFUSE_LOCAL.md` |
| `frontend/` | витрина «Сеанс» (React 19, Vite 7), браузерные проверки в `frontend/tests/` |
| `web/` | контрольный интерфейс baseline для `--stub` |
| `eval/`, `docs/EVAL.md` | бенчмарк (135 запросов), метрики, ориентиры, сквозные проверки поиска |
| `eval/human_cases/` | 10 живых запросов с эталонными ответами |
| `data/` | каталог `ivi.db`, обогащение, составы, профили тона, снимок Иви `ivi_scrape/`, Rotten Tomatoes, демовыборка кадров → `docs/DATA.md` |
| `subtitles/` | манифест и 712 SRT |
| `scripts/ivi_scrape/`, `scripts/rt_ratings/` | сборщики данных Иви и Rotten Tomatoes (с сетью) |
| `tests/` | тесты Python (1 458) |
| `tasks/` | реестр задач → `tasks/README.md` |
| `Dockerfile`, `compose.yaml`, `compose.bge.yaml`, `compose.langfuse-local.yaml` | сборка и профили запуска |
| `docs/DECISIONS.md` | **журнал выбранных решений и почему** |
| `docs/EXPERIMENTS.md` | **реестр экспериментов и результатов** |

## Документация по задачам

- Для просмотра и защиты — [сценарий демо](docs/DEMO.md) и [дизайн](docs/DESIGN.md).
- Для источников и покрытия — [данные](docs/DATA.md), [актёрский состав](docs/CAST_ENRICHMENT.md) и [манифест субтитров](subtitles/manifest.csv).
- Для оценки — [методика и контрольные запросы](docs/EVAL.md), [результаты экспериментов](docs/EXPERIMENTS.md), [red-team baseline](docs/REDTEAM_v1.md).
- Для устройства поиска — [техническая основа](docs/FOUNDATION.md), [разбор запроса](docs/QUERY.md), [поиск и ранжирование](docs/SEARCH.md), [лексикон](docs/LEXICON.md), [планировщик](docs/PLANNER.md), [тон и ситуация зрителя](docs/VIEWER_TONE.md), [обогащение](docs/ENRICHMENT.md), [локальный Langfuse](docs/LANGFUSE_LOCAL.md) и [выпуск MVP](docs/MVP.md).
- Для работы в команде — [решения](docs/DECISIONS.md), [инструкция репозитория](AGENTS.md) и [реестр задач](tasks/README.md). [Доска GitHub](https://github.com/users/L3iHS/projects/5)
