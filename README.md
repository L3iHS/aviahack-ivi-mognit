# Агент поиска по каталогу Иви

«Сеанс» ищет фильмы и сериалы из выданного каталога Иви. Одна строка принимает название, актёров, сцену, настроение и каталожные условия. На карточке видно основание, по которому тайтл попал в подборку.

Фильтры и поиск по синопсисам используют Python, SQLite, BM25F, LSA и словарь понятий из `baseline`. Диалог, React-витрина, актёрский индекс, поиск реплик и текстовые профили тона подключены на `develop`. [Архитектура](docs/ARCHITECTURE.md)

## Документация

| Документ | Что читать |
|---|---|
| [Бриф Иви](ivi-hackathon-agent.pdf) | Условия кейса и критерии оценки жюри |
| [Продукт](docs/PRODUCT.md) | Сценарии, условия и ответы зрителю |
| [Архитектура](docs/ARCHITECTURE.md) | Поток запроса, данные и контракт поиска |
| [Интерфейс](docs/DEMO.md) · [Дизайн](docs/DESIGN.md) | Витрина «Сеанс», сценарий защиты и исходная концепция |
| [Дорожная карта](docs/ROADMAP.md) | Этапы работ, зависимости и критерии готовности |
| [Данные](docs/DATA.md) · [Актёрский состав](docs/CAST_ENRICHMENT.md) | Каталог, субтитры, привязка и проверенные результаты сбора |
| [Оценка](docs/EVAL.md) · [Эксперименты](docs/EXPERIMENTS.md) | Контрольные наборы, метрики, результаты и ограничения |
| [Решения](docs/DECISIONS.md) · [Работа с репозиторием](AGENTS.md) | Согласованные решения, задачи, делегирование и проверка |
| [Задачи](tasks/README.md) · [Доска GitHub](https://github.com/users/L3iHS/projects/5) | Подробные постановки, зависимости и обсуждение |

## Запуск

[Техническая основа «Сеанса»](docs/FOUNDATION.md) описывает данные, эмбеддинги, приёмку и команды аудита.

Из корня репозитория запустите демо через Docker Compose.

```bash
docker compose up --build
```

Сборка готовит React и SQLite-индекс реплик. Compose резервирует для распаковки индекса временную файловую систему размером до 700 МиБ. При первом поиске Python загружает каталог и строит индекс описаний в памяти. [«Сеанс» на порту 8765](http://127.0.0.1:8765/)

Для поиска по смыслу с готовым индексом `build/bge-m3/full.sqlite` и весами `build/bge-m3/model` используйте тот же порт. Профиль монтирует локальные данные только для чтения и выполняет модель на CPU внутри Docker. Сборка для индексации на Apple Silicon использует Metal на хосте.

```bash
docker compose -f compose.yaml -f compose.bge.yaml up -d --build --wait seans
python3 -m eval.bge_http --url http://127.0.0.1:8765
```

Запись `COMPOSE_FILE=compose.yaml:compose.bge.yaml` в локальном `.env` выбирает этот профиль для следующих обычных `docker compose up`. Готовность подтверждает `modes.bge_m3=active` в `/api/health`. Команды подготовки и проверки корпуса приведены в описании пилота. [Полный индекс и измерения](tasks/T-0023-semantic-retrieval-comparison.md) · [Поиск в браузере](http://127.0.0.1:8765/)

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

После изменений React выполните `npm run build --prefix frontend`. Сервер отдаёт собранный интерфейс и API по одному адресу `http://127.0.0.1:8765/`. Флаги `--scene-vectors` и `--scene-model` подключают опциональный локальный E5-индекс. [Воспроизведение экспериментов](docs/EXPERIMENTS.md)

```bash
python -m pytest -q
python -m eval.run_eval --split dev --out eval/results/my-exp.json
```

### Планировщик LLM

Диалоговый поиск разбирает реплику моделью DeepSeek напрямую или через RouterAI, затем проверяет план и исполняет инструменты кодом. Без ключа сервер работает на прежнем локальном разборе. Ключ берётся только из окружения или локального `.env`, который исключён из Git. [Маршрут запроса](docs/ARCHITECTURE.md#маршрут-запроса-через-планировщик-llm-t-0040) · [Клиенты и проверка плана](docs/PLANNER.md)

| Переменная | Значение |
|---|---|
| `IVI_PLANNER` | `auto` по умолчанию: LLM при наличии ключа. `off` — только локальный разбор. `on` — без ключа каждый запрос уходит в локальный разбор с причиной `no_api_key` |
| `DEEPSEEK_API_KEY` или `ROUTERAI_API_KEY` | ключ провайдера; `IVI_PLANNER_PROVIDER=deepseek\|routerai` выбирает провайдера явно |
| `IVI_PLANNER_MODEL` | модель, по умолчанию `deepseek-flash` для DeepSeek и `deepseek/deepseek-v4-flash` для RouterAI |
| `IVI_PLANNER_TIMEOUT_S` | таймаут одного вызова модели, по умолчанию 8 с |
| `IVI_PLANNER_BUDGET_S` | бюджет агентского цикла на реплику (до трёх ходов), по умолчанию 20 с |

`/api/health` показывает `planner` (`llm`, `fallback` или `off`) и `planner_model`. Каждый ответ содержит в `trace` метку `planner` и при отказе `fallback_reason`. Тесты по умолчанию выключают планировщик (`tests/conftest.py`) и проверяют цикл на скриптовой модели.

## Карта репозитория
| Путь | Что |
|---|---|
| `ivi_agent/types.py` | контракт данных (Item, Constraints, QueryPlan, Hit, Response) |
| `ivi_agent/data.py` | загрузка и нормализация каталога → `docs/DATA.md` |
| `ivi_agent/text.py`, `lexicon.py` | стемминг, лексикон понятий → `docs/LEXICON.md` |
| `ivi_agent/query.py` | разбор запроса + роутер стратегии → `docs/QUERY.md` |
| `ivi_agent/index.py`, `rank.py` | фильтры, BM25F+LSA, пороги отказа → `docs/SEARCH.md` |
| `ivi_agent/enrich.py` | обогащение каталога → `docs/ENRICHMENT.md` |
| `ivi_agent/session_search.py` | диалог, строгие условия, поиск по нескольким источникам |
| `ivi_agent/credits.py`, `mood.py`, `scene_search.py`, `scene_vectors.py` | актёры, профиль тона, локальные индексы субтитров |
| `ivi_agent/server.py`, `frontend/` | API и витрина «Сеанс» |
| `ivi_agent/agent.py`, `web/` | контрольный агент и интерфейс baseline |
| `eval/`, `docs/EVAL.md` | бенчмарк (135 запросов), метрики, ориентиры |
| `docs/DECISIONS.md` | **журнал выбранных решений и почему** |
| `docs/EXPERIMENTS.md` | **реестр экспериментов и результатов** |

Покрытие и происхождение данных описаны рядом с [каталогом](docs/DATA.md) и [манифестом субтитров](subtitles/manifest.csv).
