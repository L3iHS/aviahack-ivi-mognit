# «Сеанс» — поиск кино по каталогу Иви

Зритель описывает, что хочет посмотреть, и получает подборку из каталога Иви. В одной строке можно объединить название, актёра, сцену, настроение и фильтры. На карточке видно, почему фильм подошёл и чем это подтверждается. [Продукт](docs/PRODUCT.md) · [Бриф Иви](ivi-hackathon-agent.pdf)

На `develop` работают React-витрина, диалоговый поиск, актёрский индекс, поиск по репликам и текстовые профили тона. `baseline` служит контрольной версией. [Как это устроено](docs/ARCHITECTURE.md) · [Что исследуем дальше](docs/ROADMAP.md)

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

Чтобы включить планировщик и ответы по источникам, создайте локальный `.env` по [примеру](.env.example). Укажите `ROUTERAI_API_KEY` и `IVI_LLM_ENABLED=1`, затем пересоздайте контейнер командой выше. По умолчанию используется DeepSeek V4.1 Flash 1017 на BytePlus через RouterAI. `IVI_LLM_MODEL` и `IVI_LLM_PROVIDER` задают другой маршрут с поддержкой JSON Schema. Режим и маршрут видны в поле `assistant` ответа `/api/health`. В каждом ответе `/api/search` поле `assistant_mode` показывает фактически использованный режим.

Ключ читает только сервер. В режиме модели RouterAI получает текущий запрос, недавние реплики той же подборки и короткие фрагменты выбранных источников. Поиск по каталогу, векторам и дорожкам выполняется локально. При `IVI_LLM_ENABLED=0` или недоступности модели работают локальный поиск и ответы по карточкам. Обычный запуск и тесты не требуют ключа. [Агентский цикл](docs/ARCHITECTURE.md#агентский-цикл-и-ответы-по-источникам)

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

## Документация по задачам

- Для просмотра и защиты — [сценарий демо](docs/DEMO.md) и [дизайн](docs/DESIGN.md).
- Для источников и покрытия — [данные](docs/DATA.md), [актёрский состав](docs/CAST_ENRICHMENT.md) и [манифест субтитров](subtitles/manifest.csv).
- Для оценки — [методика и контрольные запросы](docs/EVAL.md), [результаты экспериментов](docs/EXPERIMENTS.md).
- Для работы в команде — [решения](docs/DECISIONS.md), [инструкция репозитория](AGENTS.md) и [реестр задач](tasks/README.md). [Доска GitHub](https://github.com/users/L3iHS/projects/5)
