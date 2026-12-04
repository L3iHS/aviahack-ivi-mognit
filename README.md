# Агент поиска по каталогу Иви

Хакатонный прототип ищет фильмы и сериалы в выданном каталоге Иви по запросу на русском и объясняет рекомендации. Текущий baseline использует фильтры, BM25F, LSA и словарь понятий. В репозитории есть снимок каталога, русские субтитры с манифестом и набор контрольных запросов.

Целевой интерфейс — единый чат-поиск по названию, актёрам, сюжету и настроению. Текущее состояние и предстоящую интеграцию описывает [дорожная карта](docs/ROADMAP.md).

## Документация

| Документ | Что читать |
|---|---|
| [Бриф Иви](ivi-hackathon-agent.pdf) | Условия кейса и критерии оценки жюри |
| [Продукт](docs/PRODUCT.md) | Сценарии, условия и ответы зрителю |
| [Архитектура](docs/ARCHITECTURE.md) | Поток запроса, данные и контракт поиска |
| [Дизайн](docs/DESIGN.md) | Чат, подборка, панель условий и варианты для v0 |
| [Дорожная карта](docs/ROADMAP.md) | Этапы работ, зависимости и критерии готовности |
| [Данные](docs/DATA.md) · [Актёрский состав](docs/CAST_ENRICHMENT.md) | Каталог, субтитры, привязка и проверенные результаты сбора |
| [Оценка](docs/EVAL.md) · [Эксперименты](docs/EXPERIMENTS.md) | Контрольные наборы, метрики, результаты и ограничения |
| [Решения](docs/DECISIONS.md) · [Работа с репозиторием](AGENTS.md) | Согласованные решения, задачи, делегирование и проверка |
| [Задачи](tasks/README.md) · [Доска GitHub](https://github.com/users/L3iHS/projects/5) | Подробные постановки, зависимости и обсуждение |

## Запуск

Из корня репозитория запустите демо через Docker Compose:

```bash
docker compose up --build
```

Интерфейс доступен по адресу [http://localhost:8000](http://localhost:8000).
При первом поиске агент загружает каталог и строит индекс.

Для запуска и тестирования напрямую через Python:

```bash
pip install -r requirements.txt
python3 -m ivi_agent.server --port 8000      # демо-интерфейс: http://localhost:8000
python3 -m pytest -q                          # тесты
python3 -m eval.run_eval --split dev --out eval/results/my-exp.json     # метрики
python3 -m eval.run_eval --compare eval/results/a.json eval/results/b.json
```
```python
from ivi_agent.agent import Agent
resp = Agent().search("комедия про айтишников", k=5)   # Response: plan, hits[reasons], trace, warnings
```

## Карта репозитория
| Путь | Что |
|---|---|
| `ivi_agent/types.py` | контракт данных (Item, Constraints, QueryPlan, Hit, Response) |
| `ivi_agent/data.py` | загрузка и нормализация каталога → `docs/DATA.md` |
| `ivi_agent/text.py`, `lexicon.py` | стемминг, лексикон понятий → `docs/LEXICON.md` |
| `ivi_agent/query.py` | разбор запроса + роутер стратегии → `docs/QUERY.md` |
| `ivi_agent/index.py`, `rank.py` | фильтры, BM25F+LSA, пороги отказа → `docs/SEARCH.md` |
| `ivi_agent/enrich.py` | обогащение каталога → `docs/ENRICHMENT.md` |
| `ivi_agent/agent.py` | оркестрация, сообщения, предупреждения |
| `ivi_agent/server.py`, `web/` | демо-интерфейс → `docs/DEMO.md` |
| `eval/`, `docs/EVAL.md` | бенчмарк (135 запросов), метрики, ориентиры |
| `docs/DECISIONS.md` | **журнал выбранных решений и почему** |
| `docs/EXPERIMENTS.md` | **реестр экспериментов и результатов** |

Данные текущего baseline лежат в [каталоге SQLite](data/ivi.db) и [обогащении из его полей](data/enriched.jsonl). Собранные для следующего этапа дорожки перечислены в [манифесте субтитров](subtitles/manifest.csv).
