# Агент подбора фильмов и сериалов для каталога Иви (baseline)

Прототип принимает запрос на естественном русском языке, выбирает стратегию поиска
(**фильтры** / **смысловой поиск** / **гибрид**), подбирает позиции из каталога Иви (топ‑5000)
и коротко объясняет, почему подходит каждая. Baseline полностью **детерминированный**: без нейросетей
и внешних сервисов, только математика (BM25F, LSA/SVD, слияние, пороги) на numpy.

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

Данные: `data/ivi.db` — каталог (VACUUM-копия исходного дампа), `data/enriched.jsonl` — артефакт обогащения.
