# Реестр экспериментов

Сравнение: `python3 -m eval.run_eval --compare eval/results/A.json eval/results/B.json`.
Правило: гиперпараметры тюнятся по **dev**; **test** запускается для отчёта о версии, не для подбора.

| ID | Описание | Split | Baseline Score | C1 релев. | C2 условия | C3 стратегия | C4 обогащ. | C5 объясн. | C6 прототип | Файл |
|---|---|---|---|---|---|---|---|---|---|---|
| ref | random / popularity / keyword / constraints-only / oracle (dev) | dev | 25.0 / 33.9 / 44.7 / 67.1 / 94.8 | | | | | | | baselines |
| v1 | **baseline‑v1**: parser+router, BM25F+LSA+concepts, пороги | dev | **84.5** | .83 | .84 | .91 | .03 | .94 | .99 | `baseline-v1-dev.json` |
| v1 | baseline‑v1 | test | **84.5** | .78 | .93 | .86 | .02 | .93 | .98 | `baseline-v1-test.json` |
| v1‑abl | v1 без обогащения (ablation) | dev | 84.0 | .81 | .84 | .91 | .00 | .94 | .99 | `ablation-no-enrichment-dev.json` |

Ключевые показатели v1 (dev/test): P@3 0.884/—, CVR@10 0.015, abstention score 0.95/0.83, semantic‑call cost ratio 1.09/1.10,
parse F1 0.978, grounding 0.865/0.888, latency p50 4–5 мс.

## Выводы
* Вклад обогащения в метриках пока мал (+0.5 пункта Score; C4≈0.03): обогащение в основном дублирует лексикон, который уже
  используется в поиске; объяснения «от обогащения» составляют <1%. Чтобы C4 вырос, нужны *новые* сведения (внешние источники) и показ их в причинах.
* Слабые места по типам: `mood` (nDCG 0.53, P@3 0.52), `hybrid` (nDCG 0.61), лишние вызовы semantic (15–25% «unnecessary»).
* Кандидаты следующих экспериментов: внешнее обогащение (Wikipedia/Wikidata при открытом доступе), расширение лексикона настроений,
  калибровка порогов на расширенной разметке, dense‑эмбеддинги + RRF, LLM‑rerank и генерация объяснений, PRF (pseudo‑relevance feedback).
