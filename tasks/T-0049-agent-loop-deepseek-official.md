---
id: T-0049
title: "Перевести агентский цикл на официальный DeepSeek API"
status: todo
priority: medium
areas: [agent, llm, deployment]
github_issue: null
depends_on: [T-0025, T-0040]
created: "06.12.2026 12:00"
---

# Результат для пользователя

Весь проект обращается к одной модели одного провайдера — официальному DeepSeek API (`https://api.deepseek.com`). Для запуска с моделью нужен один ключ `DEEPSEEK_API_KEY` или `IVI_PLANNER_KEY_PROXY=1` в среде, где ключ подставляет прокси. Ответы по источникам и выбор действия в чате работают так же, как сейчас.

# Контекст

Решение [D15](../docs/DECISIONS.md#d15-llm-провайдер--официальный-deepseek-api) фиксирует DeepSeek как провайдера проекта. Планировщик T-0040 уже вызывает DeepSeek напрямую ([llm.py](../ivi_agent/planner/llm.py)). Агентский цикл T-0025 (`IVI_LLM_ENABLED=1`) создаётся в `server.py` через `RouterAI.from_env()` и отправляет запросы на `routerai.ru` ([router_client.py](../ivi_agent/router_client.py)). Ему нужен строгий ответ по JSON-схеме `PLAN_SCHEMA` и `REVIEW_SCHEMA` из [agent_loop.py](../ivi_agent/agent_loop.py). DeepSeek принимает `response_format={"type":"json_object"}`, поэтому схему нужно передавать в сообщении и проверять ответ кодом, как это делает `DeepSeekClient` планировщика.

# Чек-лист приёмки

- [ ] Агентский цикл при `IVI_LLM_ENABLED=1` вызывает `https://api.deepseek.com/chat/completions` и не обращается к `routerai.ru`.
- [ ] Ключ читается из `DEEPSEEK_API_KEY`; при `IVI_PLANNER_KEY_PROXY=1` клиент отправляет заглушку, ключ не пишется в журналы, трассу и файлы.
- [ ] Ответ модели проверяется по `PLAN_SCHEMA` и `REVIEW_SCHEMA`. Невалидный ответ даёт прежнее переключение на локальный путь с кодом причины.
- [ ] `/api/health.assistant` показывает провайдера `deepseek` и модель. В каждом ответе `assistant_mode` остаётся прежним по смыслу.
- [ ] RouterAI остаётся запасным только при явной настройке. Без неё путь не используется.
- [ ] Тесты агентского цикла проходят на скриптовом клиенте без сети. Живой прогон сценариев `tests/test_agent_loop.py` в чате выполнен на DeepSeek и описан в результате.
- [ ] README, ARCHITECTURE и `.env.example` описывают единый ключ; строка «Состояние кода» в D15 обновлена.

# Границы

- Схемы плана и проверки, промпты и логика цикла не меняются, кроме формата вызова провайдера.
- Планировщик T-0040 и его клиент не переписываются.
- Выбор модели DeepSeek и бюджет времени цикла (`MODEL_BUDGET_SECONDS`) сохраняются, пока замер не покажет иного.

# Связи

[T-0025](T-0025-agent-plan-grounded-answer.md) · [T-0040](T-0040-llm-tool-router.md) · [D15](../docs/DECISIONS.md#d15-llm-провайдер--официальный-deepseek-api)

# План проверки

1. `python -m pytest -q tests/test_agent_loop.py tests/test_server.py tests/test_planner_llm.py`.
2. Сервер с `IVI_LLM_ENABLED=1 IVI_PLANNER_KEY_PROXY=1 DEEPSEEK_API_KEY=` и запросы чата: поиск, вопрос о карточке, сравнение, цитата. В трассе `trace.agent.provider == "deepseek"`.
3. Сетевой журнал или прокси подтверждает отсутствие обращений к `routerai.ru`.

# Фактический результат

Пока не выполнено.
