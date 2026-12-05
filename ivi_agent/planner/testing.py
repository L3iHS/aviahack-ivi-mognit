"""Тестовые двойники планировщика (без сети)."""
from __future__ import annotations

from .llm import LLMResult


class ScriptedClient:
    """LLMClient с заранее заданными ответами: строка — содержимое ответа, исключение — будет поднято.

    `calls` хранит полученные `messages` каждого вызова (глубокая копия не нужна: сообщения не мутируются),
    `schemas` — переданные схемы, `timeouts` — переданные таймауты. Когда ответы кончились,
    повторяется последний (или поднимается IndexError, если `repeat_last=False`)."""

    def __init__(self, responses: list, *, repeat_last: bool = True, model: str = "scripted/test"):
        self.responses = list(responses)
        self.repeat_last = repeat_last
        self.model = model
        self.calls: list[list[dict]] = []
        self.schemas: list[dict] = []
        self.timeouts: list[float | None] = []

    def complete(self, messages: list[dict], schema: dict, *, name: str = "agent_step",
                 timeout: float | None = None) -> LLMResult:
        index = len(self.calls)
        self.calls.append(messages)
        self.schemas.append(schema)
        self.timeouts.append(timeout)
        if index >= len(self.responses):
            if not (self.repeat_last and self.responses):
                raise IndexError("ScriptedClient: ответы закончились")
            index = len(self.responses) - 1
        response = self.responses[index]
        if isinstance(response, BaseException):
            raise response
        tokens = max(1, len(str(messages)) // 4)
        return LLMResult(content=response, usage={"prompt_tokens": tokens, "completion_tokens": max(1, len(response) // 4),
                                                  "total_tokens": tokens + max(1, len(response) // 4)},
                         seconds=0.01, cost_rub=None, model=self.model, provider="scripted", generation_id=f"gen-{index}")
