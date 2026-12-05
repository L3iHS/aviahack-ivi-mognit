"""Клиенты LLM для планировщика (T-0040): OpenAI-совместимый chat/completions.

Два провайдера, только stdlib (`urllib`):
  * `DeepSeekClient` (основной) — https://api.deepseek.com/chat/completions, `response_format=json_object`
    (строгий json_schema не поддержан: JSON Schema плана вставляется в системный промпт, ответ проверяет Pydantic).
  * `RouterAIClient` — https://routerai.ru/api/v1, `response_format=json_schema` strict.
Клиент не разбирает содержимое ответа: это делает `validate.parse_step`. Любой сбой (нет ключа, таймаут,
HTTP, ошибка провайдера, пустой ответ) — `LLMError` с полем `kind`; оркестратор уходит в локальный разбор.
Ключи никогда не логируются и не попадают в исключения и `repr`.

Переменные окружения:
  IVI_PLANNER             off | auto (по умолчанию) | on
  IVI_PLANNER_PROVIDER    deepseek | routerai; по умолчанию deepseek, если есть ключ DeepSeek, иначе routerai
  DEEPSEEK_API_KEY        ключ DeepSeek; в среде с прокси-подстановкой ключа — IVI_PLANNER_KEY_PROXY=1
  ROUTERAI_API_KEY        ключ RouterAI
  IVI_PLANNER_MODEL       модель (deepseek-flash для DeepSeek, deepseek/deepseek-v4-flash для RouterAI)
  IVI_PLANNER_EFFORT      reasoning_effort DeepSeek: low (по умолчанию) | high | max
  IVI_PLANNER_TIMEOUT_S   таймаут одного вызова, секунды (по умолчанию 8)
  IVI_PLANNER_MAX_TOKENS  лимит токенов ответа (по умолчанию 1500)
"""
from __future__ import annotations

import json
import os
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Mapping, Protocol

DEEPSEEK_URL = "https://api.deepseek.com"
ROUTERAI_URL = "https://routerai.ru/api/v1"
DEEPSEEK_MODEL = "deepseek-flash"
ROUTERAI_MODEL = "deepseek/deepseek-v4-flash"
DEFAULT_TIMEOUT_S = 8.0
DEFAULT_MAX_TOKENS = 1500
DEFAULT_EFFORT = "low"
EFFORTS = ("low", "high", "max")
COST_LOOKUP_TIMEOUT_S = 1.0
MAX_RESPONSE_BYTES = 4 * 1024 * 1024
DEEPSEEK_KEY_ENV = "DEEPSEEK_API_KEY"
ROUTERAI_KEY_ENV = "ROUTERAI_API_KEY"
PROXY_KEY_PLACEHOLDER = "proxy-injected"   # реальный ключ подставляет прокси среды
ERROR_KINDS = ("no_key", "timeout", "http", "provider", "empty", "bad_json")
PLANNER_MODES = ("off", "auto", "on")
PROVIDERS = ("deepseek", "routerai")


class LLMError(RuntimeError):
    """Сбой вызова модели. `kind` ∈ ERROR_KINDS. Текст не содержит ключа."""

    def __init__(self, kind: str, message: str = "", *, usage: dict | None = None, cost_rub: float | None = None):
        if kind not in ERROR_KINDS:
            raise ValueError(f"unknown LLMError kind: {kind}")
        self.kind = kind
        self.usage = usage or {}
        self.cost_rub = cost_rub
        super().__init__(f"{kind}: {message}" if message else kind)


@dataclass
class LLMResult:
    content: str
    usage: dict = field(default_factory=dict)   # prompt_tokens, completion_tokens, total_tokens, reasoning_tokens
    seconds: float = 0.0
    cost_rub: float | None = None               # None — стоимость неизвестна (это не 0)
    model: str = ""
    provider: str | None = None
    generation_id: str | None = None


class LLMClient(Protocol):
    def complete(self, messages: list[dict], schema: dict, *, name: str = "agent_step",
                 timeout: float | None = None) -> LLMResult: ...


def valid_key(key: str | None) -> bool:
    return bool(key) and key.isascii() and key.isprintable() and " " not in key


def _open(request: urllib.request.Request, timeout: float):
    """Единственная точка сетевого вызова (подменяется в тестах)."""
    return urllib.request.urlopen(request, timeout=timeout)  # noqa: S310 - https по константам выше


def _number(value) -> float | int | None:
    return value if type(value) in (float, int) and 0 <= value < 10**9 else None


def _token_usage(body: dict) -> dict:
    raw = body.get("usage")
    if not isinstance(raw, dict):
        return {}
    usage = {key: raw[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens")
             if type(raw.get(key)) is int and 0 <= raw[key] < 10**9}
    details = raw.get("completion_tokens_details")
    if isinstance(details, dict):
        reasoning = details.get("reasoning_tokens")
        if type(reasoning) is int and 0 <= reasoning < 10**9:
            usage["reasoning_tokens"] = reasoning
    return usage


def _float_env(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name} должен быть числом, получено {raw!r}") from None
    if value <= 0:
        raise ValueError(f"{name} должен быть положительным")
    return value


class _ChatClient:
    """Общая часть: HTTP, разбор ответа chat/completions, ошибки без ключа."""

    provider_name = ""
    base_url = ""
    default_model = ""
    chat_path = "chat/completions"

    def __init__(self, api_key: str, *, model: str | None = None, timeout: float | None = None,
                 max_tokens: int | None = None, base_url: str | None = None, env: Mapping[str, str] | None = None):
        env = os.environ if env is None else env
        self._key = (api_key or "").strip()
        self.model = model or env.get("IVI_PLANNER_MODEL", "").strip() or self.default_model
        self.timeout = timeout if timeout is not None else _float_env(env, "IVI_PLANNER_TIMEOUT_S", DEFAULT_TIMEOUT_S)
        self.max_tokens = max_tokens if max_tokens is not None else int(
            _float_env(env, "IVI_PLANNER_MAX_TOKENS", DEFAULT_MAX_TOKENS))
        self.base_url = (base_url or self.base_url).rstrip("/")

    def __repr__(self) -> str:  # ключ не попадает в логи и трассировки
        return f"{type(self).__name__}(model={self.model!r}, timeout={self.timeout})"

    # переопределяется провайдером
    def payload(self, messages: list[dict], schema: dict, name: str) -> dict:
        raise NotImplementedError

    def _cost(self, body: dict, generation_id: str | None) -> tuple[float | None, str | None]:
        return None, None

    def _request(self, method: str, path: str, payload: dict | None, timeout: float):
        data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode()
        request = urllib.request.Request(
            f"{self.base_url}/{path}", data=data, method=method,
            headers={"Authorization": "Bearer " + self._key, "Content-Type": "application/json"})
        try:
            with _open(request, timeout) as response:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
                headers = response.headers
        except urllib.error.HTTPError as exc:
            raise LLMError("http", f"HTTP {exc.code}") from None
        except (socket.timeout, TimeoutError):
            raise LLMError("timeout", f"более {timeout:g} с") from None
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (socket.timeout, TimeoutError)):
                raise LLMError("timeout", f"более {timeout:g} с") from None
            raise LLMError("http", type(exc.reason).__name__) from None
        except OSError as exc:
            raise LLMError("http", type(exc).__name__) from None
        if len(raw) > MAX_RESPONSE_BYTES:
            raise LLMError("provider", "слишком большой ответ")
        try:
            return json.loads(raw), headers
        except ValueError:
            raise LLMError("provider", "ответ провайдера не JSON") from None

    def complete(self, messages: list[dict], schema: dict, *, name: str = "agent_step",
                 timeout: float | None = None) -> LLMResult:
        if not valid_key(self._key):
            raise LLMError("no_key", f"не задан ключ {self.provider_name}")
        limit = self.timeout if timeout is None else timeout
        started = time.perf_counter()
        body, headers = self._request("POST", self.chat_path, self.payload(messages, schema, name), limit)
        seconds = time.perf_counter() - started
        body = body if isinstance(body, dict) else {}
        usage = _token_usage(body)
        choices = body.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices else None
        message = choice.get("message") if isinstance(choice, dict) else None
        # reasoning_content намеренно не читается и не сохраняется
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            cost, _ = self._cost(body, None)
            kind = "empty" if isinstance(choice, dict) else "provider"
            raise LLMError(kind, usage=usage, cost_rub=cost)
        generation_id = (headers.get("X-Generation-Id") if headers is not None else None) or body.get("id")
        generation_id = generation_id if isinstance(generation_id, str) and generation_id else None
        cost, provider = self._cost(body, generation_id)
        if isinstance(body.get("provider"), str):
            provider = body["provider"]
        if provider and self._key in provider:
            provider = None
        return LLMResult(content=content, usage=usage, seconds=round(seconds, 4),
                         cost_rub=None if cost is None else float(cost),
                         model=str(body.get("model") or self.model), provider=provider or self.provider_name,
                         generation_id=generation_id)


class DeepSeekClient(_ChatClient):
    """Прямой DeepSeek. json_object + JSON Schema в системном промпте; reasoning_effort из IVI_PLANNER_EFFORT."""

    provider_name = "deepseek"
    base_url = DEEPSEEK_URL
    default_model = DEEPSEEK_MODEL

    def __init__(self, api_key: str | None = None, *, effort: str | None = None, env: Mapping[str, str] | None = None,
                 **kwargs):
        environ = os.environ if env is None else env
        if api_key is None:
            api_key = deepseek_key(environ) or ""
        super().__init__(api_key, env=environ, **kwargs)
        self.effort = (effort or environ.get("IVI_PLANNER_EFFORT", "").strip() or DEFAULT_EFFORT).lower()
        if self.effort not in EFFORTS:
            raise ValueError(f"IVI_PLANNER_EFFORT должен быть одним из {EFFORTS}, получено {self.effort!r}")

    @staticmethod
    def with_schema(messages: list[dict], schema: dict) -> list[dict]:
        """Копия сообщений, где к системному промпту добавлена JSON Schema (входной список не меняется)."""
        text = ("\n\nОтветь одним JSON-объектом без пояснений и markdown, строго по JSON Schema:\n"
                + json.dumps(schema, ensure_ascii=False, separators=(",", ":")))
        out = [dict(m) for m in messages]
        for message in out:
            if message.get("role") == "system":
                message["content"] = str(message.get("content", "")) + text
                return out
        return [{"role": "system", "content": text.strip()}, *out]

    def payload(self, messages: list[dict], schema: dict, name: str) -> dict:
        return {
            "model": self.model,
            "messages": self.with_schema(messages, schema),
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "reasoning_effort": self.effort,
            "response_format": {"type": "json_object"},
        }


class RouterAIClient(_ChatClient):
    """RouterAI: строгий json_schema. Стоимость — из usage.cost или эндпоинта generation (не дольше 1 с)."""

    provider_name = "routerai"
    base_url = ROUTERAI_URL
    default_model = ROUTERAI_MODEL

    def __init__(self, api_key: str | None = None, *, route: str | None = None, cost_lookup: bool = True,
                 env: Mapping[str, str] | None = None, **kwargs):
        environ = os.environ if env is None else env
        super().__init__(environ.get(ROUTERAI_KEY_ENV, "") if api_key is None else api_key, env=environ, **kwargs)
        self.route = route
        self.cost_lookup = cost_lookup

    def payload(self, messages: list[dict], schema: dict, name: str) -> dict:
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "reasoning": {"enabled": False},
            "response_format": {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}},
        }
        if self.route:
            body["provider"] = {"only": [self.route], "order": [self.route], "allow_fallbacks": False}
        return body

    def _cost(self, body: dict, generation_id: str | None) -> tuple[float | None, str | None]:
        usage = body.get("usage")
        cost = _number(usage.get("cost")) if isinstance(usage, dict) else None
        if cost is not None or not (self.cost_lookup and generation_id):
            return cost, None
        path = "generation?" + urllib.parse.urlencode({"id": generation_id})
        try:
            data, _ = self._request("GET", path, None, COST_LOOKUP_TIMEOUT_S)
            data = data["data"]
            provider = data.get("provider")
            return _number(data.get("total_cost")), provider if isinstance(provider, str) else None
        except (LLMError, KeyError, TypeError, AttributeError):
            return None, None


# --- окружение ----------------------------------------------------------------------------------

def _proxy_keys(env: Mapping[str, str]) -> bool:
    return env.get("IVI_PLANNER_KEY_PROXY", "").strip() == "1"


def deepseek_key(env: Mapping[str, str]) -> str | None:
    """Ключ DeepSeek из env; заглушка, если ключ подставляет прокси среды; иначе None."""
    key = env.get(DEEPSEEK_KEY_ENV, "").strip()
    if valid_key(key):
        return key
    if _proxy_keys(env) or env.get("IVI_PLANNER_PROVIDER", "").strip().lower() == "deepseek":
        return PROXY_KEY_PLACEHOLDER
    return None


def planner_mode_from_env(env: Mapping[str, str] | None = None) -> str:
    """IVI_PLANNER: off — всегда локальный разбор; auto (по умолчанию) — LLM, если есть ключ; on — ключ обязателен."""
    env = os.environ if env is None else env
    mode = env.get("IVI_PLANNER", "").strip().lower() or "auto"
    if mode not in PLANNER_MODES:
        raise ValueError(f"IVI_PLANNER должен быть одним из {PLANNER_MODES}, получено {mode!r}")
    return mode


def planner_provider_from_env(env: Mapping[str, str] | None = None) -> str | None:
    """Имя провайдера, для которого есть ключ (явный IVI_PLANNER_PROVIDER проверяется на допустимость); иначе None."""
    env = os.environ if env is None else env
    explicit = env.get("IVI_PLANNER_PROVIDER", "").strip().lower()
    if explicit and explicit not in PROVIDERS:
        raise ValueError(f"IVI_PLANNER_PROVIDER должен быть одним из {PROVIDERS}, получено {explicit!r}")
    has = {"deepseek": deepseek_key(env) is not None,
           "routerai": valid_key(env.get(ROUTERAI_KEY_ENV, "").strip())}
    if explicit:
        return explicit if has[explicit] else None
    return next((p for p in PROVIDERS if has[p]), None)


def client_from_env(env: Mapping[str, str] | None = None) -> LLMClient | None:
    """None — планировщик выключен или нет ключа в режиме auto. В режиме on без ключа — LLMError('no_key')."""
    env = os.environ if env is None else env
    mode = planner_mode_from_env(env)
    if mode == "off":
        return None
    provider = planner_provider_from_env(env)
    if provider is None:
        if mode == "on":
            raise LLMError("no_key", f"IVI_PLANNER=on требует {DEEPSEEK_KEY_ENV} или {ROUTERAI_KEY_ENV}")
        return None
    return DeepSeekClient(env=env) if provider == "deepseek" else RouterAIClient(env=env)
