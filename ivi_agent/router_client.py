"""Bounded JSON-schema chat calls to the configured RouterAI route."""

from __future__ import annotations

import http.client
import json
import os
from threading import BoundedSemaphore
from time import perf_counter


DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash-1017"
DEFAULT_PROVIDER = "byteplus"
MAX_RESPONSE_BYTES = 64 * 1024


class ModelUnavailable(RuntimeError):
    """Public error codes intentionally omit the upstream payload."""


class RouterAI:
    def __init__(self, key: str, model: str, provider: str):
        self._key = key
        self.model = model
        self.provider = provider
        self._slots = BoundedSemaphore(4)

    @classmethod
    def from_env(cls):
        key = os.getenv("ROUTERAI_API_KEY", "").strip()
        if os.getenv("IVI_LLM_ENABLED") == "1" and key and key.isascii() and key.isprintable():
            return cls(key, os.getenv("IVI_LLM_MODEL") or DEFAULT_MODEL,
                       os.getenv("IVI_LLM_PROVIDER") or DEFAULT_PROVIDER)
        return None

    def complete(self, name, schema, instruction, facts, *, deadline):
        if not self._slots.acquire(blocking=False):
            raise ModelUnavailable("busy")
        try:
            return self._request(name, schema, instruction, facts, deadline)
        finally:
            self._slots.release()

    def _request(self, name, schema, instruction, facts, deadline):
        remaining = deadline - perf_counter()
        if remaining <= 0:
            raise ModelUnavailable("timeout")
        connection = http.client.HTTPSConnection("routerai.ru", timeout=min(remaining, 6))
        payload = {
            "model": self.model,
            "provider": {"only": [self.provider], "allow_fallbacks": False},
            "messages": [
                {"role": "system", "content": instruction},
                {"role": "user", "content": json.dumps(facts, ensure_ascii=False)},
            ],
            "temperature": 0,
            "max_tokens": 550,
            "reasoning": {"enabled": False},
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": name, "strict": True, "schema": schema},
            },
        }
        try:
            connection.request("POST", "/api/v1/chat/completions",
                               body=json.dumps(payload, ensure_ascii=False).encode(),
                               headers={"Authorization": "Bearer " + self._key, "Content-Type": "application/json"})
            response = connection.getresponse()
            if response.status != 200:
                raise ModelUnavailable(f"http_{response.status}")
            body = response.read(MAX_RESPONSE_BYTES + 1)
            if len(body) > MAX_RESPONSE_BYTES:
                raise ModelUnavailable("invalid_response")
            answer = json.loads(body)
            content = json.loads(answer["choices"][0]["message"]["content"])
        except TimeoutError:
            raise ModelUnavailable("timeout") from None
        except (OSError, http.client.HTTPException):
            raise ModelUnavailable("network") from None
        except (KeyError, IndexError, TypeError, ValueError):
            raise ModelUnavailable("invalid_response") from None
        finally:
            connection.close()
        if not isinstance(content, dict):
            raise ModelUnavailable("invalid_response")
        usage = answer.get("usage")
        metrics = {}
        if isinstance(usage, dict):
            for key in ("prompt_tokens", "completion_tokens", "total_tokens", "cost"):
                value = usage.get(key)
                if type(value) in (float, int) and 0 <= value < 10**9:
                    metrics[key] = value
        return content, metrics
