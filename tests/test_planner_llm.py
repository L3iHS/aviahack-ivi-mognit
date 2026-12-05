import io
import json
import socket
import urllib.error

import pytest

from ivi_agent.planner import llm
from ivi_agent.planner.llm import (DeepSeekClient, LLMError, RouterAIClient, client_from_env, planner_mode_from_env,
                                   planner_provider_from_env)
from ivi_agent.planner.schema import json_schema
from ivi_agent.planner.testing import ScriptedClient
from ivi_agent.planner.validate import PlanRejected, parse_step

KEY = "sk-test-secret-0123456789"
MESSAGES = [{"role": "system", "content": "роль"}, {"role": "user", "content": "{}"}]


class FakeResponse:
    def __init__(self, body, headers=None):
        self._raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.headers = headers or {}

    def read(self, limit=None):
        return self._raw[:limit]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def chat_body(content='{"action": "out_of_scope"}', **extra):
    return {"id": "gen-1", "model": "m", "choices": [{"message": {"content": content, "reasoning_content": "СЕКРЕТ-РАССУЖДЕНИЕ"},
                                                      "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
                      "completion_tokens_details": {"reasoning_tokens": 2}}, **extra}


@pytest.fixture
def net(monkeypatch):
    """Подменяет сетевой вызов; запросы пишутся в net.requests, ответы берутся из net.responses (по порядку)."""
    class Net:
        requests, responses = [], []
    state = Net()
    state.requests, state.responses = [], []

    def fake_open(request, timeout):
        state.requests.append((request, timeout))
        item = state.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item
    monkeypatch.setattr(llm, "_open", fake_open)
    return state


def test_deepseek_request_shape_and_result(net):
    net.responses = [FakeResponse(chat_body())]
    client = DeepSeekClient(KEY, env={})
    result = client.complete(MESSAGES, json_schema())
    request, timeout = net.requests[0]
    assert request.full_url == "https://api.deepseek.com/chat/completions" and timeout == 8.0
    assert request.get_header("Authorization") == "Bearer " + KEY
    payload = json.loads(request.data)
    assert payload["model"] == "deepseek-flash" and payload["temperature"] == 0
    assert payload["reasoning_effort"] == "low" and payload["max_tokens"] == 1500
    assert payload["response_format"] == {"type": "json_object"}
    assert payload["messages"][0]["content"].startswith("роль") and "JSON Schema" in payload["messages"][0]["content"] and '"properties"' in payload["messages"][0]["content"]
    assert MESSAGES[0]["content"] == "роль"  # входной список не изменён
    assert result.content == '{"action": "out_of_scope"}'
    assert result.usage == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "reasoning_tokens": 2}
    assert result.cost_rub is None and result.provider == "deepseek" and result.generation_id == "gen-1"
    assert "СЕКРЕТ-РАССУЖДЕНИЕ" not in repr(result)


def test_deepseek_env_settings(net):
    net.responses = [FakeResponse(chat_body())]
    env = {"IVI_PLANNER_MODEL": "deepseek-pro", "IVI_PLANNER_EFFORT": "HIGH", "IVI_PLANNER_TIMEOUT_S": "3",
           "IVI_PLANNER_MAX_TOKENS": "900"}
    DeepSeekClient(KEY, env=env).complete(MESSAGES, {}, timeout=None)
    request, timeout = net.requests[0]
    payload = json.loads(request.data)
    assert (payload["model"], payload["reasoning_effort"], payload["max_tokens"], timeout) == ("deepseek-pro", "high", 900, 3.0)
    with pytest.raises(ValueError):
        DeepSeekClient(KEY, env={"IVI_PLANNER_EFFORT": "extreme"})


def test_routerai_payload_and_cost_from_generation(net):
    net.responses = [FakeResponse(chat_body(), {"X-Generation-Id": "g-7"}),
                     FakeResponse({"data": {"total_cost": 0.012, "provider": "Novita"}})]
    result = RouterAIClient(KEY, env={}).complete(MESSAGES, {"type": "object"}, name="plan")
    first, second = net.requests
    payload = json.loads(first[0].data)
    assert first[0].full_url == "https://routerai.ru/api/v1/chat/completions"
    assert payload["model"] == "deepseek/deepseek-v4-flash" and payload["reasoning"] == {"enabled": False}
    assert payload["response_format"]["json_schema"] == {"name": "plan", "strict": True, "schema": {"type": "object"}}
    assert second[0].full_url.startswith("https://routerai.ru/api/v1/generation?id=g-7") and second[1] <= 1.0
    assert result.cost_rub == 0.012 and result.provider == "Novita" and result.generation_id == "g-7"


def test_routerai_cost_unknown_is_none_not_zero(net):
    net.responses = [FakeResponse(chat_body()), urllib.error.HTTPError("u", 404, "nf", {}, io.BytesIO())]
    result = RouterAIClient(KEY, env={}).complete(MESSAGES, {})
    assert result.cost_rub is None and result.content


def test_routerai_cost_from_usage(net):
    body = chat_body()
    body["usage"]["cost"] = 0.5
    net.responses = [FakeResponse(body)]
    assert RouterAIClient(KEY, env={}).complete(MESSAGES, {}).cost_rub == 0.5
    assert len(net.requests) == 1


def test_empty_completion_keeps_reported_usage_and_cost(net):
    body = chat_body(content=" ")
    body["usage"]["cost"] = 0
    net.responses = [FakeResponse(body)]
    with pytest.raises(LLMError) as exc:
        RouterAIClient(KEY, env={}).complete(MESSAGES, {})
    assert exc.value.kind == "empty"
    assert exc.value.usage == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "reasoning_tokens": 2}
    assert exc.value.cost_rub == 0
    assert len(net.requests) == 1


# --- ошибки ------------------------------------------------------------------------------------

@pytest.mark.parametrize("failure,kind", [
    (socket.timeout("timed out"), "timeout"),
    (TimeoutError(), "timeout"),
    (urllib.error.URLError(socket.timeout("timed out")), "timeout"),
    (urllib.error.URLError(ConnectionRefusedError()), "http"),
    (urllib.error.HTTPError("https://x", 500, "boom " + KEY, {}, io.BytesIO(b"body " + KEY.encode())), "http"),
    (ConnectionResetError(), "http"),
    (FakeResponse(b"<html>not json</html>"), "provider"),
    (FakeResponse({"error": {"code": 429, "message": "limit " + KEY}}), "provider"),
    (FakeResponse({"choices": [{"message": {"content": "  "}, "finish_reason": "length"}]}), "empty"),
    (FakeResponse({"choices": [{"message": {}}]}), "empty"),
])
def test_errors_have_kind_and_never_leak_key(net, failure, kind):
    net.responses = [failure]
    client = DeepSeekClient(KEY, env={})
    with pytest.raises(LLMError) as exc:
        client.complete(MESSAGES, {})
    assert exc.value.kind == kind
    assert KEY not in str(exc.value) and KEY not in repr(exc.value) and KEY not in repr(client)
    assert exc.value.__cause__ is None


@pytest.mark.parametrize("key", ["", "has space", "кириллица"])
def test_no_key(net, key):
    with pytest.raises(LLMError) as exc:
        DeepSeekClient(key, env={}).complete(MESSAGES, {})
    assert exc.value.kind == "no_key" and net.requests == []


def test_llmerror_rejects_unknown_kind():
    with pytest.raises(ValueError):
        LLMError("nope")


def test_bad_json_content_is_a_plan_rejection_not_llm_error(net):
    net.responses = [FakeResponse(chat_body("это не JSON"))]
    result = DeepSeekClient(KEY, env={}).complete(MESSAGES, {})
    with pytest.raises(PlanRejected) as exc:
        parse_step(result.content)
    assert exc.value.reason == "bad_json"


# --- режимы и выбор провайдера -----------------------------------------------------------------

def test_planner_mode():
    assert planner_mode_from_env({}) == "auto"
    assert planner_mode_from_env({"IVI_PLANNER": " OFF "}) == "off"
    assert planner_mode_from_env({"IVI_PLANNER": "on"}) == "on"
    with pytest.raises(ValueError):
        planner_mode_from_env({"IVI_PLANNER": "maybe"})


def test_client_from_env_modes():
    assert client_from_env({}) is None                                   # auto без ключа
    assert client_from_env({"IVI_PLANNER": "off", "DEEPSEEK_API_KEY": KEY}) is None
    assert isinstance(client_from_env({"DEEPSEEK_API_KEY": KEY}), DeepSeekClient)
    with pytest.raises(LLMError) as exc:
        client_from_env({"IVI_PLANNER": "on"})
    assert exc.value.kind == "no_key"
    assert isinstance(client_from_env({"IVI_PLANNER": "on", "DEEPSEEK_API_KEY": KEY}), DeepSeekClient)


def test_provider_selection():
    both = {"DEEPSEEK_API_KEY": KEY, "ROUTERAI_API_KEY": KEY + "2"}
    assert planner_provider_from_env(both) == "deepseek"
    assert isinstance(client_from_env({"ROUTERAI_API_KEY": KEY}), RouterAIClient)
    assert isinstance(client_from_env({**both, "IVI_PLANNER_PROVIDER": "routerai"}), RouterAIClient)
    assert client_from_env({"DEEPSEEK_API_KEY": KEY, "IVI_PLANNER_PROVIDER": "routerai"}) is None
    with pytest.raises(ValueError):
        client_from_env({"IVI_PLANNER_PROVIDER": "openai", "DEEPSEEK_API_KEY": KEY})


def test_proxy_injected_key(net):
    client = client_from_env({"IVI_PLANNER_KEY_PROXY": "1"})
    assert isinstance(client, DeepSeekClient)
    net.responses = [FakeResponse(chat_body())]
    client.complete(MESSAGES, {})
    assert net.requests[0][0].get_header("Authorization") == "Bearer proxy-injected"
    assert isinstance(client_from_env({"IVI_PLANNER_PROVIDER": "deepseek"}), DeepSeekClient)
    # без явной настройки заглушка не подставляется
    assert client_from_env({}) is None


def test_real_key_wins_over_placeholder():
    client = client_from_env({"DEEPSEEK_API_KEY": KEY, "IVI_PLANNER_KEY_PROXY": "1"})
    assert client._key == KEY


# --- ScriptedClient ----------------------------------------------------------------------------

def test_scripted_client_sequence_and_errors():
    client = ScriptedClient(['{"action": "out_of_scope"}', LLMError("timeout", "8 с")])
    assert client.complete(MESSAGES, {}).content == '{"action": "out_of_scope"}'
    with pytest.raises(LLMError):
        client.complete(MESSAGES, {})
    assert len(client.calls) == 2 and client.calls[0] == MESSAGES
    result = ScriptedClient(["{}"]).complete(MESSAGES, {})
    assert result.usage["total_tokens"] > 0 and result.cost_rub is None
    with pytest.raises(IndexError):
        ScriptedClient([], repeat_last=False).complete(MESSAGES, {})
