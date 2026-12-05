"""Проверка RouterAI на одном пакете из трёх синтетических текстов."""

import argparse
import http.client
import json
import math
import os
import sys
from contextlib import closing


HOST = "routerai.ru"
PATH = "/api/v1/embeddings"
MODEL = "qwen/qwen3-embedding-8b"
TIMEOUT_SECONDS = 30
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
LIVE_COMMAND = "docker compose run --rm embedding-probe --live"
INPUTS = (
    "Instruct: Retrieve film scenes that match the event described in the query.\n"
    "Query: Где героиня прячет письмо в хлебе, чтобы незаметно передать его брату?",
    "Нина разрезала буханку, вложила внутрь записку и у задней двери пекарни отдала хлеб брату.",
    "Утром машинист заметил упавшую ветку, остановил поезд и вызвал путевую бригаду.",
)


class ProbeError(Exception):
    """Ошибка, которую можно показать без вывода ответа API."""


def request_embeddings(body: bytes, api_key: str) -> object:
    connection = http.client.HTTPSConnection(HOST, timeout=TIMEOUT_SECONDS)
    try:
        connection.request(
            "POST",
            PATH,
            body=body,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        with closing(connection.getresponse()) as response:
            if response.status != 200:
                details = {
                    401: "проверьте ROUTERAI_API_KEY в корневом .env",
                    402: "проверьте баланс RouterAI",
                    429: "RouterAI ограничил частоту запросов, повторите позже",
                }
                detail = details.get(response.status, "RouterAI не вернул эмбеддинги")
                raise ProbeError(f"HTTP {response.status} — {detail}.")
            raw_response = response.read(MAX_RESPONSE_BYTES + 1)
    except TimeoutError:
        raise ProbeError("Истекло время ожидания ответа RouterAI.") from None
    except (OSError, http.client.HTTPException):
        raise ProbeError("Не удалось получить ответ от RouterAI по HTTPS.") from None
    finally:
        connection.close()

    if len(raw_response) > MAX_RESPONSE_BYTES:
        raise ProbeError("Ответ RouterAI превышает 2 МиБ.")
    try:
        return json.loads(raw_response)
    except ValueError:
        raise ProbeError("Ответ RouterAI не удалось разобрать как JSON.") from None


def unit_vector(vector: list[float]) -> list[float]:
    try:
        if not all(type(value) in (int, float) and math.isfinite(value) for value in vector):
            raise ProbeError("В эмбеддинге есть нечисловое или неконечное значение.")
    except OverflowError:
        raise ProbeError("В эмбеддинге есть значение вне диапазона float.") from None
    scale = max(map(abs, vector))
    if not scale:
        raise ProbeError("Эмбеддинг имеет нулевую норму.")
    scaled = [value / scale for value in vector]
    norm = math.hypot(*scaled)
    return [value / norm for value in scaled]


def summarize(response: object, api_key: str) -> dict[str, object]:
    items = response.get("data") if isinstance(response, dict) else None
    if not isinstance(items, list) or len(items) != len(INPUTS):
        raise ProbeError("RouterAI должен вернуть три эмбеддинга.")

    vectors = {}
    dimension = None
    for item in items:
        index = item.get("index") if isinstance(item, dict) else None
        if type(index) is not int or index not in range(len(INPUTS)) or index in vectors:
            raise ProbeError("Ответ должен содержать уникальные индексы 0, 1 и 2.")
        vector = item.get("embedding")
        if not isinstance(vector, list) or not vector:
            raise ProbeError(f"Эмбеддинг {index} должен быть непустым массивом.")
        if dimension is not None and len(vector) != dimension:
            raise ProbeError("RouterAI вернул эмбеддинги разной размерности.")
        dimension = len(vector)
        vectors[index] = unit_vector(vector)

    provider = response.get("provider")
    report = {
        "model": MODEL,
        "dimension": dimension,
        "provider": provider.replace(api_key, "[скрыто]") if isinstance(provider, str) else None,
        "cosine": {
            "candidate_1": math.sumprod(vectors[0], vectors[1]),
            "candidate_2": math.sumprod(vectors[0], vectors[2]),
        },
    }
    usage = response.get("usage")
    if isinstance(usage, dict):
        report["usage"] = {
            name: value for name, value in usage.items()
            if name in ("prompt_tokens", "completion_tokens", "total_tokens", "cost")
            and (type(value) is int or isinstance(value, float) and math.isfinite(value))
        }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="отправить один платный запрос к RouterAI")
    args = parser.parse_args(argv)
    payload = {"model": MODEL, "input": INPUTS, "encoding_format": "float"}
    body = json.dumps(payload, ensure_ascii=False, indent=2)
    if not args.live:
        print(f"Пробный запуск без сети. Синтетические тексты для POST https://{HOST}{PATH}")
        print(body)
        print(f"Платный запуск после заполнения ROUTERAI_API_KEY в корневом .env\n{LIVE_COMMAND}")
        return 0

    api_key = os.getenv("ROUTERAI_API_KEY", "").strip()
    if not api_key:
        print("Задайте ROUTERAI_API_KEY в корневом .env по образцу .env.example.", file=sys.stderr)
        return 1
    if not api_key.isascii() or not api_key.isprintable() or " " in api_key:
        print("Проверьте формат ROUTERAI_API_KEY в корневом .env.", file=sys.stderr)
        return 1
    try:
        report = summarize(request_embeddings(body.encode("utf-8"), api_key), api_key)
    except ProbeError as error:
        print(error, file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
