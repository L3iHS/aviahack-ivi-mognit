"""Публикуемый контракт инструментов и версии схемы и системного промпта."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache

from .schema import EXPLICIT_FIELDS, LOOP_TURNS, MAX_CALLS, MAX_TEXT, OBSERVATIONS, json_schema

GUIDANCE = {
    "catalog_filter": "Выбирай для свойств каталога и явных условий. Жанр и страна сверяются по справочникам. "
                      "Для мультфильмов используй categories_any, для дорам и аниме — tags_all. "
                      "Уточняй жёсткость и формат явно. После нулевой выдачи сохраняй жёсткие условия.",
    "title_lookup": "Используй при названном произведении или исключении конкретного названия. "
                    "При восстановлении названия по сюжету выбирай сюжетные инструменты.",
    "person_search": "Используй для человека в титрах. Город, страна, студия, персонаж и жанр в name не подходят.",
    "catalog_text": "Выбирай для темы вместе с plot_dense. Сохраняй ключевые слова зрителя. "
                    "Для чистого исключения темы оставь query пустым и перечисли темы в exclude_terms.",
    "plot_dense": "Выбирай вместе с catalog_text для формулировок сюжета и пересказа, где важен смысл. "
                  "Личные обстоятельства зрителя передавай в tone_profile.",
    "scene_exact": "Выбирай для дословной реплики. Отрицания и условия внутри неё принадлежат персонажу.",
    "scene_dense": "Добавляй при пересказе запомнившейся сцены или описании того, что зритель видит в кадре.",
    "song_lyric": "Выбирай, когда зритель цитирует песню или говорит, что в фильме пели или звучала песня. "
                  "Можно вызвать вместе со scene_exact для той же строки. Слова песни не переносятся в условия каталога.",
    "tone_profile": "Выбирай для желаемого впечатления и ситуации зрителя. «Страшное» и «жуткое» передай "
                     "мягким фильтром жанров Ужасы и Триллеры и лексическим поиском по слову зрителя. "
                     "Явное пожелание к началу, финалу или форме по репликам передавай в arc_opening, "
                     "arc_ending или arc_shape с excluded=false. В чистом пожелании к дуге tone можно опустить.",
    "external_rating": "Применяй при просьбе об оценках критиков или зрителей. Укажи min_percent при названном пороге.",
    "discuss_selection": "Вызывай при action=discuss и открытой подборке. UID бери из selection.",
}
REJECTIONS = {
    "catalog_filter": "not_in_catalog / wrong_field — удалить значение. out_of_range и противоречивые границы — "
                      "снять соответствующее поле; empty_after_validation — убрать пустой вызов.",
    "title_lookup": "empty_query / out_of_range — убрать вызов с пустым или слишком длинным названием. Для одноимённых работ используется год.",
    "person_search": "empty_query, name_is_catalog_value, person_without_cue — убрать вызов. "
                     "Неразрешённое имя с признаком человека остаётся в плане.",
    "catalog_text": "empty_query — убрать вызов без темы и исключений. Аргументы сверх лимита обрезаются.",
    "plot_dense": "empty_query — убрать вызов без темы и исключений. Аргументы сверх лимита обрезаются.",
    "scene_exact": "empty_query / quote_not_in_utterance — убрать неподтверждённую цитату.",
    "scene_dense": "empty_query — убрать вызов. Длинный пересказ обрезается с out_of_range.",
    "song_lyric": "empty_query / quote_not_in_utterance — убрать неподтверждённую цитату.",
    "tone_profile": "Слишком длинная situation обрезается. Значения тона и части проверяет схема. "
                    "ungrounded_arc_preference — убрать неподтверждённый аргумент дуги. "
                    "missing_tone_or_arc — убрать вызов без применимого тона или дуги.",
    "external_rating": "out_of_range — убрать порог вне 0–100.",
    "discuss_selection": "no_open_selection — убрать вызов. unknown_uid — убрать чужие UID или вызов без оставшихся UID.",
}


def definitions() -> dict:
    return {entry["properties"]["tool"]["const"]: entry for entry in json_schema()["$defs"].values()}


@lru_cache(maxsize=1)
def render_tool_guidance() -> str:
    sections = [f"# Инструменты (модель предлагает до {MAX_CALLS} вызовов за ход, до {LOOP_TURNS} ходов)"]
    for tool, definition in definitions().items():
        sections.append(f"- {tool}. {definition['description']} {GUIDANCE[tool]}")
    fields = ", ".join(EXPLICIT_FIELDS["CatalogFilter"])
    sections.append(f"Явные поля каждого catalog_filter: {fields}. Для неназванных условий используй [] или null.")
    sections.append(OBSERVATIONS)
    return "\n".join(sections)


def _type_label(info: dict) -> str:
    if "anyOf" in info:
        return " или ".join(_type_label(option) for option in info["anyOf"])
    if "const" in info:
        return f"`{info['const']}`"
    if "enum" in info:
        return ", ".join(f"`{value}`" for value in info["enum"])
    if "items" in info:
        return "список, элементы " + _type_label(info["items"])
    if "prefixItems" in info:
        return "пара " + " / ".join(_type_label(item) for item in info["prefixItems"])
    return f"`{info['type']}`"


def render_reference() -> str:
    sections = [f"Модель предлагает до {MAX_CALLS} вызовов за ход. Цикл выполняет до {LOOP_TURNS} ходов.", OBSERVATIONS,
                f"Для query, description и situation сохраняется до {MAX_TEXT} символов. "
                "empty_source и source_not_in_utterance удаляют вызов. duplicate и over_limit удаляют лишние "
                "вызовы. Код может добавить подтверждённое репликой условие каталога, если модель опустила поле. "
                "Пустая граница года восстанавливается в пригодном жёстком catalog_filter, когда одна и та же явная "
                "формулировка присутствует в его основании и в каталожной части реплики. При отказе из-за недословного "
                "source код может вернуть эту границу отдельно, если указанный моделью год равен подтверждённому. "
                "Если у поиска или уточнения не осталось пригодных вызовов, цикл отмечает empty_plan "
                "и использует локальный разбор или ранее полученный результат."]
    for tool, definition in definitions().items():
        parts = [f"### `{tool}`", f"{definition['description']} {GUIDANCE[tool]}", f"Проверка. {REJECTIONS[tool]}",
                 "| Поле | Тип и значения | Обязательность для модели | Назначение |", "|---|---|---|---|"]
        for field, info in definition["properties"].items():
            required = "явно" if field in definition["required"] else "можно опустить"
            if "default" in info:
                required += f", значение по умолчанию `{json.dumps(info['default'], ensure_ascii=False)}`"
            parts.append(f"| `{field}` | {_type_label(info)} | {required} | {info['description']} |")
        sections.append("\n".join([*parts[:3], "", *parts[3:]]))
    return "\n\n".join(sections)


def _digest(value: object) -> str:
    content = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(content).hexdigest()


@lru_cache(maxsize=3)
def versions(occasion_mode: str = "off") -> tuple[str, str]:
    from .occasion_plan import occasion_rule
    from .prompts import build_system

    # Справочники зависят от снимка корпуса и версионируются вместе с ним.
    system = build_system({})
    if occasion_mode != "off":
        system += "\n\n" + occasion_rule(occasion_mode)
    prompt = _digest(system)
    schema = json_schema(occasions=occasion_mode == "on")
    return _digest({"prompt": prompt, "schema": schema, "reference": render_reference()}), prompt


def version_fields(occasion_mode: str = "off") -> dict[str, str]:
    contract, prompt = versions(occasion_mode)
    return {"planner_contract_version": contract, "planner_prompt_version": prompt}


if __name__ == "__main__":
    print(render_reference())
