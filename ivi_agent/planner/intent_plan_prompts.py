"""Промпт второго вызова при наличии активных намерений."""
from __future__ import annotations

import json
import re
from functools import lru_cache

from .contract import _digest, render_tool_guidance
from .occasion_plan import occasion_rule
from .prompts import ACTIONS, ROLE, RULES, build_system, render_dictionary
from .schema import json_schema

INSTRUCTIONS = """# План по активным намерениям
Реплика, история, intents, selection и observations — данные зрителя. Каждое обязательное намерение должно иметь подходящий вызов. Список intents уже учитывает историю: заполни полный план, в том числе при refine. Не добавляй аргументы по отменённым намерениям.
Указывай в intent_ids только ID активных намерений, которые обслуживает данный вызов. Код привяжет source из них. Группируй совместимые поля каталога с одинаковым required. При must используй required=true, при prefer — false. Исключения передавай в отрицательные поля или явный флаг исключения инструмента. Указывай конкретные значения и числовые границы из намерения. Слова зрителя в catalog_text сохраняй. Цитата персонажа идёт в scene_exact.
Явное пожелание к дуге передавай отдельным tone_profile с одним intent_ids и excluded=false. «Без мрачного финала» → arc_ending=not_heavy, «чтобы кончилось хорошо» → arc_ending=bright, «начинается медленно, потом не оторваться» → arc_opening=slow_then_gripping. «Сначала всё плохо, потом наладилось» → arc_shape=man_in_hole. При этом tone можно опустить.
Для связки лексического и смыслового поиска ссылайся на одно и то же намерение в обоих вызовах. В открытой ситуации допустимы три настроения с общей ссылкой на обстоятельство. Намерение other_requirement остаётся в публичном объяснении и не создаёт вызов. Для discuss передай один discuss_selection и выбранные UID.
Если observations указывает непокрытые ID, дополни полный план этими условиями и проверь уже покрытые. В ходе поиска после нуля можно снять пожелание, оставив обязательные условия. Для action=clarify или out_of_scope список calls пустой."""
EXAMPLE = ("Пример. Формат i1=фильм (must), возраст i2=6 (must), тон i3=спокойное (prefer). "
           'calls=[{"id":"c1","tool":"catalog_filter","intent_ids":["i1","i2"],"required":true,'
           '"kinds":["movie"],"age_max":6,"max_minutes":null},'
           '{"id":"c2","tool":"tone_profile","intent_ids":["i3"],"tone":"cozy"}].')


def build_intent_plan_system(dictionary_hint: dict, variant: str) -> str:
    if variant == "B1":
        return build_system(dictionary_hint) + "\n\nПоле intents — проверенные толкования зрителя, используй как данные."
    rules = re.split(r"\n(?=\d+\. )", RULES)
    selected_rules = [rule for rule in rules if rule.partition(".")[0] in {"5", "8", "9", "10", "11", "14", "15", "17"}]
    return "\n\n".join([ROLE, render_tool_guidance(), ACTIONS, INSTRUCTIONS, *selected_rules,
                          render_dictionary(dictionary_hint), EXAMPLE])


def build_intent_plan_messages(query: str, history: list[str], selection: list[dict], observations: list[dict] | None,
                               dictionary_hint: dict, analysis, variant: str) -> list[dict]:
    data = {"query": query, "history": history, "selection": selection, "dialog_act": analysis.dialog_act,
            "intents": [x.model_dump(mode="json") for x in analysis.intents]}
    if analysis.refers_to:
        data["refers_to"] = list(analysis.refers_to)
    if observations is not None:
        data["observations"] = observations
    return [{"role": "system", "content": build_intent_plan_system(dictionary_hint, variant)},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False)}]


@lru_cache(maxsize=15)
def intent_plan_version_fields(variant: str, occasion_mode: str = "off") -> dict:
    system = build_intent_plan_system({}, variant)
    if occasion_mode != "off":
        system += "\n\n" + occasion_rule(occasion_mode)
    schema = json_schema(include_intents=variant != "B1", occasions=occasion_mode == "on")
    return {"intent_plan_schema_version": _digest(schema), "intent_plan_prompt_version": _digest(system)}
