from typing import get_args

import pytest

from ivi_agent.planner.intent_prompts import build_intent_messages, intent_version_fields
from ivi_agent.planner.intents import (INTENT_TOOLS, Intent, IntentFrame, IntentKind, IntentRejected, numeric_fields,
                                       parse_frame, validate_frame)


def item(id, kind, source, value=None, **options):
    return Intent(id=id, kind=kind, source=source, value=source if value is None else value, **options)


def test_schema_rejects_unknown_fields_without_echo():
    with pytest.raises(IntentRejected, match="schema") as error:
        parse_frame('{"dialog_act":"new_search","unknown":"private-value"}')
    assert "private-value" not in str(error.value)
    assert set(INTENT_TOOLS) == set(get_args(IntentKind))


def test_grounding_ignores_case_yo_and_punctuation_and_checks_values():
    frame = validate_frame(IntentFrame(dialog_act="new_search", intents=[
        item("i1", "country", "ФРАНЦУЗСКИЕ", "Франция"),
        item("i2", "genre", "легкие комедии", "комедии"),
        item("i3", "country", "сериалы", "Германия"),
        item("i4", "duration", "до 90 минут", 120),
    ]), "французские лёгкие, комедии и сериалы до 90 минут")
    assert [intent.id for intent in frame.intents] == ["i1", "i2"]
    assert [drop.reason for drop in frame.dropped] == ["value_not_grounded", "value_not_grounded"]
    assert frame.uncovered == ("и сериалы до 90 минут",)


def test_colloquial_word_is_valid_grounding_for_film_format():
    frame = validate_frame(IntentFrame(dialog_act="new_search", intents=[
        item("i1", "format", "кинцо", "фильм"),
        item("i2", "plot_topic", "про тачки и гонки", "тачки и гонки"),
    ]), "кинцо про тачки и гонки")
    assert [intent.kind for intent in frame.intents] == ["format", "plot_topic"]


def test_tone_lexicon_recovers_a_mislabeled_tag_without_relabeling_catalogue_tags():
    query = "дорамы, не хочу чернухи, желательно спокойные"
    frame = validate_frame(IntentFrame(dialog_act="new_search", intents=[
        item("i1", "tag", "дорамы"), item("i2", "tag", "не хочу чернухи", "чернуха", polarity="exclude"),
        item("i3", "tag", "спокойные"),
    ]), query)
    assert [(i.kind, i.polarity, i.strength) for i in frame.intents] == [
        ("tag", "include", "must"), ("tone", "exclude", "must"), ("tone", "include", "prefer"),
    ]


def test_scene_quote_and_unsupported_requirement_are_separate():
    query = 'Ищу фильм с репликой «Без насилия»'
    frame = validate_frame(IntentFrame(dialog_act="new_search", intents=[
        item("i1", "format", "фильм"),
        item("i2", "scene_quote", "Без насилия"),
        item("i3", "other_requirement", query, "Без насилия", polarity="exclude"),
    ]), query)
    assert [intent.kind for intent in frame.intents] == ["format", "scene_quote"]
    assert frame.intents[1].subject == "character_quote" and frame.intents[1].polarity == "include"
    assert frame.dropped[0].reason == "quote_span_mismatch"
    assert frame.uncovered == ()


def test_unsupported_violence_stays_visible_without_negating_neighboring_genre():
    query = "Ужасы без насилия"
    frame = validate_frame(IntentFrame(dialog_act="new_search", intents=[
        item("i1", "genre", query, "Ужасы"),
        item("i2", "other_requirement", "без насилия", "насилия", polarity="exclude"),
    ]), query)
    assert frame.intents[0].polarity == "include"
    assert frame.public()[1]["reason"] and "id" not in frame.public()[1]


def test_soft_modifier_and_numeric_bound_keep_separate_meanings():
    query = "Фильм до 95 минут, желательно до 100 минут"
    frame = validate_frame(IntentFrame(dialog_act="new_search", intents=[
        item("i1", "format", "фильм"), item("i2", "duration", "до 95 минут", 95),
        item("i3", "duration", "желательно до 100 минут", 100),
    ]), query)
    assert [(intent.strength, numeric_fields(intent)) for intent in frame.intents[1:]] == [
        ("must", {"max_minutes": 95}), ("prefer", {"max_minutes": 100}),
    ]
    assert frame.uncovered == ()


def test_story_time_is_outside_catalogue_bounds():
    query = "Фильм, где герой успел сбежать до 2020 года"
    frame = validate_frame(IntentFrame(dialog_act="new_search", intents=[
        item("i1", "format", "фильм"), item("i2", "year", "до 2020 года", 2019),
        item("i3", "scene_memory", "где герой успел сбежать до 2020 года"),
    ]), query)
    assert [intent.id for intent in frame.intents] == ["i1", "i3"]
    assert frame.dropped[0].reason == "story_condition"


def test_conflicting_year_bounds_yield_clarification():
    query = "фильм до 1950 года, снятый после 2000"
    frame = validate_frame(IntentFrame(dialog_act="new_search", intents=[
        item("i1", "format", "фильм"), item("i2", "year", "до 1950 года", 1949),
        item("i3", "year", "после 2000", 2001),
    ]), query)
    assert frame.clarify and frame.clarify.reason == "conflict" and frame.dialog_act == "clarify"
    assert "1950" in frame.clarify.question and "2000" in frame.clarify.question


def test_cancel_add_and_keep_merge_with_previous_conditions():
    previous = (item("i1", "country", "французские"), item("i2", "genre", "драмы"))
    frame = validate_frame(IntentFrame(dialog_act="refine", intents=[
        item("i1", "country", "французские", relation="keep", target="i1"),
        item("i2", "genre", "без драм", "драм", relation="cancel", target="i2"),
        item("i3", "genre", "без драм", "драм", relation="add", polarity="exclude"),
    ]), "Без драм", ["Французские драмы"], previous)
    assert [(intent.id, intent.polarity) for intent in frame.intents] == [("i1", "include"), ("i3", "exclude")]
    assert [intent.id for intent in frame.removed] == ["i2"]


def test_unknown_cancel_target_does_not_create_new_condition():
    frame = validate_frame(IntentFrame(dialog_act="refine", intents=[
        item("i1", "genre", "без драм", relation="cancel", target="i99"),
    ]), "без драм")
    assert not frame.intents and frame.dropped[0].reason == "bad_target"


def test_replacing_title_clears_its_year_and_preserves_a_general_bound():
    previous = (item("i1", "title", "Рыцари неба"), item("i2", "year", "2005", 2005),
                item("i3", "duration", "до 100 минут", 100))
    frame = validate_frame(IntentFrame(dialog_act="refine", intents=[
        item("i4", "title", "Игра престолов", relation="replace", target="i1"),
        item("i5", "format", "сериал", relation="add"),
    ]), "сериал Игра престолов", ["Рыцари неба, 2005, до 100 минут"], previous)
    assert {intent.id: intent.value for intent in frame.intents} == {"i1": "Игра престолов", "i3": 100, "i5": "сериал"}
    assert {intent.id for intent in frame.removed} == {"i1", "i2"}


def test_discussion_card_numbers_follow_spoken_ordinals():
    frame = validate_frame(IntentFrame(dialog_act="discuss", refers_to=[3], intents=[
        item("i1", "discuss", "сравни первые два"),
    ]), "сравни первые два", selection_size=3)
    assert frame.refers_to == (1, 2)


def test_system_prompt_is_stable_and_does_not_embed_viewer_data():
    one = build_intent_messages("private-marker", [], [])
    two = build_intent_messages("another-marker", [], [])
    assert one[0] == two[0] and "private-marker" not in one[0]["content"]
    assert "private-marker" in one[1]["content"]
    assert all(len(value) == 64 for value in intent_version_fields().values())


def test_exclusion_verb_and_from_country_keep_model_polarity():
    # Holdout H-S23 и H-D33/2: отрицание стоит в source перед значением.
    frame = validate_frame(IntentFrame(dialog_act="new_search", intents=[
        item("i1", "genre", "Приключения", "Приключения"),
        item("i2", "genre", "исключи военный жанр", "военный", polarity="exclude"),
    ]), "Приключения, исключи военный жанр.")
    assert [(i.id, i.polarity) for i in frame.intents] == [("i1", "include"), ("i2", "exclude")]
    assert not frame.dropped
    frame = validate_frame(IntentFrame(dialog_act="new_search", intents=[
        item("i1", "country", "не из США", "США", polarity="exclude"),
        item("i2", "country", "лучше из Дании", "Дании", strength="prefer"),
    ]), "Детективы, главное не из США, лучше из Дании")
    assert [(i.id, i.polarity, i.strength) for i in frame.intents] == [("i1", "exclude", "must"), ("i2", "include", "prefer")]


def test_negated_imperative_before_value_keeps_exclusion():
    # Holdout H-D13/3: «не добавляй детективы» — исключение, а «не русский детектив» не исключает жанр.
    frame = validate_frame(IntentFrame(dialog_act="new_search", intents=[
        item("i1", "genre", "не добавляй детективы", "детективы", polarity="exclude"),
    ]), "Мистику теперь можно, но не добавляй детективы.")
    assert [(i.id, i.polarity) for i in frame.intents] == [("i1", "exclude")]
    frame = validate_frame(IntentFrame(dialog_act="new_search", intents=[
        item("i1", "genre", "детектив", "детектив"),
    ]), "Не русский детектив")
    assert [(i.id, i.polarity) for i in frame.intents] == [("i1", "include")]
