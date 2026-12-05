from collections import Counter

import pytest

from ivi_agent.planner.intent_plan import bind_intent_sources, check_intent_plan, plan_catalog_only
from ivi_agent.planner.intents import Intent
from ivi_agent.planner.schema import AgentStep
from ivi_agent.planner.validate import CatalogDictionary, validate_step


@pytest.fixture(scope="module")
def dictionary():
    return CatalogDictionary(genres=Counter({"Комедии": 1, "Ужасы": 1, "Драмы": 1}),
                             tags=Counter({"Дорамы": 1}), countries=Counter({"Франция": 1, "Россия": 1, "Таиланд": 1}),
                             categories=Counter({"Мультфильмы": 1}), ages={6, 12, 16}, year_range=(1880, 2026),
                             rating_range=(0, 10), uids=frozenset({"m:1", "m:2", "m:3"}), titles=frozenset({"брат"}))


def item(id, kind, source, value=None, **options):
    return Intent(id=id, kind=kind, source=source, value=source if value is None else value, **options)


def check(dictionary, query, intents, *calls, action="new_search", refers_to=(), selection_uids=()):
    raw = AgentStep.model_validate({"action": action, "calls": [{"id": f"c{i}", "source": "", **call}
                                                                  for i, call in enumerate(calls, 1)]})
    step = bind_intent_sources(raw, intents)
    validated = validate_step(step, query, dictionary, selection_uids=selection_uids, restore_fields=False)
    return check_intent_plan(validated, intents, dictionary, refers_to=refers_to, selection_uids=selection_uids)


def test_recovers_exact_format_duration_and_year_without_extra_arguments(dictionary):
    query = "кино до 2010 года до 95 минут, желательно до 100 минут, без ужасов"
    intents = [item("i1", "format", "кино"), item("i2", "year", "до 2010 года", 2009),
               item("i3", "duration", "до 95 минут", 95),
               item("i4", "duration", "желательно до 100 минут", 100, strength="prefer"),
               item("i5", "genre", "без ужасов", "Ужасы", polarity="exclude")]
    result = check(dictionary, query, intents, {"tool": "catalog_filter", "intent_ids": [i.id for i in intents],
                   "required": False, "genres_all": ["Ужасы", "Драмы"], "countries_any": ["Россия"],
                   "year_min": 2000, "max_minutes": 100, "age_max": 6})
    hard, soft = result.step.calls
    assert not result.missing and hard.required and not soft.required
    assert hard.kinds == ["movie"] and hard.year_max == 2009 and hard.year_min is None and hard.max_minutes == 95
    assert hard.genres_all == [] and hard.genres_not == ["Ужасы"] and hard.countries_any == [] and hard.age_max is None
    assert soft.max_minutes == 100 and soft.genres_not == []
    assert result.covered[hard.id] == ("i1", "i2", "i3", "i5") and result.covered[soft.id] == ("i4",)


def test_wrong_field_or_value_never_counts_as_coverage(dictionary):
    query = "французские дорамы"
    intents = [item("i1", "country", "французские"), item("i2", "tag", "дорамы")]
    result = check(dictionary, query, intents, {"tool": "catalog_filter", "intent_ids": ["i1", "i2"],
                   "countries_any": ["Россия"], "genres_all": ["Драмы"]})
    assert result.missing == ("i1", "i2") and not result.step.calls


def test_no_intent_never_produces_a_hard_mask(dictionary):
    query = "комедии про космос"
    intents = [item("i1", "genre", "комедии")]
    result = check(dictionary, query, intents, {"tool": "catalog_filter", "source": "про космос", "genres_all": ["Драмы"]},
                   {"tool": "catalog_filter", "intent_ids": ["i1"], "genres_all": ["Комедии"]})
    assert result.step.calls[0].genres_all == ["Комедии"] and not result.missing
    assert any("no_intent" in note for note in result.notes)


def test_story_polarity_cannot_be_overwritten_by_the_plan(dictionary):
    query = "не хочу фильм про братьев"
    intents = [item("i1", "format", "фильм"), item("i2", "plot_topic", "не хочу фильм про братьев", "братьев", polarity="exclude")]
    result = check(dictionary, query, intents,
                   {"tool": "catalog_filter", "intent_ids": ["i1"]},
                   {"tool": "plot_dense", "intent_ids": ["i2"], "query": "братья зомби", "exclude_terms": ["кот"]})
    hard, topic = result.step.calls
    assert hard.kinds == ["movie"] and not result.missing
    assert topic.query == "" and topic.exclude_terms == ["братьев"]


@pytest.mark.parametrize("words,covered", [("гонки тачки", True), ("тачки гонки", True), ("гонки тачки зомби", False)])
def test_lexical_topic_allows_word_order_and_conjunctions_without_new_words(dictionary, words, covered):
    query = "кинцо про тачки и гонки"
    intents = [item("i1", "format", "кинцо", "фильм"), item("i2", "plot_topic", "про тачки и гонки", "тачки и гонки")]
    result = check(dictionary, query, intents, {"tool": "catalog_filter", "intent_ids": ["i1"]},
                   {"tool": "catalog_text", "intent_ids": ["i2"], "query": words})
    assert result.step.calls[0].kinds == ["movie"]
    if covered:
        assert not result.missing and result.step.calls[1].query == "тачки и гонки"
    else:
        assert result.missing == ("i2",) and len(result.step.calls) == 1


def test_title_year_is_applied_by_linked_catalogue_bound(dictionary):
    query = "Брат 1997 года"
    intents = [item("i1", "title", "Брат"), item("i2", "year", "1997 года", 1997)]
    result = check(dictionary, query, intents, {"tool": "title_lookup", "intent_ids": ["i1"], "title": "Брат", "year": 2010},
                   {"tool": "catalog_filter", "intent_ids": ["i2"], "year_min": 1997})
    title, year = result.step.calls
    assert title.year is None and not result.missing
    assert year.year_min == year.year_max == 1997


def test_restores_only_supported_values_from_typed_intents(dictionary):
    query = "камедии францускии для детей"
    intents = [item("i1", "genre", "камедии"), item("i2", "country", "францускии"), item("i3", "age", "для детей", 6)]
    result = check(dictionary, query, intents, {"tool": "catalog_filter", "intent_ids": ["i1", "i2", "i3"],
                   "genres_all": ["Комедии"], "countries_any": ["Франция", "Таиланд"], "age_max": 12})
    (call,) = result.step.calls
    assert call.genres_all == ["Комедии"] and call.countries_any == ["Франция"] and call.age_max == 6


def test_unstated_external_rating_threshold_is_removed(dictionary):
    query = "хвалят критики и зрители"
    intents = [item("i1", "external_rating", query, strength="prefer")]
    result = check(dictionary, query, intents, {"tool": "external_rating", "intent_ids": ["i1"],
                   "which": "critic", "min_percent": 70})
    (call,) = result.step.calls
    assert call.which == "both" and call.min_percent is None and not result.missing


def test_discussion_uses_uids_at_confirmed_positions(dictionary):
    query = "сравни первые два"
    result = check(dictionary, query, [item("i1", "discuss", query)],
                   {"tool": "discuss_selection", "intent_ids": ["i1"], "question": "что про третьего?", "uids": ["m:3"]},
                   action="discuss", refers_to=(1, 2), selection_uids=("m:1", "m:2", "m:3"))
    (call,) = result.step.calls
    assert call.uids == ["m:1", "m:2"] and call.question == query and not result.missing


def test_only_permitted_derived_tones_can_use_open_situation(dictionary):
    query = "экзамены всё"
    result = check(dictionary, query, [item("i1", "situation", query, strength="prefer")],
                   {"tool": "tone_profile", "tone": "cozy", "derived": True},
                   {"tool": "tone_profile", "tone": "dark", "derived": True})
    assert [call.tone for call in result.step.calls] == ["cozy"]
    assert result.step.calls[0].situation == query


def test_direct_catalogue_plan_has_no_unverified_conditions(dictionary):
    filters = [item("i1", "genre", "комедии"), item("i2", "country", "французские"),
               item("i3", "year", "до 2010 года", 2009)]
    plan = plan_catalog_only(filters, dictionary)
    assert plan is not None
    (call,) = plan.calls
    assert call.genres_all == ["Комедии"] and call.countries_any == ["Франция"] and call.year_max == 2009
    assert plan_catalog_only([*filters, item("i4", "plot_topic", "про космос", "космос")], dictionary) is None


@pytest.mark.parametrize("source,value,scope,field,expected,polarity", [
    ("без мрачного финала", "dark", "ending", "arc_ending", "not_heavy", "exclude"),
    ("чтобы кончилось хорошо", "чтобы кончилось хорошо", "ending", "arc_ending", "bright", "include"),
    ("начинается медленно, потом не оторваться", "медленно", "beginning", "arc_opening", "slow_then_gripping", "include"),
    ("сначала всё плохо, а потом наладилось", "сначала всё плохо", "whole", "arc_shape", "man_in_hole", "include"),
])
def test_verified_arc_intent_stays_soft_in_bound_plan(dictionary, monkeypatch, source, value, scope, field, expected, polarity):
    from ivi_agent.planner.intents import IntentFrame, validate_frame

    monkeypatch.setenv("IVI_EMOTION_ARCS", "on")
    raw = item("i1", "tone", source, value, polarity=polarity)
    verified = validate_frame(IntentFrame(dialog_act="new_search", intents=[raw]), source)
    assert len(verified.intents) == 1
    assert (verified.intents[0].scope, verified.intents[0].strength) == (scope, "prefer")
    result = check(dictionary, source, verified.intents, {"tool": "tone_profile", "intent_ids": ["i1"], field: expected})
    call, = result.step.calls
    assert result.covered == {"c1": ("i1",)}
    assert getattr(call, field) == expected and call.tone is None and not call.excluded


def test_bound_plan_separates_ordinary_tone_from_ending(dictionary, monkeypatch):
    monkeypatch.setenv("IVI_EMOTION_ARCS", "on")
    query = "уютное начало, но без мрачного финала"
    intents = [item("i1", "tone", "уютное начало", "уютное", scope="beginning", strength="prefer"),
               item("i2", "tone", "без мрачного финала", "мрачного финала", scope="ending",
                    strength="prefer", polarity="exclude")]
    result = check(dictionary, query, intents, {"tool": "tone_profile", "intent_ids": ["i1", "i2"],
                                               "tone": "cozy", "arc_ending": "not_heavy"})
    ordinary, arc = result.step.calls
    assert ordinary.tone == "cozy" and ordinary.part == "beginning" and ordinary.arc_ending is None
    assert arc.tone is None and arc.arc_ending == "not_heavy" and not arc.excluded
    assert set(result.covered.values()) == {("i1",), ("i2",)}
