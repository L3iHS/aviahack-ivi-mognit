import pytest

from ivi_agent.query import parse_query
from ivi_agent.viewer_intent import detect_viewer_intent


@pytest.mark.parametrize("query", [
    "Сдал последний экзамен, наконец добрался домой",
    "Экзамены всё!!!",
    "Что посмотреть, пока складываю бельё?",
    "Посмотреть что-нибудь с детьми",
    "Устал после смены",
    "Мне весело",
    "Мне не спокойно",
])
def test_situation_is_open_without_explicit_wish(query):
    intent = detect_viewer_intent(query)

    assert intent.open_situation
    assert not intent.needs_clarification
    assert intent.remaining_query == ""
    assert intent.preferences == ()
    assert all(query[span.start:span.end] == span.text for span in intent.spans)


@pytest.mark.parametrize("query,tone", [
    ("Устал после смены, но хочется адреналина", "tense"),
    ("Устал после смены, хочу выдохнуть", "cozy"),
    ("Пока складываю бельё, хочу посмеяться", "funny"),
    ("Пока складываю бельё, хочу, чтобы было весело", "funny"),
    ("Мне не грустно, хочу чего-нибудь смешного", "funny"),
    ("Ну да, после смены только тяжёлой драмы и не хватало. Хочу смешное", "funny"),
])
def test_wish_takes_priority_over_situation_and_irony(query, tone):
    intent = detect_viewer_intent(query)

    assert intent.situation
    assert not intent.open_situation
    assert intent.remaining_query == ""
    assert [(pref.tone, pref.excluded) for pref in intent.preferences] == [(tone, False)]


def test_desired_feeling_is_separate_from_present_state():
    intent = detect_viewer_intent("Мне грустно, хочу, чтобы мне не было грустно")

    assert intent.situation == "Мне грустно"
    assert intent.remaining_query == ""
    assert intent.preferences == ()
    assert intent.needs_clarification
    assert not intent.open_situation
    assert [(span.role, span.text) for span in intent.spans] == [
        ("situation", "Мне грустно"), ("viewing_goal", "хочу, чтобы мне не было грустно"),
    ]


@pytest.mark.parametrize("query", [
    "Фильм про спокойного врача",
    "Фильм о тяжёлой промышленности",
    "Сериал об уютном доме",
    "Спокойный главный герой",
    "Герой, который спокойно пережил развод",
    "Найди реплику «Ничего о любви»",
    "найди сцену, где герой говорит «Мне грустно»",
    "Нужен фильм про персонажа, который жил спокойно и сдал экзамен",
])
def test_plot_properties_and_dialogue_survive(query):
    intent = detect_viewer_intent(query)

    assert intent.situation is None
    assert not intent.preferences
    assert intent.remaining_query == query
    assert any(span.role == "plot_property" for span in intent.spans)


def test_film_tone_and_character_subject_can_coexist():
    intent = detect_viewer_intent("Хочу спокойный фильм про смешного врача")

    assert intent.remaining_query == "фильм про смешного врача"
    assert intent.tone == "cozy"
    assert [(span.role, span.text) for span in intent.spans] == [
        ("effect", "спокойный"), ("plot_property", "про смешного врача"),
    ]


@pytest.mark.parametrize("query,first,last", [
    ("Уютное начало и напряжённый финал", "cozy", "tense"),
    ("Напряжённое начало, уютный финал", "tense", "cozy"),
    ("Сначала уютно, потом напряжённо", "cozy", "tense"),
    ("Начинается напряжённо и заканчивается уютно", "tense", "cozy"),
])
def test_tone_order_is_explicit(query, first, last):
    intent = detect_viewer_intent(query)

    assert intent.remaining_query == ""
    assert [(pref.tone, pref.part, pref.excluded) for pref in intent.preferences] == [
        (first, "beginning", False), (last, "ending", False),
    ]


@pytest.mark.parametrize("query,parts", [
    ("Хочу фильм с уютным началом и напряжённым финалом", ["beginning", "ending"]),
    ("Фильм с уютной серединой и напряжённым концом", ["middle", "ending"]),
    ("Фильм с уютной первой частью и напряжённой последней третью", ["beginning", "ending"]),
])
def test_inflected_parts_leave_only_the_catalogue_constraint(query, parts):
    intent = detect_viewer_intent(query)

    assert [(pref.tone, pref.part) for pref in intent.preferences] == list(zip(["cozy", "tense"], parts))
    assert intent.remaining_query.lower() == "фильм"
    assert parse_query(intent.remaining_query).semantic_text == ""


def test_two_tones_can_describe_the_same_part():
    intent = detect_viewer_intent("Уютное и смешное начало, напряжённый и мрачный финал")

    assert intent.remaining_query == ""
    assert [(pref.tone, pref.part) for pref in intent.preferences] == [
        ("cozy", "beginning"), ("funny", "beginning"), ("tense", "ending"), ("dark", "ending"),
    ]


@pytest.mark.parametrize("query,part", [
    ("Без тяжёлой концовки", "ending"),
    ("Начало не должно быть тяжёлым", "beginning"),
    ("В середине не слишком тяжело", "middle"),
    ("Тяжёлую концовку не люблю", "ending"),
])
def test_negation_scopes_to_the_part(query, part):
    intent = detect_viewer_intent(query)

    assert intent.remaining_query == ""
    assert [(pref.tone, pref.part, pref.excluded) for pref in intent.preferences] == [("heavy", part, True)]
    assert intent.spans[0].role == "tone_exclusion"


def test_negative_list_ends_at_contrast():
    intent = detect_viewer_intent("Без мрачного и напряжённого, но смешное")

    assert intent.remaining_query == ""
    assert [(pref.tone, pref.excluded) for pref in intent.preferences] == [
        ("dark", True), ("tense", True), ("funny", False),
    ]


def test_negative_pronoun_governs_tones_until_the_next_clause():
    intent = detect_viewer_intent("Ничего тяжёлого или напряжённого, хочу смешное про мрачного врача")
    assert [(pref.tone, pref.excluded) for pref in intent.preferences] == [
        ("heavy", True), ("tense", True), ("funny", False),
    ]
    assert "мрачного врача" in intent.remaining_query
    assert not detect_viewer_intent("Найди реплику «Ничего мрачного»").preferences
    assert not detect_viewer_intent("Сюжет про врача, который испугался, но ничего мрачного не увидел").preferences
    assert detect_viewer_intent("Ничего мрачного").preferences[0].excluded


def test_viewer_emotion_and_requested_film_effect_have_distinct_roles():
    intent = detect_viewer_intent("Мне сейчас жутко, хочу, чтобы мне было смешно")
    assert intent.situation == "Мне сейчас жутко"
    assert [(pref.tone, pref.excluded) for pref in intent.preferences] == [("funny", False)]
    assert intent.remaining_query == ""
    assert detect_viewer_intent("Я сегодня очень напряжён").open_situation
    assert detect_viewer_intent("Мне мрачный фильм").tone == "dark"


@pytest.mark.parametrize("query", [
    "Не хочу смотреть мрачный фильм, хочу смешное",
    "Не хочется включать ничего мрачного, хочу смешной фильм",
    "Нужен не мрачный и смешной фильм",
])
def test_negation_covers_the_rejected_tone_and_preserves_a_positive_preference(query):
    intent = detect_viewer_intent(query)

    assert parse_query(intent.remaining_query).semantic_text == ""
    assert [(pref.tone, pref.excluded) for pref in intent.preferences] == [
        ("dark", True), ("funny", False),
    ]


def test_negated_request_can_govern_multiple_coordinated_tones():
    intent = detect_viewer_intent("Не хочу смотреть мрачное или напряжённое, нужно весёлое")

    assert [(pref.tone, pref.excluded) for pref in intent.preferences] == [
        ("dark", True), ("tense", True), ("funny", False),
    ]


def test_implicit_viewing_construction_preserves_negation():
    intent = detect_viewer_intent("Хочу, чтобы не было мрачно")

    assert intent.remaining_query == ""
    assert [(pref.tone, pref.excluded) for pref in intent.preferences] == [("dark", True)]


def test_repeated_negation_preserves_both_tones():
    intent = detect_viewer_intent("Не должно быть ни мрачно, ни тяжело")

    assert intent.remaining_query == ""
    assert [(pref.tone, pref.excluded) for pref in intent.preferences] == [("dark", True), ("heavy", True)]


@pytest.mark.parametrize("query,excluded_term,tone,part", [
    ("Без мрачной середины и войны", "войн", "dark", "middle"),
    ("Без драк и напряжённой концовки", "драк", "tense", "ending"),
    ("Без романтической линии и тяжёлого финала", "романтическ", "heavy", "ending"),
])
def test_plot_exclusion_can_share_negation_with_tone(query, excluded_term, tone, part):
    intent = detect_viewer_intent(query)
    plan = parse_query(intent.remaining_query)

    assert excluded_term in plan.not_terms
    assert plan.semantic_text == ""
    assert [(pref.tone, pref.part, pref.excluded) for pref in intent.preferences] == [(tone, part, True)]


@pytest.mark.parametrize("exclusion", ["ничего о любви", "ни слова о любви", "без любви", "не про любовь"])
def test_plot_exclusion_survives_without_viewer_story(exclusion):
    intent = detect_viewer_intent(f"После расставания хочу отвлечься, {exclusion}")
    plan = parse_query(intent.remaining_query)

    assert intent.open_situation
    assert plan.not_terms == ["любв"]
    assert plan.semantic_text == ""
    assert [(span.role, span.text) for span in intent.spans] == [
        ("situation", "После расставания"), ("viewing_goal", "хочу отвлечься"), ("plot_exclusion", exclusion),
    ]


def test_explicit_tone_leaves_catalogue_constraints():
    intent = detect_viewer_intent("Пришёл с работы, хочу напряжённый французский боевик, не выше 16+")

    assert intent.tone == "tense"
    assert intent.remaining_query == "французский боевик, не выше 16+"


def test_generic_question_without_a_situation_can_be_clarified():
    intent = detect_viewer_intent("Что посмотреть?")

    assert intent.needs_clarification
    assert intent.remaining_query == ""
    assert not intent.open_situation
