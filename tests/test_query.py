"""Тесты разбора запроса (ivi_agent/query.py): ограничения + стратегия роутера."""
from __future__ import annotations

import dataclasses
import os

import pytest

from ivi_agent.data import CANONICAL_GENRES, load_catalog
from ivi_agent.query import (_COUNTRY_GROUPS, _COUNTRY_SPECS, CATALOG_LATEST_YEAR, parse_query)
from ivi_agent.types import Constraints

_EMPTY = dataclasses.asdict(Constraints())


def _c(**kw):
    """Ожидаемые ограничения: всё, что не указано, должно быть пустым."""
    d = dict(_EMPTY)
    for k, v in kw.items():
        d[k] = set(v) if isinstance(d[k], set) else v
    return d


G = lambda *x: set(x)  # noqa: E731
NEW = CATALOG_LATEST_YEAR - 1

# (запрос, ожидаемые constraints, стратегия)
CASES = [
    # --- примеры из ТЗ
    ("Французские комедии", _c(genres_all=G("Комедии"), countries_any=G("Франция")), "filter"),
    ("Фильмы про бои на истребителях", _c(kinds=G("movie")), "semantic"),
    ("комедия про айтишников для вечера с друзьями", _c(genres_all=G("Комедии")), "hybrid"),
    ("романтический вечер французские мелодрамы", _c(genres_all=G("Мелодрамы"), countries_any=G("Франция")), "hybrid"),
    ("сериалы 2023 с высоким рейтингом",
     _c(kinds=G("series"), year_min=2023, year_max=2023, rating_min=8.0, sort="rating"), "filter"),
    ("российские сериалы про врачей", _c(kinds=G("series"), countries_any=G("Россия")), "hybrid"),
    # --- жанры, словоформы
    ("комедии", _c(genres_all=G("Комедии")), "filter"),
    ("комедия", _c(genres_all=G("Комедии")), "filter"),
    ("комедийный фильм", _c(kinds=G("movie"), genres_all=G("Комедии")), "filter"),
    ("драмы", _c(genres_all=G("Драмы")), "filter"),
    ("боевик", _c(genres_all=G("Боевики")), "filter"),
    ("мелодрама", _c(genres_all=G("Мелодрамы")), "filter"),
    ("детективы", _c(genres_all=G("Детективы")), "filter"),
    ("хорроры", _c(genres_all=G("Ужасы")), "filter"),
    ("ужастики", _c(genres_all=G("Ужасы")), "filter"),
    ("научная фантастика", _c(genres_all=G("Фантастика")), "filter"),
    ("фэнтези", _c(genres_all=G("Фэнтези")), "filter"),
    ("исторические фильмы", _c(kinds=G("movie"), genres_all=G("Исторические")), "filter"),
    ("документальное кино", _c(genres_all=G("Документальные")), "filter"),
    ("про животных", _c(genres_all=G("Про животных")), "filter"),
    ("мистический триллер", _c(genres_all=G("Мистические", "Триллеры")), "filter"),
    ("романтическая комедия", _c(genres_all=G("Комедии", "Мелодрамы")), "filter"),
    ("семейное кино", _c(genres_all=G("Семейные")), "filter"),
    ("смешное кино", _c(), "semantic"),                       # настроение -- не жанр
    ("страшный фильм на ночь", _c(kinds=G("movie")), "semantic"),
    # --- опечатки и разговорные формы
    ("камедии", _c(genres_all=G("Комедии")), "filter"),
    ("боивики", _c(genres_all=G("Боевики")), "filter"),
    ("франсузкие камедии", _c(genres_all=G("Комедии"), countries_any=G("Франция")), "filter"),
    ("мелодрамма", _c(genres_all=G("Мелодрамы")), "filter"),
    # --- страны
    ("корейские дорамы", _c(tags_all=G("Дорамы"), countries_any=G("Южная Корея")), "filter"),
    ("турецкие сериалы", _c(kinds=G("series"), countries_any=G("Турция")), "filter"),
    ("советские фильмы", _c(kinds=G("movie"), countries_any=G("СССР")), "filter"),
    ("наши сериалы", _c(kinds=G("series"), countries_any=G("Россия")), "filter"),
    ("американские боевики", _c(genres_all=G("Боевики"), countries_any=G("США")), "filter"),
    ("комедии из Франции", _c(genres_all=G("Комедии"), countries_any=G("Франция")), "filter"),
    ("британские детективы", _c(genres_all=G("Детективы"), countries_any=G("Великобритания")), "filter"),
    # --- форматы
    ("сериалы", _c(kinds=G("series")), "filter"),
    ("аниме", _c(tags_all=G("Аниме")), "filter"),
    ("мультфильмы для детей", _c(categories_any=G("Мультфильмы"), age_max=6), "filter"),
    ("российские мультфильмы", _c(countries_any=G("Россия"), categories_any=G("Мультфильмы")), "filter"),
    ("ток-шоу", _c(genres_all=G("Ток-шоу")), "filter"),
    ("аниме про школу", _c(tags_all=G("Аниме")), "hybrid"),
    # --- годы
    ("фильмы 2020 года", _c(kinds=G("movie"), year_min=2020, year_max=2020), "filter"),
    ("в 2015 году", _c(year_min=2015, year_max=2015), "filter"),
    ("до 2000", _c(year_max=1999), "filter"),
    ("после 2010", _c(year_min=2011), "filter"),
    ("с 2010 по 2020", _c(year_min=2010, year_max=2020), "filter"),
    ("от 2005 до 2010", _c(year_min=2005, year_max=2010), "filter"),
    ("комедии 90-х", _c(genres_all=G("Комедии"), year_min=1990, year_max=1999), "filter"),
    ("боевики девяностых", _c(genres_all=G("Боевики"), year_min=1990, year_max=1999), "filter"),
    ("фильмы 2010-х", _c(kinds=G("movie"), year_min=2010, year_max=2019), "filter"),
    ("не старше 2000 года", _c(year_min=2000), "filter"),
    ("новинки", _c(year_min=NEW, sort="year_desc"), "filter"),
    ("свежие российские сериалы", _c(kinds=G("series"), countries_any=G("Россия"), year_min=NEW, sort="year_desc"), "filter"),
    ("старые фильмы", _c(kinds=G("movie"), year_max=1995), "filter"),
    ("классика", _c(year_max=1995), "filter"),
    # --- возраст
    ("для детей", _c(age_max=6), "filter"),
    ("без 18+", _c(age_max=16), "filter"),
    ("16+", _c(age_max=16), "filter"),
    ("12+ комедии", _c(genres_all=G("Комедии"), age_max=12), "filter"),
    # --- рейтинг / сортировка / количество
    ("рейтинг выше 8", _c(rating_min=8.0, sort="rating"), "filter"),
    ("рейтинг не ниже 7.5", _c(rating_min=7.5, sort="rating"), "filter"),
    ("лучшие комедии", _c(genres_all=G("Комедии"), sort="rating"), "filter"),
    ("топ 5 детективов", _c(genres_all=G("Детективы"), sort="rating"), "filter"),
    ("с высоким рейтингом", _c(rating_min=8.0, sort="rating"), "filter"),
    ("лучшие фильмы про космос", _c(kinds=G("movie"), sort="rating"), "hybrid"),
    # --- отрицания
    ("без ужасов", _c(genres_not=G("Ужасы")), "filter"),
    ("комедии кроме французских", _c(genres_all=G("Комедии"), countries_not=G("Франция")), "filter"),
    ("не хочу ужасов", _c(genres_not=G("Ужасы")), "filter"),
    ("боевики без комедии", _c(genres_all=G("Боевики"), genres_not=G("Комедии")), "filter"),
    ("без аниме", _c(tags_not=G("Аниме")), "filter"),
    ("не сериалы", _c(kinds=G("movie")), "filter"),
    ("комедии без войны", _c(genres_all=G("Комедии")), "filter"),
    ("не про войну", _c(), "filter"),
    ("комедия, но не французская", _c(genres_all=G("Комедии"), countries_not=G("Франция")), "filter"),
    # --- или
    ("комедии или драмы", _c(genres_any=G("Комедии", "Драмы")), "filter"),
    ("боевик или триллер про маньяка", _c(genres_any=G("Боевики", "Триллеры")), "hybrid"),
    ("комедия/мелодрама", _c(genres_any=G("Комедии", "Мелодрамы")), "filter"),
    # --- смесь
    ("корейские дорамы про любовь", _c(tags_all=G("Дорамы"), countries_any=G("Южная Корея")), "hybrid"),
    ("фильмы про космос после 2015 года с рейтингом выше 8",
     _c(kinds=G("movie"), year_min=2016, rating_min=8.0, sort="rating"), "hybrid"),
    ("документальные про природу", _c(genres_all=G("Документальные")), "hybrid"),
    ("научная фантастика про роботов", _c(genres_all=G("Фантастика")), "hybrid"),
    # --- чистая семантика
    ("хочу что-нибудь смешное и лёгкое", _c(), "semantic"),
    ("фильм о путешествии во времени", _c(kinds=G("movie")), "semantic"),
    ("про любовь в Париже", _c(), "semantic"),
    ("Новый год", _c(), "semantic"),
    # --- ловушки
    ("ужасы без ужасов", _c(genres_all=G("Ужасы"), genres_not=G("Ужасы")), "filter"),
    ("до 1990 новинки", _c(year_min=NEW, year_max=1989, sort="year_desc"), "filter"),
    ("детские ужасы", _c(genres_all=G("Ужасы"), age_max=6), "filter"),
    ("фильмы с Брэдом Питтом", _c(kinds=G("movie")), "semantic"),
    ("фильмы режиссёра Нолана", _c(kinds=G("movie")), "semantic"),
    ("что-нибудь с Томом Крузом про шпионов", _c(), "semantic"),
]


@pytest.mark.parametrize("query,expected,strategy", CASES, ids=[c[0] for c in CASES])
def test_constraints_and_strategy(query, expected, strategy):
    plan = parse_query(query)
    assert dataclasses.asdict(plan.constraints) == expected
    assert plan.strategy == strategy
    assert plan.reasons, "трассировка решений не должна быть пустой"


def test_case_count():
    assert len(CASES) >= 60


# ---------------------------------------------------------------- тексты и термы
def test_semantic_text_and_must_terms():
    p = parse_query("комедия про айтишников для вечера с друзьями")
    assert p.semantic_text == "айтишников друзьями"
    assert "айтишник" in p.must_terms

    p = parse_query("Фильмы про бои на истребителях")
    assert "истребител" in p.must_terms

    p = parse_query("романтический вечер французские мелодрамы")
    assert p.semantic_text == "романтический"      # настроение остаётся смысловому поиску
    assert p.must_terms == []                        # настроения не обязательны


def test_filter_query_has_no_semantic_text():
    p = parse_query("Французские комедии")
    assert p.semantic_text == ""
    assert p.strategy == "filter"
    assert any("смысловой поиск не нужен" in r for r in p.reasons)


def test_not_terms():
    p = parse_query("комедии без войны")
    assert p.not_terms == ["войн"]
    assert p.strategy == "filter"
    p = parse_query("ужастики без крови и насилия")
    assert p.not_terms == ["кров", "насил"]


def test_negated_mood_not_in_semantic_text():
    p = parse_query("не грустное кино про любовь")
    assert p.not_terms == ["грустн"]
    assert p.semantic_text == "любовь"
    assert p.strategy == "semantic"


def test_top_n():
    assert parse_query("топ 5 детективов").top_n == 5
    assert parse_query("топ-3 фильма").top_n == 3
    assert parse_query("10 лучших комедий").top_n == 10
    assert not hasattr(parse_query("комедии"), "top_n")


# ---------------------------------------------------------------- ловушки
def test_conflict_genre_negated():
    p = parse_query("ужасы без ужасов")
    assert any(r.startswith("CONFLICT:") for r in p.reasons)
    assert p.constraints.genres_all == p.constraints.genres_not == {"Ужасы"}   # различимо, не стёрто


def test_conflict_years():
    p = parse_query("до 1990 новинки")
    assert any(r.startswith("CONFLICT:") and "year_min" in r for r in p.reasons)


def test_conflict_kids_horror():
    assert any(r.startswith("CONFLICT:") for r in parse_query("детские ужасы").reasons)


@pytest.mark.parametrize("q,who", [
    ("фильмы с Брэдом Питтом", "Брэдом Питтом"),
    ("фильмы режиссёра Нолана", "Нолана"),
    ("что-нибудь с Томом Крузом про шпионов", "Томом Крузом"),
    ("фильмы Marvel", "Marvel"),
])
def test_unsupported_people(q, who):
    p = parse_query(q)
    assert who in p.unparsed
    assert any(r.startswith("UNSUPPORTED:") for r in p.reasons)


def test_no_false_unsupported():
    for q in ("Французские комедии", "фильмы про Париж", "комедии на Новый год", "Мелодрамы из Франции"):
        assert not any(r.startswith("UNSUPPORTED:") for r in parse_query(q).reasons), q


def test_not_flagged_degree():
    p = parse_query("не слишком страшный фильм")
    assert p.constraints.genres_not == set() and p.not_terms == []


def test_empty_and_noise():
    p = parse_query("")
    assert p.strategy == "semantic" and p.constraints.is_empty()
    p = parse_query("что посмотреть")
    assert p.strategy == "semantic" and p.unparsed


def test_deterministic():
    q = "новые российские комедии без Франции с рейтингом выше 7"
    a, b = parse_query(q), parse_query(q)
    assert dataclasses.asdict(a) == dataclasses.asdict(b)


def test_fuzzy_does_not_break_short_or_real_words():
    assert parse_query("комета").constraints.genres_all == set()
    assert parse_query("мистер").constraints.genres_all == set()
    assert parse_query("драка").constraints.genres_all == set()
    assert parse_query("коммерция").constraints.genres_all == set()


# ---------------------------------------------------------------- согласованность со справочниками
def test_canonical_genres_only():
    for q in ("комедии", "ужасы", "боевики", "документальные", "сказки", "про животных", "реалити",
              "фильм-нуар", "тру-крайм", "вестерн", "спорт", "мюзикл"):
        for g in parse_query(q).constraints.genres_all:
            assert g in CANONICAL_GENRES, (q, g)


@pytest.mark.skipif(not os.path.exists("data/ivi.db"), reason="нет data/ivi.db")
def test_countries_exist_in_catalog():
    present = {i.country for i in load_catalog() if i.country}
    for name in _COUNTRY_SPECS:
        assert name in present, name
    for _, (_, members) in _COUNTRY_GROUPS.items():
        for name in members:
            assert name in present, name
