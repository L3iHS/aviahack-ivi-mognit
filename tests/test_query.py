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
    ("рейтинг выше 8", _c(rating_min=8.0, rating_min_exclusive=True, sort="rating"), "filter"),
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
     _c(kinds=G("movie"), year_min=2016, rating_min=8.0, rating_min_exclusive=True, sort="rating"), "hybrid"),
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
    # --- v2: область отрицания «не»
    ("не страшные комедии", _c(genres_all=G("Комедии")), "filter"),
    ("не новые фильмы", _c(kinds=G("movie")), "filter"),
    ("не хочу ничего про войну, хочу мелодраму", _c(genres_all=G("Мелодрамы")), "filter"),
    ("не хочу ужасов, хочу комедию", _c(genres_all=G("Комедии"), genres_not=G("Ужасы")), "filter"),
    ("не мелодрамы и не драмы", _c(genres_not=G("Мелодрамы", "Драмы")), "filter"),
    ("не французские комедии", _c(genres_all=G("Комедии"), countries_not=G("Франция")), "filter"),
    # --- v2: сравнения после числа
    ("рейтинг 9 и выше", _c(rating_min=9.0, sort="rating"), "filter"),
    ("2010 года и позже", _c(year_min=2010), "filter"),
    ("сериалы 2015 и новее", _c(kinds=G("series"), year_min=2015), "filter"),
    ("1999 и старше", _c(year_max=1999), "filter"),
    ("высокооценённые фильмы", _c(kinds=G("movie"), rating_min=8.0, sort="rating"), "filter"),
    ("рейтинг ниже 6", _c(rating_max=6.0, rating_max_exclusive=True), "filter"),
    ("комедия с рейтингом до 6", _c(genres_all=G("Комедии"), rating_max=6.0), "filter"),
    ("оценка не выше 5", _c(rating_max=5.0), "filter"),
    ("рейтинг не больше 2,7", _c(rating_max=2.7), "filter"),
    ("с рейтингом Иви не выше 3", _c(rating_max=3.0), "filter"),
    ("рейтинг от 0 до 3", _c(rating_min=0.0, rating_max=3.0, sort="rating"), "filter"),
    ("рейтинг от 7 до 9", _c(rating_min=7.0, rating_max=9.0, sort="rating"), "filter"),
    # --- v2: несколько годов, сеттинг vs год выпуска
    ("2010–2015", _c(year_min=2010, year_max=2015), "filter"),
    ("сериалы не в 2024 году", _c(kinds=G("series"), year_ranges_not={(2024, 2024)}), "filter"),
    ("фильмы не 2010–2015 годов", _c(kinds=G("movie"), year_ranges_not={(2010, 2015)}), "filter"),
    ("кроме 2010–2015 годов и не 2024 года", _c(year_ranges_not={(2010, 2015), (2024, 2024)}), "filter"),
    ("кроме 2023 или 2024 года", _c(year_ranges_not={(2023, 2023), (2024, 2024)}), "filter"),
    ("фильмы не с 2010 по 2015 год", _c(kinds=G("movie"), year_ranges_not={(2010, 2015)}), "filter"),
    ("фильмы 2010 — 2015 годов", _c(kinds=G("movie"), year_min=2010, year_max=2015), "filter"),
    ("80-х и 90-х", _c(year_min=1980, year_max=1999), "filter"),
    ("2010 или 2015 года", _c(year_min=2010, year_max=2015), "filter"),
    ("новые фильмы 2019 года", _c(kinds=G("movie"), year_min=2019, year_max=2019), "filter"),
    ("классика 2000-х", _c(year_min=2000, year_max=2009), "filter"),
    ("фильмы из 90-х", _c(kinds=G("movie"), year_min=1990, year_max=1999), "filter"),
    ("криминальные сериалы про 90-е в России", _c(kinds=G("series"), genres_all=G("Криминал")), "hybrid"),
    # --- v2: возраст
    ("до 6 лет", _c(age_max=6), "filter"),
    ("мультики для малыша 3 года", _c(categories_any=G("Мультфильмы"), age_max=6), "filter"),
    ("мультфильм про динозавров для детей 4 лет", _c(categories_any=G("Мультфильмы"), age_max=6), "hybrid"),
    ("0+", _c(age_max=0), "filter"),
    ("комедии 18+", _c(genres_all=G("Комедии")), "filter"),
    ("комедии для взрослых 18+", _c(genres_all=G("Комедии")), "filter"),
    ("не 18+", _c(age_max=16), "filter"),
    ("фильм без рейтинга 18+", _c(kinds=G("movie"), age_max=16), "filter"),
    # --- v2: отрицание категорий/тегов/форматов
    ("без мультиков", _c(), "filter"),
    ("без сериалов", _c(kinds=G("movie")), "filter"),
    ("без дорам", _c(tags_not=G("Дорамы")), "filter"),
    ("японские фильмы не аниме", _c(kinds=G("movie"), countries_any=G("Япония"), tags_not=G("Аниме")), "filter"),
    # --- v2: жанры и стратегия
    ("док фильм про природу", _c(kinds=G("movie"), genres_all=G("Документальные")), "hybrid"),
    ("документалки про космос", _c(genres_all=G("Документальные")), "hybrid"),
    ("детектив ужасы и комедия одновременно", _c(genres_all=G("Детективы", "Ужасы", "Комедии")), "filter"),
    ("топ 3 лучших комедий", _c(genres_all=G("Комедии"), sort="rating"), "filter"),
    ("ко\u0301медии", _c(genres_all=G("Комедии")), "filter"),
    ("ко\u200bмедии", _c(genres_all=G("Комедии")), "filter"),
    # --- v2: неподдерживаемые атрибуты
    ("короткий фильм до 90 минут", _c(kinds=G("movie")), "filter"),
    ("сериал на 8 серий", _c(kinds=G("series")), "filter"),
    ("самый длинный сериал", _c(kinds=G("series")), "filter"),
    ("фильм длиной 2 часа", _c(kinds=G("movie")), "filter"),
    ("сериал Игра престолов", _c(kinds=G("series")), "semantic"),
    # --- v2: английские запросы
    ("horror movies from the 90s", _c(kinds=G("movie"), genres_all=G("Ужасы"), year_min=1990, year_max=1999), "filter"),
    ("romantic comedy set in Paris", _c(genres_all=G("Комедии", "Мелодрамы")), "hybrid"),
    ("something about time travel", _c(), "semantic"),
    ("french comedies", _c(genres_all=G("Комедии"), countries_any=G("Франция")), "filter"),
    ("action movies without war", _c(kinds=G("movie"), genres_all=G("Боевики")), "filter"),
]


@pytest.mark.parametrize("query,expected,strategy", CASES, ids=[c[0] for c in CASES])
def test_constraints_and_strategy(query, expected, strategy):
    plan = parse_query(query)
    assert dataclasses.asdict(plan.constraints) == expected
    assert plan.strategy == strategy
    assert plan.reasons, "трассировка решений не должна быть пустой"


def test_case_count():
    assert len(CASES) >= 120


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
    assert parse_query("комедии").top_n is None


# ---------------------------------------------------------------- ловушки
def test_conflict_genre_negated():
    p = parse_query("ужасы без ужасов")
    assert any(r.startswith("CONFLICT:") for r in p.reasons)
    assert p.constraints.genres_all == p.constraints.genres_not == {"Ужасы"}   # различимо, не стёрто


def test_conflict_years():
    p = parse_query("до 1990 новинки")
    assert any(r.startswith("CONFLICT:") and "year_min" in r for r in p.reasons)


def test_kids_horror_is_a_catalog_intersection():
    assert not any(r.startswith("CONFLICT:") for r in parse_query("детские ужасы").reasons)


@pytest.mark.parametrize("q,who", [
    ("фильмы с Брэдом Питтом", "Брэдом Питтом"),
    ("фильмы режиссёра Нолана", "Нолана"),
    ("что-нибудь с Томом Крузом про шпионов", "Томом Крузом"),
    ("фильмы Marvel", "Marvel"),
])
def test_unsupported_people(q, who):
    p = parse_query(q)
    assert any(u.startswith("UNSUPPORTED:") and who in u for u in p.unparsed), p.unparsed
    assert any(r.startswith("UNSUPPORTED:") and "имена/студии отсутствуют в каталоге" in r for r in p.reasons)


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


def test_story_adverb_does_not_set_a_production_country():
    plan = parse_query("Женщина тайком поселила супруга под домом")
    assert not plan.constraints.countries_any
    assert "тайком поселила супруга" in plan.semantic_text
    assert parse_query("тайский фильм").constraints.countries_any == {"Таиланд"}


@pytest.mark.parametrize("query,unit", [
    ("тебе можно сегодня баллы", "баллы"),
    ("команда набирает сто баллов в финале", "баллов"),
])
def test_story_points_do_not_request_a_rating(query, unit):
    plan = parse_query(query)
    assert plan.constraints.is_empty()
    assert unit in plan.semantic_text.split()


@pytest.mark.parametrize("query,lower,upper", [
    ("рейтинг 8 баллов и выше", 8, None),
    ("оценка от 4 до 7 баллов", 4, 7),
    ("рейтинг до 6 баллов", None, 6),
])
def test_points_as_a_unit_of_an_explicit_rating(query, lower, upper):
    plan = parse_query(query)
    assert (plan.constraints.rating_min, plan.constraints.rating_max) == (lower, upper)
    assert plan.constraints.sort == ("rating" if lower is not None else None)
    assert not plan.semantic_text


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


# ---------------------------------------------------------------- v2: разбор запроса после ревью
def test_negation_does_not_leak():
    p = parse_query("не страшные комедии")
    assert p.constraints.genres_not == set() and p.constraints.genres_all == {"Комедии"}
    assert p.not_terms == ["страшн"]
    p = parse_query("не хочу ничего про войну, хочу мелодраму")
    assert p.not_terms == ["войн"] and p.constraints.genres_all == {"Мелодрамы"}
    assert p.constraints.genres_not == set()


def test_negation_list_after_bez():
    p = parse_query("комедии без крови, насилия и мата")
    assert p.not_terms == ["кров", "насил", "мат"]
    p = parse_query("подросток 12+, школа, дружба, без драк, современная Россия")
    assert p.not_terms == ["драк"] and "современная" in p.semantic_text


def test_category_negation_marker():
    p = parse_query("без мультиков")
    assert p.not_terms == ["cat:Мультфильмы"]
    assert p.constraints.categories_any == set()
    assert any("cat:Мультфильмы" in r for r in p.reasons)
    p = parse_query("сериалы без мультсериалов")
    assert "cat:Мультфильмы" in p.not_terms and p.constraints.kinds == {"series"}


def test_era_theme_vs_release_year():
    p = parse_query("сериалы про 90-е")
    assert p.constraints.year_min is None and p.constraints.year_max is None
    assert "90-е" in p.semantic_text and "90-е" in p.must_terms
    p = parse_query("фильмы в стиле 80-х")
    assert p.constraints.year_min is None
    assert parse_query("сериалы из 90-х").constraints.year_min == 1990


def test_recent_only_without_explicit_year():
    assert parse_query("новые фильмы").constraints.year_min == NEW
    c = parse_query("новые фильмы 2019 года").constraints
    assert (c.year_min, c.year_max) == (2019, 2019)
    c = parse_query("классика 2000-х").constraints
    assert (c.year_min, c.year_max) == (2000, 2009)


def test_year_union_not_intersection():
    c = parse_query("80-х и 90-х").constraints
    assert (c.year_min, c.year_max) == (1980, 1999)
    c = parse_query("2015 или 2010").constraints
    assert (c.year_min, c.year_max) == (2010, 2015)
    c = parse_query("комедии после 2010 и до 2020").constraints
    assert (c.year_min, c.year_max) == (2011, 2019)


def test_tail_comparison_absorbed():
    for q in ("рейтинг 9 и выше", "2010 года и позже", "рейтинг 6 и ниже"):
        p = parse_query(q)
        assert p.semantic_text == "", q
        assert p.strategy == "filter", q


def test_rating_max_field():
    assert parse_query("рейтинг ниже 6").constraints.rating_max == 6.0
    assert parse_query("рейтинг 6 и ниже").constraints.rating_max == 6.0
    c = parse_query("низкооценённые комедии").constraints
    assert c.rating_max == 6.0 and c.rating_min is None
    assert parse_query("рейтинг не ниже 6").constraints.rating_min == 6.0


@pytest.mark.parametrize("q,age", [
    ("до 6 лет", 6), ("ребёнку 4 года", 6), ("для 8-летнего", 6), ("подростку от 12 лет", 12), ("фильм подростку 14 лет", 12),
    ("для ребёнка 10 лет", 6), ("подростку 16 лет", 16), ("0+", 0), ("6+", 6), ("12+", 12), ("16+", 16),
    ("без 18+", 16), ("не 18+", 16), ("без 16+", 12),
])
def test_age_gradations(q, age):
    assert parse_query(q).constraints.age_max == age


def test_18plus_is_not_a_constraint_or_adult_tag():
    for q in ("комедии 18+", "комедии для взрослых 18+ без мата"):
        c = parse_query(q).constraints
        assert c.age_max is None and "Для взрослых" not in c.tags_all, q


def test_age_numbers_not_in_text():
    p = parse_query("мультики для малыша 3 года")
    assert p.semantic_text == "" and p.unparsed == []
    assert "лет" not in parse_query("мультфильм про динозавров для детей 4 лет").must_terms
    assert parse_query("фильм про лето").must_terms == ["лето"]


@pytest.mark.parametrize("q,label,absent", [
    ("короткий фильм до 90 минут", "длительность", "90"),
    ("фильм длиной 2 часа", "длительность", "часа"),
    ("сериал на 8 серий", "число серий", "серий"),
    ("самый длинный сериал", "число серий", "длинный"),
    ("сериал на 3 сезона", "число серий", "сезона"),
    ("топ по голосам", "число голосов", "голосам"),
])
def test_unsupported_attributes(q, label, absent):
    p = parse_query(q)
    assert any(u.startswith("UNSUPPORTED:") and label in u for u in p.unparsed), p.unparsed
    assert any(r.startswith("UNSUPPORTED:") and "в каталоге нет данных" in r for r in p.reasons)
    assert absent not in p.semantic_text.split() and absent not in p.must_terms
    assert not p.semantic_text


def test_unsupported_only_query_is_general():
    p = parse_query("что-нибудь на 2 часа")
    assert p.strategy == "filter" and p.constraints.is_empty() and p.semantic_text == ""


def test_series_title_is_not_a_name():
    p = parse_query("сериал Игра престолов")
    assert not any(r.startswith("UNSUPPORTED:") for r in p.reasons)
    assert p.unparsed == []


def test_brand_without_capital_is_unsupported():
    p = parse_query("пиксар")
    assert any("пиксар" in u and u.startswith("UNSUPPORTED:") for u in p.unparsed)
    assert p.name_terms == ["пиксар"]


def test_person_name_unsupported_but_not_corrected():
    p = parse_query("фильм с Леонардо Ди Каприо")
    assert any("Ди Каприо" in u for u in p.unparsed)
    assert p.must_terms == []
    assert "каприо" in p.name_terms


def test_no_fuzzy_correction_for_midsentence_capitals():
    assert parse_query("камедии").constraints.genres_all == {"Комедии"}
    assert parse_query("фильм Камедии").constraints.genres_all == set()


def test_top_n_with_lucky_words():
    p = parse_query("топ 3 лучших комедий всех времён")
    assert p.top_n == 3 and p.constraints.genres_all == {"Комедии"} and p.constraints.sort == "rating"


@pytest.mark.parametrize("q,genres", [
    ("что-то уютное под дождь", {"Мелодрамы", "Семейные", "Комедии"}),
    ("страшное, но не слишком", {"Мистические", "Триллеры", "Детективы"}),
    ("хочу фильм который заставит плакать", {"Драмы", "Мелодрамы"}),
    ("хочу что-нибудь смешное на вечер", {"Комедии"}),
    ("что-то захватывающее на адреналине", {"Боевики", "Триллеры"}),
    ("фильм чтобы расслабиться", {"Комедии", "Мелодрамы", "Семейные"}),
    ("интеллектуальный фильм, над чем подумать", {"Драмы", "Детективы", "Фантастика"}),
    ("страшный фильм на ночь", {"Ужасы", "Триллеры"}),
])
def test_mood_soft_genres(q, genres):
    p = parse_query(q)
    assert p.soft_genres == genres
    assert p.constraints.genres_all == set() and p.constraints.genres_any == set()
    assert any(r.startswith("настроение «") and "мягкое предпочтение" in r for r in p.reasons)


def test_mood_soft_not_hard_when_genre_given():
    p = parse_query("смешные комедии")
    assert p.soft_genres == set()           # жанр уже задан жёстко
    assert parse_query("комедии").soft_genres == set()


def test_mild_scary_caps_age():
    assert parse_query("страшное, но не слишком").constraints.age_max == 16
    assert parse_query("страшное").constraints.age_max is None


def test_english_queries():
    p = parse_query("horror movies from the 90s")
    assert p.constraints.genres_all == {"Ужасы"} and (p.constraints.year_min, p.constraints.year_max) == (1990, 1999)
    assert any("Английский запрос" in r for r in p.reasons)
    p = parse_query("something about time travel")
    assert "something" not in p.semantic_text and "about" not in p.semantic_text
    assert "путешеств" in p.must_terms
    p = parse_query("romantic comedy set in Paris")
    assert "set" not in p.semantic_text.split() and "париж" in p.semantic_text
    p = parse_query("movies with Tom Cruise")
    assert any("Tom Cruise" in u for u in p.unparsed)
    assert not set(p.semantic_text.split()) & {"with", "movies", "the", "from"}


def test_double_range_dash_variants():
    for q in ("2010\u20132015", "2010\u20142015", "2010 \u2013 2015", "2010-2015"):
        c = parse_query("фильмы " + q).constraints
        assert (c.year_min, c.year_max) == (2010, 2015), q


def test_reasons_expose_unsupported_marker_for_agent():
    p = parse_query("сериал на 8 серий")
    assert [r for r in p.reasons if r.startswith("UNSUPPORTED:")] == [
        "UNSUPPORTED: число серий/сезонов («на 8 серий») -- в каталоге нет данных о числе серий и сезонов; "
        "условие не применено"]


def test_spelled_child_age_describes_viewer_only_in_audience_context():
    assert parse_query("какой фильм можно показать шестилетнему ребёнку").constraints.age_max == 6
    assert parse_query("комедия для пятилетней дочери").constraints.age_max == 0
    assert parse_query("история про шестилетнего ребёнка").constraints.age_max is None
