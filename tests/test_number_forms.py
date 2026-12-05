"""Формы слов и чисел, которые проверка плана B3 восстанавливает из дословного фрагмента (T-0045)."""
import pytest

from ivi_agent.planner.intents import Intent, IntentFrame, format_values, numeric_fields, validate_frame
from ivi_agent.query import parse_query
from ivi_agent.session_search import parse_duration
from ivi_agent.text import normalize_numbers


@pytest.mark.parametrize("text, expected", [
    ("максимум восемьдесят восемь минут", "максимум 88 минут"),
    ("не дольше двух часов", "не дольше 2 часов"),
    ("до ста двадцати минут", "до 120 минут"),
    ("тридцать семь серий", "37 серий"),
    ("рейтинг выше семи", "рейтинг выше 7"),
    ("Топ три сериалов", "Топ 3 сериалов"),
    ("после 2020-го", "после 2020"),
    ("с 2016-го по 2019-й", "с 2016 по 2019"),
    ("в 1989-м", "в 1989"),
    # Сюжетные числа и десятилетия не меняются.
    ("восемь друзей", "восемь друзей"),
    ("двадцать лет спустя", "двадцать лет спустя"),
    ("фильмы 2010-е и 90-х", "фильмы 2010-е и 90-х"),
    ("одиннадцать двенадцать", "одиннадцать двенадцать"),
])
def test_normalize_numbers(text, expected):
    assert normalize_numbers(text) == expected


@pytest.mark.parametrize("text, year_min, year_max", [
    ("после 2020-го", 2021, None),
    ("выпущенные после 2020-го года", 2021, None),
    ("раньше 1979-го", None, 1978),
    ("позже 2021-го", 2022, None),
    ("с 2016-го по 2019-й включительно", 2016, 2019),
    ("1988-го или 1989-го", 1988, 1989),
    ("в 1989-м", 1989, 1989),
    ("фильмы 2010-х", 2010, 2019),
])
def test_ordinal_years(text, year_min, year_max):
    constraints = parse_query(text).constraints
    assert (constraints.year_min, constraints.year_max) == (year_min, year_max)


@pytest.mark.parametrize("text, minutes", [
    ("максимум восемьдесят восемь минут", 88),
    ("не дольше двух часов", 120),
    ("до девяноста пяти минут", 95),
])
def test_spelled_duration(text, minutes):
    assert parse_duration(text)[1].maximum == minutes


def test_plot_numbers_keep_original_text():
    rest, hard, soft = parse_duration("про восемь друзей и двадцать лет спустя")
    assert rest == "про восемь друзей и двадцать лет спустя" and hard is None and soft is None


@pytest.mark.parametrize("text, genres", [
    ("приключенческий", {"Приключения"}),
    ("приключенческую комедию", {"Приключения", "Комедии"}),
    ("приключенческих мультфильмов", {"Приключения"}),
    ("фантастический боевик", {"Фантастика", "Боевики"}),
    ("мистический триллер", {"Мистические", "Триллеры"}),
])
def test_genre_adjectives(text, genres):
    constraints = parse_query(text).constraints
    assert constraints.genres_all | constraints.genres_any == genres


@pytest.mark.parametrize("text, years, genres", [
    ("Исключи 2022 год", {(2022, 2022)}, set()),
    ("уберите 2020 год", {(2020, 2020)}, set()),
    ("исключи военный жанр", set(), {"Военные"}),
    ("уберите драмы", set(), {"Драмы"}),
])
def test_imperative_exclusions(text, years, genres):
    constraints = parse_query(text).constraints
    assert constraints.year_ranges_not == years and constraints.genres_not == genres


def test_exclusively_is_not_an_exclusion():
    constraints = parse_query("исключительно комедии").constraints
    assert constraints.genres_all == {"Комедии"} and not constraints.genres_not


@pytest.mark.parametrize("text, sort, top_n", [
    ("три самых новых", "year_desc", 3),
    ("самый новый фильм", "year_desc", None),
    ("новейшие сериалы", "year_desc", None),
    ("5 самых старых фильмов", "year_asc", 5),
    ("самых ранних", "year_asc", None),
])
def test_superlative_year_order(text, sort, top_n):
    plan = parse_query(text)
    assert (plan.constraints.sort, plan.top_n) == (sort, top_n)
    assert plan.constraints.year_min is None          # порядок, а не окно новинок


def test_superlative_does_not_catch_new_year_words():
    assert parse_query("самые новогодние").constraints.sort is None


def test_feature_length_is_movie_format():
    assert format_values("полнометражную") == ({"movie"}, set())
    assert format_values("полнометражный мультфильм") == (set(), {"Мультфильмы"})


@pytest.mark.parametrize("kind, source, value, expected", [
    ("duration", "максимум восемьдесят восемь минут", 88, {"max_minutes": 88}),
    ("duration", "не короче ста пяти минут", 105, {"min_minutes": 105}),
    ("year", "с 2016-го по 2019-й включительно", 2016, {"year_min": 2016, "year_max": 2019}),
    ("year", "1988-го или 1989-го", 1988, {"year_min": 1988, "year_max": 1989}),
    ("year", "после 2020-го", 2020, {"year_min": 2021}),
    ("sort", "самых новых", "новых", {"sort": "year_desc"}),
])
def test_numeric_fields_from_spelled_sources(kind, source, value, expected):
    assert numeric_fields(Intent(id="i1", kind=kind, source=source, value=value)) == expected


def test_holdout_sources_survive_frame_validation():
    # H-S03, H-S13 и H-D34/2: верные намерения модели больше не отбрасываются проверкой.
    frame = validate_frame(IntentFrame(dialog_act="new_search", intents=[
        Intent(id="i1", kind="format", source="полнометражную", value="фильм"),
        Intent(id="i2", kind="duration", source="максимум восемьдесят восемь минут", value=88),
        Intent(id="i3", kind="year", source="Исключи 2022 год", value=2022, polarity="exclude"),
    ]), "Полнометражную, максимум восемьдесят восемь минут. Исключи 2022 год")
    assert not frame.dropped
    assert [(i.kind, i.polarity) for i in frame.intents] == [("format", "include"), ("duration", "include"),
                                                            ("year", "exclude")]
