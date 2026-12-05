import re
from collections import Counter

import pytest

from ivi_agent import data
from ivi_agent.data import (CANONICAL_GENRES, GENRE_ALIASES, TAG_VALUES, load_catalog,
                            normalize_country, parse_json_list, split_labels)


@pytest.fixture(scope="module")
def items():
    return load_catalog()


def test_count(items):
    assert len(items) == 1916 + 3084
    assert sum(i.kind == "movie" for i in items) == 1916
    assert sum(i.kind == "series" for i in items) == 3084


def test_uid_unique_sorted_and_prefix(items):
    uids = [i.uid for i in items]
    assert len(set(uids)) == len(uids)
    assert uids == sorted(uids)
    for i in items:
        assert i.uid == ("m:" if i.kind == "movie" else "c:") + str(i.id)


def test_shared_ids_kept_apart(items):
    by = {i.uid: i for i in items}
    for id_ in (19761, 15111, 19909, 19895):
        assert by[f"m:{id_}"].title != by[f"c:{id_}"].title


def test_genres_canonical_and_single_form(items):
    canon = set(CANONICAL_GENRES)
    for i in items:
        assert set(i.genres) <= canon
        assert len(set(i.genres)) == len(i.genres)
        assert len(set(i.tags)) == len(i.tags)
        assert not (set(i.genres) & set(i.tags))
    c = Counter(g for i in items for g in i.genres)
    for dup in ("Комедия", "Комедийные", "Драма", "Боевик", "Мелодрама", "Детектив"):
        assert dup not in c
    assert c["Комедии"] > 600


def test_aliases_target_canonical():
    assert set(GENRE_ALIASES.values()) <= set(CANONICAL_GENRES)
    assert not (set(GENRE_ALIASES) & set(TAG_VALUES))
    for k in ("Комедия", "Комедии", "Комедийные"):
        assert GENRE_ALIASES[k] == "Комедии"


def test_split_labels_keeps_unknown_as_tag():
    g, t = split_labels(["Комедия", "Комедийные", "Российские", "Российские", "Нечто"])
    assert g == ("Комедии",) and t == ("Российские", "Нечто")


def test_tags_present(items):
    tags = Counter(t for i in items for t in i.tags)
    for t in ("Российские", "Зарубежные", "Дорамы", "Для детей", "Аниме"):
        assert tags[t] > 0


def test_years(items):
    for i in items:
        if i.year_from is not None:
            assert 1900 <= i.year_from <= i.year_to <= 2030
        else:
            assert i.year_to is None
        if i.kind == "movie":
            assert i.year_from == i.year_to
    by = {i.uid: i for i in items}
    assert (by["c:21002"].year_from, by["c:21002"].year_to) == (2024, 2026)
    assert by["c:22769"].year_from is None  # пустой список лет


def test_country(items):
    assert all(i.country != "Unknown" for i in items)
    assert sum(i.country is None for i in items) == 4 + 34
    assert normalize_country("Unknown") is None
    assert normalize_country("") is None and normalize_country(None) is None
    assert normalize_country(" США ") == "США"
    assert normalize_country("Англия") == "Великобритания"


def test_url_and_fields(items):
    for i in items:
        assert re.fullmatch(r"https://www\.ivi\.ru/watch/\d+", i.url)
        assert i.url.endswith(str(i.id))
        assert isinstance(i.synopsis, str)
        assert i.rating is None or 0 < i.rating <= 10
        assert i.age in (None, 0, 6, 12, 16, 18)
        assert isinstance(i.categories, tuple) and i.categories


def test_parse_json_list_robust():
    assert parse_json_list(b'["a","b"]') == ["a", "b"]
    assert parse_json_list("[2024,2026]") == [2024, 2026]
    assert parse_json_list(None) == [] and parse_json_list("") == [] and parse_json_list("[]") == []
    assert parse_json_list("2024") == [2024]
    assert parse_json_list("[a, b]") == ["a", "b"]


def test_deterministic():
    assert load_catalog() == load_catalog()
