"""Загрузка и нормализация каталога Иви (data/ivi.db) в список Item.

Правила описаны в docs/DATA.md. Модуль детерминирован: результат отсортирован по uid.
"""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Optional

from .types import Item

DEFAULT_DB = str(Path(__file__).resolve().parent.parent / "data" / "ivi.db")
URL_TEMPLATE = "https://www.ivi.ru/watch/{id}"


def scrape_header(path: Path, fields: set[str]) -> dict[str, str]:
    """Read selected fields from the Markdown header written by the Иви importer."""
    header = {}
    with path.open(encoding="utf-8") as source:
        if next(source, "").strip() != "---":
            raise ValueError(f"Missing metadata header: {path}")
        for line in source:
            if line.strip() == "---":
                return header
            key, _, value = line.partition(": ")
            if key in fields:
                header[key] = value.strip()
    raise ValueError(f"Incomplete metadata header: {path}")

# ---------------------------------------------------------------- жанры
CANONICAL_GENRES: tuple[str, ...] = (
    "Комедии", "Драмы", "Боевики", "Мелодрамы", "Детективы", "Триллеры", "Ужасы",
    "Фантастика", "Фэнтези", "Приключения", "Криминал", "Исторические", "Военные",
    "Семейные", "Биография", "Мюзикл", "Музыкальные", "Документальные", "Спорт",
    "Мистические", "Катастрофы", "Вестерн", "Фильм-нуар", "Артхаус", "Тру-крайм",
    "Медицинские", "Сказки", "Про животных", "Путешествия", "Духовные",
    "Развивающие", "Познавательные", "Развлекательные", "Реальное ТВ", "Ток-шоу",
    "Лайфстайл",
)

# сырое значение (как в БД) -> каноническое. Включает и тождественные записи.
GENRE_ALIASES: dict[str, str] = {g: g for g in CANONICAL_GENRES}
GENRE_ALIASES.update({
    "Комедия": "Комедии", "Комедийные": "Комедии", "Юмористические": "Комедии",
    "Драма": "Драмы",
    "Боевик": "Боевики",
    "Мелодрама": "Мелодрамы", "Романтика": "Мелодрамы",
    "Детектив": "Детективы",
    "Военный": "Военные",
    "История": "Исторические",
    "Музыка": "Музыкальные",
    "Духовное": "Духовные",
    "Развлекательное": "Развлекательные",
    "Научпоп": "Познавательные", "Хочу всё знать": "Познавательные",
    "Живая природа": "Познавательные", "О знаменитостях": "Познавательные",
    "Вокруг света": "Путешествия",
    "Кулинария": "Лайфстайл", "Дом и сад": "Лайфстайл", "Красота и здоровье": "Лайфстайл",
    "Воспитание детей": "Лайфстайл", "Увлечения": "Лайфстайл",
    "Психология и гороскопы": "Лайфстайл",
    "Для всей семьи": "Семейные",
})

# ---------------------------------------------------------------- метки (не жанры)
TAG_VALUES: tuple[str, ...] = (
    # происхождение / регион
    "Российские", "Зарубежные", "Советские", "Турецкие", "Дорамы", "Латино",
    # аудитория
    "Для детей", "Для взрослых",
    # анимация / аниме
    "Аниме", "Российские мультфильмы", "Западные мультфильмы",
    # формат / тип контента
    "Фильмы", "Сериалы", "Полнометражные", "Короткометражки", "Мини-драмы",
    "Вертикальные", "Шортс", "Блогерское", "ИИ-контент", "Фильмы-спектакли",
    "Детские песни",
    # источник / подборка
    "Экранизации", "По комиксам", "Мировая классика",
)

TAG_ALIASES: dict[str, str] = {t: t for t in TAG_VALUES}
TAG_ALIASES.update({
    "Аниме / Дунхуа": "Аниме",
    "Детское": "Для детей",
})

# ---------------------------------------------------------------- страны
COUNTRY_UNKNOWN = {"", "unknown", "none", "null", "n/a", "-", "—"}
COUNTRY_ALIASES: dict[str, str] = {
    "сша": "США", "соединённые штаты": "США", "соединенные штаты": "США",
    "соединённые штаты америки": "США", "usa": "США", "us": "США",
    "россия": "Россия", "рф": "Россия", "российская федерация": "Россия",
    "ссср": "СССР", "советский союз": "СССР",
    "великобритания": "Великобритания", "англия": "Великобритания",
    "соединённое королевство": "Великобритания", "uk": "Великобритания",
    "корея": "Южная Корея", "республика корея": "Южная Корея",
    "южная корея": "Южная Корея",
    "китай": "Китай", "кнр": "Китай",
    "юар": "ЮАР",
    "беларусь": "Беларусь", "белоруссия": "Беларусь",
    "киргизия": "Кыргызстан", "кыргызстан": "Кыргызстан",
    "македония": "Македония", "северная македония": "Македония",
}


def normalize_country(value: Any) -> Optional[str]:
    """Страна -> каноническое название или None (Unknown/пусто)."""
    if value is None:
        return None
    if isinstance(value, bytes):
        value = value.decode("utf-8", "replace")
    s = re.sub(r"\s+", " ", str(value)).strip()
    key = s.lower()
    if key in COUNTRY_UNKNOWN:
        return None
    return COUNTRY_ALIASES.get(key, s)


# ---------------------------------------------------------------- парсинг
def parse_json_list(value: Any) -> list:
    """Устойчивый разбор BLOB/TEXT-поля со списком (JSON-строка, bytes, уже список)."""
    if value is None:
        return []
    if isinstance(value, (bytes, bytearray, memoryview)):
        value = bytes(value).decode("utf-8", "replace")
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, (int, float)):
        return [value]
    s = str(value).strip().lstrip("﻿")
    if not s or s.lower() in ("null", "none"):
        return []
    try:
        data = json.loads(s)
    except (ValueError, TypeError):
        inner = s.strip("[]")
        return [p.strip().strip("'\"") for p in inner.split(",") if p.strip().strip("'\"")]
    if data is None:
        return []
    if isinstance(data, list):
        return data
    return [data]


def _dedupe(seq) -> tuple:
    return tuple(dict.fromkeys(seq))


def split_labels(raw_labels: list) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Сырые genres -> (канонические жанры, метки). Порядок сохраняется, дубли убираются.
    Неизвестные значения не теряются: попадают в tags."""
    genres: list[str] = []
    tags: list[str] = []
    for r in raw_labels:
        if r is None:
            continue
        v = str(r).strip()
        if not v:
            continue
        if v in GENRE_ALIASES:
            genres.append(GENRE_ALIASES[v])
        elif v in TAG_ALIASES:
            tags.append(TAG_ALIASES[v])
        else:
            tags.append(v)
    return _dedupe(genres), _dedupe(tags)


def _to_int(v: Any) -> Optional[int]:
    if v is None or v == "":
        return None
    try:
        return int(float(v))
    except (ValueError, TypeError):
        return None


def _to_float(v: Any) -> Optional[float]:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def _text(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bytes):
        v = v.decode("utf-8", "replace")
    return str(v).strip()


def _build(kind: str, row: tuple) -> Item:
    (id_, title, synopsis, years, genres, categories, age, country, rating, poster) = row
    if kind == "movie":
        y = _to_int(years)
        yf = yt = y
        prefix = "m"
    else:
        ys = [y for y in (_to_int(x) for x in parse_json_list(years)) if y]
        yf, yt = (min(ys), max(ys)) if ys else (None, None)
        prefix = "c"
    g, t = split_labels(parse_json_list(genres))
    cats = _dedupe(str(c).strip() for c in parse_json_list(categories) if str(c).strip())
    return Item(
        uid=f"{prefix}:{id_}", id=int(id_), kind=kind, title=_text(title),
        synopsis=_text(synopsis), year_from=yf, year_to=yt, genres=g, tags=t,
        categories=cats, age=_to_int(age), country=normalize_country(country),
        rating=_to_float(rating), poster=_text(poster) or None,
        url=URL_TEMPLATE.format(id=id_),
    )


def load_catalog(path: str = DEFAULT_DB) -> list[Item]:
    """Загрузить movie + compilation; отсортировано по uid (строковая сортировка)."""
    con = sqlite3.connect(path)
    try:
        movies = con.execute(
            "SELECT id,title,synopsis,year,genres,categories,age_restriction,"
            "origin_country,ivi_rating,poster FROM movie").fetchall()
        comps = con.execute(
            "SELECT id,title,synopsis,years,genres,categories,age_restriction,"
            "origin_country,ivi_rating,poster FROM compilation").fetchall()
    finally:
        con.close()
    items = [_build("movie", r) for r in movies] + [_build("series", r) for r in comps]
    items.sort(key=lambda it: it.uid)
    return items
