"""Независимое от агента чтение сырого каталога для оценки.

Здесь намеренно НЕ используется код агента (ivi_agent.*): золото и проверки
условий считаются только по сырым полям SQLite, чтобы ошибка в нормализации
агента не «подтверждала» сама себя.

Единица каталога — uid: "m:<id>" для таблицы movie, "c:<id>" для compilation
(id пересекаются между таблицами).
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB = os.path.join(ROOT, "data", "ivi.db")

# ---------------------------------------------------------------------------
# Группы эквивалентности сырых меток (genres + categories).
# Ключ группы — одно из сырых названий; в queries.jsonl можно писать ЛЮБОЕ
# сырое название, eval сведёт его к ключу группы. Одна сырая метка может
# входить в несколько групп («Российские мультфильмы» -> Мультфильмы + Российские).
# ---------------------------------------------------------------------------
LABEL_GROUPS: dict[str, tuple[str, ...]] = {
    "Комедии": ("Комедии", "Комедия", "Комедийные", "Юмористические"),
    "Драмы": ("Драмы", "Драма"),
    "Мелодрамы": ("Мелодрамы", "Мелодрама", "Романтика"),
    "Боевики": ("Боевики", "Боевик"),
    "Детективы": ("Детективы", "Детектив"),
    "Военные": ("Военные", "Военный"),
    "Исторические": ("Исторические", "История"),
    "Семейные": ("Семейные", "Для всей семьи"),
    "Для детей": ("Для детей", "Детское"),
    "Аниме": ("Аниме", "Аниме / Дунхуа"),
    "Музыкальные": ("Музыкальные", "Музыка"),
    "Мультфильмы": ("Мультфильмы", "Российские мультфильмы", "Западные мультфильмы"),
    "Российские": ("Российские", "Российские мультфильмы"),
    "Развлекательные": ("Развлекательные", "Развлекательное"),
    "Познавательные": ("Познавательные", "Научпоп", "Хочу всё знать"),
}
_RAW2GROUPS: dict[str, set[str]] = {}
for _g, _members in LABEL_GROUPS.items():
    for _m in _members:
        _RAW2GROUPS.setdefault(_m, set()).add(_g)

# Мягкие синонимы, которыми агент может назвать группу (для Constraint parse F1).
_LABEL_ALIASES: dict[str, str] = {
    "комедия": "Комедии", "comedy": "Комедии", "юмор": "Комедии",
    "драма": "Драмы", "drama": "Драмы",
    "мелодрама": "Мелодрамы", "романтика": "Мелодрамы", "romance": "Мелодрамы",
    "боевик": "Боевики", "action": "Боевики", "экшн": "Боевики",
    "детектив": "Детективы", "триллер": "Триллеры", "thriller": "Триллеры",
    "ужасы": "Ужасы", "хоррор": "Ужасы", "horror": "Ужасы",
    "фэнтези": "Фэнтези", "фантастика": "Фантастика", "sci-fi": "Фантастика",
    "военный": "Военные", "война": "Военные", "war": "Военные",
    "исторический": "Исторические", "история": "Исторические",
    "мультфильм": "Мультфильмы", "мультфильмы": "Мультфильмы", "анимация": "Мультфильмы",
    "дорама": "Дорамы", "аниме": "Аниме", "семейный": "Семейные", "детский": "Для детей",
    "документальный": "Документальные", "мюзикл": "Мюзикл", "криминал": "Криминал",
    "приключения": "Приключения", "биография": "Биография", "спорт": "Спорт",
}

# Метки, обозначающие страну (агент может выразить страну меткой, а не полем).
LABEL_TO_COUNTRY = {"Российские": "Россия", "Советские": "СССР", "Турецкие": "Турция"}
COUNTRY_ALIASES: dict[str, tuple[str, ...]] = {
    # Страна условия -> какие метки тоже считаются подтверждением страны.
    "Россия": ("Российские",),
    "СССР": ("Советские",),
    "Турция": ("Турецкие",),
}
ALL_KNOWN_LABELS: set[str] = set()


def label_groups(raw: str) -> set[str]:
    """Сырая метка -> множество ключей групп (сама метка, если группы нет)."""
    return set(_RAW2GROUPS.get(raw, {raw}))


def normalize_label(name: str) -> Optional[str]:
    """Произвольное название жанра/метки (в т.ч. канон агента) -> ключ группы eval.

    Возвращает None, если сопоставить не удалось.
    """
    if not name:
        return None
    s = name.strip()
    if s in _RAW2GROUPS:
        return sorted(_RAW2GROUPS[s])[0]
    if s in ALL_KNOWN_LABELS:
        return s
    low = s.lower()
    if low in _LABEL_ALIASES:
        return _LABEL_ALIASES[low]
    for raw in sorted(ALL_KNOWN_LABELS):
        if raw.lower() == low:
            return normalize_label(raw)
    # префиксное совпадение по «стему» из 5 букв
    stem = low[:5]
    if len(stem) >= 4:
        for alias, grp in _LABEL_ALIASES.items():
            if alias.startswith(stem):
                return grp
        for raw in sorted(ALL_KNOWN_LABELS):
            if raw.lower().startswith(stem):
                return normalize_label(raw)
    return None


@dataclass(frozen=True)
class Rec:
    uid: str
    id: int
    table: str                 # "movie" | "compilation"
    title: str
    synopsis: str
    years: tuple[int, ...]     # для фильма — (year,), для сериала — все годы
    genres_raw: tuple[str, ...]
    categories_raw: tuple[str, ...]
    age: Optional[int]
    country: Optional[str]     # None если Unknown/пусто
    rating: Optional[float]

    @property
    def kind(self) -> str:
        return "movie" if self.table == "movie" else "series"

    @property
    def year_from(self) -> Optional[int]:
        return min(self.years) if self.years else None

    @property
    def year_to(self) -> Optional[int]:
        return max(self.years) if self.years else None

    @property
    def labels(self) -> set[str]:
        """Ключи групп по genres ∪ categories."""
        out: set[str] = set()
        for r in self.genres_raw + self.categories_raw:
            out |= label_groups(r)
        return out

    @property
    def text(self) -> str:
        return f"{self.title}\n{self.synopsis}".lower().replace("ё", "е")


def _loads(v) -> list:
    if v is None:
        return []
    if isinstance(v, (bytes, bytearray)):
        v = v.decode("utf-8")
    try:
        x = json.loads(v)
    except (TypeError, ValueError):
        return []
    return x if isinstance(x, list) else [x]


def _uniq(xs: Iterable) -> tuple:
    seen, out = set(), []
    for x in xs:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return tuple(out)


@lru_cache(maxsize=4)
def load_catalog(db_path: str = DEFAULT_DB) -> dict[str, Rec]:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        out: dict[str, Rec] = {}
        q_m = ("select id,title,synopsis,year,genres,categories,age_restriction,"
               "origin_country,ivi_rating from movie")
        q_c = ("select id,title,synopsis,years,genres,categories,age_restriction,"
               "origin_country,ivi_rating from compilation")
        for table, q, pfx in (("movie", q_m, "m"), ("compilation", q_c, "c")):
            for (id_, title, syn, yr, gen, cat, age, country, rating) in con.execute(q):
                if table == "movie":
                    years = (int(yr),) if yr is not None else ()
                else:
                    years = tuple(sorted({int(y) for y in _loads(yr)}))
                c = (country or "").strip()
                out[f"{pfx}:{id_}"] = Rec(
                    uid=f"{pfx}:{id_}", id=int(id_), table=table,
                    title=title or "", synopsis=syn or "", years=years,
                    genres_raw=_uniq(_loads(gen)), categories_raw=_uniq(_loads(cat)),
                    age=int(age) if age is not None else None,
                    country=None if c in ("", "Unknown") else c,
                    rating=float(rating) if rating is not None else None,
                )
        for r in out.values():
            ALL_KNOWN_LABELS.update(r.genres_raw)
            ALL_KNOWN_LABELS.update(r.categories_raw)
        return out
    finally:
        con.close()


def all_countries(cat: dict[str, Rec]) -> set[str]:
    return {r.country for r in cat.values() if r.country}


_WS = re.compile(r"\s+")


def norm_title(t: str) -> str:
    """Название без номера части/подзаголовка — для детекта франшиз-дублей."""
    t = t.lower().replace("ё", "е")
    t = re.split(r"[:.(«»]|\s\d+\s*$|\s(?:часть|сезон|фильм)\s", t)[0]
    t = re.sub(r"\s\d+$", "", t.strip())
    return _WS.sub(" ", t).strip()
