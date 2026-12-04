"""Проверки ответа агента по сырому каталогу: атомы условий (для parse F1),
проверка объяснений (grounding), сверка полей карточки (fidelity).

Работает с объектами ivi_agent.types (или совместимыми dict/duck-typed),
но НЕ импортирует код агента, кроме типов.
"""
from __future__ import annotations

import re
from dataclasses import asdict, is_dataclass
from typing import Any, Optional

from eval.catalog import (LABEL_GROUPS, LABEL_TO_COUNTRY, Rec, label_groups,
                          normalize_label)


def _get(obj: Any, name: str, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


# ---------------------------------------------------------------------------
# Атомы условий
# ---------------------------------------------------------------------------
COUNTRY_SYNONYMS = {
    "корея": "Южная Корея", "южная корея": "Южная Корея", "республика корея": "Южная Корея",
    "америка": "США", "сша": "США", "usa": "США", "англия": "Великобритания",
    "великобритания": "Великобритания", "uk": "Великобритания", "ссср": "СССР",
    "россия": "Россия", "рф": "Россия",
}


def norm_country(c: str) -> str:
    c = (c or "").strip()
    return COUNTRY_SYNONYMS.get(c.lower(), c)


def constraints_to_atoms(c: Any) -> set[tuple]:
    """Constraints (dataclass агента или dict из queries.jsonl) -> множество атомов.

    Нормализация, чтобы не штрафовать эквивалентные формы:
    * genres_all/tags_all -> ("label+", группа); метки-страны («Российские») -> ("country+", ...)
    * одноэлементные *_any трактуются как «+» (жанр «А» ≡ любой из {А});
    * многоэлементные genres_any/categories_any -> ("label|", группа);
    * genres_not/tags_not -> ("label-", группа);
    * год/возраст/рейтинг — точные значения (рейтинг округлён до 0.1).
    sort в атомы не входит (оценивается отдельно).
    """
    if c is None:
        return set()
    if is_dataclass(c):
        c = asdict(c)
    atoms: set[tuple] = set()

    def lab(x: str) -> Optional[str]:
        return normalize_label(x) or x

    def add_label(x: str, sign: str):
        g = lab(x)
        if sign in ("+", "|") and g in LABEL_TO_COUNTRY:
            atoms.add(("country" + ("+" if sign == "+" else "|"), LABEL_TO_COUNTRY[g]))
        elif sign == "-" and g in LABEL_TO_COUNTRY:
            atoms.add(("country-", LABEL_TO_COUNTRY[g]))
        else:
            atoms.add(("label" + sign, g))

    for k in c.get("kinds") or ():
        atoms.add(("kind", k))
    for fld in ("genres_all", "tags_all"):
        for x in c.get(fld) or ():
            add_label(x, "+")
    for fld in ("genres_any", "categories_any"):
        xs = list(c.get(fld) or ())
        for x in xs:
            add_label(x, "+" if len(xs) == 1 else "|")
    for fld in ("genres_not", "tags_not"):
        for x in c.get(fld) or ():
            add_label(x, "-")
    cs = [norm_country(x) for x in (c.get("countries_any") or ())]
    for x in cs:
        atoms.add(("country+" if len(cs) == 1 else "country|", x))
    for x in c.get("countries_not") or ():
        atoms.add(("country-", norm_country(x)))
    for fld in ("year_min", "year_max", "age_max"):
        if c.get(fld) is not None:
            atoms.add((fld, int(c[fld])))
    if c.get("rating_min") is not None:
        atoms.add(("rating_min", round(float(c["rating_min"]), 1)))
    return atoms


def atoms_match(pred: set[tuple], gold: set[tuple]) -> tuple[set, set]:
    """Сопоставление с допуском: rating_min ±0.1 считается совпадением (строгое «выше 8.5»
    vs «>= 8.5»). Возвращает (pred', gold') — pred с подменой «почти равных» на gold-атомы."""
    pred = set(pred)
    for g in gold:
        if g[0] == "rating_min" and g not in pred:
            for p in list(pred):
                if p[0] == "rating_min" and abs(p[1] - g[1]) <= 0.1 + 1e-9:
                    pred.discard(p)
                    pred.add(g)
    return pred, gold


# ---------------------------------------------------------------------------
# Проверка объяснений (grounding)
# ---------------------------------------------------------------------------
# Упоминание страны в тексте причины -> страна каталога.
COUNTRY_CLAIMS = [
    (r"франц", "Франция"), (r"американ|\bсша\b|голливуд", "США"),
    (r"британ|англи[йя]", "Великобритания"), (r"коре[йя]", "Южная Корея"),
    (r"япон", "Япония"), (r"китай|китае|\bкнр\b", "Китай"), (r"турец|турци", "Турция"),
    (r"советск|\bссср\b", "СССР"), (r"российск|\bросси[яи]", "Россия"),
    (r"испан", "Испания"), (r"итальян|итали[яи]", "Италия"), (r"немецк|германи", "Германия"),
    (r"индийск|\bинди[яи]", "Индия"), (r"казахстан|казахск", "Казахстан"),
    (r"канад", "Канада"), (r"австрали", "Австралия"), (r"мексик", "Мексика"),
]
# Упоминание жанра в тексте -> группа eval. Строим из LABEL_GROUPS + основных жанров.
GENRE_CLAIMS = [
    (r"комеди|комедийн", "Комедии"), (r"мелодрам|романтич", "Мелодрамы"),
    (r"\bдрам[аы]\b|драматич", "Драмы"), (r"боевик", "Боевики"), (r"детектив", "Детективы"),
    (r"триллер", "Триллеры"), (r"ужас|хоррор", "Ужасы"), (r"фэнтези", "Фэнтези"),
    (r"фантастик|фантастич", "Фантастика"), (r"военн", "Военные"), (r"историческ", "Исторические"),
    (r"мультфильм|мультсериал|анимац", "Мультфильмы"), (r"дорам", "Дорамы"), (r"аниме", "Аниме"),
    (r"документальн", "Документальные"), (r"мюзикл", "Мюзикл"), (r"семейн", "Семейные"),
    (r"приключен", "Приключения"), (r"криминал", "Криминал"), (r"биограф", "Биография"),
]
_GENRE_SKIP = {"Фильмы", "Сериалы", "Зарубежные", "Российские", "Советские", "Турецкие", "Полнометражные",
               "Видео", "Шоу", "Шортс", "Вертикальные", "ИИ-контент", "Для детей", "Детское", "Комедия",
               "Драма", "Мелодрама", "Боевик", "Детектив", "Военный", "История", "Романтика"}


def _genre_claims() -> list[tuple[str, str]]:
    """Базовый список + автоматически все прочие сырые метки каталога (по стему 6 букв)."""
    from eval.catalog import ALL_KNOWN_LABELS, load_catalog
    load_catalog()
    covered = {g for _, g in GENRE_CLAIMS}
    extra = []
    for lab in sorted(ALL_KNOWN_LABELS):
        grp = normalize_label(lab) or lab
        if grp in covered or lab in _GENRE_SKIP or grp in _GENRE_SKIP:
            continue
        if not re.fullmatch(r"[А-ЯЁа-яё]{6,}", lab):  # только однословные метки — меньше ложных срабатываний
            continue
        stem = re.escape(lab.lower().replace("ё", "е")[:6])
        extra.append((r"\b" + stem, grp))
        covered.add(grp)
    return GENRE_CLAIMS + extra


# «нет жанра: Ужасы» — отрицание через одно слово с двоеточием тоже не утверждение жанра
_NEG = re.compile(r"(?:\bне\b|\bбез\b|\bкроме\b|\bнет\b)\s*(?:\w+:?\s+){0,1}$")
_YEAR = re.compile(r"\b(19[0-9]{2}|20[0-9]{2})\b")
_RATING = re.compile(r"(?<![\d.])(\d{1,2}[.,]\d)(?![\d])")
_AGE = re.compile(r"\b(0|6|12|16|18)\s*\+")


_GC_CACHE: list = []


def _ALL_GENRE_CLAIMS() -> list[tuple[str, str]]:
    if not _GC_CACHE:
        _GC_CACHE.extend(_genre_claims())
    return _GC_CACHE


def _negated(text: str, pos: int) -> bool:
    return bool(_NEG.search(text[max(0, pos - 20):pos]))


def _year_ok(text: str, m: re.Match, rec: Rec) -> Optional[bool]:
    if not rec.years:
        return None
    y = int(m.group(1))
    before = text[max(0, m.start() - 14):m.start()]
    if re.search(r"(после|позже|не раньше|начиная с|с|от)\s*$", before):
        return rec.year_to is not None and rec.year_to >= y
    if re.search(r"(до|раньше|не позже|по)\s*$", before):
        return rec.year_from is not None and rec.year_from <= y
    if re.search(r"(\d{4})\s*[–—-]\s*$", before):  # вторая граница интервала
        return True
    return y in rec.years or (rec.year_from is not None and rec.year_from <= y <= (rec.year_to or y))


def verify_reason(reason: Any, rec: Optional[Rec], matched_terms=()) -> dict:
    """Проверяет одну причину. Возвращает
    {"caveat": bool, "has_source": bool, "claims": [(тип, ok|None)], "grounded": bool|None,
     "mentions": set(тип)}.

    grounded=None — причина не содержит проверяемых утверждений (не штрафуется, но и не
    засчитывается как подтверждённая в claim_accuracy).
    """
    kind = str(_get(reason, "kind", "") or "")
    text = str(_get(reason, "text", "") or "")
    source = str(_get(reason, "source", "") or "")
    url = _get(reason, "url")
    if kind == "theme" and ":" in text:
        # «тема «Война и армия»: …цитата…» — проверяется только фрагмент после «:» (доказательство);
        # название понятия до двоеточия — не утверждение о карточке
        text = text.split(":", 1)[1]
    low = text.lower().replace("ё", "е")
    res = {"caveat": kind == "caveat", "has_source": bool(source.strip()),
           "claims": [], "mentions": set(), "grounded": None}
    if rec is None:
        res["grounded"] = False
        return res
    claims: list[tuple[str, Optional[bool]]] = []
    for rx, country in COUNTRY_CLAIMS:
        for m in re.finditer(rx, low):
            if _negated(low, m.start()):
                continue
            res["mentions"].add("country")
            ok = rec.country == country or any(
                a in rec.genres_raw for a, c in LABEL_TO_COUNTRY.items() if c == country)
            claims.append(("country", ok))
            break
    src_is_labels = any(s in source for s in ("genre", "tag", "categor", "label", "жанр"))
    for rx, grp in _ALL_GENRE_CLAIMS():
        for m in re.finditer(rx, low):
            if _negated(low, m.start()):
                continue
            res["mentions"].add("genre")
            if src_is_labels or kind == "filter":
                claims.append(("genre", bool(label_groups(grp) & rec.labels) or grp in rec.labels))
            break
    for m in _YEAR.finditer(low):
        res["mentions"].add("year")
        claims.append(("year", _year_ok(low, m, rec)))
    if "рейтинг" in low or "rating" in source:
        for m in _RATING.finditer(low):
            v = float(m.group(1).replace(",", "."))
            if v > 10 or rec.rating is None:
                continue
            res["mentions"].add("rating")
            before = low[max(0, m.start() - 14):m.start()]
            if re.search(r"(выше|от|не ниже|больше|более|≥|>=|>)\s*$", before):
                claims.append(("rating", rec.rating + 1e-9 >= v))
            else:
                claims.append(("rating", abs(rec.rating - v) <= 0.05))
    for m in _AGE.finditer(low):
        res["mentions"].add("age")
        a = int(m.group(1))
        before = low[max(0, m.start() - 14):m.start()]
        if rec.age is None:
            claims.append(("age", None))
        elif re.search(r"(до|не старше|не выше|максимум)\s*$", before):
            claims.append(("age", rec.age <= a))
        else:
            claims.append(("age", rec.age == a))
    if source.startswith("catalog:synopsis") or kind == "text":
        body = rec.text
        quotes = [q for q in re.findall(r"[«\"]([^»\"]{4,})[»\"]", text)]
        for q in quotes:  # цитата должна дословно встречаться в названии/синопсисе
            qn = re.sub(r"\s+", " ", q.lower().replace("ё", "е")).strip(" .…")
            claims.append(("synopsis_quote", qn in re.sub(r"\s+", " ", body)))
        terms = [t for t in matched_terms if t and len(t) >= 3]
        if terms and not quotes:  # стем совпавшего понятия должен быть в тексте
            ok = any(t.lower().replace("ё", "е")[:5] in body for t in terms)
            claims.append(("synopsis_term", ok))
    if source.startswith("enrich") or kind == "theme":
        # Внешние сведения нельзя проверить офлайн — требуем проверяемую ссылку.
        claims.append(("source_url", bool(url) and str(url).startswith("http")))
    res["claims"] = claims
    checked = [ok for _, ok in claims if ok is not None]
    if not res["has_source"]:
        res["grounded"] = False
    elif any(ok is False for ok in checked):
        res["grounded"] = False
    elif checked:
        res["grounded"] = True
    return res


# ---------------------------------------------------------------------------
# Сверка карточки с каталогом
# ---------------------------------------------------------------------------


def item_fidelity(item: Any, rec: Optional[Rec]) -> dict[str, bool]:
    """Совпадают ли показанные поля карточки с сырым каталогом (защита от «выдуманных» фактов
    в самом item). Сравниваются только заполненные агентом поля."""
    if rec is None:
        return {"in_catalog": False}
    out = {"in_catalog": True}
    t = _get(item, "title")
    if t:
        out["title"] = str(t).strip() == rec.title.strip()
    y = _get(item, "year_from")
    if y is not None and rec.years:
        out["year"] = int(y) == rec.year_from
    c = _get(item, "country")
    if c:
        out["country"] = norm_country(c) == rec.country
    r = _get(item, "rating")
    if r is not None and rec.rating is not None:
        out["rating"] = abs(float(r) - rec.rating) < 0.051
    a = _get(item, "age")
    if a is not None and rec.age is not None:
        out["age"] = int(a) == rec.age
    return out


def expected_condition_types(c: Optional[dict]) -> set[str]:
    """Какие типы условий запроса должны упоминаться в объяснениях."""
    c = c or {}
    out = set()
    if any(c.get(f) for f in ("genres_all", "genres_any", "tags_all", "categories_any")):
        out.add("genre")
    if c.get("countries_any"):
        out.add("country")
    if c.get("year_min") is not None or c.get("year_max") is not None:
        out.add("year")
    if c.get("rating_min") is not None:
        out.add("rating")
    if c.get("age_max") is not None:
        out.add("age")
    return out


__all__ = ["constraints_to_atoms", "atoms_match", "verify_reason", "item_fidelity",
           "expected_condition_types", "norm_country", "LABEL_GROUPS"]
