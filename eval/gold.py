"""Золотая / серебряная разметка, вычисляемая из сырого каталога.

* Структурные условия (expected_constraints) — ТОЧНЫЙ предикат по сырым полям
  БД (gold). Не зависит от кода агента.
* Смысловая часть запроса (поле "silver" в queries.jsonl) — высокоточные
  regex-паттерны по title+synopsis и/или мягкие метки. Это эвристика (silver):
  высокая точность, неполный охват. См. docs/EVAL.md, раздел «Смещение разметки».
* Ручные/экспертные оценки — eval/qrels.jsonl (annotator не "regex-*")
  перекрывают вычисленные попозиционно.

Публичное API:
    gold_ids(query_spec) -> set[uid]
    graded_gold(query_spec) -> dict[uid, grade]   # grade 1|2
    gold_source(query_spec) -> "exact" | "silver" | "explicit" | "empty" (+ "+qrels")
    check_constraints(rec, constraints) -> dict[field, True|False|None]
"""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from typing import Optional

from eval.catalog import COUNTRY_ALIASES, Rec, label_groups, load_catalog

HERE = os.path.dirname(os.path.abspath(__file__))
QUERIES_PATH = os.path.join(HERE, "queries.jsonl")
QRELS_PATH = os.path.join(HERE, "qrels.jsonl")

CONSTRAINT_FIELDS = (
    "kinds", "genres_all", "genres_any", "genres_not", "tags_all", "tags_not",
    "countries_any", "countries_not", "categories_any",
    "year_min", "year_max", "age_max", "rating_min",
)


# ---------------------------------------------------------------------------
# Загрузка набора запросов и qrels
# ---------------------------------------------------------------------------
def load_queries(path: str = QUERIES_PATH, split: str = "all") -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            q = json.loads(line)
            if split in ("all", q.get("split")):
                out.append(q)
    return out


def load_qrels(path: str = QRELS_PATH) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


@lru_cache(maxsize=2)
def _manual_qrels(path: str = QRELS_PATH) -> dict[str, dict[str, int]]:
    """Только НЕ-автоматические оценки (ручные/экспертные).

    Строки с annotator "regex-*" или source "auto*" — это выгрузка silver для
    удобства ревью; при подсчёте метрик они игнорируются (silver считается заново).
    """
    out: dict[str, dict[str, int]] = {}
    for r in load_qrels(path):
        if r.get("grade") is None:
            continue  # строка пула, ещё не размеченная
        if str(r.get("annotator", "")).startswith("regex-") or str(r.get("source", "")).startswith("auto"):
            continue
        out.setdefault(r["query_id"], {})[r["uid"]] = int(r["grade"])
    return out


# ---------------------------------------------------------------------------
# Предикаты жёстких условий
# ---------------------------------------------------------------------------
def _labels_of(names) -> set[str]:
    out: set[str] = set()
    for n in names or ():
        out |= label_groups(n)
    return out


def _has_label(rec: Rec, name: str) -> bool:
    return bool(label_groups(name) & rec.labels)


def _country_ok(rec: Rec, country: str) -> bool:
    if rec.country == country:
        return True
    return any(a in rec.genres_raw for a in COUNTRY_ALIASES.get(country, ()))


def _kind_ok(rec: Rec, kind: str) -> bool:
    if kind == "series":
        return rec.table == "compilation"
    if kind == "movie":
        # Компиляции с категорией «Фильмы» (ТВ-фильмы/мини-сериалы) — допустимы.
        return rec.table == "movie" or (
            "Фильмы" in rec.categories_raw and "Сериалы" not in rec.categories_raw)
    return False


def check_constraints(rec: Rec, c: Optional[dict]) -> dict[str, Optional[bool]]:
    """Проверка каждого заданного поля условий. None = данных нет (не проверяемо)."""
    c = c or {}
    res: dict[str, Optional[bool]] = {}
    if c.get("kinds"):
        res["kinds"] = any(_kind_ok(rec, k) for k in c["kinds"])
    for fld in ("genres_all", "tags_all"):
        if c.get(fld):
            res[fld] = all(_has_label(rec, g) for g in c[fld])
    if c.get("genres_any"):
        res["genres_any"] = any(_has_label(rec, g) for g in c["genres_any"])
    if c.get("categories_any"):
        res["categories_any"] = any(_has_label(rec, g) for g in c["categories_any"])
    for fld in ("genres_not", "tags_not"):
        if c.get(fld):
            res[fld] = not any(_has_label(rec, g) for g in c[fld])
    if c.get("countries_any"):
        res["countries_any"] = any(_country_ok(rec, x) for x in c["countries_any"])
    if c.get("countries_not"):
        res["countries_not"] = not any(_country_ok(rec, x) for x in c["countries_not"])
    # Годы: для сериала — пересечение интервала выхода с [year_min, year_max].
    if c.get("year_min") is not None:
        res["year_min"] = None if rec.year_to is None else rec.year_to >= int(c["year_min"])
    if c.get("year_max") is not None:
        res["year_max"] = None if rec.year_from is None else rec.year_from <= int(c["year_max"])
    if c.get("age_max") is not None:
        res["age_max"] = None if rec.age is None else rec.age <= int(c["age_max"])
    if c.get("rating_min") is not None:
        res["rating_min"] = None if rec.rating is None else rec.rating >= float(c["rating_min"])
    return res


def satisfies(rec: Rec, c: Optional[dict]) -> bool:
    """Строго: все поля True (неизвестное значение = не подтверждено = не золото)."""
    return all(v is True for v in check_constraints(rec, c).values())


# ---------------------------------------------------------------------------
# Silver: смысловые regex-паттерны
# ---------------------------------------------------------------------------
@lru_cache(maxsize=4096)
def _rx(p: str) -> re.Pattern:
    return re.compile(p.lower().replace("ё", "е"), re.I)


def silver_grade(rec: Rec, s: Optional[dict]) -> int:
    """0 — не подходит, 1 — подходит, 2 — сильное совпадение.

    Поля silver: text_all (все), text_any (хотя бы один), text_not (ни одного),
    labels_any / labels_not (мягкие метки, напр. для «настроения»), strong (паттерны,
    дающие оценку 2). Без strong: оценка 2 при ≥2 разных совпавших text_any.
    """
    if not s:
        return 1
    t = rec.text
    if any(_rx(p).search(t) for p in s.get("text_not", ())):
        return 0
    if s.get("labels_not") and any(_has_label(rec, g) for g in s["labels_not"]):
        return 0
    if not all(_rx(p).search(t) for p in s.get("text_all", ())):
        return 0
    n_any = sum(1 for p in s.get("text_any", ()) if _rx(p).search(t))
    lab = bool(s.get("labels_any")) and any(_has_label(rec, g) for g in s["labels_any"])
    if s.get("text_any") and s.get("labels_any"):
        # оба канала заданы: нужен хотя бы один, сила — по совпадению обоих
        if not (n_any or lab):
            return 0
        if s.get("mode") == "and" and not (n_any and lab):
            return 0
        base = 2 if (n_any and lab) else 1
    elif s.get("text_any"):
        if not n_any:
            return 0
        base = 2 if n_any >= 2 else 1
    elif s.get("labels_any"):
        if not lab:
            return 0
        base = 1
    else:
        base = 1
    if s.get("strong"):
        base = 2 if any(_rx(p).search(t) for p in s["strong"]) else min(base, 1)
    return base


# ---------------------------------------------------------------------------
# Публичное API
# ---------------------------------------------------------------------------
def gold_source(spec: dict) -> str:
    """Происхождение разметки: exact (предикат), silver (regex), explicit (gold_uids),
    empty (не определено); с суффиксом "+qrels", если есть ручные оценки."""
    if spec.get("gold_uids") is not None:
        base = "explicit"
    elif spec.get("silver"):
        base = "silver"
    elif not spec.get("expected_constraints") or not any(
            spec["expected_constraints"].get(f) not in (None, [], {}) for f in CONSTRAINT_FIELDS):
        base = "empty"
    else:
        base = "exact"
    return base + ("+qrels" if spec.get("id") in _manual_qrels() else "")


def computed_gold(spec: dict, catalog: Optional[dict[str, Rec]] = None) -> dict[str, int]:
    """Только вычисленная разметка (предикат + silver), без ручных qrels."""
    catalog = catalog or load_catalog()
    if spec.get("gold_uids") is not None:
        g = spec["gold_uids"]
        return dict(g) if isinstance(g, dict) else {u: 1 for u in g}
    silver = spec.get("silver")
    if gold_source(spec).startswith("empty"):
        return {}  # нет ни условий, ни смысла -> золото не определено
    c = spec.get("expected_constraints") or {}
    out: dict[str, int] = {}
    for uid, rec in catalog.items():
        if not satisfies(rec, c):
            continue
        g = silver_grade(rec, silver)
        if g > 0:
            out[uid] = g
    return out


def graded_gold(spec: dict, catalog: Optional[dict[str, Rec]] = None) -> dict[str, int]:
    """uid -> оценка (1|2) всех релевантных позиций.

    Ручные оценки из qrels.jsonl перекрывают вычисленные ПОПОЗИЦИОННО
    (grade 0 удаляет ложноположительное silver-совпадение, 1/2 — добавляет пропуск).
    """
    out = computed_gold(spec, catalog)
    for uid, g in (_manual_qrels().get(spec.get("id")) or {}).items():
        if g > 0:
            out[uid] = g
        else:
            out.pop(uid, None)
    return out


def gold_ids(spec: dict, catalog: Optional[dict[str, Rec]] = None) -> set[str]:
    return set(graded_gold(spec, catalog))


def constraint_violations(uid: str, spec: dict, catalog: Optional[dict[str, Rec]] = None
                          ) -> dict[str, Optional[bool]]:
    """Для CVR: поле -> нарушено? (True = нарушено, None = нельзя проверить).

    Неизвестный каталогу uid — нарушение поля "in_catalog" (выдумка).
    """
    catalog = catalog or load_catalog()
    rec = catalog.get(uid)
    if rec is None:
        return {"in_catalog": True}
    chk = check_constraints(rec, spec.get("expected_constraints"))
    return {k: (None if v is None else (not v)) for k, v in chk.items()}
