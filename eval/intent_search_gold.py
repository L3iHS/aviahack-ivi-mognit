"""Каталожные условия из ручной разметки и предикаты для новых наборов T-0043."""
from __future__ import annotations

from collections import defaultdict

from eval.catalog import norm_title
from eval.gold import check_constraints

FORMATS = {"movie": ("movie", None), "series": ("series", None), "animation": (None, "Мультфильмы"),
           "animated_series": ("series", "Мультфильмы"), "show": (None, "Шоу")}
LABEL_FIELDS = {"genre": ("genres_all", "genres_not"), "tag": ("tags_all", "tags_not"),
                "country": ("countries_any", "countries_not")}
RANGE_FIELDS = {"year": ("year_min", "year_max"), "rating_ivi": ("rating_min", "rating_max"),
                "duration": ("min_minutes", "max_minutes")}
EXTRA_FIELDS = frozenset({"rating_max", "year_ranges_not", "excluded_titles", "kinds_not", "categories_not",
                          "min_minutes", "max_minutes"})


def active_after(active: list[dict], turn: dict) -> list[dict]:
    act = turn["dialog_act"]
    if act not in {"new_search", "refine"}:
        return active
    updated = [] if act == "new_search" else list(active)
    for intent in turn["intents"]:
        relation = intent["relation"]
        if relation in {"cancel", "replace"}:
            same_kind = [i for i, stored in enumerate(updated) if stored["kind"] == intent["kind"]]
            matching_value = [i for i in same_kind if updated[i]["value"] == intent["value"]]
            targets = matching_value or same_kind
            if targets:
                updated.pop(targets[-1])
        if relation in {"new", "add", "replace"}:
            updated.append(intent)
    return updated


def _bounds(value: str | int) -> tuple[float | None, float | None]:
    sides = str(value).split(":", 1)
    try:
        if sides[0] == "min":
            return float(sides[1]), None
        if sides[0] == "max":
            return None, float(sides[1])
        if len(sides) == 1:
            return float(sides[0]), float(sides[0])
        return float(sides[0]), float(sides[1])
    except (ValueError, IndexError):
        return None, None


def constraints_of(active: list[dict]) -> dict:
    many: defaultdict[str, list] = defaultdict(list)
    single: dict = {}
    for intent in active:
        if intent["strength"] != "must" or intent["subject"] != "viewer":
            continue
        kind, value = intent["kind"], intent["value"]
        exclude = intent["polarity"] == "exclude"
        if kind in LABEL_FIELDS:
            many[LABEL_FIELDS[kind][exclude]].append(value)
        elif kind == "format" and (form := FORMATS.get(value)):
            form_kind, category = form
            if form_kind:
                many["kinds_not" if exclude else "kinds"].append(form_kind)
            if category:
                many["categories_not" if exclude else "categories_any"].append(category)
        elif kind == "title" and exclude:
            many["excluded_titles"].append(value)
        elif kind == "age" and isinstance(value, int) and not exclude:
            single["age_max"] = min(value, single.get("age_max", value))
        elif kind in RANGE_FIELDS:
            low, high = _bounds(value)
            if exclude and kind == "year" and low is not None and high is not None:
                many["year_ranges_not"].append((int(low), int(high)))
            if not exclude:
                min_field, max_field = RANGE_FIELDS[kind]
                if low is not None:
                    single[min_field] = max(low, single.get(min_field, low))
                if high is not None:
                    single[max_field] = min(high, single.get(max_field, high))
    return {**single, **{key: list(dict.fromkeys(entries)) for key, entries in many.items()}}


def extra_checks(uid: str, catalogue: dict, constraints: dict, credit) -> dict:
    record = catalogue.get(uid)
    if record is None:
        return {"in_catalog": True}
    failed = {}
    if "rating_max" in constraints:
        failed["rating_max"] = None if record.rating is None else record.rating > constraints["rating_max"]
    if ranges := constraints.get("year_ranges_not"):
        failed["year_ranges_not"] = (any(lo <= year <= hi for lo, hi in ranges for year in record.years)
                                     if record.years else None)
    if names := constraints.get("excluded_titles"):
        failed["excluded_titles"] = norm_title(record.title) in {norm_title(name) for name in names}
    if kinds := constraints.get("kinds_not"):
        failed["kinds_not"] = record.kind in kinds
    if categories := constraints.get("categories_not"):
        failed["categories_not"] = bool(set(categories) & set(record.categories_raw))
    if "min_minutes" in constraints or "max_minutes" in constraints:
        runtime = credit.runtime(uid)
        seconds = runtime.get("seconds", runtime.get("minutes", 0) * 60) if runtime else None
        if "min_minutes" in constraints:
            failed["min_minutes"] = None if seconds is None else seconds < constraints["min_minutes"] * 60
        if "max_minutes" in constraints:
            failed["max_minutes"] = None if seconds is None else seconds > constraints["max_minutes"] * 60
    return failed


def spec_for(case: dict, turn: dict, turn_id: str, active: list[dict], catalogue: dict, credit) -> dict:
    constraints = constraints_of(active) if turn["dialog_act"] in {"new_search", "refine"} else {}
    independent_labels = {"format", "genre", "country", "tag", "year", "age", "rating_ivi", "duration", "sort", "title"}
    searchable = turn["dialog_act"] in {"new_search", "refine"}
    hard_positive_titles = {norm_title(intent["value"]) for intent in active if intent["kind"] == "title"
                            and intent["polarity"] == "include" and intent["strength"] == "must"}
    gradeable = searchable and (constraints or hard_positive_titles) and all(i["kind"] in independent_labels for i in active)
    grades = {}
    if gradeable:
        for uid, record in catalogue.items():
            if hard_positive_titles and norm_title(record.title) not in hard_positive_titles:
                continue
            if (all(ok is True for ok in check_constraints(record, constraints).values())
                    and all(bad is False for bad in extra_checks(uid, catalogue, constraints, credit).values())):
                grades[uid] = 2
    return {"id": turn_id, "query": turn["query"], "type": case["type"], "split": case.get("split", "dev"),
            "suite": case.get("suite", "intent"), "expected_strategy": "filter", "answerable": bool(grades),
            "expected_constraints": constraints,
            "gold_uids": grades, "expect_warning": searchable and any(i["kind"] == "other_requirement" for i in active)}
