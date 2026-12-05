"""Обогащение позиций каталога производными сведениями (детерминированно, без сети).

Каждое сведение вычисляется из полей самого каталога (`catalog:<поле>`) и снабжено
источником: ссылкой на карточку Иви (Item.url), идентификатором правила и способом проверки.
Артефакт кэша: data/enriched.jsonl (коммитится); пересборка: `python3 -m ivi_agent.enrich`.
Внешние источники (Wikipedia/Wikidata) здесь НЕ используются -- см. enrich_external.py.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from . import lexicon
from .data import load_catalog
from .text import STOPWORDS, normalize
from .types import Item

ENRICHED_PATH = str(Path(__file__).resolve().parent.parent / "data" / "enriched.jsonl")
CURRENT_YEAR = 2026          # фиксированная константа (детерминизм), не datetime.now()

# Чего в каталоге НЕТ: агент честно говорит об этом, а не выдумывает.
MISSING_FIELDS: dict[str, str] = {
    "actors": "актёры",
    "director": "режиссёр",
    "duration": "длительность",
    "episodes": "число серий и сезонов",
    "plot_full": "полный сюжет (в каталоге краткое описание до ~200 символов)",
    "awards": "награды",
}

# Описание правил/источников: как получено и как проверить.
SOURCE_HOW: dict[str, str] = {
    "catalog:card": "Карточка позиции на Иви (Item.url); все поля каталога взяты оттуда.",
    "catalog:synopsis": "Понятия лексикона (ivi_agent/lexicon.py, side=syn) найдены в тексте synopsis; "
                        "доказательство -- цитата в concepts. Проверка: открыть карточку и прочитать описание.",
    "catalog:title": "Серия/франшиза выведены из названия (числовой суффикс, общий корень, общий префикс до ':', "
                     "одинаковое название). Проверка: сравнить названия по ссылкам в related.",
    "catalog:year": "Десятилетие/эпоха вычислены из year_from (Item.year_from).",
    "catalog:age": "Аудитория вычислена из age + genres/tags/categories (правила audience.* ниже).",
    "catalog:kind": "Формат из таблицы-источника (movie/compilation) и числа лет выхода; "
                    "числа серий в каталоге нет, оно не выдумывается.",
    "catalog:genres": "Настроение/аудитория используют канонические жанры позиции.",
    "catalog:synopsis_quality": "Флаги качества описания: длина и признаки обрыва текста.",
    "rule:mood": "Настроение вычислено правилами MOOD_RULES (жанры + понятия + возраст).",
    "rule:audience": "Аудитория вычислена правилами AUDIENCE (возраст + жанры/теги/категории).",
}


@dataclass
class ItemEnrichment:
    uid: str
    concepts: dict[str, str] = field(default_factory=dict)       # concept_id -> цитата-доказательство
    extras: dict[str, "str | list"] = field(default_factory=dict)
    sources: list[dict] = field(default_factory=list)            # {source_id,url,how,confidence}


# ---------------------------------------------------------------- доказательства по synopsis
_RAW_WORD = re.compile(r"[0-9A-Za-zА-Яа-яЁё]+(?:[-'][0-9A-Za-zА-Яа-яЁё]+)*")


def _evidence(text: str, span: str, ctx: int = 4) -> str:
    """Расширить найденный span (нормализованные слова) до цитаты из исходного текста ±ctx слов."""
    raws = [(m.start(), m.end(), normalize(m.group())) for m in _RAW_WORD.finditer(text)]
    raws = [r for r in raws if r[2] and r[2] not in STOPWORDS]
    want = span.split()
    n = len(want)
    for i in range(len(raws) - n + 1):
        if [r[2] for r in raws[i:i + n]] == want:
            all_raw = [(m.start(), m.end()) for m in _RAW_WORD.finditer(text)]
            a_pos, b_pos = raws[i][0], raws[i + n - 1][1]
            ia = next(k for k, (s, e) in enumerate(all_raw) if s == a_pos)
            ib = next(k for k, (s, e) in enumerate(all_raw) if e == b_pos)
            lo, hi = max(0, ia - ctx), min(len(all_raw) - 1, ib + ctx)
            frag = text[all_raw[lo][0]:all_raw[hi][1]]
            return ("…" if lo > 0 else "") + frag + ("…" if hi < len(all_raw) - 1 else "")
    return span


def concepts_with_evidence(text: str) -> dict[str, str]:
    return {cid: _evidence(text, span) for cid, span in lexicon.find_concepts(text or "")}


# ---------------------------------------------------------------- эпоха/десятилетие
def decade_era(year: Optional[int]) -> tuple[str, str]:
    if not year:
        return "", ""
    decade = f"{year // 10 * 10}-е"
    if year < 1960:
        era = "ранняя классика (до 1960)"
    elif year < 1992:
        era = "советская/классическая эпоха (1960-1991)"
    elif year < 2000:
        era = "90-е (1992-1999)"
    elif year < 2010:
        era = "нулевые (2000-2009)"
    elif year < 2020:
        era = "десятые (2010-2019)"
    elif year < CURRENT_YEAR - 1:
        era = "новое время (2020-2024)"
    else:
        era = "новинка (последние два года каталога)"
    return decade, era


# ---------------------------------------------------------------- аудитория
KIDS_GENRES = {"Семейные", "Сказки", "Про животных", "Развивающие"}
KIDS_MARK = {"Для детей", "Детские песни", "Российские мультфильмы", "Западные мультфильмы"}
ADULT_GENRES = {"Ужасы", "Триллеры", "Криминал", "Тру-крайм", "Военные"}

AUDIENCE_RULES = {
    "audience.kids": "age<=6 и (тег/категория 'Для детей', мультфильм или жанр из Семейные/Сказки/Про животных/Развивающие)",
    "audience.family": "age<=12 и (жанр Семейные/Сказки/Про животных или понятие family_viewing/kids/fairytale), либо детская метка при age<=12",
    "audience.teen": "age in (12,16) и жанры приключения/фантастика/фэнтези/комедии/спорт/боевики без Ужасов и Тру-крайма",
    "audience.adult": "age>=16 (или 18) без детских меток; age=18 -> 'только взрослым (18+)'",
}


def audience(it: Item, concepts: dict[str, str]) -> tuple[list[str], list[str]]:
    g = set(it.genres)
    marks = set(it.tags) | set(it.categories)
    kidsish = bool(g & KIDS_GENRES) or bool(marks & (KIDS_MARK | {"Для детей", "Мультфильмы"}))
    age = it.age
    out: list[str] = []
    rules: list[str] = []
    if age is not None and age <= 6 and kidsish:
        out.append("детям"); rules.append("audience.kids")
    if age is not None and age <= 12 and (
            g & {"Семейные", "Сказки", "Про животных"}
            or {"family_viewing", "kids", "fairytale"} & set(concepts)
            or marks & {"Для детей"}):
        out.append("семейный просмотр"); rules.append("audience.family")
    if age in (12, 16) and not (g & {"Ужасы", "Тру-крайм"}) and \
            g & {"Приключения", "Фантастика", "Фэнтези", "Комедии", "Спорт", "Боевики"}:
        out.append("подросткам"); rules.append("audience.teen")
    if age is not None and age >= 16 and not (marks & KIDS_MARK):
        out.append("взрослым")
        rules.append("audience.adult")
        if age >= 18:
            out.append("только взрослым (18+)")
    return out, rules


# ---------------------------------------------------------------- настроение
DARK_CONCEPTS = {"murder", "maniac", "war", "ww2", "horror_mood", "dark_mood", "kidnap", "terror",
                 "drugs", "prison", "modern_war", "zombies", "apocalypse", "disaster"}
DARK_GENRES = {"Криминал", "Ужасы", "Триллеры", "Военные", "Катастрофы", "Тру-крайм", "Мистические"}

# (id, настроение, описание правила)
MOOD_RULES: dict[str, tuple[str, str]] = {
    "mood.cozy": ("уютное",
                  "жанр из Семейные/Мелодрамы/Комедии/Сказки/Про животных ИЛИ понятие feelgood/relaxing/christmas_mood; "
                  "при этом нет жанров Криминал/Ужасы/Триллеры/Военные/Катастрофы/Тру-крайм/Мистические, "
                  "нет тёмных понятий (убийство, маньяк, война, похищение, наркотики, тюрьма...) и age<=16"),
    "mood.tense": ("напряжённое",
                   "жанр Триллеры/Криминал/Ужасы/Катастрофы/Тру-крайм ИЛИ понятие thriller_mood/race_against_time/"
                   "kidnap/terror/maniac/horror_mood/survival"),
    "mood.funny": ("весёлое", "жанр Комедии ИЛИ понятие comedy_mood/sitcom; без dark_mood"),
    "mood.romantic": ("романтичное", "жанр Мелодрамы ИЛИ понятие romantic_mood/love/wedding"),
    "mood.dynamic": ("динамичное", "жанр Боевики/Приключения ИЛИ понятие dynamic_action/adventure"),
    "mood.dark": ("мрачное", "жанр Ужасы/Военные/Тру-крайм ИЛИ понятие dark_mood/maniac/apocalypse/war при age>=16"),
    "mood.touching": ("трогательное", "понятие tearjerker/sacrifice_for_kids/orphans ИЛИ жанр Драмы + Семейные"),
    "mood.thoughtful": ("познавательное/вдумчивое", "жанр Документальные/Познавательные/Биография/Артхаус "
                        "ИЛИ понятие documentary/true_story/biography/scientists"),
}


def moods(it: Item, concepts: dict[str, str]) -> tuple[list[str], list[str]]:
    g, c = set(it.genres), set(concepts)
    age = it.age if it.age is not None else 99
    hit: list[str] = []
    if (g & {"Семейные", "Мелодрамы", "Комедии", "Сказки", "Про животных"}
            or c & {"feelgood", "relaxing", "christmas_mood"}) \
            and not (g & DARK_GENRES) and not (c & DARK_CONCEPTS) and age <= 16:
        hit.append("mood.cozy")
    if g & {"Триллеры", "Криминал", "Ужасы", "Катастрофы", "Тру-крайм"} or \
            c & {"thriller_mood", "race_against_time", "kidnap", "terror", "maniac", "horror_mood", "survival"}:
        hit.append("mood.tense")
    if (g & {"Комедии"} or c & {"comedy_mood", "sitcom"}) and "dark_mood" not in c:
        hit.append("mood.funny")
    if g & {"Мелодрамы"} or c & {"romantic_mood", "love", "wedding"}:
        hit.append("mood.romantic")
    if g & {"Боевики", "Приключения"} or c & {"dynamic_action", "adventure"}:
        hit.append("mood.dynamic")
    if g & {"Ужасы", "Военные", "Тру-крайм"} or (age >= 16 and c & {"dark_mood", "maniac", "apocalypse", "war"}):
        hit.append("mood.dark")
    if c & {"tearjerker", "sacrifice_for_kids", "orphans"} or {"Драмы", "Семейные"} <= g:
        hit.append("mood.touching")
    if g & {"Документальные", "Познавательные", "Биография", "Артхаус"} or \
            c & {"documentary", "true_story", "biography", "scientists"}:
        hit.append("mood.thoughtful")
    return [MOOD_RULES[r][0] for r in hit], hit


# ---------------------------------------------------------------- формат
def format_info(it: Item) -> tuple[str, str]:
    """(формат, пояснение). Число серий в каталоге отсутствует -- не выдумываем."""
    tags = set(it.tags)
    if it.kind == "movie":
        if "Короткометражки" in tags:
            return "короткометражный фильм", "таблица movie + метка 'Короткометражки'"
        if "Фильмы-спектакли" in tags:
            return "фильм-спектакль", "таблица movie + метка 'Фильмы-спектакли'"
        return "полнометражный фильм", "таблица movie"
    span = (it.year_to - it.year_from + 1) if it.year_from and it.year_to else None
    if "Мини-драмы" in tags or "Вертикальные" in tags or "Шортс" in tags:
        return "короткие серии (мини-драма/шортс)", "таблица compilation + метка формата"
    if "Шоу" in it.categories or "Ток-шоу" in it.genres or "Реальное ТВ" in it.genres:
        base = "шоу/программа"
    else:
        base = "сериал"
    if span is None:
        return base, "таблица compilation; годы выхода неизвестны"
    if span == 1:
        return base + " (выходил один год: один сезон или мини-сериал)", f"compilation, годы выхода: {it.year_from}"
    if span >= 3:
        return base + f" (выходит несколько лет: {it.year_from}-{it.year_to})", f"compilation, лет выхода: {span}"
    return base + f" ({it.year_from}-{it.year_to})", f"compilation, лет выхода: {span}"


# ---------------------------------------------------------------- серии/франшизы по названию
_NUM_SUFFIX = re.compile(
    r"^(?P<base>.*?\S)[\s:,\-]*(?:часть|part|chapter|глава|сезон|season)?\s*"
    r"(?P<num>\d{1,2}|ii|iii|iv|vi|vii|viii|ix|x|xi|xii)$")
_ROMAN = {"ii": 2, "iii": 3, "iv": 4, "vi": 6, "vii": 7, "viii": 8, "ix": 9, "x": 10, "xi": 11, "xii": 12}


def parse_title(title: str) -> tuple[str, Optional[int], str]:
    """(ключ франшизы, номер части или None, ключ префикса до ':' или '')."""
    n = normalize(title)
    num = None
    m = _NUM_SUFFIX.match(n)
    if m and len(m.group("base")) >= 3:
        s = m.group("num")
        v = int(s) if s.isdigit() else _ROMAN.get(s)
        if v and 2 <= v <= 12:
            n, num = m.group("base"), v
    prefix = ""
    if ":" in title:
        p = normalize(title.split(":", 1)[0])
        if len(p) >= 4:
            prefix = p
    return n, num, prefix


def build_relations(items: list[Item]) -> dict[str, dict]:
    """uid -> {franchise_key, sequel_number, related:[...], flags:[...]}"""
    by_key: dict[str, list[Item]] = defaultdict(list)
    by_prefix: dict[str, list[Item]] = defaultdict(list)
    by_full: dict[str, list[Item]] = defaultdict(list)
    info: dict[str, tuple[str, Optional[int], str]] = {}
    for it in items:
        k, num, pre = parse_title(it.title)
        info[it.uid] = (k, num, pre)
        by_key[k].append(it)
        by_full[normalize(it.title)].append(it)
        if pre:
            by_prefix[pre].append(it)
    out: dict[str, dict] = {}

    def label(o: Item) -> str:
        y = o.year_from or "?"
        return f"{o.uid}|{o.title} ({y}, {'фильм' if o.kind == 'movie' else 'сериал'})"

    for it in items:
        k, num, pre = info[it.uid]
        rel: list[str] = []
        seen = {it.uid}
        group = by_key[k]
        franchise = len(group) >= 2 and (num is not None or any(info[o.uid][1] for o in group))
        rec: dict = {"related": rel}
        if franchise:
            rec["franchise_key"] = k
            for o in sorted(group, key=lambda x: (x.year_from or 0, x.uid)):
                if o.uid not in seen and normalize(o.title) != normalize(it.title):
                    seen.add(o.uid)
                    rel.append("franchise|" + label(o))
        elif pre and len(by_prefix[pre]) >= 2:
            rec["franchise_key"] = pre
            for o in sorted(by_prefix[pre], key=lambda x: (x.year_from or 0, x.uid)):
                if o.uid not in seen:
                    seen.add(o.uid)
                    rel.append("same_prefix|" + label(o))
        if num is not None:
            rec["sequel_number"] = str(num)
        same = [o for o in by_full[normalize(it.title)] if o.uid != it.uid]
        for o in sorted(same, key=lambda x: x.uid):
            if o.uid in seen:
                continue
            seen.add(o.uid)
            kind = "same_title_other_kind" if o.kind != it.kind else "same_title_same_kind"
            rel.append(kind + "|" + label(o))
        out[it.uid] = {**rec, "related": rel[:12]}
    return out


# ---------------------------------------------------------------- качество описания
def quality_flags(it: Item) -> list[str]:
    s = it.synopsis or ""
    flags: list[str] = []
    if not s.strip():
        return ["no_synopsis"]
    last = s.rstrip()[-1]
    if last == "…" or s.rstrip().endswith("...") or last.isalnum() or last in ",;:-–—(":
        flags.append("synopsis_truncated")
    if len(s) < 100:
        flags.append("synopsis_short")
    if it.year_from is None:
        flags.append("no_year")
    if it.country is None:
        flags.append("no_country")
    if not it.genres:
        flags.append("no_genres")
    return flags


# ---------------------------------------------------------------- сборка
def _src(sid: str, url: str, conf: str, rule: str = "") -> dict:
    d = {"source_id": sid + (f"#{rule}" if rule else ""), "url": url, "confidence": conf}
    return d


def enrich_item(it: Item, rel: dict) -> ItemEnrichment:
    e = ItemEnrichment(uid=it.uid)
    e.concepts = concepts_with_evidence(it.synopsis)
    x = e.extras
    s = e.sources
    s.append(_src("catalog:card", it.url, "high"))
    if e.concepts:
        s.append(_src("catalog:synopsis", it.url, "medium"))
    decade, era = decade_era(it.year_from)
    if decade:
        x["decade"], x["era"] = decade, era
        s.append(_src("catalog:year", it.url, "high"))
    aud, arules = audience(it, e.concepts)
    if aud:
        x["audience"] = aud
        x["audience_rules"] = arules
        s.append(_src("catalog:age", it.url, "medium", ",".join(arules)))
    fmt, why = format_info(it)
    x["format"], x["format_basis"] = fmt, why
    s.append(_src("catalog:kind", it.url, "medium" if it.kind == "series" else "high"))
    mood, mrules = moods(it, e.concepts)
    if mood:
        x["mood"] = mood
        x["mood_rules"] = mrules
        s.append(_src("rule:mood", it.url, "medium", ",".join(mrules)))
    if rel.get("franchise_key"):
        x["franchise_key"] = rel["franchise_key"]
    if rel.get("sequel_number"):
        x["sequel_number"] = rel["sequel_number"]
    if rel.get("related"):
        x["related"] = rel["related"]
        s.append(_src("catalog:title", it.url, "medium"))
    flags = quality_flags(it)
    x["flags"] = flags
    x["synopsis_len"] = str(len(it.synopsis or ""))
    s.append(_src("catalog:synopsis_quality", it.url, "high"))
    return e


def build_enrichment(items: list[Item]) -> dict[str, ItemEnrichment]:
    rels = build_relations(items)
    return {it.uid: enrich_item(it, rels[it.uid]) for it in sorted(items, key=lambda i: i.uid)}


# ---------------------------------------------------------------- кэш
def _fill_how(srcs: list[dict]) -> list[dict]:
    out = []
    for s in srcs:
        base = s["source_id"].split("#")[0]
        d = dict(s)
        d["how"] = SOURCE_HOW.get(base, "")
        out.append(d)
    return out


def _to_json(e: ItemEnrichment) -> str:
    srcs = [{k: v for k, v in s.items() if k != "how"} for s in e.sources]
    return json.dumps({"uid": e.uid, "concepts": e.concepts, "extras": e.extras, "sources": srcs},
                      ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def write_enrichment(enr: dict[str, ItemEnrichment], path: str = ENRICHED_PATH) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for uid in sorted(enr):
            f.write(_to_json(enr[uid]) + "\n")


_CACHE: dict[str, dict[str, ItemEnrichment]] = {}


def load_enrichment(path: str = ENRICHED_PATH, items: Optional[list[Item]] = None) -> dict[str, ItemEnrichment]:
    """Из кэша; если файла нет -- строит из каталога (items или data/ivi.db) и не пишет на диск."""
    if path in _CACHE:
        return _CACHE[path]
    p = Path(path)
    if p.exists():
        res: dict[str, ItemEnrichment] = {}
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            res[d["uid"]] = ItemEnrichment(d["uid"], d["concepts"], d["extras"], _fill_how(d["sources"]))
    else:
        res = build_enrichment(items if items is not None else load_catalog())
        for e in res.values():
            e.sources = _fill_how(e.sources)
    _CACHE[path] = res
    return res


# ---------------------------------------------------------------- статистика
def coverage_stats(enr: dict[str, ItemEnrichment]) -> dict[str, object]:
    n = len(enr)
    c: Counter = Counter()
    flags: Counter = Counter()
    for e in enr.values():
        x = e.extras
        if e.concepts:
            c["concepts>=1"] += 1
        if len(e.concepts) >= 3:
            c["concepts>=3"] += 1
        for k in ("decade", "audience", "mood", "franchise_key", "sequel_number", "related"):
            if x.get(k):
                c[k] += 1
        if any(r.startswith("franchise|") for r in x.get("related", [])):
            c["related:franchise"] += 1
        if any(r.startswith("same_prefix|") for r in x.get("related", [])):
            c["related:same_prefix"] += 1
        if any(r.startswith("same_title_other_kind|") for r in x.get("related", [])):
            c["related:same_title_other_kind"] += 1
        if any(r.startswith("same_title_same_kind|") for r in x.get("related", [])):
            c["related:same_title_same_kind"] += 1
        for f in x.get("flags", []):
            flags[f] += 1
        for m in x.get("mood", []):
            c["mood:" + m] += 1
        for a in x.get("audience", []):
            c["audience:" + a] += 1
        c["format:" + x["format"].split(" (")[0]] += 1
    return {"n": n, "counts": dict(sorted(c.items())), "flags": dict(sorted(flags.items()))}


def main(argv: Optional[list[str]] = None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    out = argv[0] if argv else ENRICHED_PATH
    enr = build_enrichment(load_catalog())
    write_enrichment(enr, out)
    st = coverage_stats(enr)
    print(f"written {len(enr)} items -> {out}")
    print(json.dumps(st, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
