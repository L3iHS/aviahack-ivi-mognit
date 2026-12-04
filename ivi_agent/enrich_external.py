"""Офлайн-коннектор внешних источников (Wikipedia ru, Wikidata) с дисковым кэшем.

ПО УМОЛЧАНИЮ ВЫКЛЮЧЕН и в baseline не используется: ни одно внешнее сведение в
data/enriched.jsonl не попало. Сеть вызывается только при IVI_ENRICH_EXTERNAL=1 и offline=False.

Формат файла кэша data/external_cache/<source_id>__<key>.json, где
key = sha1(normalize(title) + "|" + str(year or ""))[:16]:

    {
      "schema": 1,
      "source_id": "wikipedia_ru" | "wikidata",
      "query": {"title": str, "year": int | null},
      "status": "ok" | "not_found",
      "fetched_at": "ISO-8601" | null,
      "candidates": [
        {"title": str, "year": int | null, "url": str, "description": str,
         "genres": [str], "directors": [str], "cast": [str], "keywords": [str]}
      ]
    }

Матчинг по title+year даёт confidence в [0,1]; принимаются кандидаты с confidence >= MIN_CONFIDENCE.
Применение сведений к позициям -- только через apply_external(), результат кладётся в
ItemEnrichment.extras с префиксом "ext_" и в sources (url статьи, confidence).
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .enrich import ItemEnrichment
from .text import normalize
from .types import Item

CACHE_DIR = "data/external_cache"
ENV_FLAG = "IVI_ENRICH_EXTERNAL"
MIN_CONFIDENCE = 0.6
SCHEMA = 1
USER_AGENT = "ivi-catalog-enrichment/0.1 (offline-first research prototype)"


def network_enabled() -> bool:
    return os.environ.get(ENV_FLAG) == "1"


def cache_key(title: str, year: Optional[int]) -> str:
    return hashlib.sha1(f"{normalize(title)}|{year or ''}".encode("utf-8")).hexdigest()[:16]


def match_confidence(item_title: str, item_year: Optional[int], cand_title: str,
                     cand_year: Optional[int]) -> float:
    """Оценка совпадения кандидата с позицией по названию и году."""
    a, b = normalize(item_title), normalize(cand_title)
    if not a or not b:
        return 0.0
    if a == b:
        base = 0.7
    else:
        # допускаем только название + уточнение в скобках/после запятой: "Брат (фильм, 1997)"
        head = normalize(cand_title.split("(")[0])
        if head == a:
            base = 0.65
        else:
            ratio = difflib.SequenceMatcher(None, a, b).ratio()
            base = 0.6 * ratio if ratio >= 0.85 else 0.0
    if item_year and cand_year:
        d = abs(item_year - cand_year)
        base += 0.25 if d == 0 else (0.1 if d == 1 else -0.4)
    elif item_year or cand_year:
        base -= 0.05
    return round(max(0.0, min(1.0, base)), 3)


def best_match(item: Item, candidates: list[dict]) -> tuple[Optional[dict], float]:
    best, conf = None, 0.0
    for c in candidates:
        s = match_confidence(item.title, item.year_from, c.get("title", ""), c.get("year"))
        if s > conf:
            best, conf = c, s
    if best is None or conf < MIN_CONFIDENCE:
        return None, conf
    return best, conf


class ExternalSource(ABC):
    """Источник внешних сведений. Подкласс реализует только _fetch_remote()."""
    source_id: str = ""

    def __init__(self, cache_dir: str = CACHE_DIR, offline: bool = True):
        self.cache_dir = Path(cache_dir)
        self.offline = offline

    def cache_path(self, title: str, year: Optional[int]) -> Path:
        return self.cache_dir / f"{self.source_id}__{cache_key(title, year)}.json"

    def read_cache(self, title: str, year: Optional[int]) -> Optional[dict]:
        p = self.cache_path(title, year)
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def lookup(self, title: str, year: Optional[int]) -> Optional[dict]:
        """Запись кэша; при промахе -- сеть, только если offline=False И IVI_ENRICH_EXTERNAL=1."""
        rec = self.read_cache(title, year)
        if rec is not None:
            return rec
        if self.offline or not network_enabled():
            return None
        cands = self._fetch_remote(title, year)
        rec = {"schema": SCHEMA, "source_id": self.source_id, "query": {"title": title, "year": year},
               "status": "ok" if cands else "not_found",
               "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "candidates": cands}
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_path(title, year).write_text(
            json.dumps(rec, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
        return rec

    def for_item(self, item: Item) -> Optional[tuple[dict, float]]:
        rec = self.lookup(item.title, item.year_from)
        if not rec:
            return None
        cand, conf = best_match(item, rec.get("candidates", []))
        return (cand, conf) if cand else None

    @abstractmethod
    def _fetch_remote(self, title: str, year: Optional[int]) -> list[dict]:
        ...


def _http_json(url: str, timeout: int = 15) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (только при явном включении)
        return json.loads(r.read().decode("utf-8"))


class WikipediaRuSource(ExternalSource):
    """ru.wikipedia.org: поиск статьи + REST summary (описание и ссылка)."""
    source_id = "wikipedia_ru"

    def _fetch_remote(self, title, year):
        q = urllib.parse.quote(f"{title} {year or ''} фильм сериал".strip())
        res = _http_json(f"https://ru.wikipedia.org/w/api.php?action=query&list=search&srlimit=3"
                         f"&format=json&srsearch={q}")
        out = []
        for hit in res.get("query", {}).get("search", []):
            t = hit["title"]
            s = _http_json("https://ru.wikipedia.org/api/rest_v1/page/summary/" +
                           urllib.parse.quote(t.replace(" ", "_")))
            out.append({"title": t, "year": _year_from_text(s.get("description", "") + " " + t),
                        "url": s.get("content_urls", {}).get("desktop", {}).get("page", ""),
                        "description": s.get("extract", ""), "genres": [], "directors": [],
                        "cast": [], "keywords": []})
        return out


def _year_from_text(s: str) -> Optional[int]:
    import re
    m = re.search(r"\b(19\d\d|20[0-3]\d)\b", s)
    return int(m.group(1)) if m else None


_SPARQL = """SELECT ?f ?fLabel ?year
  (GROUP_CONCAT(DISTINCT ?genreL; separator="|") AS ?genres)
  (GROUP_CONCAT(DISTINCT ?dirL; separator="|") AS ?dirs)
  (GROUP_CONCAT(DISTINCT ?castL; separator="|") AS ?cast) WHERE {{
  ?f rdfs:label "{title}"@ru . ?f wdt:P31/wdt:P279* ?t . VALUES ?t {{ wd:Q11424 wd:Q5398426 }}
  OPTIONAL {{ ?f wdt:P577 ?d . BIND(YEAR(?d) AS ?year) }}
  OPTIONAL {{ ?f wdt:P136 ?g . ?g rdfs:label ?genreL FILTER(LANG(?genreL)="ru") }}
  OPTIONAL {{ ?f wdt:P57 ?di . ?di rdfs:label ?dirL FILTER(LANG(?dirL)="ru") }}
  OPTIONAL {{ ?f wdt:P161 ?c . ?c rdfs:label ?castL FILTER(LANG(?castL)="ru") }}
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "ru". }}
}} GROUP BY ?f ?fLabel ?year LIMIT 5"""


class WikidataSource(ExternalSource):
    """Wikidata SPARQL: жанры, режиссёры, актёры по точному русскому названию."""
    source_id = "wikidata"

    def _fetch_remote(self, title, year):
        q = _SPARQL.format(title=title.replace('"', '\\"'))
        res = _http_json("https://query.wikidata.org/sparql?format=json&query=" + urllib.parse.quote(q))
        out = []
        for b in res.get("results", {}).get("bindings", []):
            def v(k):
                return b.get(k, {}).get("value", "")
            out.append({"title": v("fLabel"), "year": int(v("year")) if v("year").isdigit() else None,
                        "url": v("f"), "description": "",
                        "genres": [x for x in v("genres").split("|") if x],
                        "directors": [x for x in v("dirs").split("|") if x],
                        "cast": [x for x in v("cast").split("|") if x][:15], "keywords": []})
        return out


def apply_external(enr: ItemEnrichment, item: Item, sources: list[ExternalSource]) -> ItemEnrichment:
    """Дополнить ItemEnrichment сведениями из внешних источников (только из кэша при offline=True).
    Не меняет baseline-поля; добавляет extras 'ext_*' и записи в sources."""
    for src in sources:
        m = src.for_item(item)
        if not m:
            continue
        cand, conf = m
        for key, name in (("genres", "ext_genres"), ("directors", "ext_directors"),
                          ("cast", "ext_cast"), ("keywords", "ext_keywords")):
            if cand.get(key):
                enr.extras[name] = list(cand[key])
        if cand.get("description"):
            enr.extras["ext_description"] = cand["description"]
        enr.sources.append({
            "source_id": f"external:{src.source_id}", "url": cand.get("url", ""),
            "how": f"Совпадение по названию и году (confidence={conf}); данные из кэша внешнего источника.",
            "confidence": conf})
    return enr
