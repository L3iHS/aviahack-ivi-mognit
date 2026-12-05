"""Агент: запрос -> разбор (query) -> стратегия -> поиск/ранжирование (rank) -> объяснения -> Response."""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Optional

from . import lexicon
from .data import load_catalog
from .enrich import AUDIENCE_RULES, MOOD_RULES, load_enrichment
from .text import normalize
from .query import parse_query
from .rank import RankConfig, rank
from .index import SearchIndex
from .text import stem_word, stems as _stems, tokens as _tokens
from .types import QueryPlan, Reason, Response

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = str(ROOT / "data" / "ivi.db")

# Условия, для которых в каталоге нет данных: распознаются по тексту запроса независимо от того,
# как их разобрал парсер, — пользователь должен узнать, что условие НЕ проверялось.
_DATA_GAPS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"минут|\bчас(а|ов)?\b|длительн|продолжительн|длинн\w*\s+(фильм|сериал)|самый длинн|"
                r"коротк\w*\s+(фильм|сериал)", re.I), "длительности"),
    (re.compile(r"\d+\s*(сери[йия]|эпизод\w*|сезон\w*)|(сколько|много|мало|числ\w*)\s+(серий|сезонов|эпизодов)",
                re.I), "числе серий и сезонов"),
    (re.compile(r"оскар|наград|премии|номинац", re.I), "наградах"),
    (re.compile(r"imdb|кинопоиск|metacritic|rotten", re.I), "рейтингах IMDb/Кинопоиска (есть только рейтинг Иви)"),
]
_QUOTED = re.compile(r"«([^»]+)»")
_NAME_RX = re.compile(r"акт[её]р|режисс|\bимен|\bстуди|сценарист|продюсер", re.I)
_GAP_WORDS = re.compile(r"длительн|сери[йия]|сезон|наград|imdb|кинопоиск", re.I)


class Agent:
    def __init__(self, cfg: Optional[RankConfig] = None, use_enrichment: bool = True,
                 db_path: Optional[str] = None):
        self.cfg = cfg or RankConfig()
        self.items = load_catalog(db_path or DEFAULT_DB_PATH)
        self.enrichment = load_enrichment() if use_enrichment else None
        self.index = SearchIndex(self.items, self.enrichment, self.cfg.index)

    # ------------------------------------------------------------------
    def _enrich_reasons(self, hit, qconcepts: list[str], query: str) -> list[Reason]:
        """Причины, которые дало обогащение: понятие позиции (en.concepts) совпало с понятием запроса,
        но слово запроса в описании НЕ встречается — связь найдена по смыслу (лексика понятия), а
        доказательство — цитата из описания. Такая причина заменяет одноимённую «тему» из rank."""
        if not self.enrichment:
            return []
        en = self.enrichment.get(hit.item.uid)
        if not en:
            return []
        out: list[Reason] = []
        syn = set(_stems(hit.item.synopsis or ""))
        for cid in qconcepts:
            ev = en.concepts.get(cid)
            if not ev or self._direct(cid, query, syn):
                continue
            name = lexicon.concept_name(cid) if cid in lexicon.CONCEPTS else cid
            prefix = f"тема «{name}»"
            hit.reasons = [r for r in hit.reasons if not (r.kind == "theme" and r.text.startswith(prefix))]
            out.append(Reason("theme", f"{prefix} (обогащение, по смыслу): «{ev}»", "enrich:concepts",
                              hit.item.url))
        flags = en.extras.get("flags") or []
        if "synopsis_truncated" in flags:
            out.append(Reason("caveat", "Описание в каталоге обрезано — сюжетные условия проверены неполно.",
                              "enrich:flags", None))
        have = {r.text for r in hit.reasons}
        return [r for r in out if r.text not in have][:3]

    _EXTRA_NAMES = {"mood": "настроение", "audience": "аудитория", "decade": "десятилетие", "era": "эпоха",
                    "franchise_key": "франшиза"}

    def _explain_extras(self, hit) -> None:
        """«в обогащении: «уютное»» -> какое поле обогащения совпало и каким правилом оно получено."""
        if not self.enrichment:
            return
        en = self.enrichment.get(hit.item.uid)
        if not en:
            return
        out: list[Reason] = []
        for r in hit.reasons:
            if r.source != "enrich:extras":
                out.append(r)
                continue
            words = _QUOTED.findall(r.text)
            parts: list[str] = []
            for key, ru in self._EXTRA_NAMES.items():
                v = en.extras.get(key)
                vals = [str(x) for x in (v if isinstance(v, (list, tuple)) else [v])] if v else []
                got = [x for x in vals if any(normalize(w) in normalize(x) for w in words)]
                if not got:
                    continue
                rules = [x for x in (en.extras.get(f"{key}_rules") or [])
                         if (MOOD_RULES.get(x, ("",))[0] in got or key != "mood")]
                desc = ""
                if key == "mood" and rules:
                    desc = "; правило " + ", ".join(f"{x} ({MOOD_RULES[x][1]})" for x in rules if x in MOOD_RULES)
                elif key == "audience" and rules:
                    desc = "; правило " + ", ".join(x for x in rules if x in AUDIENCE_RULES)
                parts.append(f"{ru} {', '.join(got)}{desc}")
            if parts:
                out.append(Reason("theme", "обогащение каталога: " + " | ".join(parts), "enrich:extras", r.url))
            else:
                out.append(r)
        hit.reasons = out

    @staticmethod
    def _direct(cid: str, query: str, syn: set[str]) -> bool:
        """Слово запроса, вызвавшее понятие, встречается в описании дословно (стем или его продолжение:
        «шпион» ~ «шпионский»). Тогда связь видна и без обогащения."""
        trig = [s for w in _tokens(query) for s in [stem_word(w)]
                if len(s) >= 3 and cid in lexicon.concept_ids_in_query(w)]
        return any(t.startswith(s) for s in trig for t in syn)

    @staticmethod
    def _gap_warnings(query: str, plan) -> list[str]:
        out: list[str] = []
        for rx, what in _DATA_GAPS:
            if rx.search(query or ""):
                out.append(f"В каталоге нет данных о {what}: это условие не проверялось.")
        names: list[str] = []
        other: list[str] = []
        seen: set[str] = set()
        for r in list(plan.reasons) + list(plan.unparsed):
            r = str(r)
            if not r.startswith("UNSUPPORTED"):
                continue
            body = r.split(":", 1)[1].strip()
            if body in seen:
                continue
            seen.add(body)
            if _GAP_WORDS.search(body) or any(rx.search(body) for rx, _ in _DATA_GAPS):
                continue                    # длительность/серии/награды — сообщены выше по тексту запроса
            if _NAME_RX.search(body):
                m = _QUOTED.search(body)
                lab = m.group(1) if m else body.split(" (")[0].split(" --")[0].strip()
                if lab and not _NAME_RX.search(lab) and lab not in names:
                    names.append(lab)
            else:
                other.append(body)
        if names:
            nm = ", ".join(f"«{n}»" for n in names)
            out.append("В каталоге нет данных об актёрах, режиссёрах и студиях: условие"
                       + (f" {nm}" if nm else "") + " не проверялось.")
        for b in other:
            out.append(f"Условие не поддерживается данными каталога и не проверялось: {b}.")
        covered = " ".join(out).lower()
        rest = [u for u in plan.unparsed if not str(u).startswith(("UNSUPPORTED", "CONFLICT"))
                and str(u).strip() and str(u) != plan.raw and str(u).lower() not in covered]
        if rest and not any(rx.search(query or "") for rx, _ in _DATA_GAPS):
            out.append("Часть запроса не распознана и не учитывалась: " + ", ".join(f"«{u}»" for u in rest) + ".")
        return out

    def search(self, query: str, k: int = 10, *, plan: QueryPlan | None = None,
               cfg: RankConfig | None = None,
               allowed_uids: set[str] | frozenset[str] | None = None) -> Response:
        t0 = time.perf_counter()
        try:
            k = max(1, int(k))
        except (TypeError, ValueError):
            k = 10
        plan = plan if plan is not None else parse_query(query)
        top_n = getattr(plan, "top_n", None)
        if top_n is not None:
            k = min(k, max(1, int(top_n)))
        res = rank(plan, self.index, k=k, cfg=cfg or self.cfg, allowed_uids=allowed_uids)
        blank = bool(res.trace.get("blank_query"))
        warnings = list(res.warnings)
        for r in plan.reasons:
            if r.startswith("CONFLICT:"):
                warnings.append(r.split(":", 1)[1].strip())
        if not blank:
            warnings.extend(w for w in self._gap_warnings(query, plan) if w not in warnings)
        neg = [x for x in (res.trace.get("negation_filter") or res.trace.get("negated") or [])
               if not x.startswith(("категория «", "жанр «", "метка «"))]
        if res.hits and neg and plan.not_terms:
            warnings.append("Исключение (" + ", ".join(neg) + ") проверено по тексту описания: позиции, "
                            "где тема не названа прямо, могли остаться.")
        qconcepts = lexicon.concept_ids_in_query(query or "")
        for h in res.hits:
            self._explain_extras(h)
            extra = self._enrich_reasons(h, qconcepts, query or "")   # может заменить h.reasons
            h.reasons.extend(extra)
        n = len(res.hits)
        if blank:
            message = " ".join(res.reasons)
        elif res.trace.get("general_query") and n:
            message = (f"Запрос слишком общий — показаны {n} позиций с высоким рейтингом Иви (с описанием и "
                       "жанром). Уточните жанр, тему или настроение.")
        elif res.empty or n == 0:
            message = "Подходящих позиций в каталоге не найдено. " + " ".join(res.reasons)
        else:
            message = f"Найдено {res.n_total or n} подходящих; показаны лучшие {n}."
            if res.low_confidence:
                message += " Уверенность невысокая: совпадения частичные."
            nt = res.n_total or n
            if nt < 5 and nt < k:
                message += f" Подходящих вариантов мало: всего {nt}."
        trace = dict(res.trace)
        trace["total_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
        trace["strategy_planned"] = plan.strategy
        trace["router_reasons"] = plan.reasons
        trace["k_effective"] = k
        return Response(query=query, plan=plan, hits=res.hits, empty=res.empty or n == 0,
                        message=message.strip(), warnings=warnings, trace=trace)
