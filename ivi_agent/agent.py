"""Агент: запрос -> разбор (query) -> стратегия -> поиск/ранжирование (rank) -> объяснения -> Response."""
from __future__ import annotations

import time
from typing import Optional

from .data import load_catalog
from .enrich import MISSING_FIELDS, load_enrichment
from .query import parse_query
from .rank import RankConfig, rank
from .index import SearchIndex
from .types import Reason, Response


class Agent:
    def __init__(self, cfg: Optional[RankConfig] = None, use_enrichment: bool = True,
                 db_path: str = "data/ivi.db"):
        self.cfg = cfg or RankConfig()
        self.items = load_catalog(db_path)
        self.enrichment = load_enrichment() if use_enrichment else None
        self.index = SearchIndex(self.items, self.enrichment, self.cfg.index)

    # ------------------------------------------------------------------
    def _enrich_reasons(self, hit, plan) -> list[Reason]:
        """Причины, которые дало обогащение (не видны из жанров/страны каталога)."""
        if not self.enrichment:
            return []
        en = self.enrichment.get(hit.item.uid)
        if not en:
            return []
        out: list[Reason] = []
        have = {r.text for r in hit.reasons}
        # понятия, совпавшие с запросом, с цитатой-доказательством
        qconcepts = set(plan.must_terms)
        for cid, ev in en.concepts.items():
            if cid in qconcepts or any(cid == t for t in plan.must_terms):
                out.append(Reason("theme", f"Понятие «{cid}» в сюжете: «…{ev}…»", "enrich:concepts", hit.item.url))
        flags = en.extras.get("flags") or []
        if "synopsis_truncated" in flags:
            out.append(Reason("caveat", "Описание в каталоге обрезано — сюжетные условия проверены неполно.",
                              "enrich:flags", None))
        return [r for r in out if r.text not in have][:2]

    def search(self, query: str, k: int = 10) -> Response:
        t0 = time.perf_counter()
        plan = parse_query(query)
        res = rank(plan, self.index, k=k, cfg=self.cfg)
        warnings = list(res.warnings)
        for r in plan.reasons:
            if r.startswith(("CONFLICT:", "UNSUPPORTED:")):
                warnings.append(r.split(":", 1)[1].strip() + (
                    f" (в каталоге нет полей: {', '.join(MISSING_FIELDS)})" if r.startswith("UNSUPPORTED") else ""))
        for h in res.hits:
            h.reasons.extend(self._enrich_reasons(h, plan))
        n = len(res.hits)
        if res.empty or n == 0:
            message = "Подходящих позиций в каталоге не найдено. " + " ".join(res.reasons)
        else:
            message = f"Найдено {res.n_total or n} подходящих; показаны лучшие {n}."
            if res.low_confidence:
                message += " Уверенность невысокая: совпадения частичные."
            if res.n_total and res.n_total < 3:
                message += " Подходящих вариантов мало."
        trace = dict(res.trace)
        trace["total_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
        trace["strategy_planned"] = plan.strategy
        trace["router_reasons"] = plan.reasons
        return Response(query=query, plan=plan, hits=res.hits, empty=res.empty or n == 0,
                        message=message.strip(), warnings=warnings, trace=trace)
