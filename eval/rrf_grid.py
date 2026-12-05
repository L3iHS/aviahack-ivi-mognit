"""Взвешенный RRF против прежнего ранжирования и подбор весов RRF по сетке (T-0040).

Один процесс строит «Сеанс» (``SessionSearch`` с FTS5 субтитров) один раз и прогоняет набор
``eval/queries.jsonl`` при разных ``RankConfig.rrf_weights``. Метрики и судья — те же функции, что в
``eval/run_eval.py``. Подбор идёт по координатам: для каждого веса перебирается его сетка при
остальных фиксированных, лучший по цели на dev сохраняется; два прохода. Test запускается один раз
для выбранных весов.

    python -m eval.rrf_grid run --split dev --out eval/results/rrf-dev.json      # текущие веса
    python -m eval.rrf_grid grid --split dev --out eval/results/rrf-grid-dev.json
    python -m eval.rrf_grid run --split test --weights eval/results/rrf-grid-dev.json --out …

Цель подбора: среднее nDCG@10 и P@3 по смысловым типам (semantic, hybrid, mood, negation, typo)
при условии, что на filter и numeric nDCG@10 и P@3 не ниже исходной конфигурации и нет нарушений
жёстких условий (cvr@10 = 0 там, где их не было).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sqlite3
import time
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from eval.catalog import load_catalog
from eval.gold import load_queries
from eval.run_eval import evaluate_query, summarize

ROOT = Path(__file__).resolve().parent.parent
SEMANTIC_TYPES = ("semantic", "hybrid", "mood", "negation", "typo")
GUARD_TYPES = ("filter", "numeric")
REPORT_KEYS = ("p@3", "ndcg@10", "cvr@10", "top3_clean", "recall@10")

# Сетка по каждому весу (остальные фиксированы). Только веса rrf_weights.
GRID = {
    "catalog_text": (0.7, 1.0, 1.4, 2.0, 3.0, 4.5),
    "catalog_filter": (0.5, 1.0, 2.0, 3.0),
    "plot_lexical": (0.0, 0.5, 0.8, 1.3, 2.0),
    "plot_dense": (0.0, 0.4, 0.8, 1.2),
    "story_facts": (0.6, 1.2, 2.4),
    "rating_prior": (0.0, 0.1, 0.3, 0.6, 1.0),
    "tone": (0.75, 1.5, 3.0, 6.0, 10.0),
    "semantic": (0.5, 1.0, 2.0, 3.0),
    "bm25": (0.0, 0.25, 0.5),
    "concept": (0.0, 0.25, 0.5),
    "lsa": (0.0, 0.25, 0.5),
    "title": (0.0, 0.25, 0.5),
    "quality": (0.0, 0.1, 0.3, 0.6),
    "soft_genre": (0.0, 0.25, 0.5, 1.0, 2.0),
}


def catalog_agent_linear():
    """Каталожный агент с прежним линейным смешиванием (для run_eval --agent eval.rrf_grid:catalog_agent_linear)."""
    from ivi_agent.agent import Agent
    from ivi_agent.rank import RankConfig
    return Agent(cfg=RankConfig(fusion="linear"))


def sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def corpus_version(scenes: Path) -> dict:
    version = {"ivi_db_sha256": sha256(ROOT / "data/ivi.db"),
               "queries_sha256": sha256(ROOT / "eval/queries.jsonl"),
               "qrels_sha256": sha256(ROOT / "eval/qrels.jsonl"),
               "enriched_sha256": sha256(ROOT / "data/enriched.jsonl"),
               "ivi_rating_votes_sha256": sha256(ROOT / "data/ivi_rating_votes.csv")}
    if scenes.is_file():
        with closing(sqlite3.connect(f"{scenes.resolve().as_uri()}?mode=ro", uri=True)) as db:
            build = json.loads(db.execute("SELECT value FROM metadata WHERE key='build'").fetchone()[0])
        version["scenes"] = {key: build.get(key) for key in ("version", "manifest_sha256", "windows")}
    return version


class Runner:
    def __init__(self, scenes: Path):
        from ivi_agent.agent import Agent
        from ivi_agent.session_search import SessionSearch
        self.worker = SessionSearch(Agent(), scenes if scenes.is_file() else None)
        self.base_cfg = self.worker.cfg
        self.catalog = load_catalog()

    def evaluate(self, queries: list[dict], weights: dict[str, float] | None = None, k: int = 10) -> dict:
        cfg = self.base_cfg if weights is None else replace(self.base_cfg, rrf_weights=dict(weights))
        self.worker.cfg = cfg
        rows = []
        for q in queries:
            t0 = time.perf_counter()
            err, resp = None, None
            try:
                resp = self.worker.search(q["query"]).response
                resp.hits = resp.hits[:k]
            except Exception as exc:  # как в run_eval: ошибка — часть результата
                err = f"{type(exc).__name__}: {exc}"
            rows.append(evaluate_query(q, resp, (time.perf_counter() - t0) * 1000, err, k, self.catalog))
        self.worker.cfg = self.base_cfg
        return {"summary": summarize(rows), "per_query": rows}


def brief(summary: dict) -> dict:
    out = {"overall": {key: summary["overall"].get(key) for key in REPORT_KEYS}}
    out["overall"]["n"] = summary["overall"]["n"]
    out["overall"]["violations_by_field"] = summary["overall"].get("violations_by_field")
    for t, s in summary["by_type"].items():
        out[t] = {key: s.get(key) for key in REPORT_KEYS} | {"n": s["n"], "n_relevance": s["n_relevance"]}
    return out


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else 0.0


def objective(b: dict, reference: dict | None) -> tuple[float, bool]:
    gain = _mean([b.get(t, {}).get(m) for t in SEMANTIC_TYPES if t in b for m in ("ndcg@10", "p@3")])
    ok = True
    if reference is not None:
        for t in GUARD_TYPES:
            for m in ("ndcg@10", "p@3"):
                if (b.get(t, {}).get(m) or 0.0) < (reference.get(t, {}).get(m) or 0.0) - 1e-9:
                    ok = False
        if (b["overall"].get("cvr@10") or 0.0) > (reference["overall"].get("cvr@10") or 0.0) + 1e-9:
            ok = False
    return gain, ok


def grid_search(runner: Runner, queries: list[dict], rounds: int = 2, start: dict | None = None,
                reference: dict | None = None) -> dict:
    """Покоординатный перебор. reference — brief прежнего ранжирования (охрана filter/numeric и cvr);
    без него охраной служит стартовая конфигурация."""
    start = dict(start or runner.base_cfg.rrf_weights)
    first = brief(runner.evaluate(queries, start)["summary"])
    ref = reference or first
    best_w, (best_gain, _) = start, objective(first, None)
    history = [{"weights": start, "objective": best_gain, "guard_ok": objective(first, ref)[1], "summary": first}]
    for _ in range(rounds):
        changed = False
        for name, values in GRID.items():
            for value in values:
                if value == best_w.get(name):
                    continue
                trial = {**best_w, name: value}
                b = brief(runner.evaluate(queries, trial)["summary"])
                gain, ok = objective(b, ref)
                history.append({"weights": {name: value}, "objective": gain, "guard_ok": ok})
                print(f"{name}={value}: objective {gain:.4f} guard {'ok' if ok else 'FAIL'}", flush=True)
                if ok and gain > best_gain + 1e-6:
                    best_w, best_gain, changed = trial, gain, True
                    print(f"  -> new best {best_gain:.4f}", flush=True)
        if not changed:
            break
    return {"start_weights": start, "best_weights": best_w, "best_objective": best_gain,
            "start_objective": history[0]["objective"], "evaluations": len(history), "history": history}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("run", "grid"))
    ap.add_argument("--split", default="dev", choices=("dev", "test", "all"))
    ap.add_argument("--scenes", type=Path, default=ROOT / "data/scenes.db")
    ap.add_argument("--weights", type=Path, help="JSON с best_weights (результат grid) или rrf_weights")
    ap.add_argument("--reference", type=Path, help="brief прежнего ранжирования на том же сплите (охрана)")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    queries = load_queries(split=args.split)
    runner = Runner(args.scenes)
    meta = {"protocol": "t0040-rrf-v1", "split": args.split, "n": len(queries), "k": 10,
            "agent": "SessionSearch(Agent(), scenes) — как eval.seans:SeansAgent",
            "corpus": corpus_version(args.scenes), "rrf_k": runner.base_cfg.rrf_k, "fusion": runner.base_cfg.fusion,
            "plan_weight_boosts": copy.deepcopy(getattr(runner.base_cfg, "plan_weight_boosts", None)),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}
    weights = None
    if args.weights:
        loaded = json.loads(args.weights.read_text(encoding="utf-8"))
        weights = loaded.get("best_weights") or loaded.get("meta", {}).get("rrf_weights") or loaded
    if args.mode == "grid":
        reference = json.loads(args.reference.read_text(encoding="utf-8"))["brief"] if args.reference else None
        meta["reference"] = str(args.reference) if args.reference else None
        result = {"meta": meta, **grid_search(runner, queries, args.rounds, weights, reference)}
    else:
        report = runner.evaluate(queries, weights)
        meta["rrf_weights"] = dict(weights or runner.base_cfg.rrf_weights)
        result = {"meta": meta, "brief": brief(report["summary"]), "summary": report["summary"],
                  "per_query": [{key: row.get(key) for key in ("id", "type", "query", "shown", "p@3", "ndcg@10",
                                                              "cvr@10", "violations")}
                                for row in report["per_query"]]}
        print(json.dumps(result["brief"], ensure_ascii=False, indent=1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    runner.worker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
