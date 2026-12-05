"""Прогон бенчмарка.

    python3 -m eval.run_eval --split dev --out eval/results/<name>.json [--agent module:factory]
    python3 -m eval.run_eval --split dev --baseline popularity --out eval/results/popularity.json
    python3 -m eval.run_eval --compare eval/results/a.json eval/results/b.json

По умолчанию агент: ivi_agent.agent:Agent (фабрика вызывается без аргументов,
у объекта должен быть метод search(query, k) -> ivi_agent.types.Response).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import importlib
import importlib.metadata
import hashlib
import json
import os
import re
import sys
import time
import traceback
import subprocess
from pathlib import Path
from collections import defaultdict
from dataclasses import asdict, is_dataclass
from typing import Any, Optional

from eval import metrics as M
from eval.catalog import load_catalog, norm_title
from eval.checks import (atoms_match, constraints_to_atoms, expected_condition_types,
                         item_fidelity, verify_reason)
from eval.gold import constraint_violations, gold_source, graded_gold, load_queries

_FEW_RX = re.compile(r"мало|не найд|не наш|нет данных|нет сведени|недостат|не хватает|"
                     r"нет в каталоге|отсутству|не удалось|только \d|лишь \d|не можем провер|"
                     r"нельзя провер|нет информац", re.I)

TYPE_ORDER = ["filter", "numeric", "negation", "semantic", "hybrid", "mood", "trap", "typo"]


def _g(obj: Any, name: str, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def load_agent(spec: str):
    mod, _, attr = spec.partition(":")
    m = importlib.import_module(mod)
    factory = getattr(m, attr or "Agent")
    return factory()


# ---------------------------------------------------------------------------
# Оценка одного запроса
# ---------------------------------------------------------------------------
def evaluate_query(q: dict, resp: Any, latency_ms: float, error: Optional[str], k: int,
                   cat: dict) -> dict:
    grades = graded_gold(q, cat)
    rel = set(grades)
    hits = list(_g(resp, "hits", []) or [])
    uids = [str(_g(_g(h, "item"), "uid", "")) for h in hits]
    shown = uids[:k]
    plan = _g(resp, "plan")
    trace = _g(resp, "trace", {}) or {}
    warnings = list(_g(resp, "warnings", []) or [])
    message = str(_g(resp, "message", "") or "")
    empty_flag = bool(_g(resp, "empty", False))
    abstained = error is None and (empty_flag or not hits)
    flagged = bool(warnings) or bool(_FEW_RX.search(message))
    hedged = (not abstained) and flagged and len(shown) <= 5

    r: dict[str, Any] = {
        "id": q["id"], "split": q["split"], "type": q["type"], "query": q["query"],
        "answerable": q["answerable"], "expected_strategy": q["expected_strategy"],
        "gold_source": gold_source(q), "gold_n": len(rel), "gold_n2": sum(1 for v in grades.values() if v >= 2),
        "error": error, "latency_ms": latency_ms, "n_shown": len(shown), "shown": shown,
        "relevant_shown": [u for u in shown if u in rel],
        "abstained": abstained, "hedged": hedged, "flagged": flagged,
        "warnings": warnings[:5], "message": message[:300],
    }
    # --- релевантность (только ответимые с непустым золотом)
    if q["answerable"] and rel:
        r["ndcg@10"] = M.ndcg_at_k(shown, grades, 10)
        r["ndcg@3"] = M.ndcg_at_k(shown, grades, 3)
        r["p@3"] = M.precision_at_k(shown, rel, 3)
        r["p@10"] = M.precision_at_k(shown, rel, 10)
        r["top3_clean"] = M.top_k_clean(shown, rel, 3)
        r["recall@10"] = M.recall_at_k(shown, rel, 10)
        r["mrr"] = M.reciprocal_rank(shown, rel)
        r["map@10"] = M.average_precision_at_k(shown, rel, 10)
    # --- нарушения условий (по сырым полям, на всех запросах с выдачей)
    viol = [constraint_violations(u, q, cat) for u in shown]
    r["violations"] = viol
    r["cvr@10"] = M.constraint_violation_rate(viol, 10)
    r["cvr@3"] = M.constraint_violation_rate(viol, 3)
    r["unverifiable@10"] = M.unverifiable_rate(viol, 10)
    r["not_in_catalog"] = sum(1 for u in shown if u not in cat)
    # --- нехватка данных / «мало»
    need_warn = bool(q.get("expect_warning")) or (q["answerable"] and 0 < len(rel) < 3)
    r["need_warning"] = need_warn
    # --- стратегия
    strategy = _g(plan, "strategy")
    r["strategy"] = strategy
    su = trace.get("semantic_used") if isinstance(trace, dict) else None
    r["semantic_used"] = bool(su) if su is not None else (strategy in ("semantic", "hybrid"))
    # --- разбор условий
    pred_atoms = constraints_to_atoms(_g(plan, "constraints"))
    gold_atoms = constraints_to_atoms(q.get("expected_constraints") or {})
    pred_atoms, gold_atoms = atoms_match(pred_atoms, gold_atoms)
    p, rc, f = M.set_prf(pred_atoms, gold_atoms)
    r.update({"parse_p": p, "parse_r": rc, "parse_f1": f,
              "parse_missing": sorted(map(str, gold_atoms - pred_atoms)),
              "parse_extra": sorted(map(str, pred_atoms - gold_atoms))})
    r["_atoms"] = ([list(a) for a in pred_atoms], [list(a) for a in gold_atoms])
    if q.get("sort"):
        ps = _g(_g(plan, "constraints"), "sort")
        r["sort_ok"] = float(ps == q["sort"])
        # year_desc/year_asc — по году выхода (year_from), как сортирует агент (docs/EVAL.md,
        # «Изменения в eval»)
        key = {"rating": lambda x: x.rating, "year_desc": lambda x: x.year_from,
               "year_asc": lambda x: x.year_from}[q["sort"]]
        vals = [key(cat[u]) if u in cat else None for u in shown]
        r["sort_compliance"] = M.sort_compliance(vals, descending=q["sort"] != "year_asc")
    # --- разнообразие
    recs = [cat[u] for u in shown if u in cat]
    r["ils@10"] = M.intra_list_similarity([x.labels for x in recs], 10)
    r["uniq_country@10"] = M.unique_ratio([x.country for x in recs], 10)
    r["dup_rate@10"] = M.duplicate_rate([norm_title(x.title) for x in recs], 10)
    # --- объяснения
    exp_types = expected_condition_types(q.get("expected_constraints"))
    n_reasons = n_grounded = n_claims = n_claims_ok = 0
    n_explained = n_enriched = n_fidel = 0
    cov = []
    bad_reasons = []
    for h in hits[:k]:
        it = _g(h, "item")
        rec = cat.get(str(_g(it, "uid", "")))
        reasons = list(_g(h, "reasons", []) or [])
        mt = list(_g(h, "matched_terms", []) or [])
        mentions: set = set()
        has_main, has_enrich = False, False
        for rs in reasons:
            v = verify_reason(rs, rec, mt)
            mentions |= v["mentions"]
            for _, ok in v["claims"]:
                if ok is not None:
                    n_claims += 1
                    n_claims_ok += int(ok)
            if v["caveat"]:
                continue
            has_main = True
            n_reasons += 1
            ok = v["has_source"] and v["grounded"] is not False
            n_grounded += int(ok)
            if not ok and len(bad_reasons) < 5:
                bad_reasons.append({"uid": _g(it, "uid"), "text": str(_g(rs, "text", ""))[:160],
                                    "source": _g(rs, "source"), "claims": v["claims"]})
            src = str(_g(rs, "source", "") or "")
            url = _g(rs, "url")
            if src.startswith("enrich") and url and str(url).startswith("http") and v["grounded"] is not False:
                has_enrich = True
        n_explained += int(has_main)
        n_enriched += int(has_enrich)
        fid = item_fidelity(it, rec)
        n_fidel += int(all(fid.values()))
        if exp_types:
            cov.append(len(mentions & exp_types) / len(exp_types))
    nh = len(hits[:k])
    r["grounding_rate"] = (n_grounded / n_reasons) if n_reasons else (0.0 if nh else None)
    r["claim_accuracy"] = (n_claims_ok / n_claims) if n_claims else None
    r["explained_hit_share"] = (n_explained / nh) if nh else None
    r["enriched_hit_share"] = (n_enriched / nh) if nh else None
    r["fidelity"] = (n_fidel / nh) if nh else None
    r["condition_coverage"] = M.nanmean(cov) if cov else None
    r["bad_reasons"] = bad_reasons
    return r


# ---------------------------------------------------------------------------
# Агрегирование
# ---------------------------------------------------------------------------
MEAN_KEYS = ["ndcg@10", "ndcg@3", "p@3", "p@10", "top3_clean", "recall@10", "mrr", "map@10",
             "cvr@10", "cvr@3", "unverifiable@10", "parse_f1", "parse_p", "parse_r", "sort_ok",
             "sort_compliance", "ils@10", "uniq_country@10", "dup_rate@10", "grounding_rate",
             "claim_accuracy", "explained_hit_share", "enriched_hit_share", "fidelity",
             "condition_coverage"]


def aggregate(rows: list[dict]) -> dict:
    s: dict[str, Any] = {"n": len(rows)}
    for key in MEAN_KEYS:
        s[key] = M.nanmean(r.get(key) for r in rows)
    s["n_relevance"] = sum(1 for r in rows if r.get("ndcg@10") is not None)
    ans = [r for r in rows if r["answerable"]]
    s["coverage"] = M.coverage([r["n_shown"] for r in rows])
    s["coverage_answerable"] = M.coverage([r["n_shown"] for r in ans]) if ans else None
    ab = M.abstention_metrics([r["answerable"] for r in rows], [r["abstained"] for r in rows],
                              [r["hedged"] for r in rows])
    s.update({"abstention_score": ab["abstention_score"], "abstain_f1": ab["abstain_f1"],
              "honest_empty_rate": ab["honest_empty_rate"], "false_refusal_rate": ab["false_refusal_rate"],
              "abstain_precision": ab["abstain_precision"], "n_unanswerable": ab["n_unanswerable"]})
    nw = [r for r in rows if r["need_warning"]]
    s["warn_recall"] = (sum(r["flagged"] or r["abstained"] for r in nw) / len(nw)) if nw else None
    clean = [r for r in rows if r["answerable"] and not r["need_warning"] and r["gold_n"] >= 10]
    s["warn_noise_rate"] = (sum(r["flagged"] for r in clean) / len(clean)) if clean else None
    rc = M.routing_confusion([r["expected_strategy"] for r in rows], [r["strategy"] for r in rows])
    s["routing_acc"] = rc["accuracy"]
    s["routing_macro_f1"] = rc["macro_f1"]
    s["routing_confusion"] = rc
    sc = M.semantic_call_stats([r["expected_strategy"] for r in rows], [r["semantic_used"] for r in rows])
    s["semantic_actual_rate"] = sc["actual_rate"]
    s["semantic_ideal_rate"] = sc["ideal_rate"]
    s["semantic_unnecessary_rate"] = sc["unnecessary_rate"]
    s["semantic_missed_rate"] = sc["missed_rate"]
    s["semantic_cost_ratio"] = sc["cost_ratio"]
    pairs = [(set(map(tuple, r["_atoms"][0])), set(map(tuple, r["_atoms"][1]))) for r in rows]
    mp = M.micro_prf(pairs)
    s["parse_micro_f1"] = mp["f1"]
    s["parse_by_field"] = {f: round(v["f1"], 3) for f, v in M.per_field_prf(pairs).items()}
    s["violations_by_field"] = M.violations_by_field([r["violations"] for r in rows])
    s["not_in_catalog"] = sum(r["not_in_catalog"] for r in rows)
    s["error_rate"] = sum(1 for r in rows if r["error"]) / len(rows) if rows else None
    lat = M.latency_percentiles([r["latency_ms"] for r in rows if not r["error"]])
    s["latency_p50_ms"], s["latency_p95_ms"] = lat["p50"], lat["p95"]
    return s


def summarize(rows: list[dict]) -> dict:
    out = {"overall": aggregate(rows)}
    out["overall"]["baseline_score"] = M.baseline_score(out["overall"])
    by_type = defaultdict(list)
    by_src = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
        by_src[r["gold_source"].split("+")[0]].append(r)
    out["by_type"] = {t: aggregate(by_type[t]) for t in TYPE_ORDER if t in by_type}
    out["by_gold_source"] = {s_: {k: v for k, v in aggregate(rs).items()
                                  if k in ("n", "n_relevance", "ndcg@10", "p@3", "top3_clean", "recall@10",
                                           "cvr@10")}
                             for s_, rs in by_src.items()}
    return out


# ---------------------------------------------------------------------------
# Печать
# ---------------------------------------------------------------------------
def _f(x, w=6, pct=False):
    if x is None:
        return "—".rjust(w)
    return f"{x:.3f}".rjust(w)


TABLE_COLS = [("nDCG10", "ndcg@10"), ("P@3", "p@3"), ("T3cln", "top3_clean"), ("R@10", "recall@10"),
              ("MRR", "mrr"), ("CVR10", "cvr@10"), ("Cover", "coverage"), ("Route", "routing_acc"),
              ("ParsF1", "parse_f1"), ("Ground", "grounding_rate"), ("CondCv", "condition_coverage"),
              ("ILS", "ils@10")]


def print_table(summary: dict, name: str = "") -> None:
    head = f"{'type':<10}{'n':>4}" + "".join(f"{c:>8}" for c, _ in TABLE_COLS)
    print(f"\n== {name} ==")
    print(head)
    print("-" * len(head))
    for t, s in list(summary["by_type"].items()) + [("ALL", summary["overall"])]:
        if t == "ALL":
            print("-" * len(head))
        print(f"{t:<10}{s['n']:>4}" + "".join(_f(s.get(k), 8) for _, k in TABLE_COLS))
    o = summary["overall"]
    bs = o["baseline_score"]
    print(f"\nAbstention: score={_f(o['abstention_score'],5)} F1={_f(o['abstain_f1'],5)} "
          f"honest_empty={_f(o['honest_empty_rate'],5)} false_refusal={_f(o['false_refusal_rate'],5)} "
          f"warn_recall={_f(o['warn_recall'],5)} warn_noise={_f(o['warn_noise_rate'],5)}")
    print(f"Semantic calls: actual={_f(o['semantic_actual_rate'],5)} ideal={_f(o['semantic_ideal_rate'],5)} "
          f"unnecessary={_f(o['semantic_unnecessary_rate'],5)} missed={_f(o['semantic_missed_rate'],5)} "
          f"cost_ratio={_f(o['semantic_cost_ratio'],5)}")
    print(f"Explanations: grounding={_f(o['grounding_rate'],5)} claim_acc={_f(o['claim_accuracy'],5)} "
          f"explained={_f(o['explained_hit_share'],5)} enriched={_f(o['enriched_hit_share'],5)} "
          f"fidelity={_f(o['fidelity'],5)}")
    print(f"Prototype: errors={_f(o['error_rate'],5)} latency p50={o['latency_p50_ms'] or 0:.0f}ms "
          f"p95={o['latency_p95_ms'] or 0:.0f}ms not_in_catalog={o['not_in_catalog']}")
    print("Gold source:", {k: (v["n"], None if v["p@3"] is None else round(v["p@3"], 3))
                           for k, v in summary["by_gold_source"].items()})
    comps = " ".join(f"{c.split('_')[0]}={v:.2f}" for c, v in bs["components"].items())
    print(f"BASELINE SCORE = {bs['score']:.1f}/100  [{comps}]  (≈{bs['jury_equiv_30']:.1f}/30)")


# ---------------------------------------------------------------------------
# Сравнение экспериментов
# ---------------------------------------------------------------------------
COMPARE_KEYS = ["ndcg@10", "p@3", "top3_clean", "recall@10", "mrr", "map@10", "cvr@10",
                "abstention_score", "abstain_f1", "false_refusal_rate", "warn_recall", "routing_acc",
                "semantic_actual_rate", "semantic_unnecessary_rate", "semantic_missed_rate", "parse_f1",
                "coverage_answerable", "ils@10", "dup_rate@10", "grounding_rate", "claim_accuracy",
                "condition_coverage", "enriched_hit_share", "fidelity", "error_rate", "latency_p50_ms",
                "latency_p95_ms"]
NEUTRAL = {"semantic_actual_rate"}  # «лучше» = ближе к semantic_ideal_rate, а не больше/меньше
LOWER_IS_BETTER = {"cvr@10", "false_refusal_rate", "semantic_unnecessary_rate", "semantic_missed_rate",
                   "ils@10", "dup_rate@10", "error_rate", "latency_p50_ms", "latency_p95_ms"}
METHOD_DIFFERENCES = {"agent", "code_revision", "agent_code_sha256", "index_sha256"}
JUDGE_FILES = ("run_eval.py", "metrics.py", "gold.py", "checks.py", "catalog.py")


def _file_hash(path):
    path = Path(path)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def comparison_identity(split, k, queries, agent_spec):
    root = Path(__file__).resolve().parent.parent
    index = Path(os.environ.get("IVI_EVAL_SCENES", root / "data/scenes.db"))
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    deps = sorted((d.metadata.get("Name", ""), d.version) for d in importlib.metadata.distributions())
    return {
        "version": 2, "split": split, "k": k, "query_ids": [q["id"] for q in queries], "agent": agent_spec,
        "queries_sha256": _file_hash(root / "eval/queries.jsonl"),
        "qrels_sha256": _file_hash(root / "eval/qrels.jsonl"),
        "catalog_sha256": _file_hash(root / "data/ivi.db"),
        "data_sha256": {p.name: _file_hash(p) for p in sorted((root / "data").iterdir())
                        if p.is_file() and p.suffix in {".jsonl", ".csv"}},
        "index_sha256": (_file_hash(index) if agent_spec == "eval.seans:SeansAgent" else "not_used"
                         if agent_spec.startswith("baseline:") or agent_spec == "ivi_agent.agent:Agent" else None),
        "judge_sha256": {name: _file_hash(root / "eval" / name) for name in JUDGE_FILES},
        "code_revision": revision,
        "agent_code_sha256": ({"ivi_agent/" + p.name: _file_hash(p) for p in sorted((root / "ivi_agent").glob("*.py"))}
                              | {"eval/" + name: _file_hash(root / "eval" / name) for name in ("seans.py", "baselines.py")}),
        "python": sys.version,
        "dependencies_sha256": hashlib.sha256(json.dumps(deps).encode()).hexdigest(),
    }


def validate_comparable(a, b, allowed_differences=(), note=None):
    ia, ib = a.get("meta", {}).get("comparison_identity"), b.get("meta", {}).get("comparison_identity")
    if not ia or not ib:
        raise ValueError("Отчёт не содержит данных для проверки сопоставимости; выполните оба прогона заново")
    required = {"version", "split", "k", "query_ids", "agent", "queries_sha256", "qrels_sha256", "catalog_sha256", "data_sha256", "index_sha256", "judge_sha256", "code_revision", "agent_code_sha256", "python", "dependencies_sha256"}
    if not required <= ia.keys() or not required <= ib.keys():
        raise ValueError("Неполные данные для проверки сопоставимости")
    if any(ia.get(key) is None or ib.get(key) is None for key in required):
        raise ValueError("Неизвестны обязательные данные для проверки сопоставимости")
    allowed = set(allowed_differences)
    if allowed - METHOD_DIFFERENCES:
        raise ValueError("Нельзя разрешить изменение входов или методики судьи: " + ", ".join(sorted(allowed - METHOD_DIFFERENCES)))
    if allowed and (not isinstance(note, str) or not note.strip()):
        raise ValueError("Для разрешённых различий метода требуется непустое описание")
    mismatch = {key for key in required if ia[key] != ib[key]}
    unexpected = mismatch - allowed
    if unexpected:
        raise ValueError("Несопоставимые прогоны: " + ", ".join(sorted(unexpected)))
    unused = allowed - mismatch
    if unused:
        raise ValueError("Заявленные различия отсутствуют: " + ", ".join(sorted(unused)))
    for report, identity in ((a, ia), (b, ib)):
        if [row["id"] for row in report.get("per_query", [])] != identity["query_ids"]:
            raise ValueError("Список запросов не соответствует метаданным")
    return sorted(mismatch)


def compare(a_path: str, b_path: str, top: int = 10, allowed_differences=(), note=None) -> None:
    A, B = (json.load(open(p, encoding="utf-8")) for p in (a_path, b_path))
    differences = validate_comparable(A, B, allowed_differences, note)
    na, nb = A["meta"]["name"], B["meta"]["name"]
    oa, ob = A["summary"]["overall"], B["summary"]["overall"]
    print(f"A = {na}\nB = {nb}")
    if differences:
        print(f"Изменение метода: {note.strip()}")
        for key in differences:
            old, new = A["meta"]["comparison_identity"][key], B["meta"]["comparison_identity"][key]
            if isinstance(old, dict) and isinstance(new, dict):
                for name in sorted(old.keys() | new.keys()):
                    if old.get(name) != new.get(name):
                        print(f"  {key}.{name}: {old.get(name)} -> {new.get(name)}")
            else:
                print(f"  {key}: {old} -> {new}")
    print(f"{'metric':<28}{'A':>12}{'B':>12}{'delta':>10}")
    sa, sb = oa["baseline_score"]["score"], ob["baseline_score"]["score"]
    print(f"{'BASELINE SCORE':<28}{sa:>12.2f}{sb:>12.2f}{sb - sa:>+10.2f}")
    for c in oa["baseline_score"]["components"]:
        va, vb = oa["baseline_score"]["components"][c], ob["baseline_score"]["components"][c]
        print(f"  {c:<26}{va:>12.3f}{vb:>12.3f}{vb - va:>+10.3f}")
    for k in COMPARE_KEYS:
        va, vb = oa.get(k), ob.get(k)
        if va is None and vb is None:
            continue
        d = None if (va is None or vb is None) else vb - va
        mark = ""
        if d is not None and abs(d) > 1e-9 and k not in NEUTRAL:
            better = (d < 0) if k in LOWER_IS_BETTER else (d > 0)
            mark = " ↑" if better else " ↓"
        print(f"{k:<28}{_f(va, 12)}{_f(vb, 12)}{('—' if d is None else f'{d:+.3f}'):>10}{mark}")
    print("\nP@3 / nDCG@10 по типам:")
    for t in TYPE_ORDER:
        ta, tb = A["summary"]["by_type"].get(t), B["summary"]["by_type"].get(t)
        if not ta or not tb:
            continue
        print(f"  {t:<10} P@3 {_f(ta.get('p@3'))} -> {_f(tb.get('p@3'))}   "
              f"nDCG {_f(ta.get('ndcg@10'))} -> {_f(tb.get('ndcg@10'))}   "
              f"CVR {_f(ta.get('cvr@10'))} -> {_f(tb.get('cvr@10'))}")
    qa = {r["id"]: r for r in A["per_query"]}
    diffs = []
    for r in B["per_query"]:
        o = qa.get(r["id"])
        if not o:
            continue
        da = (r.get("ndcg@10") or 0) - (o.get("ndcg@10") or 0)
        dc = (o.get("cvr@10") or 0) - (r.get("cvr@10") or 0)
        dz = float(r["abstained"] == (not r["answerable"])) - float(o["abstained"] == (not o["answerable"]))
        diffs.append((da + dc + dz, r["id"], r["query"], da, dc, dz))
    diffs.sort()
    print(f"\nХудшие изменения (Δ nDCG + Δ(−CVR) + Δ abstain-ok), top {top}:")
    for s_, i, qtext, da, dc, dz in diffs[:top]:
        if s_ < 0:
            print(f"  {i:<5}{s_:+.2f}  nDCG{da:+.2f} CVR{-dc:+.2f} abst{dz:+.0f}  {qtext}")
    print(f"Лучшие изменения:")
    for s_, i, qtext, da, dc, dz in diffs[::-1][:top]:
        if s_ > 0:
            print(f"  {i:<5}{s_:+.2f}  nDCG{da:+.2f} CVR{-dc:+.2f} abst{dz:+.0f}  {qtext}")


# ---------------------------------------------------------------------------
def _jsonable(x):
    if is_dataclass(x):
        return asdict(x)
    if isinstance(x, set):
        return sorted(x)
    return str(x)


def run(agent_spec: str, split: str, k: int, out: Optional[str], name: Optional[str],
        types: Optional[list[str]] = None, limit: Optional[int] = None, quiet: bool = False) -> dict:
    cat = load_catalog()
    qs = load_queries(split=split)
    if types:
        qs = [q for q in qs if q["type"] in types]
    if limit:
        qs = qs[:limit]
    if agent_spec.startswith("baseline:"):
        from eval.baselines import BASELINES
        agent = BASELINES[agent_spec.split(":", 1)[1]]()
    else:
        agent = load_agent(agent_spec)
    rows = []
    for q in qs:
        err, resp = None, None
        t0 = time.perf_counter()
        try:
            resp = agent.search(q["query"], k=k)
        except Exception as e:  # прототип не должен падать — считаем ошибку
            err = f"{type(e).__name__}: {e}"
            if not quiet:
                traceback.print_exc(limit=2)
        ms = (time.perf_counter() - t0) * 1000.0
        rows.append(evaluate_query(q, resp, ms, err, k, cat))
    summary = summarize(rows)
    name = name or (os.path.splitext(os.path.basename(out))[0] if out else agent_spec)
    result = {
        "meta": {"name": name, "agent": agent_spec, "split": split, "k": k, "n": len(rows),
                 "types": types, "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
                 "comparison_identity": comparison_identity(split, k, qs, agent_spec)},
        "summary": summary,
        "per_query": rows,
    }
    if not quiet:
        print_table(summary, f"{name} [{split}, n={len(rows)}]")
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=1, default=_jsonable)
        if not quiet:
            print(f"\nсохранено: {out}")
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Бенчмарк агента подбора фильмов/сериалов")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--out", help="путь JSON с результатами (eval/results/<name>.json)")
    ap.add_argument("--name", help="имя эксперимента (по умолчанию — из --out)")
    ap.add_argument("--agent", default="ivi_agent.agent:Agent", help="module:factory")
    ap.add_argument("--baseline", choices=["random", "popularity", "keyword", "constraints-only",
                                           "oracle-filter"], help="эталонный ориентир вместо агента")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--types", nargs="*", help="только эти типы запросов")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"))
    ap.add_argument("--allow-method-difference", nargs="+", choices=sorted(METHOD_DIFFERENCES), default=[],
                    help="Явно перечислить различающиеся агент, ревизию, код агента и/или индекс")
    ap.add_argument("--comparison-note", help="Описание запланированного изменения метода")
    args = ap.parse_args(argv)
    if args.compare:
        try:
            compare(*args.compare, allowed_differences=args.allow_method_difference, note=args.comparison_note)
        except ValueError as e:
            print(str(e), file=sys.stderr)
            return 2
        return 0
    spec = f"baseline:{args.baseline}" if args.baseline else args.agent
    try:
        run(spec, args.split, args.k, args.out, args.name, args.types, args.limit)
    except (ImportError, AttributeError) as e:
        print(f"Не удалось загрузить агента {spec!r}: {e}\n"
              f"Укажите --agent module:factory или --baseline random|popularity|keyword|"
              f"constraints-only|oracle-filter", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
