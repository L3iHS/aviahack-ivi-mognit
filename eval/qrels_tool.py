"""Работа с eval/qrels.jsonl — оценками релевантности (uid, query_id, grade 0/1/2, annotator, source).

    python3 -m eval.qrels_tool silver                      # пересобрать silver-строки из regex
    python3 -m eval.qrels_tool pool eval/results/a.json eval/results/b.json [--depth 10]
                                                           # -> eval/pool_todo.jsonl для ручной разметки
    python3 -m eval.qrels_tool merge eval/pool_todo.jsonl  # перенести размеченные строки в qrels.jsonl
    python3 -m eval.qrels_tool stats

Происхождение строки — поле annotator/source:
  annotator="regex-silver", source="auto:regex"     — автоматическое серебро (игнорируется при
                                                      подсчёте: silver всегда пересчитывается из queries.jsonl);
  annotator="<имя>", source="manual:pool:<runs>"    — ручная оценка по пулу выдач (перекрывает silver);
  annotator="expert:<имя>", source="manual:expert"  — экспертная оценка.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from eval.catalog import load_catalog
from eval.gold import (QRELS_PATH, computed_gold, gold_source, load_qrels, load_queries,
                       silver_grade)

HERE = os.path.dirname(os.path.abspath(__file__))
POOL_PATH = os.path.join(HERE, "pool_todo.jsonl")
SILVER_MAX = 300  # не выгружаем silver для запросов с огромным пулом (настроение) — считается на лету


def _write(path: str, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _is_auto(r: dict) -> bool:
    return str(r.get("annotator", "")).startswith("regex-") or str(r.get("source", "")).startswith("auto")


def cmd_silver(_args) -> None:
    cat = load_catalog()
    manual = [r for r in load_qrels() if not _is_auto(r)]
    rows = list(manual)
    n_q = 0
    for q in load_queries():
        if not gold_source(q).startswith("silver"):
            continue
        g = computed_gold(q, cat)
        if len(g) > SILVER_MAX:
            continue
        n_q += 1
        for uid in sorted(g, key=lambda u: (-g[u], u)):
            rows.append({"query_id": q["id"], "uid": uid, "grade": g[uid],
                         "annotator": "regex-silver", "source": "auto:regex",
                         "title": cat[uid].title})
    _write(QRELS_PATH, rows)
    print(f"qrels: {len(rows) - len(manual)} silver-строк по {n_q} запросам, ручных строк сохранено: {len(manual)}")


def cmd_pool(args) -> None:
    cat = load_catalog()
    qs = {q["id"]: q for q in load_queries()}
    judged = {(r["query_id"], r["uid"]) for r in load_qrels() if not _is_auto(r) and r.get("grade") is not None}
    pool: dict[tuple, set] = {}
    for path in args.results:
        res = json.load(open(path, encoding="utf-8"))
        for r in res["per_query"]:
            for uid in r["shown"][: args.depth]:
                pool.setdefault((r["id"], uid), set()).add(res["meta"]["name"])
    rows = []
    for (qid, uid), runs in sorted(pool.items()):
        if (qid, uid) in judged or uid not in cat or qid not in qs:
            continue
        q, rec = qs[qid], cat[uid]
        rows.append({"query_id": qid, "query": q["query"], "uid": uid, "title": rec.title,
                     "year": rec.year_from, "country": rec.country, "genres": list(rec.genres_raw),
                     "synopsis": rec.synopsis, "silver_grade": silver_grade(rec, q.get("silver")),
                     "grade": None, "annotator": "", "source": "manual:pool:" + ",".join(sorted(runs))})
    _write(args.out, rows)
    print(f"пул: {len(rows)} пар (query, uid) без ручной оценки -> {args.out}")


def cmd_merge(args) -> None:
    todo = [json.loads(l) for l in open(args.pool, encoding="utf-8") if l.strip()]
    done = [r for r in todo if r.get("grade") is not None and r.get("annotator")]
    keep = [r for r in todo if not (r.get("grade") is not None and r.get("annotator"))]
    qrels = load_qrels()
    key = {(r["query_id"], r["uid"], r.get("annotator")) for r in qrels}
    added = 0
    for r in done:
        k = (r["query_id"], r["uid"], r["annotator"])
        if k in key:
            continue
        qrels.append({"query_id": r["query_id"], "uid": r["uid"], "grade": int(r["grade"]),
                      "annotator": r["annotator"], "source": r.get("source", "manual"),
                      "title": r.get("title")})
        added += 1
    _write(QRELS_PATH, qrels)
    _write(args.pool, keep)
    print(f"перенесено {added} оценок; в пуле осталось {len(keep)}")


def cmd_stats(_args) -> None:
    rows = load_qrels()
    by = {}
    for r in rows:
        k = (r.get("annotator", "?"), r.get("source", "?").split(":")[0])
        by[k] = by.get(k, 0) + 1
    for k, v in sorted(by.items()):
        print(f"{k[0]:<20}{k[1]:<10}{v}")
    print("запросов:", len({r["query_id"] for r in rows}))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("silver")
    p = sub.add_parser("pool")
    p.add_argument("results", nargs="+")
    p.add_argument("--depth", type=int, default=10)
    p.add_argument("--out", default=POOL_PATH)
    m = sub.add_parser("merge")
    m.add_argument("pool", nargs="?", default=POOL_PATH)
    sub.add_parser("stats")
    a = ap.parse_args(argv)
    {"silver": cmd_silver, "pool": cmd_pool, "merge": cmd_merge, "stats": cmd_stats}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
