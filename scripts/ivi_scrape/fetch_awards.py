"""Награды и номинации -> data/ivi_scrape/awards/<movie|series>/<id>.md

Только тайтлы из data/ivi.db с has_awards = true (карточка info(kind, id)).
Источник: video/awards/v5?id=ID (награда, номинация, год, победитель, id персон).
awards/v5 отдаёт общий справочник из 25 премий, одинаковый для любого id,
поэтому не используется.
Запуск: python3 -I scripts/ivi_scrape/fetch_awards.py [--limit N]
"""
import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import client  # noqa: E402

DATASET = "awards"


def q(s):
    return '"' + str(s).replace("\\", "\\\\").replace('"', '\\"') + '"'


def process(item):
    kind, iid, title = item
    if client.done(DATASET, kind, iid):
        return None
    c = client.info(kind, iid)
    if not c or not c.get("has_awards"):
        return None
    rows = client.get("video/awards/v5", id=iid)
    if not rows:
        return None
    rows = sorted(rows, key=lambda r: (-(r.get("year") or 0), r.get("award_title") or "",
                                       not r.get("is_winner"), r.get("nomination_title") or ""))
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = ["---", f"id: {iid}", f"kind: {kind}", f"title: {q(title)}",
           f"source_url: https://www.ivi.ru/watch/{iid}", f"awards_count: {len(rows)}",
           f"winners_count: {sum(1 for r in rows if r.get('is_winner'))}",
           f"fetched_at: {now}", "---", "", f"# Награды: {title}", ""]
    cur = None
    for r in rows:
        key = (r.get("award_title"), r.get("year"))
        if key != cur:
            cur = key
            if out[-1] != "":
                out.append("")
            out += [f"## {r.get('award_title')}, {r.get('year')}", ""]
        status = "победа" if r.get("is_winner") else "номинация"
        pers = r.get("persons") or []
        ptxt = "; id персон на Иви: " + ", ".join(map(str, pers)) if pers else ""
        out.append(f"- {r.get('nomination_title')}: {status}{ptxt}")
    out.append("")
    client.out_path(DATASET, kind, iid).write_text("\n".join(out), encoding="utf-8")
    return iid


def write_index(items):
    rows = []
    for kind, iid, title in items:
        p = client.OUT / DATASET / kind / f"{iid}.md"
        if p.exists():
            cnt = next((int(l.split(": ")[1]) for l in p.read_text(encoding="utf-8").split("\n", 9)
                        if l.startswith("awards_count:")), 0)
            rows.append((kind, iid, title, cnt))
    with open(client.OUT / DATASET / "INDEX.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kind", "id", "title", "count"])
        w.writerows(rows)
    return len(rows)


if __name__ == "__main__":
    items = client.titles()
    if "--limit" in sys.argv:
        items = items[: int(sys.argv[sys.argv.index("--limit") + 1])]
    with ThreadPoolExecutor(4) as ex:
        for i, r in enumerate(ex.map(process, items)):
            if i % 200 == 0:
                print(i, r, flush=True)
    print("index rows:", write_index(items))
