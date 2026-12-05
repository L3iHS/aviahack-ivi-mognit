"""Эпизоды сериалов (только compilation из data/ivi.db) -> data/ivi_scrape/episodes/series/<id>.md

Запуск: python3 -I scripts/ivi_scrape/fetch_episodes.py [--limit N]
Докачка: пропускает тайтлы, для которых файл уже есть (done()).
"""
import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import client  # noqa: E402

DATASET = "episodes"
CHUNK = 100
MAX_ALL = 1000  # больше этого числа серий: только первые 100, truncated: true


def q(s):
    return '"' + str(s).replace("\\", "\\\\").replace('"', '\\"') + '"'


def clean(s):
    return (s or "").replace("\r\n", "\n").replace("\r", "\n").strip()


def fetch_season(cid, season, total):
    eps, start = [], 0
    while start < total:
        r = client.get("videofromcompilation/v7", id=cid, season=season,
                       **{"from": start, "to": start + CHUNK - 1})
        if not r:
            break
        eps += [e for e in r if e.get("season") == season]
        if len(r) < CHUNK:
            break
        start += CHUNK
    return eps


def process(item):
    kind, cid, title = item
    if client.done(DATASET, kind, cid):
        return None
    c = client.info(kind, cid)
    if not c:
        return None
    seasons = sorted(c.get("seasons") or [])
    per = {int(k): v for k, v in (c.get("seasons_content_total") or {}).items()}
    total = c.get("total_contents") or sum(per.values())
    truncated = total > MAX_ALL
    sdesc = c.get("seasons_description") or {}
    body, n = [], 0
    for s in seasons:
        cnt = per.get(s, CHUNK)
        if truncated:
            cnt = min(cnt, CHUNK - n)
            if cnt <= 0:
                break
        eps = fetch_season(cid, s, cnt)
        if truncated:
            eps = eps[:cnt]
        if not eps:
            continue
        n += len(eps)
        body.append(f"## Сезон {s}\n")
        d = clean(sdesc.get(str(s)))
        if d:
            body.append(d + "\n")
        for e in eps:
            loc = (e.get("localizations") or [{}])[0]
            dur = loc.get("duration")
            mins = f", {round(dur / 60)} мин" if dur else ""
            body.append(f"### Серия {e.get('episode')}: {clean(e.get('title'))}\n")
            body.append(f"- id эпизода на Иви: {e.get('id')}{mins}\n")
            desc = clean(e.get("description"))
            if desc:
                body.append(desc + "\n")
    if not n:
        return None
    head = ["---", f"id: {cid}", f"kind: {kind}", f"title: {q(title)}",
            f"source_url: https://www.ivi.ru/watch/{cid}",
            f"seasons_count: {len(seasons)}", f"total_contents: {total}",
            f"episodes_saved: {n}"]
    if truncated:
        head.append("truncated: true")
    head += [f"fetched_at: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
             "---", "", f"# {title}", ""]
    client.out_path(DATASET, kind, cid).write_text("\n".join(head + body), encoding="utf-8")
    return cid


def write_index(items):
    d = client.OUT / DATASET / "series"
    rows = []
    for kind, cid, title in items:
        p = d / f"{cid}.md"
        if p.exists():
            cnt = next((int(l.split(": ")[1]) for l in p.read_text(encoding="utf-8").split("\n", 12)
                        if l.startswith("episodes_saved:")), 0)
            rows.append((kind, cid, title, cnt))
    with open(client.OUT / DATASET / "INDEX.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kind", "id", "title", "count"])
        w.writerows(rows)
    return len(rows)


if __name__ == "__main__":
    items = [t for t in client.titles() if t[0] == "series"]
    if "--limit" in sys.argv:
        items = items[: int(sys.argv[sys.argv.index("--limit") + 1])]
    with ThreadPoolExecutor(4) as ex:
        for i, r in enumerate(ex.map(process, items)):
            if i % 100 == 0:
                print(i, r, flush=True)
    print("index rows:", write_index(items))
