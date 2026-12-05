"""Описания и метаданные тайтлов Иви -> data/ivi_scrape/{description,meta}/<kind>/<id>.md.

Запуск: python -I scripts/ivi_scrape/fetch_description_meta.py [--limit N]
Докачка: пропускает тайтлы, у которых есть оба файла. Если API ничего не вернул,
файлы не создаются, id попадает в INDEX.csv как missing.
"""
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import client  # noqa: E402

DESC, META = "description", "meta"
q = lambda v: json.dumps(v, ensure_ascii=False)


def head(d, kind, i, title, now):
    return ["---", f"id: {i}", f"kind: {kind}", f"title: {q(d.get('title') or title)}",
            f"source_url: {q(d.get('share_link'))}", f"fetched_at: {now}"]


def write_desc(d, kind, i, title, now):
    desc = (d.get("description") or "").strip()
    syn = (d.get("synopsis") or "").strip()
    h = head(d, kind, i, title, now)
    if not desc:
        h.append("empty: true")
    h.append("---")
    body = ["", "## description", "", desc if desc else "(empty: API вернул пустое описание)",
            "", "## synopsis", "", syn if syn else "(empty)"]
    sd = d.get("seasons_description")
    if kind == "series" and sd:
        body += ["", "## seasons_description"]
        for s in sorted(sd, key=lambda x: int(x) if str(x).isdigit() else 0):
            body += ["", f"### Сезон {s}", "", (sd[s] or "").strip() or "(empty)"]
    client.out_path(DESC, kind, i).write_text("\n".join(h + body) + "\n", encoding="utf-8")
    return len(desc)


def write_meta(d, kind, i, title, now):
    rat = (d.get("rating") or {}).get("ready") or {}
    trailers = [{"title": a.get("title"), "type": a.get("data_type"), "duration": a.get("duration"),
                 "preview": a.get("preview"),
                 "files": {x.get("content_format"): x.get("url") for x in (a.get("files") or [])}}
                for a in (d.get("additional_data") or [])
                if "trailer" in str(a.get("data_type", "")).lower()]
    f = {
        "orig_title": d.get("orig_title"),
        "release_date": d.get("release_date"),
        "year": d.get("year"),
        "years": d.get("years"),
        "duration_minutes": d.get("duration_minutes"),
        "seasons_count": d.get("seasons_count"),
        "total_contents": d.get("total_contents"),
        "kp_rating": d.get("kp_rating"),
        "imdb_rating": d.get("imdb_rating"),
        "kp_id": d.get("kp_id"),
        "ivi_rating_10": d.get("ivi_rating_10"),
        "ivi_rating_10_count": d.get("ivi_rating_10_count") or rat.get("votes"),
        "restrict": d.get("restrict"),
        "country_id": d.get("country"),
        "has_awards": d.get("has_awards"),
        "artists": d.get("artists"),
        "beerkas_tones": [t.get("title") for t in ((d.get("beerkas") or {}).get("tones") or [])],
        "shields": [s.get("name") for s in (d.get("shields") or [])],
        "trailers": trailers,
    }
    lines = head(d, kind, i, title, now)
    lines += [f"{k}: {q(v)}" for k, v in f.items() if v not in (None, [], "")]
    lines.append("---")
    client.out_path(META, kind, i).write_text("\n".join(lines) + "\n", encoding="utf-8")


def work(t):
    kind, i, title = t
    if client.done(DESC, kind, i) and client.done(META, kind, i):
        return
    d = client.info(kind, i)
    if not d or not isinstance(d, dict):
        return
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    write_desc(d, kind, i, title, now)
    write_meta(d, kind, i, title, now)


def build_index(ts):
    rows, got, empty, missing = [], 0, 0, 0
    for kind, i, title in ts:
        p = client.OUT / DESC / kind / f"{i}.md"
        if p.exists():
            txt = p.read_text(encoding="utf-8")
            body = txt.split("## description\n\n", 1)[1].split("\n\n## synopsis", 1)[0]
            n = 0 if "\nempty: true\n" in txt.split("---", 2)[1] + "\n" else len(body)
            got += 1
            empty += n == 0
            rows.append((kind, i, title, n))
        else:
            missing += 1
            rows.append((kind, i, title, "missing"))
    with open(client.OUT / DESC / "INDEX.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["kind", "id", "title", "chars"])
        w.writerows(rows)
    return got, empty, missing


if __name__ == "__main__":
    ts = client.titles()
    if "--limit" in sys.argv:
        ts = ts[: int(sys.argv[sys.argv.index("--limit") + 1])]
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(work, ts))
    got, empty, missing = build_index(ts)
    print(f"total={len(ts)} got={got} empty={empty} missing={missing}")
