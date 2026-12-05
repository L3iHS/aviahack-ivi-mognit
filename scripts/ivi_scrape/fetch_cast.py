"""Состав и съёмочная группа для всех тайтлов из data/ivi.db.

Эндпоинты: video/persons/v5 (movie), compilation/persons/v5 (series);
ответ: список групп-ролей [{id,title,persons:[...]}], пагинация не нужна.
Результат: data/ivi_scrape/cast/<movie|series>/<id>.md и cast/INDEX.csv.
Докачка: готовые .md пропускаются (done()), missing-id берутся из INDEX.csv.
Запуск: python3 -I scripts/ivi_scrape/fetch_cast.py [--limit N]
"""
import csv
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import client  # noqa: E402

DS = "cast"
INDEX = client.OUT / DS / "INDEX.csv"
ENDPOINT = {"movie": "video/persons/v5", "series": "compilation/persons/v5"}
SECTIONS = [  # (заголовок, id групп ролей)
    ("Актёры", {6}),
    ("Режиссёры", {3, 64}),
    ("Сценаристы", {7}),
    ("Продюсеры", {5}),
]
lock = threading.Lock()


def q(s):
    return str(s if s is not None else "").replace("|", "\\|").replace("\n", " ").strip()


def render(kind, ivi_id, title, groups):
    used = {i for _, ids in SECTIONS for i in ids}
    secs = [(h, [g for g in groups if g["id"] in ids]) for h, ids in SECTIONS]
    secs.append(("Прочее", [g for g in groups if g["id"] not in used]))
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t = title.replace('"', '\\"')
    out = ["---", f"id: {ivi_id}", f"kind: {kind}", f'title: "{t}"',
           f"source_url: https://www.ivi.ru/watch/{ivi_id}", f"fetched_at: {ts}", "---", "",
           f"# {title}", ""]
    for h, gs in secs:
        gs = [g for g in gs if g["persons"]]
        if not gs:
            continue
        out += [f"## {h}", ""]
        for g in gs:
            if h == "Прочее" or len(gs) > 1:
                out += [f"### {g['title']}", ""]
            out += ["| Имя | Английское имя | ivi person id | kp_id | Звезда |", "|---|---|---|---|---|"]
            for p in g["persons"]:
                out.append(f"| {q(p.get('name'))} | {q(p.get('eng_title'))} | {p.get('id', '')} | "
                           f"{p.get('kp_id') or ''} | {'да' if p.get('is_star') else ''} |")
            out.append("")
    return "\n".join(out)


def work(item, rows):
    kind, ivi_id, title = item
    groups = client.get(ENDPOINT[kind], id=ivi_id)
    if groups is None:
        groups = client.get(ENDPOINT[kind], id=ivi_id)
    groups = [g for g in (groups or []) if g.get("persons")]
    ids = [p["id"] for g in groups for p in g["persons"]]
    actors = sum(len(g["persons"]) for g in groups if g["id"] == 6)
    if ids:
        client.out_path(DS, kind, ivi_id).write_text(render(kind, ivi_id, title, groups), encoding="utf-8")
    with lock:
        rows[(kind, ivi_id)] = (kind, ivi_id, title, len(set(ids)), actors)


def main():
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    rows = {}
    if INDEX.exists():
        for r in csv.DictReader(INDEX.open(encoding="utf-8")):
            rows[(r["kind"], int(r["id"]))] = (r["kind"], int(r["id"]), r["title"],
                                               int(r["people_count"]), int(r["actors_count"]))
    todo = [t for t in client.titles()
            if not client.done(DS, t[0], t[1]) and (t[0], t[1]) not in rows]
    if limit:
        todo = todo[:limit]
    print(f"to fetch: {len(todo)}", flush=True)
    with ThreadPoolExecutor(4) as ex:
        for n, _ in enumerate(ex.map(lambda t: work(t, rows), todo), 1):
            if n % 250 == 0:
                print(n, flush=True)
                save(rows)
    save(rows)


def save(rows):
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    with lock, INDEX.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "id", "title", "people_count", "actors_count"])
        for k in sorted(rows):
            w.writerow(rows[k])


if __name__ == "__main__":
    main()
