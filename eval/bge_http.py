"""Black-box BGE acceptance against the HTTP server and the original local corpus.

python -m eval.bge_http --url http://127.0.0.1:8765 [--output /tmp/bge-http.json]
Requires the repository's catalog, scrape and SRT files. Only uses the standard library.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
import re
import sqlite3
from urllib.request import Request, urlopen
from uuid import uuid4

from eval.foundation_smoke import Smoke, require

ROOT = Path(__file__).resolve().parents[1]
PLOT = "Фильм где японского министра обороны похищают в Париже, а на помощь полицейским приходит водитель такси"
SCENE = "Помню сцену, немцы сбрасывают на Брестскую крепость авиабомбу весом две тонны"
TIGERS = "На судне пасутся тигры! Джунгли развели какие!"
EPISODES = (
    ("В какой серии Фандорин узнаёт о самоубийстве наследника Кокорина в Александровском саду?",
     "c:11077", "Серия 2: Человек будущего", 197561, "Александровском саду"),
    ("В какой серии Фандорин выясняет, что покойный Кокорин оставил всё своё имущество сиротскому дому баронессы Эстер?",
     "c:11077", "Серия 3: Рулетенбург", 197562, "баронессе Эстер"),
    ("В какой серии Владимир Дудников на встрече одноклассников признаётся Ольге, что по-прежнему её любит?",
     "c:19761", "Серия 2: Серия 2", 595830, "Владимир Дудников"),
)


def normalized(text):
    return " ".join(re.sub(r"<[^>]*>", " ", html.unescape(text)).split()).casefold().replace("ё", "е")


def check_excerpt(reason, body):
    # The card can introduce the actual excerpt with a short explanatory sentence.
    text = normalized(reason["text"]).strip(" …")
    candidates = [text]
    _, separator, tail = text.partition(". ")
    if separator:
        candidates.append(tail.strip(" …"))
    require(any(len(s) >= 20 and s in normalized(body) for s in candidates),
            f"Displayed passage absent from its original source: {text!r}")


def catalog(uid):
    table, item_id = uid.split(":")
    table = {"m": "movie", "c": "compilation"}[table]
    with sqlite3.connect((ROOT / "data/ivi.db").as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        return dict(db.execute(f"SELECT * FROM {table} WHERE id=?", (item_id,)).fetchone())


def milliseconds(stamp):
    hours, minutes, seconds, millis = map(int, re.split("[:,.]", stamp))
    return ((hours * 60 + minutes) * 60 + seconds) * 1000 + millis


def check_scene(reason, uid, cue_ids, anchor, semantic):
    item = catalog(uid)
    with (ROOT / "subtitles/manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        (line, row), = [(i, r) for i, r in enumerate(csv.DictReader(stream), 2)
                        if r["ivi_id"] == str(item["id"]) and r["status"] == "saved"
                        and r["subtitle_source"] == "OpenSubtitles"]
    track = "subtitles/" + row["srt_file"]
    require(row["title"] == item["title"] and row["year"] == str(item["year"]), "Manifest title/year mismatch")
    require(reason.get("manifest_ref", "").endswith(f"subtitles/manifest.csv#L{line}"), "Manifest row mismatch")
    require(reason.get("release") == row["release"] and reason.get("source") == "subtitles:OpenSubtitles",
            "Wrong track source or release")
    raw = (ROOT / track).read_bytes()
    if semantic:
        require(reason.get("track_file") == track and reason.get("source_file") == track, "Wrong SRT file")
        require(reason.get("sha256") == hashlib.sha256(raw).hexdigest(), "SRT fingerprint mismatch")
    found, window = {}, []
    for block in re.split(r"\n\s*\n", raw.decode("utf-8-sig").replace("\r\n", "\n").strip()):
        lines = block.splitlines()
        if len(lines) < 3 or " --> " not in lines[1]:
            continue
        start, end = [milliseconds(stamp) for stamp in lines[1].split(" --> ")]
        if reason["start_ms"] <= start < end <= reason["end_ms"]:
            window.append((start, end, " ".join(lines[2:])))
            if lines[0] in cue_ids:
                found[lines[0]] = window[-1][2]
    require(set(found) == set(cue_ids), f"Reported window misses verified cues {cue_ids}")
    require(min(c[0] for c in window) == reason["start_ms"] and max(c[1] for c in window) == reason["end_ms"],
            "Reported interval does not match SRT boundaries")
    require(normalized(anchor) in normalized(" ".join(found.values()))
            and normalized(anchor) in normalized(reason["text"]), "Missing event in excerpt or reference cue")
    require(reason.get("time_label") == "время в дорожке", "Missing external-track time label")
    check_excerpt(reason, " ".join(c[2] for c in window))


def evidence(result, uid, kind):
    require(result["hits"] and result["hits"][0]["item"]["uid"] == uid,
            f"Expected {uid} first, got {[h['item']['uid'] for h in result['hits']]}")
    hit = result["hits"][0]
    require(hit["item"]["title"] == catalog(uid)["title"], "Card title differs from catalog")
    reasons = [r for r in hit["reasons"] if r.get("retrieval") == "bge-m3" and r["kind"] == kind]
    require(bool(reasons), f"Missing BGE {kind} explanation on {uid}")
    reason = reasons[0]
    require(reason.get("uid") == uid and reason.get("match_kind") == "semantic", "Incorrect evidence UID or label")
    trace = result["trace"].get("retrieval", {}).get("bge_m3", {})
    require(uid in trace.get("selected_uids", []), "Card and trace disagree about BGE selection")
    return reason


def check_plot(result):
    uid = "m:114984"
    reason = evidence(result, uid, "story")
    row = catalog(uid)
    if reason["layer"] == "card":
        require(reason["source_file"] == "data/ivi.db", "Wrong catalog pointer")
        body = row["synopsis"]
    else:
        source = "data/ivi_scrape/description/movie/114984.md"
        require(reason["layer"] == "description" and reason["source_file"] == source, "Wrong description pointer")
        body = (ROOT / source).read_text()
    require(reason["url"] == "https://www.ivi.ru/watch/114984", "Wrong film URL")
    require("министр" in normalized(reason["text"]) and "похищ" in normalized(reason["text"]), "Missing plot event")
    check_excerpt(reason, body)


def check_episode(smoke, case):
    query, uid, heading, episode_id, anchor = case
    series_id = uid.split(":")[1]
    result = smoke.post(query, k=3)
    reason = evidence(result, uid, "episode")
    source = f"data/ivi_scrape/episodes/series/{series_id}.md"
    file = (ROOT / source).read_text()
    season = file.split("\n## Сезон 1\n")[1].split("\n## ")[0]
    entry = season.split(f"\n### {heading}\n")[1].split("\n### ")[0]
    require(f"id эпизода на Иви: {episode_id}," in entry, "Independent episode ID changed")
    require(reason.get("episode_id") == episode_id and reason.get("season") == "Сезон 1"
            and reason.get("episode") == heading, "Card contains wrong episode coordinates")
    require(reason["layer"] == "episode" and reason["source_file"] == source, "Wrong episode source")
    meta = (ROOT / f"data/ivi_scrape/meta/series/{series_id}.md").read_text()
    canonical = re.search(r'^source_url: "([^"]+)"$', meta, re.M)[1]
    allowed_urls = {canonical}
    with sqlite3.connect((ROOT / "data/ivi.db").as_uri() + "?mode=ro", uri=True) as db:
        if not db.execute("SELECT 1 FROM movie WHERE id=?", (series_id,)).fetchone():
            allowed_urls.add(f"https://www.ivi.ru/watch/{series_id}")
    require(reason["url"] in allowed_urls, f"Wrong series evidence URL for {uid}: {reason['url']}")
    if len(allowed_urls) == 1:
        require(result["hits"][0]["item"]["url"] == canonical, "Series card links to a same-ID film")
    require("start_ms" not in reason and "end_ms" not in reason, "Episode description contains a fabricated time")
    require(normalized(anchor) in normalized(reason["text"]), "Displayed episode excerpt misses the event")
    check_excerpt(reason, entry)


def check_exact(smoke):
    result = smoke.ok(f'Ищу фильм с репликой «{TIGERS}»')
    hit = smoke.target(result, "m:19761")
    scenes = [r for r in hit["reasons"] if r["kind"] == "scene" and r.get("match_kind") == "exact"]
    require(bool(scenes), "Expected an exact FTS scene for the literal quote")
    require(not any(r.get("retrieval") == "bge-m3" for h in result["hits"] for r in h["reasons"]),
            "Semantic explanation leaked into literal quote result")
    check_scene(scenes[0], "m:19761", ["506"], TIGERS, semantic=False)


def check_subtitle(smoke):
    reason = evidence(smoke.post(SCENE, k=3), "m:39492", "scene")
    check_scene(reason, "m:39492", ["716", "717"], "двухтонную бомбу", semantic=True)


def check_empty(smoke, query):
    result = smoke.post(query, k=3)
    require(result["status"] == "no_results" and result["empty"] and not result["hits"], "Expected no cards")


def check_missing_quote(smoke, quote, country=None):
    query = f'{"Французский фильм" if country else "Фильм"} с дословной репликой «{quote}»'
    with (ROOT / "subtitles/manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        tracks = [r for r in csv.DictReader(stream) if r["status"] == "saved" and r["subtitle_source"] == "OpenSubtitles"
                  and (country is None or r["country"] == country)]
    require(bool(tracks), "No reference subtitle tracks")
    for row in tracks:
        raw = (ROOT / "subtitles" / row["srt_file"]).read_text(encoding="utf-8-sig")
        # A phrase can span neighbouring subtitle cues.
        cues = re.sub(r"(?m)^\s*\d+\s*\n[^\n]*-->[^\n]*\n", " ", raw)
        require(normalized(quote) not in normalized(cues), f"Negative quote found in reference {row['srt_file']}")
    check_empty(smoke, query)


def check_missing_title(smoke):
    title = "Властелин колец"
    with sqlite3.connect((ROOT / "data/ivi.db").as_uri() + "?mode=ro", uri=True) as db:
        names = {normalized(row[0]) for row in db.execute("SELECT title FROM movie UNION SELECT title FROM compilation")}
    with (ROOT / "data/ivi_original_titles.csv").open() as stream:
        names.update(normalized(row["original_title"]) for row in csv.DictReader(stream))
    require(normalized(title) not in names, "An exact catalog title or alias now exists")
    check_empty(smoke, f'Ищу фильм под названием «{title}»')


def check_bare_title(smoke):
    result = smoke.post("Властелин колец", k=3)
    require(not result["hits"] and result["status"] in {"no_results", "needs_clarification"},
            "Unrelated subtitle mentions were offered for a missing title")


def check_quoted_title(smoke):
    result = smoke.ok("Найди реплику «Властелин колец»", k=3)
    hit = smoke.target(result, "m:103329")  # «Горько!», cue 1203
    scenes = [r for r in hit["reasons"] if r["kind"] == "scene" and r.get("match_kind") == "exact"]
    require(bool(scenes), "Explicit subtitle lookup lost the exact phrase")
    check_scene(scenes[0], "m:103329", ["1203"], "Властелин колец", semantic=False)


def check_filters(smoke):
    cid = uuid4().hex
    original = smoke.ok("Французские фильмы 2000 года", conversation=cid, k=3)
    result = smoke.post("А про похищение японского министра обороны в Париже?", conversation=cid,
                        context={**original["context"], "refine": True}, k=3)
    check_plot(result)
    for hit in original["hits"] + result["hits"]:
        uid = hit["item"]["uid"]
        require(uid.startswith("m:"), "Series leaked through movie filter")
        row = catalog(uid)
        require(row["year"] == 2000 and row["origin_country"] == "Франция", f"Country/year mismatch for {uid}")


def legacy(smoke):
    request = Request(smoke.endpoint, json.dumps({"query": PLOT, "k": 3}).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=smoke.timeout) as response:
        result = json.load(response)
    require(not result.get("stub"), "Legacy endpoint returned a stub")
    check_plot(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    smoke = Smoke(args.url, timeout=90)
    with urlopen(smoke.origin + "/api/health", timeout=90) as response:
        health = json.load(response)
    cases = {
        "synopsis": lambda: check_plot(smoke.post(PLOT, k=3)),
        "episode-garden": lambda: check_episode(smoke, EPISODES[0]),
        "episode-will": lambda: check_episode(smoke, EPISODES[1]),
        "episode-film-id-collision": lambda: check_episode(smoke, EPISODES[2]),
        "subtitle-paraphrase": lambda: check_subtitle(smoke),
        "literal-quote": lambda: check_exact(smoke),
        "literal-wrong-country": lambda: check_missing_quote(smoke, TIGERS, "Франция"),
        "invented-quote": lambda: check_missing_quote(smoke, "Арбузодрон выдал кварковому кентавру талон номер 913572"),
        "absent-title": lambda: check_missing_title(smoke),
        "bare-absent-title": lambda: check_bare_title(smoke),
        "quoted-absent-title": lambda: check_quoted_title(smoke),
        "unsupported-scene": lambda: check_empty(smoke, 'Помню сцену, где в доме на Марсе выращивают ананасы под фиолетовыми фонарями'),
        "dialog-filter": lambda: check_filters(smoke),
        "legacy-api": lambda: legacy(smoke),
    }
    outcomes = {}
    for name, run in cases.items():
        try:
            run()
            outcomes[name] = "pass"
        except (AssertionError, KeyError, ValueError, IndexError, OSError) as exc:
            outcomes[name] = f"{type(exc).__name__}: {exc}"
        print(f"{name}: {outcomes[name]}", flush=True)
    report = {"url": smoke.origin, "snapshot_id": health.get("snapshot_id"), "modes": health.get("modes"),
              "artifacts": health.get("deployment", {}).get("artifacts", {}).get("bge_m3"), "cases": outcomes}
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return int(any(status != "pass" for status in outcomes.values()))


if __name__ == "__main__":
    raise SystemExit(main())
