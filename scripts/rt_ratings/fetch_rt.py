#!/usr/bin/env python3
"""Сбор Tomatometer и Popcornmeter с Rotten Tomatoes для тайтлов Иви.

Поиск идёт по оригинальному названию (meta/<kind>/<id>.md, поле orig_title),
если его нет, то по русскому, только когда в нём есть латиница.
Совпадение: нормализованное название равно запросу и год в пределах +-1.
Результат: data/rotten_tomatoes/ratings.csv. Кэш в data/rotten_tomatoes/match_log.jsonl
(докачка при перезапуске).
"""
import csv, html, json, re, sqlite3, sys, time, threading, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "rotten_tomatoes"
CACHE = OUT / "match_log.jsonl"
UA = {"User-Agent": "Mozilla/5.0"}
lock = threading.Lock()


def get(url):
    for i in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=25) as r:
                return r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(2 * (i + 1))
        except Exception:
            time.sleep(2 * (i + 1))
    return None


def norm(s):
    s = s.lower().replace("&", "and")
    s = re.sub(r"^(the|a|an)\s+", "", s.strip())
    return re.sub(r"[^a-z0-9]+", "", s)


def orig_title(kind, i):
    p = ROOT / "data/ivi_scrape/meta" / kind / f"{i}.md"
    if p.exists():
        m = re.search(r'^orig_title:\s*"(.*)"', p.read_text("utf-8"), re.M)
        if m and m.group(1).strip():
            return m.group(1).strip()
    return None


def load_titles():
    c = sqlite3.connect(ROOT / "data/ivi.db")
    rows = []
    for i, t, y in c.execute("select id,title,year from movie"):
        rows.append(("m:%d" % i, "movie", i, t, y))
    for i, t, ys in c.execute("select id,title,years from compilation"):
        try:
            yl = json.loads(ys)
        except Exception:
            yl = []
        rows.append(("c:%d" % i, "series", i, t, min(yl) if yl else None))
    return rows


ROW = re.compile(r"<search-page-media-row(.*?)</search-page-media-row>", re.S)


def search(q):
    h = get("https://www.rottentomatoes.com/search?search=" + urllib.parse.quote(q))
    if not h:
        return []
    res = []
    for sec in re.split(r'(?=<search-page-result)', h)[1:]:
        typ = re.search(r'type="(\w+)"', sec[:600])
        typ = typ.group(1) if typ else ""
        typ = {"tvSeries": "tv"}.get(typ, typ)
        if typ not in ("movie", "tv"):
            continue
        for m in ROW.finditer(sec):
            b = m.group(1)
            href = re.search(r'data-qa="info-name"[^>]*>', b)
            link = re.search(r'<a href="([^"]+)"[^>]*data-qa="info-name"[^>]*>\s*(.*?)\s*</a>', b, re.S)
            if not link:
                continue
            yr = ""
            for a in ("release-year", "releaseyear", "start-year", "startyear"):
                mm = re.search(a + r'="(\d+)"', b)
                if mm:
                    yr = mm.group(1)
                    break
            res.append({"type": typ, "url": link.group(1), "name": html.unescape(re.sub(r"<[^>]+>", "", link.group(2))).strip(),
                        "year": int(yr) if yr else None})
    return res


def pct(x):
    m = re.search(r"(\d+)", x or "")
    return int(m.group(1)) if m else None


def scores(url):
    h = get(url)
    if not h:
        return None
    m = re.search(r'id="media-scorecard-json"[^>]*>\s*(\{.*?\})\s*</script>', h, re.S)
    if not m:
        return None
    d = json.loads(m.group(1))
    return {"tomatometer": pct(d.get("criticsScore", {}).get("scorePercent")),
            "popcornmeter": pct(d.get("audienceScore", {}).get("scorePercent")),
            "critic_reviews": d.get("criticsScore", {}).get("ratingCount"),
            "audience_ratings": d.get("audienceScore", {}).get("bandedRatingCount")}


def work(row):
    uid, kind, i, title, year = row
    q = orig_title(kind, i)
    if not q:
        q = title if re.search(r"[A-Za-z]", title) else None
    if q and not re.search(r"[A-Za-z]", q):
        q = None
    out = {"uid": uid, "kind": kind, "ivi_id": i, "title": title, "year": year, "query": q}
    if not q:
        out["status"] = "no_latin_title"
        return out
    want = "movie" if kind == "movie" else "tv"
    cands = [c for c in search(q) if c["type"] == want and norm(c["name"]) == norm(q)
             and (year is None or c["year"] is None or abs(c["year"] - year) <= 1)]
    if not cands:
        out["status"] = "not_found"
        return out
    c = cands[0]
    s = scores(c["url"])
    out.update(rt_url=c["url"], rt_name=c["name"], rt_year=c["year"])
    if not s or (s["tomatometer"] is None and s["popcornmeter"] is None):
        out["status"] = "no_scores"
        return out
    out.update(s)
    out["status"] = "ok"
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_titles()
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    if limit:
        rows = rows[:limit]
    done = {}
    if CACHE.exists():
        for l in CACHE.read_text("utf-8").splitlines():
            d = json.loads(l)
            done[d["uid"]] = d
    todo = [r for r in rows if r[0] not in done]
    print(len(rows), "всего,", len(todo), "осталось", flush=True)
    n = 0
    with ThreadPoolExecutor(6) as ex, open(CACHE, "a", encoding="utf-8") as f:
        for d in ex.map(work, todo):
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
            f.flush()
            done[d["uid"]] = d
            n += 1
            if n % 100 == 0:
                print(n, flush=True)
    write(rows, done)


def write(rows, done):
    fields = ["uid", "ivi_id", "kind", "title", "year", "rt_url", "tomatometer", "popcornmeter"]
    with open(OUT / "ratings.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            d = done.get(r[0])
            if d and d.get("status") == "ok":
                w.writerow(d)


if __name__ == "__main__":
    main()
