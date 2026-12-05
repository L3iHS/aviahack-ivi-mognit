"""Общий клиент для сбора данных с публичного API Иви.

Только тайтлы из data/ivi.db (movie -> kind 'movie', compilation -> 'series').
Результаты: data/ivi_scrape/<тип данных>/<movie|series>/<id>.md
"""
import json
import sqlite3
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "data" / "ivi.db"
OUT = ROOT / "data" / "ivi_scrape"
API = "https://api.ivi.ru/mobileapi"
APP = "app_version=870"
_lock = threading.Lock()
_last = [0.0]
MIN_GAP = 0.25  # секунд между запросами на процесс


def titles():
    """[(kind, id, title)] строго из базы: kind in {'movie','series'}."""
    c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    out = [("movie", i, t) for i, t in c.execute("select id,title from movie")]
    out += [("series", i, t) for i, t in c.execute("select id,title from compilation")]
    return out


def get(path, **params):
    """GET JSON с паузой и повторами. None, если 404/пусто."""
    q = "&".join(f"{k}={v}" for k, v in params.items())
    url = f"{API}/{path}/?{q}&{APP}"
    for attempt in range(4):
        with _lock:
            wait = MIN_GAP - (time.time() - _last[0])
            if wait > 0:
                time.sleep(wait)
            _last[0] = time.time()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r).get("result")
        except urllib.error.HTTPError as e:
            if e.code in (404, 400):
                return None
            time.sleep(2 ** attempt)
        except Exception:
            time.sleep(2 ** attempt)
    return None


def out_path(dataset, kind, ivi_id):
    p = OUT / dataset / kind / f"{ivi_id}.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def done(dataset, kind, ivi_id):
    return out_path(dataset, kind, ivi_id).exists()


def info(kind, ivi_id):
    """Карточка тайтла: videoinfo для фильмов, compilationinfo для сериалов."""
    return get("videoinfo/v6" if kind == "movie" else "compilationinfo/v5", id=ivi_id)
