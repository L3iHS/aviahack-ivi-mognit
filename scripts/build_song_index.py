#!/usr/bin/env python3
"""Собирает data/film_songs.jsonl: метаданные песен + хэш-индекс 2/3-грамм стемов.

Читаемые тексты песен в репозитории не хранятся: их кладут во временную папку
(--lyrics-dir, файлы <id>.txt по одному на песню), скрипт строит хэши, тексты остаются вне git.

  python3 scripts/build_song_index.py --lyrics-dir /tmp/lyrics
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ivi_agent.songs_hash import HASH_ALGO, HASH_ALGO_DESCRIPTION, normalize, shingles  # noqa: E402


def build(meta_path: Path, lyrics_dir: Path, out_path: Path, require: bool) -> int:
    rows, missing = [], []
    for line in meta_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        meta = json.loads(line)
        f = lyrics_dir / f"{meta['id']}.txt"
        if f.is_file():
            toks = normalize(f.read_text(encoding="utf-8"))
            bi, tri = shingles(toks)
        else:
            missing.append(meta["id"])
            toks, bi, tri = [], [], []
        rows.append({**meta, "hash_algo": HASH_ALGO, "hash_algo_description": HASH_ALGO_DESCRIPTION, "bigrams": bi, "trigrams": tri,
                     "n_tokens": len(toks)})
    if missing:
        print(f"нет текстов для: {', '.join(missing)}", file=sys.stderr)
        if require:
            return 1
    out_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"записано {len(rows)} песен, пустых индексов: {len(missing)} -> {out_path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lyrics-dir", type=Path, required=True)
    ap.add_argument("--meta", type=Path, default=ROOT / "data" / "film_songs.meta.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "film_songs.jsonl")
    ap.add_argument("--require", action="store_true", help="ошибка, если для песни нет текста")
    a = ap.parse_args()
    return build(a.meta, a.lyrics_dir, a.out, a.require)


if __name__ == "__main__":
    raise SystemExit(main())
