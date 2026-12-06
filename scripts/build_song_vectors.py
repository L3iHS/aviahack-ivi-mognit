#!/usr/bin/env python3
"""Строит data/film_songs.vectors.npz: эмбеддинги BGE-M3 строк песен и пар соседних строк.

Тексты читаются из --lyrics-dir (<id>.txt, одна строка песни на строку файла), лежат вне git
и после сборки удаляются. В npz попадают только векторы и служебные поля, без текстов.
Нужны torch, transformers и локальная модель BGE-M3 (по умолчанию build/bge-m3, тот же
чекпойнт, что использует поиск: eval/bge_index.py).

  python3 scripts/build_song_vectors.py --lyrics-dir /tmp/lyrics --model-path build/bge-m3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ivi_agent.songs_hash import HASH_ALGO  # noqa: E402


def units(path: Path) -> list[tuple[str, str]]:
    """(kind, text): уникальные строки и пары соседних строк; повторы припева схлопнуты."""
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out, seen = [], set()
    for kind, texts in (("line", lines), ("pair", [f"{a} {b}" for a, b in zip(lines, lines[1:])])):
        for t in texts:
            if t.lower() not in seen:
                seen.add(t.lower())
                out.append((kind, t))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lyrics-dir", type=Path, required=True)
    ap.add_argument("--songs", type=Path, default=ROOT / "data" / "film_songs.meta.jsonl")
    ap.add_argument("--model-path", type=Path, default=ROOT / "build" / "bge-m3")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "film_songs.vectors.npz")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()

    from eval import bge_index as bge

    model = bge.load_model(a.model_path, a.device, a.threads)
    tokenizer = bge.tokenizer_at(a.model_path)
    ids, kinds, texts = [], [], []
    for line in a.songs.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        song_id = json.loads(line)["id"]
        f = a.lyrics_dir / f"{song_id}.txt"
        if not f.is_file():
            print(f"нет текста для {song_id}", file=sys.stderr)
            return 1
        for kind, text in units(f):
            ids.append(song_id)
            kinds.append(kind)
            texts.append(text)
    chunks = [bge.encode_queries(model, tokenizer, texts[i:i + 16]) for i in range(0, len(texts), 16)]
    vectors = np.concatenate(chunks).astype(np.float16)
    np.savez_compressed(
        a.out, song_ids=np.array(ids), kinds=np.array(kinds), vectors=vectors,
        model=np.array(f"bge-m3:{bge.WEIGHTS_SHA}"), hash_algo=np.array(HASH_ALGO),
    )
    print(f"записано {len(ids)} векторов {vectors.shape} -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
