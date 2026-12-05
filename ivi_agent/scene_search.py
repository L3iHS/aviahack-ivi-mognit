"""Offline scene retrieval, FTS5 + existing Russian stems/concepts.

Build: python -m ivi_agent.scene_search build --output data/scenes.db
Only OpenSubtitles tracks enter the public index. Other sources are counted,
never exposed. Excerpts are <=160 characters; times describe the external
track, never an Ivi player edition. Concept matching is lexical, not E5.

Windows contain up to three consecutive cues, at most 30 seconds with gaps
at most 8 seconds. Every surface query stem must match, unless all query
words belong to lexicon concepts. Two-word lexical matches also need local
phrase evidence; unknown names are never dropped. This
is candidate evidence, not proof of an event or actor credit. Stored full
windows remain local; callers should expose SceneHit.text only. Manifest
references preserve the source row; download URLs are not copied to results.
A future vector phase can retrieve window rowids and rerank within the same
allowed_uids scope, retaining the existing provenance/short-excerpt contract.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterator
import csv
from dataclasses import dataclass, replace
import hashlib
import html
from itertools import pairwise
import json
from pathlib import Path
import re
import sqlite3
from threading import Lock

from . import lexicon
from .text import bounded_osa_distance, normalize, stem_word, tokens

VERSION = "scene-fts5-v1"
SRT_PARSER_VERSION = "numbered-cue-boundaries-v2"
_TIME = re.compile(r"^(\d+):([0-5]\d):([0-5]\d)[,.](\d{3})$")
_SRT_GAP = re.compile(r"\n\s*\n")
_NUMBERED_TIMING = re.compile(r"(?m)^[ \t]*(?P<id>[0-9]+)[ \t]*\n[ \t\u200b]*[0-9]+:[0-9:,. \t\u200b]*-->")


@dataclass(frozen=True)
class SceneHit:
    uid: str
    text: str
    start_ms: int
    end_ms: int
    cue_ids: tuple[str, ...]
    source: str
    source_url: str | None
    manifest_ref: str
    srt_file: str
    release: str
    sha256: str
    score: float
    match_kind: str
    time_label: str = "время в дорожке"


def _time(value: str) -> int | None:
    match = _TIME.fullmatch(value.strip())
    if not match:
        return None
    h, m, s, ms = map(int, match.groups())
    return ((h * 60 + m) * 60 + s) * 1000 + ms


def _cue_blocks(text: str) -> Iterator[str]:
    # A numbered timing header can start a cue without a blank separator.
    headers = list(_NUMBERED_TIMING.finditer(text))
    if not headers:
        yield from _SRT_GAP.split(text)
        return
    yield from _SRT_GAP.split(text[:headers[0].start()])
    for header, following in pairwise(headers):
        block = text[header.start():following.start()].rstrip()
        chunks = _SRT_GAP.split(block)
        # Recover text separated from an otherwise empty header when the
        # next numbered cue bounds it and there is no intervening timing.
        if (len(chunks) == 2 and len(chunks[0].splitlines()) == 2 and block.count("-->") == 1
                and int(following["id"]) == int(header["id"]) + 1):
            yield block
        else:
            yield from chunks
    yield from _SRT_GAP.split(text[headers[-1].start():])


def parse_srt(text: str, *, legacy_separators: bool = False) -> tuple[list[tuple[str, int, int, str]], int]:
    """Preserve cue IDs, drop malformed/nonpositive intervals, sort by time."""
    cues, invalid = [], 0
    text = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff").strip()
    blocks = _SRT_GAP.split(text) if legacy_separators else _cue_blocks(text)
    for block in blocks:
        lines = block.splitlines()
        position = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if position is None:
            if block.strip():
                invalid += 1
            continue
        timing = lines[position].split("-->", 1)
        end_parts = timing[1].strip().split()
        start, end = _time(timing[0]), _time(end_parts[0]) if end_parts else None
        clean = html.unescape(re.sub(r"<[^>]*>|\{[^}]*\}", "", " ".join(lines[position + 1:])))
        clean = " ".join(clean.split())
        if start is None or end is None or end <= start or not clean:
            invalid += 1
            continue
        cues.append((lines[position - 1].strip() if position else str(len(cues) + 1), start, end, clean))
    return sorted(cues, key=lambda x: (x[1], x[2], x[0])), invalid


# Nominative/accusative cardinal forms in Russian dialogue. Exact matching keeps
# the transcript intact and uses offsets into the original subtitle window.
_CARDINALS = {
    **dict(zip("ноль один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать".split(), range(20))),
    **dict(zip("двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто".split(), range(20, 100, 10))),
    **dict(zip("сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот".split(), range(100, 1000, 100))),
    "нуль": 0, "одна": 1, "одно": 1, "две": 2,
}
_SCALES = {"тысяча", "тысячи", "тысяч", "миллион", "миллиона", "миллионов", "миллиард", "миллиарда", "миллиардов"}
_SPOKEN_TOKEN = re.compile(r"(?<!\w)[−-]\d+(?:[.,]\d+)?|\d+(?:[.,]\d+)+|[0-9a-zа-яё]+(?:[-'][0-9a-zа-яё]+)*", re.I)


def _number_tokens(text: str):
    words = list(_SPOKEN_TOKEN.finditer(text.lower().replace("ё", "е")))
    index = 0
    while index < len(words):
        word = words[index]
        value = _CARDINALS.get(word[0])
        last = word
        index += 1
        if value is not None:
            while index < len(words) and text[last.end():words[index].start()].isspace():
                following = _CARDINALS.get(words[index][0], -1)
                if not ((value % 100 == 0 and value > 0 and 0 < following < 100) or
                        (20 <= value % 100 <= 90 and value % 10 == 0 and 0 < following < 10)):
                    break
                value += following
                last = words[index]
                index += 1
        yield str(value) if value is not None else word[0], word.start(), last.end()


def _number_span(text: str, phrase: tuple[str, ...]) -> tuple[int, int] | None:
    spans = list(_number_tokens(text))
    words = [word for word, _, _ in spans]
    for i in range(len(words) - len(phrase) + 1):
        if tuple(words[i:i + len(phrase)]) != phrase:
            continue
        if phrase[0].isdigit() and i and (words[i - 1] in _SCALES or words[i - 1] == "минус"):
            continue  # 92 must not match the tail of «тысяча девяносто два».
        return spans[i][1], spans[i + len(phrase) - 1][2]
    return None


def number_phrase(text: str) -> tuple[str, ...]:
    words = tuple(word for word, _, _ in _number_tokens(text))
    return words if any(w.isdigit() for w in words) else ()


def supports_quantities(text: str, phrase: tuple[str, ...]) -> bool:
    """Bind each story number to the following word in the cited evidence."""
    quantities = [phrase[i:i + 2] for i, word in enumerate(phrase) if word.isdigit()]
    return all(_number_span(text, quantity) is not None for quantity in quantities)


def _terms(text: str) -> str:
    return " ".join(stem_word(w) for w in tokens(text))


def _concepts(text: str, query: bool = False) -> str:
    ids = lexicon.concept_ids_in_query(text) if query else [c for c, _ in lexicon.find_concepts(text)]
    return " ".join("concept" + re.sub(r"[^a-z0-9]", "", c) for c in ids)


_CLAUSE_BREAK = re.compile(r"[.!?…;:,]|(?<!\w)[—–-](?!\w)")
# Declension endings after the final soft sign is removed (конь/коням,
# сталь/сталью). Snowball also strips unrelated verb endings to the same stem.
_SOFT_NOUN_ENDINGS = {
    "ь", "и", "ей", "е", "ю", "я", "ем", "ью", "ам", "ами", "ах", "ям", "ями", "ях",
    "ьев", "ья", "ьям", "ьями", "ьях",
}


def _short_term_matches(term, word):
    if term == word:
        return True
    if stem_word(term) != stem_word(word):
        return False
    if term.endswith("ь") and not term.endswith(("ть", "чь")) and word.startswith(term[:-1]):
        return word[len(term) - 1:] in _SOFT_NOUN_ENDINGS
    return True


def _supports_word_pair(query, text, concepts, indexed_concepts):
    """Two stems anywhere in a three-cue window are weak standalone evidence."""
    if concepts and set(concepts.split()).issubset(indexed_concepts.split()):
        return True
    if " " + query + " " in " " + normalize(text) + " ":
        return True
    first, second = tokens(query)
    surface_query = tokens(query, drop_stop=False)
    for clause in _CLAUSE_BREAK.split(text):
        words = tokens(clause, drop_stop=False)
        # Fully inflected matches must form a phrase, including its prepositions.
        for start in range(len(words) - len(surface_query) + 1):
            if all(_short_term_matches(term, words[start + k]) if term in (first, second)
                   else term == words[start + k] for k, term in enumerate(surface_query)):
                return True
        # A literal word can anchor the other term nearby in either order.
        for i, word in enumerate(words):
            if word in (first, second):
                other = second if word == first else first
                if any(i != j and _short_term_matches(other, words[j])
                       for j in range(max(0, i - 3), min(len(words), i + 4))):
                    return True
    return False


def build_scene_index(manifest_path: str | Path = "subtitles/manifest.csv",
                      srt_dir: str | Path = "subtitles", output_path: str | Path = "data/scenes.db") -> dict:
    """Build atomically from local files, recording corpus hash and coverage."""
    manifest_path, srt_dir, output_path = Path(manifest_path), Path(srt_dir), Path(output_path)
    report = dict(version=VERSION, manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                  srt_parser=SRT_PARSER_VERSION,
                  saved_tracks=0, indexed_tracks=0, excluded_source_tracks=0,
                  missing_tracks=0, invalid_cues=0, valid_cues=0, windows=0)
    rows = list(csv.DictReader(manifest_path.open(encoding="utf-8-sig")))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".building")
    temporary.unlink(missing_ok=True)
    db = sqlite3.connect(temporary)
    try:
        db.executescript('''CREATE TABLE scenes(uid,text,start_ms,end_ms,cue_ids,source,source_url,
            manifest_ref,srt_file,release,sha256,normalized);
            CREATE VIRTUAL TABLE scene_fts USING fts5(stems,concepts);
            CREATE TABLE metadata(key PRIMARY KEY,value);''')
        seen = set()
        for row_number, row in enumerate(rows, 2):
            if row.get("status") != "saved":
                continue
            report["saved_tracks"] += 1
            if row.get("subtitle_source") != "OpenSubtitles":
                report["excluded_source_tracks"] += 1
                continue
            uid = "m:" + str(int(row["ivi_id"]))
            filename = row.get("srt_file", "")
            # File ownership is explicit; never read paths supplied by another row.
            if filename != row["ivi_id"] + ".ru.srt" or uid in seen:
                raise ValueError(f"Invalid or duplicate track binding: {uid}")
            seen.add(uid)
            path = srt_dir / filename
            if not path.is_file():
                report["missing_tracks"] += 1
                continue
            raw = path.read_bytes()
            cues, invalid = parse_srt(raw.decode("utf-8-sig"))
            report["invalid_cues"] += invalid
            report["valid_cues"] += len(cues)
            report["indexed_tracks"] += bool(cues)
            checksum = hashlib.sha256(raw).hexdigest()
            for i, cue in enumerate(cues):
                window = [cue]
                for following in cues[i + 1:i + 3]:
                    if following[1] - window[-1][2] > 8000 or following[2] - cue[1] > 30000:
                        break
                    window.append(following)
                text = " ".join(c[3] for c in window)
                # Public fact link is the local manifest, not a download URL.
                db.execute("INSERT INTO scenes VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", (
                    uid, text, cue[1], max(c[2] for c in window), json.dumps([c[0] for c in window]),
                    "OpenSubtitles", None, f"{manifest_path.as_posix()}#L{row_number}", filename,
                    row.get("release", ""), checksum, normalize(text)))
                db.execute("INSERT INTO scene_fts VALUES (?,?)", (_terms(text), _concepts(text)))
                report["windows"] += 1
        db.execute("INSERT INTO metadata VALUES ('build',?)", (json.dumps(report),))
        db.commit()
    finally:
        db.close()
    temporary.replace(output_path)
    return report


class SceneIndex:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = Lock()
        self.db = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.create_function("supports_word_pair", 4, _supports_word_pair, deterministic=True)
        self.db.create_function("has_number_phrase", 2, lambda text, phrase:
                                _number_span(text, tuple(phrase.split())) is not None, deterministic=True)
        self.metadata = json.loads(self.db.execute("SELECT value FROM metadata WHERE key='build'").fetchone()[0])

    def close(self) -> None:
        with self._lock:
            self.db.close()

    def _rows(self, statement, params):
        # Materialize rows while owning the shared connection and cursor.
        with self._lock:
            return self.db.execute(statement, params).fetchall()

    def is_distinctive_exclamation(self, words: list[str]) -> bool:
        """A bare pair can be a title. Require a single track and spoken punctuation."""
        phrase = " ".join(words)
        expression = " AND ".join(f'stems:"{stem_word(w)}"' for w in words)
        rows = self._rows(
            "SELECT uid,text FROM scenes JOIN scene_fts ON scenes.rowid=scene_fts.rowid "
            "WHERE scene_fts MATCH ? AND instr(' ' || normalized || ' ', ' ' || ? || ' ') > 0 LIMIT 129",
            (expression, phrase),
        )
        if not rows or len(rows) > 128 or len({row["uid"] for row in rows}) != 1:
            return False
        # A standalone exclamation or a vocative after a clause boundary
        # provides dialogue evidence beyond a mention of the two words.
        spoken = re.compile(r"(?:^|[,!?.…—–-])\s*" + r"\s+".join(map(re.escape, words)) + r"\s*[!?]")
        return any(spoken.search(row["text"].lower().replace("ё", "е")) for row in rows)

    def recover_quote(self, query: str) -> str:
        """Recover one misspelled word only from an otherwise verbatim short phrase."""
        words = tokens(query, drop_stop=False)
        if not 2 <= len(words) <= 6 or not re.fullmatch(r"[а-яёА-ЯЁ ,!?\-]+", query):
            return ""
        content = set(tokens(query))
        if len(content) < 2:
            return ""
        for pos, word in enumerate(words):
            if word not in content or len(word) < 6:
                continue
            term = stem_word(word)
            if self._rows("SELECT 1 FROM scene_fts WHERE scene_fts MATCH ? LIMIT 1", (f'stems:"{term}"',)):
                continue
            anchors = content - {word}
            expression = " AND ".join(f'stems:"{stem_word(w)}"' for w in sorted(anchors))
            # The prefix narrows the lookup. Require all neighbouring words
            # verbatim and in order before accepting the spelling in a track.
            expression += f' AND stems:"{word[:3]}"*'
            rows = self._rows("SELECT normalized FROM scenes JOIN scene_fts "
                              "ON scenes.rowid=scene_fts.rowid WHERE scene_fts MATCH ? LIMIT 129",
                              (expression,))
            if len(rows) > 128:
                continue
            variants = set()
            for row in rows:
                track = row["normalized"].split()
                for start in range(len(track) - len(words) + 1):
                    span = track[start:start + len(words)]
                    if (span[:pos] == words[:pos] and span[pos + 1:] == words[pos + 1:]
                            and bounded_osa_distance(word, span[pos], 1) == 1):
                        variants.add(" ".join(span))
            if len(variants) == 1:
                return variants.pop()
        return ""

    def _number_search(self, query, phrase, anchors, allowed_uids, limit):
        expression = " AND ".join(f'stems:"{stem_word(w)}"' for w in anchors)
        # Cheap substring checks reduce calls into Python even for number
        # words that the existing FTS index treats as stopwords (e.g. «два»).
        digits = next(word for word in phrase if word.isdigit())
        spellings = [digits]
        if len(digits) <= 3:
            value = int(digits)
            first = value // 100 * 100 if value >= 100 else value // 10 * 10 if value >= 20 else value
            spellings.extend(word for word, n in _CARDINALS.items() if n == first)
        prefilter = " OR ".join("instr(s.normalized, ?) > 0" for _ in spellings)
        where = f" WHERE scene_fts MATCH ? AND ({prefilter}) AND has_number_phrase(s.text, ?)"
        params = [expression, *spellings, " ".join(phrase)]
        if allowed_uids is not None:
            where += " AND uid IN (" + ",".join("?" for _ in allowed_uids) + ")"
            params.extend(sorted(allowed_uids))
        rows = self._rows("SELECT s.*, bm25(scene_fts) AS relevance FROM scene_fts JOIN scenes s "
                          "ON s.rowid=scene_fts.rowid" + where +
                          " ORDER BY relevance,uid,start_ms LIMIT ?", [*params, max(100, limit * 20)])
        hits = []
        for row in rows:
            if any(hit.uid == row["uid"] and hit.start_ms < row["end_ms"] and hit.end_ms > row["start_ms"]
                   for hit in hits):
                continue
            start, end = _number_span(row["text"], phrase)
            # Clip around the evidence, never rewrite the source words as digits.
            offset = max(0, min(start, max(start - 30, end - 159)))
            excerpt = row["text"][offset:offset + 159].strip()
            if offset + 159 < len(row["text"]):
                excerpt += "…"
            kind = "exact" if normalize(row["text"][start:end]) == normalize(query) else "numeric"
            hits.append(SceneHit(row["uid"], excerpt, row["start_ms"], row["end_ms"],
                                 tuple(json.loads(row["cue_ids"])), row["source"], row["source_url"],
                                 row["manifest_ref"], row["srt_file"], row["release"], row["sha256"],
                                 -row["relevance"], kind))
            if len(hits) >= limit:
                break
        return hits

    def search(self, query: str, allowed_uids: set[str] | None = None, limit: int = 10, *,
               exact_only: bool = False) -> list[SceneHit]:
        if limit <= 0 or allowed_uids == set():
            return []
        if exact_only and (numbered := number_phrase(query)):
            anchors = [w for w in numbered if not w.isdigit() and w not in _SCALES and tokens(w)]
            if anchors:
                return self._number_search(query, numbered, anchors, allowed_uids, limit)
        words = _terms(query).split()
        phrase = normalize(query)
        if not phrase:
            return []
        # Every lexical term is required: unknown names must not silently disappear.
        lexical = " AND ".join('stems:"' + w.replace('"', '""') + '"' for w in words)
        concepts = _concepts(query, query=True).split()
        expression = lexical
        # Concepts can replace query words only when all words belong to concepts.
        concept_stems = {s for _, evidence in lexicon.find_concepts(query, side="q")
                         for s in _terms(evidence).split()}
        fully_mapped = bool(concepts) and all(w in concept_stems for w in words)
        if fully_mapped:
            expression += " OR (" + " AND ".join('concepts:"' + c + '"' for c in concepts) + ")"
        params: list = [expression]
        where = ""
        if allowed_uids is not None:
            if not allowed_uids:
                return []
            where = " AND uid IN (" + ",".join("?" for _ in allowed_uids) + ")"
            params.extend(sorted(allowed_uids))
        # Apply the evidence check before LIMIT so incidental windows cannot
        # crowd out a supported phrase. Exact quote retrieval has its own check.
        if len(words) == 2 and not exact_only:
            where += " AND supports_word_pair(?, s.text, ?, scene_fts.concepts)"
            params.extend((phrase, " ".join(concepts) if fully_mapped else ""))
        # SQL applies scope before candidate limit; no catalogue preselection needed.
        params.append(max(100, limit * 20))
        exact_match = "instr(' ' || normalized || ' ', ' ' || ? || ' ') > 0"
        if words:
            exact_filter = f" AND {exact_match}" if exact_only else ""
            exact_order = "" if exact_only else f"{exact_match} DESC, "
            rows = self._rows("SELECT s.*, bm25(scene_fts) AS relevance FROM scene_fts JOIN scenes s "
                              "ON s.rowid=scene_fts.rowid WHERE scene_fts MATCH ?" + where + exact_filter +
                              " ORDER BY " + exact_order + "relevance,uid,start_ms LIMIT ?",
                              params[:-1] + [phrase, params[-1]])
        else:
            rows = self._rows("SELECT s.*, -1.0 AS relevance FROM scenes s "
                              "WHERE " + exact_match + where +
                              " ORDER BY uid,start_ms LIMIT ?", [phrase] + params[1:])
        rows = sorted(rows, key=lambda r: ((" " + phrase + " ") not in (" " + r["normalized"] + " "), r["relevance"], r["uid"], r["start_ms"]))
        hits: list[SceneHit] = []
        for row in rows:
            # Union intersecting evidence intervals, preserving the best short excerpt.
            start, end = row["start_ms"], row["end_ms"]
            overlaps: set[int] = set()
            while True:
                connected = {i for i, h in enumerate(hits) if h.uid == row["uid"]
                             and start < h.end_ms and end > h.start_ms} - overlaps
                if not connected:
                    break
                overlaps.update(connected)
                start = min(start, *(hits[i].start_ms for i in connected))
                end = max(end, *(hits[i].end_ms for i in connected))
            if overlaps:
                i = min(overlaps)
                old = hits[i]
                ids = tuple(dict.fromkeys(old.cue_ids + tuple(json.loads(row["cue_ids"])) +
                                          tuple(c for j in sorted(overlaps) for c in hits[j].cue_ids)))
                hits[i] = replace(old, start_ms=start, end_ms=end, cue_ids=ids)
                hits = [h for j, h in enumerate(hits) if j == i or j not in overlaps]
                continue
            text = row["text"]
            offset = 0
            if len(text) > 160:
                for match in re.finditer(r"[\w-]+", text):
                    if stem_word(normalize(match.group())) in words:
                        offset = max(0, match.start() - 40)
                        break
            excerpt = text[offset:offset + 159].strip()
            if offset or offset + 159 < len(text):
                excerpt = excerpt[:159] + "…"
            hits.append(SceneHit(row["uid"], excerpt, row["start_ms"], row["end_ms"],
                                 tuple(json.loads(row["cue_ids"])), row["source"], row["source_url"],
                                 row["manifest_ref"], row["srt_file"], row["release"], row["sha256"],
                                 -row["relevance"], "exact" if (" " + phrase + " ") in (" " + row["normalized"] + " ") else "lexical"))
        return hits[:limit]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build"])
    parser.add_argument("--manifest", default="subtitles/manifest.csv")
    parser.add_argument("--srt-dir", default="subtitles")
    parser.add_argument("--output", default="data/scenes.db")
    args = parser.parse_args()
    print(json.dumps(build_scene_index(args.manifest, args.srt_dir, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
