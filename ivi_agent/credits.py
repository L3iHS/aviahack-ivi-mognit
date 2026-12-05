"""Deterministic, positive-only cast evidence from offline public sources."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import re
from typing import Iterable
from unicodedata import name as unicode_name

from .types import Item
from .cast_runtime import PACKAGED

DATA = Path(__file__).resolve().parent.parent / 'data'

def _norm(text: str) -> str:
    return ' '.join(re.findall(r'[\w-]+', text.lower().replace('ё', 'е')))


def _ordered(name: str) -> str:
    if ',' in name:
        surname, rest = name.split(',', 1)
        return rest.strip() + ' ' + surname.strip()
    return name


def _bilingual_links(uid, cast, wikidata_english):
    """Match actor rows through unique Latin names in both casts of this work."""
    english = [_norm(person[2]) if len(person) > 2 else "" for person in cast]
    names = Counter(_norm(person[1]) for person in cast)
    spellings = Counter(english)
    links = {}
    for (_, name, *_), en in zip(cast, english):
        if not en or spellings[en] != 1 or names[_norm(name)] != 1:
            continue
        candidates = wikidata_english.get((uid, en), ())
        if (len(candidates) == 1 and any(c.isalpha() for c in en)
                and all("LATIN" in unicode_name(c, "") for c in en if c.isalpha())):
            links[uid, _norm(name)] = next(iter(candidates))
    return links


def _forms(word: str) -> set[str]:
    """Finite case forms, never fuzzy prefix matching."""
    forms = {word}
    if not re.fullmatch('[а-я-]+', word):
        return forms
    if word.endswith(('ский', 'цкий')):
        forms.update(word[:-2] + end for end in ('ого', 'ому', 'им', 'ом'))
    elif word.endswith('ий'):
        forms.update(word[:-2] + end for end in ('ия', 'ию', 'ием', 'ии'))
    elif word.endswith('ей'):
        forms.update(word[:-2] + end for end in ('ея', 'ею', 'еем', 'ее'))
    elif word.endswith('й'):
        forms.update(word[:-1] + end for end in ('я', 'ю', 'ем', 'е'))
    elif word.endswith('а'):
        forms.update(word[:-1] + end for end in ('ы', 'и', 'е', 'у', 'ой', 'ою'))
        if word.endswith(('жа', 'ша', 'ча', 'ща', 'ца')):
            forms.update((word[:-1] + 'ей', word[:-1] + 'ею'))
    elif word.endswith('я'):
        forms.update(word[:-1] + end for end in ('и', 'е', 'ю', 'ей', 'ею'))
    elif word.endswith(('ов', 'ев', 'ин', 'ын')):
        forms.update(word + end for end in ('а', 'у', 'ым', 'ом', 'е'))
    elif word.endswith(('ич', 'ыч')):
        forms.update(word + end for end in ('а', 'у', 'ем', 'е'))
    elif word.endswith('ль'):
        forms.update(word[:-1] + end for end in ('я', 'ю', 'ем', 'е'))
    elif word[-1:] in 'бвгджзклмнпрстфхцчшщ':
        forms.update(word + end for end in ('а', 'у', 'ом', 'е'))
    return forms


@dataclass(frozen=True)
class ActorMatch:
    name: str
    uids: frozenset[str]
    person_id: str

    @property
    def display_name(self) -> str:
        return self.name


@dataclass(frozen=True)
class CreditResolution:
    remaining_query: str
    matches: tuple[ActorMatch, ...] = ()
    unknown: tuple[str, ...] = ()
    ambiguous: tuple[ActorMatch, ...] = ()
    excluded: tuple[ActorMatch, ...] = ()


class CreditIndex:
    def __init__(self, items: Iterable[Item], *, wikidata_path=DATA / 'cast.wikidata.jsonl',
                 ivi_path=DATA / 'credits.ivi.jsonl', projection_path=PACKAGED):
        self.items = {item.uid: item for item in items}
        self._names = {}
        self._uids = defaultdict(set)
        self._aliases = defaultdict(set)
        self._evidence = {}
        self._wikidata_cast = {}
        self.role_reviews = {}
        self._runtime = {}
        self.rejected = []
        rows = []
        for path, source in ((wikidata_path, 'wikidata:P161'), (ivi_path, 'ivi:cast')):
            if path is None or not Path(path).exists():
                continue
            for line in Path(path).read_text().splitlines():
                row = json.loads(line)
                item = self.items.get(row['uid'])
                if item is None or item.kind != 'movie' or _norm(item.title) != _norm(row['title']):
                    self.rejected.append(row['uid'])
                    continue
                if row.get('year') != item.year_from:
                    self.rejected.append(row['uid'])
                    continue
                rows.append((row, source))
        wikidata_english = defaultdict(set)
        for row, source in rows:
            if source != 'wikidata:P161':
                continue
            ids = {person['person_id'] for person in row['cast']}
            self._wikidata_cast[row['uid']] = (ids, row['source_url'])
            for person in row['cast']:
                pid = person['person_id']
                name = _ordered(person.get('name_ru') or person['name_en'])
                if en := person.get('name_en'):
                    wikidata_english[row['uid'], _norm(en)].add(pid)
                self._names[pid] = name
                for alias in (name, person.get('name_en', ''), *person.get('aliases', [])):
                    if alias:
                        self._aliases[_norm(alias)].add(pid)
                parts = name.split()
                if len(parts) == 3 and parts[1].endswith(('вич', 'вна', 'ична')):
                    self._aliases[_norm(parts[0] + ' ' + parts[-1])].add(pid)
                self._add(row, pid, name, source, row['source_url'])
        projection = []
        bilingual = {}
        if projection_path and Path(projection_path).is_file():
            with gzip.open(projection_path, "rt", encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line)
                    uid, title, _, _, cast, *_ = row
                    item = self.items.get(uid)
                    if item is None or item.title != title:
                        continue
                    projection.append(row)
                    bilingual.update(_bilingual_links(uid, cast, wikidata_english))
        for row, source in rows:
            if source != 'ivi:cast':
                continue
            minutes = row.get('runtime_minutes')
            if isinstance(minutes, int) and not isinstance(minutes, bool) and minutes > 0:
                runtime = {'minutes': minutes, 'url': row['ivi_url']}
                seconds = row.get('runtime_seconds')
                if type(seconds) is int and seconds // 60 == minutes:
                    runtime['seconds'] = seconds
                self._runtime[row['uid']] = runtime
            for person in row['cast']:
                name = person['name']
                alias = _norm(name)
                # A short public name may link to an expanded Wikidata name only
                # when the same title provides a unique matching identity.
                candidates = self._aliases[alias]
                local = {pid for pid in candidates if row['uid'] in self._uids[pid]}
                if linked := bilingual.get((row['uid'], alias)):
                    local.add(linked)
                pid = (next(iter(local)) if len(local) == 1 else
                       next(iter(candidates)) if not local and len(candidates) == 1 else person['url'])
                self._names.setdefault(pid, name)
                self._aliases[alias].add(pid)
                self._add(row, pid, name, source, row['credits_url'])
        self._load_projection(projection, bilingual)

        # Build a trie of names in dictionary form. Inflection is indexed per
        # distinct word, so lookup only visits names starting at a query token.
        self._trie = {}
        self._lemmas = defaultdict(set)
        self._surnames = defaultdict(set)
        for alias, pids in self._aliases.items():
            words = alias.split()
            if len(words) < 2:
                continue
            node = self._trie
            for word in words:
                node = node.setdefault(word, {})
                if word not in self._lemmas[word]:
                    for form in _forms(word):
                        self._lemmas[form].add(word)
            node[None] = pids
            for pid in pids:
                if words[-1] == _norm(self._names[pid]).split()[-1]:
                    self._surnames[words[-1]].add(pid)

    def _load_projection(self, projection, bilingual):
        # Join external identities only on a shared title and alias. Keep
        # distinct Ivi person IDs for namesakes even when their names agree.
        links = defaultdict(set)
        for uid, _, url, minutes, cast, *reviews in projection:
            for review in (reviews[0] if reviews else ()):
                self.role_reviews[uid, review["person_id"]] = review
            if self.items[uid].kind == "movie" and minutes:
                self._runtime.setdefault(uid, {"minutes": minutes, "url": url})
            for person_id, name, *_ in cast:
                alias = _norm(name)
                links[person_id].update(pid for pid in self._aliases.get(alias, ()) if uid in self._uids[pid])
                if linked := bilingual.get((uid, alias)):
                    links[person_id].add(linked)
        owners = defaultdict(set)
        for person_id, candidates in links.items():
            for pid in candidates:
                owners[pid].add(person_id)
        for uid, _, url, _, cast, *_ in projection:
            for person_id, name, *_ in cast:
                matched = links[person_id]
                pid = next(iter(matched)) if len(matched) == 1 else None
                if pid is None or len(owners[pid]) != 1:
                    pid = f"ivi:{person_id}"
                self._names.setdefault(pid, name)
                self._aliases[_norm(name)].add(pid)
                self._uids[pid].add(uid)
                evidence = self._evidence.get((uid, pid))
                if not evidence or evidence["source"] != "ivi:cast":
                    self._evidence[uid, pid] = {"name": name, "source": "ivi:cast", "url": url + "/person"}

        # A missing name on Ivi does not disprove positive P161 evidence.
        # Only a sourced role qualification can narrow an imported cast link.
        for (uid, pid), review in self.role_reviews.items():
            evidence = self._evidence.get((uid, pid))
            if (evidence and review["role"] == "narrator" and evidence["source"] == "wikidata:P161"
                    and evidence["url"] == f"https://www.wikidata.org/wiki/{review['work_id']}#P161"):
                self._uids[pid].discard(uid)
                self._wikidata_cast[uid][0].discard(pid)

    def _name_spans(self, query, original):
        tokens = list(re.finditer(r"[\w-]+", query))
        spans = defaultdict(set)
        for i, first in enumerate(tokens):
            nodes = [self._trie]
            for j in range(i, len(tokens)):
                token = tokens[j]
                if j > i and not re.fullmatch(r"[\s.]+", query[tokens[j-1].end():token.start()]):
                    break
                forms = self._lemmas.get(token.group(), ())
                nodes = [node[word] for node in nodes for word in forms if word in node]
                if not nodes:
                    break
                for node in nodes:
                    if None in node:
                        spans[first.start(), token.end()].update(node[None])
            prefix = re.search(r"\b(?:(?P<role>с\s+(?:участием|актером|актрисой))|с|без|кроме)\s+$",
                               query[:first.start()])
            if prefix:
                for word in self._lemmas.get(first.group(), ()):
                    # «С папой» and «с котом» are normal viewing/plot requests.
                    # Lowercase surname-only lookup needs a role or surname suffix.
                    if (word in self._surnames and (prefix["role"] or original[first.start()].isupper()
                            or word.endswith(("ский", "цкий", "ская", "цкая", "ов", "ев", "ин",
                                              "ова", "ева", "ина", "енко", "ян")))):
                        spans[first.span()].update(self._surnames[word])
        return spans

    def _add(self, row, pid, name, source, url):
        self._uids[pid].add(row['uid'])
        self._evidence[row['uid'], pid] = {'name': name, 'source': source, 'url': url}

    def _match(self, pid):
        return ActorMatch(self._names[pid], frozenset(self._uids[pid]), pid)

    def resolve(self, query: str) -> CreditResolution:
        normalized = query.lower().replace('ё', 'е')
        spans = self._name_spans(normalized, query)
        selected = []
        for (start, end), pids in sorted(spans.items(), key=lambda pair: (-(pair[0][1] - pair[0][0]), pair[0][0])):
            if not any(start < b and end > a for a, b, _ in selected):
                selected.append((start, end, pids))
        matches, ambiguous, excluded = {}, {}, {}
        chars = list(query)
        excluded_end = None
        for start, end, pids in sorted(selected):
            negative = re.search(
                r'\b(?:без|кроме|исключая|не\s+(?:только\s+)?с)\s+(?:(?:участия|участием|актера|актрисы)\s+)?$',
                normalized[:start],
            )
            continues_exclusion = excluded_end is not None and re.fullmatch(
                r'\s*(?:,|и|или)\s*', normalized[excluded_end:start]
            )
            is_excluded = bool(negative or continues_exclusion)
            excluded_end = end if is_excluded else None
            target = excluded if is_excluded else matches if len(pids) == 1 else ambiguous
            for pid in pids:
                target[pid] = self._match(pid)
            # Include the grammatical actor prefix in removed search text.
            prefix = re.search(r'(?:с\s+(?:актером|актрисой)|с\s+участием|с)\s*$', normalized[:start])
            if prefix:
                start = prefix.start()
            if negative:
                start = negative.start()
            chars[start:end] = ' ' * (end - start)
        remaining = ''.join(chars)
        unknown = tuple(m.group(1).strip() for m in re.finditer(r'с\s+(?:акт[её]ром|актрисой|участием)\s+([^,;.!?]+)', remaining, re.I))
        return CreditResolution(' '.join(remaining.split()), tuple(matches.values()), unknown,
                                tuple(ambiguous.values()), tuple(excluded.values()))

    def evidence(self, uid: str, match: ActorMatch):
        value = self._evidence.get((uid, match.person_id))
        return dict(value) if value else None

    def runtime(self, uid: str):
        value = self._runtime.get(uid)
        return dict(value) if value else None

    def shared_cast(self, anchor_uid: str, candidate_uid: str) -> tuple[list[str], str] | None:
        """Return independently identified performers and the candidate's P161 source."""
        left, _ = self._wikidata_cast.get(anchor_uid, (set(), ''))
        right, url = self._wikidata_cast.get(candidate_uid, (set(), ''))
        common = sorted(left & right)
        if len(common) >= 2:
            return [self._names[pid] for pid in common[:2]], url
        return None
