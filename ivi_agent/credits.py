"""Deterministic, positive-only cast evidence from offline public sources."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Iterable

from .types import Item

DATA = Path(__file__).resolve().parent.parent / 'data'


def _norm(text: str) -> str:
    return ' '.join(re.findall(r'[\w-]+', text.lower().replace('ё', 'е')))


def _ordered(name: str) -> str:
    if ',' in name:
        surname, rest = name.split(',', 1)
        return rest.strip() + ' ' + surname.strip()
    return name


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
    elif word.endswith('я'):
        forms.update(word[:-1] + end for end in ('и', 'е', 'ю', 'ей', 'ею'))
    elif word.endswith(('ов', 'ев', 'ин', 'ын')):
        forms.update(word + end for end in ('а', 'у', 'ым', 'е'))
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
                 ivi_path=DATA / 'credits.ivi.jsonl'):
        self.items = {item.uid: item for item in items}
        self._names = {}
        self._uids = defaultdict(set)
        self._aliases = defaultdict(set)
        self._evidence = {}
        self._wikidata_cast = {}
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
        for row, source in rows:
            if source != 'wikidata:P161':
                continue
            ids = {person['person_id'] for person in row['cast']}
            self._wikidata_cast[row['uid']] = (ids, row['source_url'])
            for person in row['cast']:
                pid = person['person_id']
                name = _ordered(person.get('name_ru') or person['name_en'])
                self._names[pid] = name
                for alias in (name, person.get('name_en', ''), *person.get('aliases', [])):
                    if alias:
                        self._aliases[_norm(alias)].add(pid)
                parts = name.split()
                if len(parts) == 3 and parts[1].endswith(('вич', 'вна', 'ична')):
                    self._aliases[_norm(parts[0] + ' ' + parts[-1])].add(pid)
                if _norm(name) == 'пьер нине':
                    self._aliases['пьер нинэ'].add(pid)
                self._add(row, pid, name, source, row['source_url'])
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
                aliases = {_norm(name)}
                if _norm(name) == 'пьер нинэ':
                    aliases.add('пьер нине')
                # A short public name may link to an expanded Wikidata name only
                # when the same title provides a unique matching identity.
                candidates = set().union(*(self._aliases[a] for a in aliases))
                local = {pid for pid in candidates if row['uid'] in self._uids[pid]}
                pid = (next(iter(local)) if len(local) == 1 else
                       next(iter(candidates)) if len(candidates) == 1 else person['url'])
                self._names.setdefault(pid, name)
                for alias in aliases:
                    self._aliases[alias].add(pid)
                self._add(row, pid, name, source, row['credits_url'])
        patterns = []
        for alias, pids in self._aliases.items():
            words = alias.split()
            if len(words) < 2:
                continue
            pattern = r'(?<!\w)' + r'[\s.]+'.join('(?:' + '|'.join(re.escape(x) for x in sorted(_forms(w), key=len, reverse=True)) + ')' for w in words) + r'(?!\w)'
            patterns.append((re.compile(pattern, re.I), pids))
        self._patterns = patterns

    def _add(self, row, pid, name, source, url):
        self._uids[pid].add(row['uid'])
        self._evidence[row['uid'], pid] = {'name': name, 'source': source, 'url': url}

    def _match(self, pid):
        return ActorMatch(self._names[pid], frozenset(self._uids[pid]), pid)

    def resolve(self, query: str) -> CreditResolution:
        normalized = query.lower().replace('ё', 'е')
        spans = defaultdict(set)
        for pattern, pids in self._patterns:
            for found in pattern.finditer(normalized):
                spans[found.span()].update(pids)
        selected = []
        for (start, end), pids in sorted(spans.items(), key=lambda pair: (-(pair[0][1] - pair[0][0]), pair[0][0])):
            if not any(start < b and end > a for a, b, _ in selected):
                selected.append((start, end, pids))
        matches, ambiguous, excluded = {}, {}, {}
        chars = list(query)
        for start, end, pids in selected:
            negative = re.search(
                r'\b(?:без|кроме|исключая|не\s+(?:только\s+)?с)\s+(?:(?:участия|участием|актера|актрисы)\s+)?$',
                normalized[:start],
            )
            target = excluded if negative else matches if len(pids) == 1 else ambiguous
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
