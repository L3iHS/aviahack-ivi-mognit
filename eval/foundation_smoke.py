"""Black-box MVP HTTP smoke (stdlib only).

Run against either the default lexical server or a server launched with E5:
    python -m eval.foundation_smoke
    python -m eval.foundation_smoke --url http://127.0.0.1:18767 --mode e5
The requested mode must match the server's reported indexes. All modes
must satisfy the same public contracts. Exit 1 means a failed check.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4


def require(condition, message):
    if not condition:
        raise AssertionError(message)


class Smoke:
    def __init__(self, url, timeout):
        self.origin = url.rstrip('/').removesuffix('/api/search')
        self.endpoint = self.origin + '/api/search'
        self.timeout = timeout
        self.exchanges = []

    def health(self, mode):
        with urlopen(self.origin + '/api/health', timeout=self.timeout) as response:
            health = json.load(response)
        require(health.get('service') == 'ivi-foundation' and bool(health.get('build')),
                'Expected a server with foundation build metadata')
        require(health.get('ui') == 'seans', 'Expected the React application')
        modes = health.get('modes', {})
        if mode == 'auto':
            mode = 'bge' if modes.get('bge_m3') == 'active' else 'e5' if modes.get('scene_e5') == 'active' else 'default'
        e5 = 'active' if mode == 'e5' else 'off'
        bge = 'active' if mode == 'bge' else 'off'
        require(modes.get('scene_fts') == 'active' and modes.get('scene_e5') == e5
                and modes.get('plot_e5') == e5 and modes.get('bge_m3', 'off') == bge,
                f'Unexpected indexes in {mode} mode: {modes}')
        return health

    def post(self, query, conversation=None, expected=200, **extra):
        body = dict(query=query, conversation_id=conversation or uuid4().hex, k=10)
        body.update(extra)
        request = Request(self.endpoint, json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
        try:
            response = urlopen(request, timeout=self.timeout)
        except HTTPError as error:
            response = error
        with response:
            status, result = response.status, json.load(response)
        self.exchanges.append({'request': body, 'http_status': status, 'response': result})
        require(status == expected, f'HTTP {status}, expected {expected}: {result}')
        if expected == 200:
            require(not result.get('stub'), 'Stub response')
            require(result.get('status') in {'ok', 'no_results', 'needs_clarification'}, 'Invalid status')
            require(bool(result.get('trace_id')), 'Missing trace_id')
            hits = result['hits']
            require(result['empty'] == (not hits), 'empty contradicts hits')
            require(len({h['item']['uid'] for h in hits}) == len(hits), 'Duplicate cards')
            for hit in hits:
                require(bool(hit['item'].get('url')), 'Missing catalogue source')
                require(any(r.get('text') and r.get('source') for r in hit['reasons']), 'Missing grounded explanation')
        return result

    def ok(self, query, **kwargs):
        result = self.post(query, **kwargs)
        require(result['status'] == 'ok' and result['hits'], f'Expected cards: {result["status"]}')
        return result

    @staticmethod
    def target(result, uid):
        hit = next((h for h in result['hits'] if h['item']['uid'] == uid), None)
        require(hit is not None, f'Missing target {uid}; got {[h["item"]["uid"] for h in result["hits"]]}')
        return hit

    @staticmethod
    def empty(result):
        require(result['status'] == 'no_results' and not result['hits'], 'Expected strict empty')
        require(result['next_cursor'] is None, 'Empty has cursor')
        require(result['message'] == 'В текущей подборке ничего не нашли', 'Empty heading changed')

    def title(self):
        result = self.ok('Такси 2')
        require(result['hits'][0]['item']['uid'] == 'm:114984', 'Exact title not first')

    def film_series(self):
        cid = uuid4().hex
        brother, sequel = 'm:33531', 'm:33560'
        first = self.ok('Брат', conversation=cid)
        switched = self.ok('Брат 2', conversation=cid, context={**first['context'], 'refine': True})
        fresh = self.ok('Брат 2')
        for result, order in [(first, [brother, sequel]), (switched, [sequel, brother]), (fresh, [sequel, brother])]:
            require([h['item']['uid'] for h in result['hits'][:2]] == order, 'Wrong order of verified parts')
            require(any(r['kind'] == 'franchise' and r.get('url') for r in result['hits'][1]['reasons']),
                    'Related part lacks evidence')
        narrow = self.ok('Только «Брат 2»')
        require([h['item']['uid'] for h in narrow['hits']] == [sequel], 'Explicit exact title was broadened')

    def filters(self):
        cid = uuid4().hex
        original = self.ok('Французские комедии, рейтинг Иви от 7', conversation=cid)
        result = self.ok('Только до 16+', conversation=cid, context=original['context'])
        for hit in original['hits'] + result['hits']:
            item = hit['item']
            require('Франция' in (item['country'] or '') and 'Комедии' in item['genres'] and item['rating'] >= 7,
                    'Country/genre/rating lost')
        require(all(h['item']['age'] <= 16 for h in result['hits']), 'Age refinement lost')

    def actor(self):
        result = self.ok('Боевики с Бенуа Мажимелем до 100 минут')
        self.target(result, 'm:573916')
        for hit in result['hits']:
            require(any(r['kind'] == 'actor' and r.get('url') for r in hit['reasons']), 'Missing actor evidence')
            require(any(r['source'] == 'ivi:duration' and r.get('url') for r in hit['reasons']), 'Missing duration evidence')

    def duration(self):
        cid = uuid4().hex
        original = self.ok('Такси 2', conversation=cid)
        short = self.ok('меньше 85 минут', conversation=cid, context=original['context'])
        hit = self.target(short, 'm:114984')
        require(any(r['source'] == 'ivi:duration' and '84 мин 48 с' in r['text'] for r in hit['reasons']), 'Seconds lost')
        self.empty(self.post('до 84 минут', conversation=cid, context=original['context']))

    def plot(self):
        hit = self.target(self.ok('Помню сцену, где лётчики преследуют угнанный Mirage'), 'm:573916')
        require(any(r['source'] == 'pathe:plot' and r.get('url') and 'Mirage 2000' in r['text'] for r in hit['reasons']), 'Missing plot evidence')

    def quote(self):
        hit = self.target(self.ok('В каком фильме звучит реплика «немцы сбросили на Брестскую крепость»?'), 'm:39492')
        require(any(r['kind'] == 'scene' and r.get('match_kind') == 'exact'
                    and 0 <= r.get('start_ms', -1) < r.get('end_ms', -1)
                    and r.get('manifest_ref') and 'OpenSubtitles' in r['source']
                    and r.get('time_label') == 'время в дорожке' for r in hit['reasons']), 'Missing exact quote/track/time evidence')

    def mood(self):
        result = self.ok('После работы хочу напряжённый французский боевик, не выше 16+')
        require(bool(result['interpretation']['preferences']), 'Missing tone preference')
        require(any(r['kind'] == 'mood' and r.get('url') for r in result['hits'][0]['reasons']), 'Top mood result lacks evidence')
        for hit in result['hits']:
            item = hit['item']
            require('Франция' in (item['country'] or '') and 'Боевики' in item['genres'] and item['age'] <= 16, 'Mood lost filters')

    def clarification(self):
        cid = uuid4().hex
        vague = self.post('Что посмотреть?', conversation=cid)
        require(vague['status'] == 'needs_clarification' and not vague['hits'], 'Missing clarification')
        prompt = vague['clarification']
        require(prompt['question'].count('?') == 1 and 'Спокойное' in prompt['options'], 'Missing actionable question')
        self.ok('Спокойное', conversation=cid, context=vague['context'])

    def situation_selection(self):
        cid = uuid4().hex
        query = 'Сдал последний экзамен, наконец добрался домой'
        first = self.ok(query, conversation=cid)
        require(first['interpretation'].get('situation') and not first['clarification'], 'Missing open situation')
        require(len(first['hits']) == 3 and not first['next_cursor'], 'Expected a small first selection')
        moods = [{r['text'] for r in hit['reasons'] if r['kind'] == 'mood' and r.get('url')} for hit in first['hits']]
        require(all(moods) and len(set.union(*moods)) >= 3, 'Expected three grounded tone explanations')
        calm = next((s for s in first['suggestions'] if s['query'] == 'Спокойное'), None)
        require(calm is not None, 'Missing optional calm refinement')
        choice = self.ok(calm['query'], conversation=cid, context={**first['context'], 'refine': True})
        require(choice['context']['turns'] == [query, calm['query']] and choice['interpretation']['situation']
                and 'Настроение · уютное' in choice['interpretation']['preferences'], 'Lost situation or chosen tone')

    def confirmation(self):
        cid = uuid4().hex
        original = self.post('Французские фильмы-комедии 2022 года не выше 12+', conversation=cid)
        self.empty(original)
        option = next((s for s in original['suggestions'] if s['label'] == 'С 2022 года'), None)
        require(option is not None, 'Missing year relaxation suggestion')
        result = self.ok(option['query'], conversation=cid, context=original['context'])
        for hit in result['hits']:
            item = hit['item']
            require(item['year_from'] >= 2022 and 'Франция' in (item['country'] or '')
                    and 'Комедии' in item['genres'] and item['age'] <= 12, 'Confirmed suggestion lost filters')

    def strict_empty(self):
        self.empty(self.post('Французские комедии после 2099 года'))

    def cursor(self):
        query, cid = 'Топ 10 французских комедий', uuid4().hex
        first = self.ok(query, conversation=cid, k=2)
        require(bool(first['next_cursor']), 'Missing pagination cursor')
        second = self.ok(query, conversation=cid, k=2, cursor=first['next_cursor'])
        require(second['trace_id'] == first['trace_id'], 'Pagination changed snapshot')
        require(not ({h['item']['uid'] for h in first['hits']} & {h['item']['uid'] for h in second['hits']}), 'Pagination duplicates')
        for token, owner in [('malformed', cid), (first['next_cursor'], uuid4().hex)]:
            rejected = self.post(query, conversation=owner, cursor=token, expected=409)
            require(rejected.get('code') == 'cursor_unavailable' and not rejected.get('hits'), 'Cursor error became search results')

    def screenshot_regression(self):
        cid = uuid4().hex
        original = self.ok('Хочу поплакать', conversation=cid)
        result = self.ok('негр с инвалидом', conversation=cid, context={**original['context'], 'refine': True})
        hit = self.target(result, 'm:109726')
        require(any(r['source'] == 'catalog:synopsis' for r in hit['reasons']), 'Recall lacks synopsis evidence')
        require('Настроение · трогательное' in result['interpretation']['preferences'], 'Explicit refinement lost touching mood')

    def neutral_paraphrase(self):
        hit = self.target(self.ok('Аристократ колясочник'), 'm:109726')
        require(any(r['source'] == 'catalog:synopsis' for r in hit['reasons']), 'Paraphrase lacks synopsis evidence')

    def original_title(self):
        response = self.ok('Intouchables')
        first = response['hits'][0]
        require(first['item']['uid'] == 'm:109726', 'Original title did not resolve to 1+1')
        require(any(r['source'] == 'ivi:original_title' and r.get('url') for r in first['reasons']),
                'Original title lost its Иви source')

    def title_or_incidental_dialogue(self):
        named = self.post('Ищу фильм «Живая сталь»')
        bare = self.post('живая сталь')
        if named['hits']:
            # A future catalog may actually contain this film.
            require(named['hits'][0]['item']['title'].casefold() == 'живая сталь', 'Unexpected named movie')
            require(bare['hits'] and bare['hits'][0]['item']['uid'] == named['hits'][0]['item']['uid'],
                    'Direct title lost to incidental dialogue')
        else:
            require(named['status'] == 'no_results' and named['trace'].get('why_empty') == 'title_not_in_catalog',
                    'Unknown named title was interpreted as a scene')
            require(bare['status'] == 'no_results' and not bare['hits'],
                    'Two ambiguous stems promoted incidental dialogue')

    def quote_then_title(self):
        phrase = 'не брат ты мне'
        cid = uuid4().hex
        original = self.ok(phrase, conversation=cid, k=3)
        for uid in ('m:33531', 'm:115686'):
            hit = self.target(original, uid)
            require(any(r.get('match_kind') == 'exact' and phrase in r['text'].lower()
                        for r in hit['reasons']), f'Missing literal evidence for {uid}')
        narrowed = self.ok('брат', conversation=cid, context={**original['context'], 'refine': True})
        require([h['item']['uid'] for h in narrowed['hits']] == ['m:33531'], 'Title did not narrow the quote')
        require(any(r.get('match_kind') == 'exact' for r in narrowed['hits'][0]['reasons']), 'Lost quote evidence')
        fresh = self.ok('брат', conversation=cid)
        require(fresh['context']['turns'] == ['брат'], 'Fresh search reused a previous quote')
        require(any(r['kind'] == 'title' for r in self.target(fresh, 'm:33531')['reasons']), 'Lost title evidence')

    def date_collision(self):
        result = self.ok('Ищу фильм после 2018 года')
        require(all(h['item']['year_from'] > 2018 for h in result['hits']), 'Date was interpreted as title')
        require(result['plan']['constraints']['year_min'] == 2019, 'Missing strict date constraint')

    def positive_after_title(self):
        result = self.ok('Ищу фильм «После» 2019 года')
        require(any(h['item']['title'].casefold() == 'после' and h['item']['year_from'] == 2019 for h in result['hits']), 'Actual title После lost')


SCENARIOS = ('title', 'film_series', 'filters', 'actor', 'duration', 'plot', 'quote', 'mood', 'clarification', 'situation_selection',
             'confirmation', 'strict_empty', 'cursor', 'screenshot_regression', 'neutral_paraphrase',
             'date_collision', 'positive_after_title', 'quote_then_title', 'original_title', 'title_or_incidental_dialogue')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8765')
    parser.add_argument('--mode', choices=('auto', 'default', 'e5', 'bge'), default='auto')
    parser.add_argument('--revision', help='Deployed server revision/configuration label; not inferred from local git')
    parser.add_argument('--timeout', type=float, default=90)
    parser.add_argument('--output', type=Path, help='Write report including all HTTP requests and responses')
    args = parser.parse_args()
    smoke, rows = Smoke(args.url, args.timeout), []
    for name in SCENARIOS:
        start, offset = perf_counter(), len(smoke.exchanges)
        try:
            getattr(smoke, name)()
            row = {'scenario': name, 'passed': True}
        except Exception as error:
            row = {'scenario': name, 'passed': False, 'error': f'{type(error).__name__}: {error}'}
        row.update(elapsed_ms=round((perf_counter() - start) * 1000), exchanges=smoke.exchanges[offset:])
        rows.append(row)
        print(f'{"PASS" if row["passed"] else "FAIL"} {name}' + (f': {row["error"]}' if not row['passed'] else ''))
    try:
        health = smoke.health(args.mode)
    except Exception as error:
        health = None
        print(f'FAIL health: {type(error).__name__}: {error}')
    report = dict(protocol='foundation-http-smoke-v1', url=args.url, mode=args.mode,
                  revision=args.revision, health=health, passed=sum(r['passed'] for r in rows),
                  total=len(rows), scenarios=rows)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(f'{report["passed"]}/{report["total"]} scenarios passed ({args.mode})')
    return 0 if health is not None and all(r['passed'] for r in rows) else 1


if __name__ == '__main__':
    raise SystemExit(main())
