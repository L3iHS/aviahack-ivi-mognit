import copy
import hashlib
import json
from io import BytesIO

import pytest

from eval import metrics
from eval.mvp_search import CASES, DEFAULT_DATA, MANIFEST, Evidence, check_runtime_manifest, health_http, lines, run_case, search_http, sha256
from eval.run_eval import compare, comparison_identity, validate_comparable


@pytest.fixture(scope='module')
def evidence():
    return Evidence(DEFAULT_DATA)


def test_exact_external_fact_requires_correct_url_and_no_extra_claim(evidence):
    uid = 'm:573916'
    fact = evidence.story_facts[(uid, 'pathe:plot')]
    ground = {'source': 'pathe:plot', 'text_all': ['Mirage 2000', 'под пассажирским Airbus']}
    reason = {'kind': 'story', 'source': ground['source'], 'text': fact['text'], 'url': fact['url']}
    assert evidence.supports(uid, reason, ground)
    assert not evidence.supports(uid, {**reason, 'text': reason['text'] + ' Выдуманный факт.'}, ground)
    assert not evidence.supports(uid, {**reason, 'url': None}, ground)
    assert not evidence.supports(uid, {**reason, 'url': 'https://example.org/'}, ground)


def test_catalog_reason_requires_supported_text_and_url(evidence):
    uid = 'm:109726'
    ground = {'source': 'catalog:synopsis', 'text_all': ['аристократ']}
    text = evidence.catalogue[uid].synopsis
    reason = {'source': ground['source'], 'kind': 'story', 'text': text, 'url': 'https://www.ivi.ru/watch/109726'}
    assert evidence.supports(uid, reason, ground)
    assert not evidence.supports(uid, {**reason, 'text': text + ' Марсиане.'}, ground)
    assert not evidence.supports(uid, {**reason, 'url': 'https://example.org/'}, ground)


def test_manifest_refs_are_csv_record_numbers_and_checked(evidence):
    cases = lines(CASES)
    case = next(c for c in cases if c['id'] == 'H01')
    evidence.audit_labels([case])
    bad = copy.deepcopy(case)
    bad['targets'][0]['refs'][-1] = 'subtitles/manifest.csv#L861'
    with pytest.raises(AssertionError):
        evidence.audit_labels([bad])


def test_duplicate_ranking_rejected():
    for fn, gold in [(metrics.ndcg_at_k, {'a': 1}), (metrics.recall_at_k, {'a'}),
                     (metrics.average_precision_at_k, {'a'}), (metrics.precision_at_k, {'a'})]:
        with pytest.raises(ValueError, match='duplicate'):
            fn(['a', 'a', 'a'], gold, 3)


def test_mvp_duplicate_response_rejected(evidence):
    hit = {'item': {'uid': 'm:109726', 'title': '1+1'}, 'reasons': []}
    case = {'id': 'x', 'query': 'test', 'targets': [], 'required': {}, 'kind': 'negative'}
    with pytest.raises(ValueError, match='Duplicate'):
        run_case(lambda *_: {'status': 'ok', 'hits': [hit, hit]}, case, evidence, 3, 1)


def test_comparison_requires_matching_dataset_and_identity():
    identity = comparison_identity('dev', 10, [{'id': 'a'}], 'baseline:keyword')
    a = {'meta': {'comparison_identity': identity}, 'per_query': [{'id': 'a'}]}
    validate_comparable(a, copy.deepcopy(a))
    for key in ('query_ids', 'qrels_sha256', 'index_sha256', 'k', 'code_revision', 'dependencies_sha256'):
        b = copy.deepcopy(a)
        b['meta']['comparison_identity'][key] = 'different'
        with pytest.raises(ValueError):
            validate_comparable(a, b)
    with pytest.raises(ValueError):
        validate_comparable(a, {'meta': {}, 'per_query': []})


def test_method_changes_require_explicit_keys_and_note(capsys, tmp_path):
    identity = comparison_identity('dev', 10, [{'id': 'a'}], 'baseline:keyword')
    a = {'meta': {'name': 'old', 'comparison_identity': identity},
         'per_query': [{'id': 'a', 'query': 'test', 'answerable': True, 'abstained': False}],
         'summary': {'overall': {'baseline_score': {'score': 1, 'components': {}}}, 'by_type': {}}}
    b = copy.deepcopy(a)
    b['meta']['name'] = 'new'
    b['meta']['comparison_identity']['code_revision'] = 'new-revision'
    b['meta']['comparison_identity']['agent_code_sha256']['ivi_agent/rank.py'] = 'new-code-hash'
    with pytest.raises(ValueError, match='несопоставимые|Несопоставимые'):
        validate_comparable(a, b)
    with pytest.raises(ValueError, match='описание'):
        validate_comparable(a, b, ['code_revision', 'agent_code_sha256'])
    with pytest.raises(ValueError, match='agent_code_sha256'):
        validate_comparable(a, b, ['code_revision'], 'Новая версия ранжирования')
    paths = [tmp_path / 'old.json', tmp_path / 'new.json']
    for path, report in zip(paths, (a, b)):
        path.write_text(json.dumps(report), encoding='utf-8')
    compare(*map(str, paths), allowed_differences=['code_revision', 'agent_code_sha256'],
            note='Новая версия ранжирования')
    out = capsys.readouterr().out
    assert 'Новая версия ранжирования' in out and 'new-revision' in out
    assert 'agent_code_sha256.ivi_agent/rank.py' in out and 'new-code-hash' in out


def test_method_opt_in_never_hides_dataset_judge_or_index_changes():
    identity = comparison_identity('dev', 10, [{'id': 'a'}], 'baseline:keyword')
    a = {'meta': {'comparison_identity': identity}, 'per_query': [{'id': 'a'}]}
    b = copy.deepcopy(a)
    b['meta']['comparison_identity']['code_revision'] = 'new-revision'
    for key in ('queries_sha256', 'qrels_sha256', 'catalog_sha256', 'data_sha256', 'judge_sha256', 'k', 'query_ids'):
        changed = copy.deepcopy(b)
        changed['meta']['comparison_identity'][key] = 'different'
        with pytest.raises(ValueError, match=key):
            validate_comparable(a, changed, ['code_revision'], 'Новая версия')
        with pytest.raises(ValueError, match='Нельзя разрешить'):
            validate_comparable(a, changed, ['code_revision', key], 'Новая версия')
    b['meta']['comparison_identity']['index_sha256'] = 'new-index'
    with pytest.raises(ValueError, match='index_sha256'):
        validate_comparable(a, b, ['code_revision'], 'Новая версия')
    assert validate_comparable(a, b, ['code_revision', 'index_sha256'], 'Новый сценовый индекс') == ['code_revision', 'index_sha256']
    with pytest.raises(ValueError, match='отсутствуют'):
        validate_comparable(a, a, ['index_sha256'], 'Нет изменения')


def test_health_observed_but_not_runtime_manifest(monkeypatch):
    class Response(BytesIO):
        def __enter__(self): return self
        def __exit__(self, *args): self.close()
    urls = []
    def fake_open(req, timeout):
        urls.append(req.full_url)
        return Response(json.dumps({'build': 'abc', 'modes': {'scene_fts': 'active'}}).encode())
    monkeypatch.setattr('eval.mvp_search.urlopen', fake_open)
    result = health_http('http://127.0.0.1:8765/api/search', 2)
    assert urls == ['http://127.0.0.1:8765/api/health']
    assert result['health']['build'] == 'abc' and result['manifest_verified'] is False


def test_http_search_binds_responses_to_reported_snapshot(monkeypatch):
    snapshot = 'a' * 64
    observed = {'health': {'snapshot_id': snapshot, 'deployment': {'snapshot_id': snapshot}}}
    replies = iter([snapshot, 'b' * 64])
    bodies = []
    def fake_open(req, timeout):
        bodies.append(json.loads(req.data))
        return BytesIO(json.dumps({'snapshot_id': next(replies), 'hits': []}).encode())
    monkeypatch.setattr('eval.mvp_search.urlopen', fake_open)
    search = search_http('http://127.0.0.1:8765', 2, observed)
    search('one', 3)
    assert bodies[0]['snapshot_id'] == snapshot
    assert observed['snapshot_binding'] == 'server_reported_match'
    with pytest.raises(RuntimeError, match='does not match'):
        search('two', 3)


def test_manifest_digest_and_judge_artifacts_are_checked():
    files = {'catalog': DEFAULT_DATA / 'ivi.db', 'credits_ivi': DEFAULT_DATA / 'credits.ivi.jsonl',
             'cast_wikidata': DEFAULT_DATA / 'cast.wikidata.jsonl', 'story_facts': DEFAULT_DATA / 'story_facts.jsonl',
             'subtitle_manifest': MANIFEST}
    manifest = {'version': 1, 'artifacts': {key: {'sha256': sha256(path)} for key, path in files.items()}}
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
    runtime = {'health': {'snapshot_id': digest, 'deployment': {**manifest, 'snapshot_id': digest}}}
    check_runtime_manifest(runtime, DEFAULT_DATA)
    assert runtime['manifest_digest_matches'] and all(runtime['judge_artifacts_match'].values())
    runtime['health']['deployment']['artifacts']['catalog']['sha256'] = 'wrong'
    with pytest.raises(RuntimeError, match='manifest digest'):
        check_runtime_manifest(runtime, DEFAULT_DATA)
    changed = {key: value for key, value in runtime['health']['deployment'].items() if key != 'snapshot_id'}
    new_digest = hashlib.sha256(json.dumps(changed, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
    runtime['health']['snapshot_id'] = new_digest
    runtime['health']['deployment']['snapshot_id'] = new_digest
    with pytest.raises(RuntimeError, match='catalog'):
        check_runtime_manifest(runtime, DEFAULT_DATA)
