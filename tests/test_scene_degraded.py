import json
import shutil
import threading
from urllib.request import Request, urlopen

import pytest

from ivi_agent import server
from ivi_agent.scene_search import build_scene_index
from ivi_agent.session_search import SCENES_UNAVAILABLE


@pytest.fixture(scope='module', params=['missing', 'invalid', 'active'])
def scene_server(request, tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp('scene-' + request.param)
    path = tmp_path / 'scenes.db'
    if request.param == 'invalid':
        path.write_bytes(b'not a sqlite index')
    elif request.param == 'active':
        shutil.copyfile(server.ROOT / 'subtitles/39492.ru.srt', tmp_path / '39492.ru.srt')
        build_scene_index(server.ROOT / 'subtitles/manifest.csv', tmp_path, path)
    srv = server.make_server(port=0, scenes=path)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    endpoint = f'http://127.0.0.1:{srv.server_port}'
    def get(path):
        with urlopen(endpoint + path, timeout=30) as response:
            return json.load(response)
    def post(query):
        req = Request(endpoint + '/api/search', json.dumps({'query': query, 'k': 3, 'conversation_id': 'test'}).encode(),
                      headers={'Content-Type': 'application/json'})
        with urlopen(req, timeout=30) as response:
            return json.load(response)
    try:
        yield request.param, get, post
    finally:
        srv.shutdown(); srv.server_close(); thread.join()


@pytest.mark.parametrize('query', ['не брат ты мне', 'Ищу фильм с репликой “Без насилия”'])
def test_scene_search_reports_missing_index_without_masking_quote(scene_server, query):
    mode, get, post = scene_server
    assert get('/api/health')['modes']['scene_fts'] == mode
    response = post(query)
    assert response['status'] == 'no_results'
    if mode == 'active':
        assert SCENES_UNAVAILABLE not in response['warnings']
        assert response['trace']['why_empty'] == 'no_supported_match'
    else:
        assert SCENES_UNAVAILABLE in response['warnings']
        assert response['message'] == 'Не удалось проверить совпадения в субтитрах'
        assert response['trace']['why_empty'] == 'subtitles_unavailable'


def test_catalog_search_works_without_scene_warning(scene_server):
    mode, _, post = scene_server
    response = post('1+1')
    assert response['status'] == 'ok'
    assert response['hits'][0]['item']['title'] == '1+1'
    assert SCENES_UNAVAILABLE not in response['warnings']


def test_scene_request_keeps_catalogue_fallback_with_clear_limit(scene_server):
    mode, _, post = scene_server
    response = post('Помню фильм, где аристократ нанимает помощника')
    assert any(hit['item']['title'] == '1+1' and
               any(reason['source'] == 'catalog:synopsis' for reason in hit['reasons'])
               for hit in response['hits'])
    assert (SCENES_UNAVAILABLE in response['warnings']) == (mode != 'active')


def test_known_subtitle_result_when_index_available(scene_server):
    mode, _, post = scene_server
    response = post('Помню сцену: двухтонную бомбу')
    if mode == 'active':
        assert SCENES_UNAVAILABLE not in response['warnings']
        assert any(hit['item']['title'] == 'Брестская крепость' for hit in response['hits'])
    else:
        assert SCENES_UNAVAILABLE in response['warnings']
