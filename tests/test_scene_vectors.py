import json
from pathlib import Path
import sqlite3

import numpy as np
import pytest

from ivi_agent import scene_vectors
from test_scene_search import cue, fixture_index


class FakeEncoder:
    def encode(self, texts, **kwargs):
        vectors = np.zeros((len(texts), scene_vectors.DIMENSION), dtype=np.float32)
        for vector, text in zip(vectors, texts):
            if "посылка" in text or text == "query: письмо":
                vector[0] = 1
            elif "записка" in text:
                vector[0] = 0.9
                vector[1] = np.sqrt(1 - 0.9 ** 2)
            else:
                vector[2] = 1
        return vectors


@pytest.fixture
def scene_files(tmp_path, monkeypatch):
    tracks = [cue('Это посылка.'), cue('Пришла записка.'), cue('В руке настоящее письмо.')]
    fts, report = fixture_index(tmp_path, tracks, ['OpenSubtitles', 'OpenSubtitles', 'LordFilm'])
    fts.close()
    model = tmp_path / 'local_model'
    model.mkdir()
    (model / 'model.safetensors').touch()
    monkeypatch.setattr(scene_vectors, '_encoder', lambda *args: FakeEncoder())
    vectors = tmp_path / 'vectors.npz'
    metadata = scene_vectors.build_scene_vectors(fts.path, model, vectors, tmp_path / 'manifest.csv', tmp_path)
    assert metadata['tracks'] == report['indexed_tracks'] == 2
    return vectors, fts.path, model


def test_scope_ranking_and_provenance(scene_files):
    index = scene_vectors.SceneVectorIndex(*scene_files)
    assert index._model is None
    assert index.search('письмо', set()) == []
    assert index.search('письмо', {'c:1', 'm:3'}) == []
    assert index._model is None
    assert [hit.uid for hit in index.search('письмо')] == ['m:1', 'm:2']
    hit, = index.search('письмо', {'m:2'}, limit=1)
    assert hit.uid == 'm:2' and hit.match_kind == 'semantic'
    assert hit.cue_ids == ('1',) and (hit.start_ms, hit.end_ms) == (1000, 3000)
    assert hit.text == 'Пришла записка.' and hit.time_label == 'время в дорожке'
    assert hit.srt_file == '2.ru.srt' and hit.release == 'external-release'
    assert hit.source == 'OpenSubtitles' and hit.source_url is None
    assert Path(hit.manifest_ref).name == 'manifest.csv#L3' and len(hit.sha256) == 64
    assert index.search('глокая куздра штеко будланула бокра') == []
    index.close()


def test_rejects_mismatched_corpus_and_short_window(scene_files):
    index = scene_vectors.SceneVectorIndex(*scene_files)
    with sqlite3.connect(scene_files[1]) as db:
        db.execute("UPDATE scenes SET sha256='wrong' WHERE uid='m:2'")
    with pytest.raises(ValueError, match='invalid source window'):
        index.search('письмо', {'m:2'})
    with sqlite3.connect(scene_files[1]) as db:
        metadata = index.metadata['source'] | {'manifest_sha256': 'wrong'}
        db.execute("UPDATE metadata SET value=? WHERE key='build'", (json.dumps(metadata),))
    with pytest.raises(ValueError, match='different FTS scene database'):
        scene_vectors.SceneVectorIndex(*scene_files)


def test_windows_cover_the_track_and_overlap_boundary_dialogue():
    starts = [0, 47_000, 50_000, 65_000, 137_000]
    cues = [(str(i), start, start + 500, str(i)) for i, start in enumerate(starts)]
    result = list(scene_vectors._windows(cues))
    assert result == [(0, 3, '0 1 2'), (2, 4, '2 3'), (4, 5, '4')]


@pytest.mark.parametrize("caption", [".", "Subtitled by Example", "Посвящается памяти Алексея"])
def test_technical_caption_is_not_a_scene_candidate(scene_files, caption):
    with sqlite3.connect(scene_files[1]) as db:
        db.execute("UPDATE scenes SET text=? WHERE uid='m:1'", (caption,))
    index = scene_vectors.SceneVectorIndex(*scene_files)
    assert index.search('письмо', {'m:1'}) == []
    assert [hit.uid for hit in index.search('письмо')] == ['m:2']
