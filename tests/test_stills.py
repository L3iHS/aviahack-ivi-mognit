from collections import defaultdict
from dataclasses import replace
from pathlib import Path
import json
import shutil

import numpy as np
import pytest

from eval import bge_index as bge
from eval.stills import _write_index, load_cases
from ivi_agent import stills
from ivi_agent.data import load_catalog


ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "data/visual_demo"
TARGET = "intouchables_2011_01"
TARGET_UID = "m:109726"


@pytest.fixture
def package(tmp_path):
    demo = tmp_path / "visual_demo"
    demo.mkdir()
    for name in ("collection.json", "manifest.jsonl", "captions.jsonl"):
        shutil.copyfile(DEMO / name, demo / name)
    catalog = load_catalog(str(ROOT / "data/ivi.db"))
    corpus = stills.read_corpus(demo, catalog)
    frames = corpus[0]
    basis = np.zeros(bge.DIM, dtype=np.float32)
    basis[0] = 1
    similarities = {TARGET: 0.93, "intouchables_2011_02": 0.929, "green_book_2018_01": 0.85}
    vectors = np.zeros((len(frames), bge.DIM), dtype="<f4")
    vectors[:, 0] = [similarities.get(frame.image_id, 0.20) for frame in frames]
    vectors[:, 1] = np.sqrt(1 - vectors[:, 0] ** 2)
    _write_index(demo, corpus, vectors, "titled", "cpu", 0)
    return demo, {item.uid: item for item in catalog}, basis


def test_stills_requires_similarity_and_between_film_margin(package):
    demo, catalog, basis = package
    index = stills.StillIndex(demo, catalog)
    hits, trace = stills.retrieve(index, None, "Мужчина пляшет в зале", None, query_vector=basis,
                                  min_sim=0.90, margin=0.07)
    assert trace["status"] == "used" and trace["count"] == 24
    assert trace["selected_uids"] == [TARGET_UID] and trace["gap"] == pytest.approx(0.08)
    assert trace["top"][1]["uid"] == TARGET_UID
    (_, reason), = hits
    assert reason.image_id == TARGET and reason.uid == TARGET_UID and reason.layer == "still"
    assert reason.retrieval == "bge-m3" and reason.time is None
    assert reason.image_url == f"/api/stills/{TARGET}.jpg" and reason.source_page.startswith("https://")
    assert "музыканты" in reason.text and "время в фильме не указано" in reason.time_label
    assert stills.retrieve(index, None, "query", None, query_vector=basis, min_sim=0.94)[1]["status"] == "no_match"
    assert stills.retrieve(index, None, "query", None, query_vector=basis, margin=0.09)[1]["status"] == "no_match"


def test_stills_masks_before_encoding_and_ranking(package):
    demo, catalog, basis = package
    index = stills.StillIndex(demo, catalog)

    class Encoder:
        calls = 0

        def encode_query(self, query):
            self.calls += 1
            return basis

    encoder = Encoder()
    assert stills.retrieve(index, encoder, "query", {"c:109726"})[1]["count"] == 0
    assert encoder.calls == 0
    hits, trace = stills.retrieve(index, encoder, "query", {"m:439400"}, min_sim=0.84, margin=0.2)
    assert encoder.calls == 1 and trace["gap"] is None and trace["count"] == 8
    assert trace["selected_uids"] == ["m:439400"]
    assert all(row["uid"] == "m:439400" for row in trace["top"]) and hits[0][1].uid == "m:439400"
    assert stills.retrieve(index, None, "query", None)[1]["status"] == "unavailable:no_model"
    assert stills.retrieve(index, encoder, "query", None, query_vector=[1, 0])[1]["status"] == "error:ValueError"


@pytest.mark.parametrize("changed", ["caption", "manifest", "catalog", "array_order"])
def test_stills_reports_stale_sources(package, changed):
    demo, catalog, _ = package
    if changed == "caption":
        path = demo / "captions.jsonl"
        path.write_text(path.read_text().replace("танцует", "стоит", 1))
    elif changed == "manifest":
        path = demo / "manifest.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["sha256"] = "0" * 64
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    elif changed == "catalog":
        catalog[TARGET_UID] = replace(catalog[TARGET_UID], country="США")
    else:
        path = demo / stills.VECTORS_NAME
        with np.load(path) as arrays:
            vectors, image_ids = arrays["vectors"], arrays["image_ids"][::-1]
        np.savez(path, vectors=vectors, image_ids=image_ids)
        manifest_path = demo / stills.MANIFEST_NAME
        metadata = json.loads(manifest_path.read_text())
        metadata["vectors_sha256"] = bge.file_sha256(path)
        manifest_path.write_text(json.dumps(metadata))
    with pytest.raises(stills.StillIndexUnavailable) as failure:
        stills.StillIndex(demo, catalog)
    assert failure.value.status == "unavailable:stale_vectors"


def test_stills_reports_missing_vectors_and_missing_catalog_binding(package):
    demo, catalog, _ = package
    (demo / stills.VECTORS_NAME).unlink()
    with pytest.raises(stills.StillIndexUnavailable) as failure:
        stills.StillIndex(demo, catalog)
    assert failure.value.status == "unavailable:no_vectors"
    del catalog[TARGET_UID]
    frames, _, skipped = stills.read_corpus(demo, catalog)
    assert len(frames) == 16 and len(skipped) == 8
    assert all(row["reason"] == "missing_catalog_uid" and row["uid"] == TARGET_UID for row in skipped)


def test_stills_serves_only_manifest_bytes_without_requiring_jpegs_for_reasons(package):
    demo, catalog, basis = package
    index = stills.StillIndex(demo, catalog)
    assert index.image_bytes(TARGET) is None
    hits, _ = stills.retrieve(index, None, "query", None, query_vector=basis, min_sim=0.8, margin=0.07)
    assert hits[0][1].text

    relative = Path("images/intouchables_2011/01.jpg")
    target_path = demo / relative
    target_path.parent.mkdir(parents=True)
    image = (DEMO / relative).read_bytes()
    target_path.write_bytes(image)
    assert index.image_bytes(TARGET) == image
    assert index.image_path(TARGET) == target_path.resolve()
    assert index.image_bytes("../" + TARGET) is None
    target_path.write_bytes(image[:-1] + bytes([image[-1] ^ 1]))
    assert index.image_bytes(TARGET) is None
    outside = demo.parent / "outside.jpg"
    outside.write_bytes(image)
    target_path.unlink()
    target_path.symlink_to(outside)
    assert index.image_bytes(TARGET) is None


def test_stills_cases_immutable_and_frames_do_not_cross_splits():
    path = ROOT / "eval/stills_cases.jsonl"
    groups = defaultdict(set)
    for split in ("dev", "holdout"):
        rows = load_cases(path, split)
        assert sum(row["kind"] == "close" for row in rows) == 24
        assert sum(row["kind"] == "loosely" for row in rows) == 12
        for row in rows:
            if row.get("expected_image_id"):
                groups[row["expected_image_id"]].add(split)
    assert len(groups) == 24 and all(len(splits) == 1 for splits in groups.values())
