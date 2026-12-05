"""Общие фикстуры тестов.

Планировщик LLM (T-0040) в тестах по умолчанию выключен: прогоны детерминированы и не тратят ключ, даже если
в окружении разработчика задан ключ провайдера. Явное `IVI_PLANNER=auto|on` в окружении сохраняется.
"""
import os
import shutil
from pathlib import Path

import pytest

os.environ.setdefault("IVI_PLANNER", "off")

ROOT = Path(__file__).resolve().parents[1]
# «Брестская крепость», «Брат», «Брат 2» и ещё две дорожки — достаточно для проверок реплик.
SCENE_TRACKS = ("39492.ru.srt", "33531.ru.srt", "33560.ru.srt", "115686.ru.srt", "491781.ru.srt")


@pytest.fixture(scope="session")
def planner_session(tmp_path_factory):
    """SessionSearch на реальном каталоге и маленьком индексе субтитров, без планировщика из окружения."""
    from ivi_agent.agent import Agent
    from ivi_agent.scene_search import build_scene_index
    from ivi_agent.session_search import SessionSearch

    directory = tmp_path_factory.mktemp("planner-scenes")
    for filename in SCENE_TRACKS:
        shutil.copyfile(ROOT / "subtitles" / filename, directory / filename)
    index = directory / "scenes.db"
    build_scene_index(ROOT / "subtitles" / "manifest.csv", directory, index)
    session = SessionSearch(Agent(), index, planner=False)
    yield session
    session.close()
