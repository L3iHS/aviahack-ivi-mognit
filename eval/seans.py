"""Run the stateless benchmark through the same search as the React app."""

from os import environ
from pathlib import Path

from ivi_agent.agent import Agent
from ivi_agent.session_search import DATA_DIR, SessionSearch


class SeansAgent:
    def __init__(self) -> None:
        path = Path(environ.get("IVI_EVAL_SCENES", DATA_DIR / "scenes.db"))
        if not path.is_file():
            raise FileNotFoundError(f"Сначала соберите индекс субтитров: {path}")
        self.worker = SessionSearch(Agent(), path)

    def search(self, query, k=10):
        response = self.worker.search(query).response
        response.hits = response.hits[:k]
        return response
