"""Runtime configuration and retrieval for the verified demo frames."""
from __future__ import annotations

import logging
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

from .stills import DEFAULT_MARGIN, DEFAULT_MIN_SIM, StillIndex, StillIndexUnavailable, retrieve

LOG = logging.getLogger(__name__)
VISUAL_DEMO = Path(__file__).resolve().parents[1] / "data/visual_demo"
_VISUAL = re.compile(
    r"\b(?:кадр\w*|на\s+экран\w*|видно|(?:танцу|прыга|сид|сто|леж|держ|ката|убега|беж)"
    r"(?:ет|ит|ют|ят|ютcя|итcя|ютcь|етcя)|в\s+(?:кожан\w*|нарядн\w*|бел\w*|ч[её]рн\w*)\s+"
    r"(?:куртк\w*|зал\w*|костюм\w*|плать\w*))\b", re.I)


def visual_request(text: str) -> bool:
    return bool(_VISUAL.search(text))


@dataclass(frozen=True)
class DemoStills:
    index: StillIndex | None = None
    status: str = "off"
    min_sim: float = DEFAULT_MIN_SIM
    margin: float = DEFAULT_MARGIN

    @classmethod
    def load(cls, items) -> DemoStills:
        mode = os.getenv("IVI_STILLS", "off").strip().lower()
        if mode == "off":
            return cls()
        try:
            similarity = float(os.getenv("IVI_STILLS_MIN_SIM", str(DEFAULT_MIN_SIM)))
            margin = float(os.getenv("IVI_STILLS_MARGIN", str(DEFAULT_MARGIN)))
            if (mode not in {"on", "auto"} or not math.isfinite(similarity) or not -1 <= similarity <= 1
                    or not math.isfinite(margin) or not 0 <= margin <= 2):
                raise ValueError("Invalid IVI_STILLS settings")
        except ValueError:
            LOG.warning("Invalid stills configuration")
            return cls(status="unavailable:invalid_config")
        try:
            index = StillIndex(VISUAL_DEMO, items)
        except StillIndexUnavailable as exc:
            LOG.warning("Still index unavailable: %s", exc.status)
            return cls(status=exc.status, min_sim=similarity, margin=margin)
        return cls(index, "ready", similarity, margin)

    def query_vector(self, bge, text: str):
        if self.index is None or bge is None:
            return None
        try:
            return bge.encode_query(text)
        except (AttributeError, OSError, RuntimeError, ValueError):
            LOG.warning("BGE encoding unavailable for stills", exc_info=True)
            return None

    def search(self, bge, text: str, eligible, *, query_vector=None):
        return retrieve(self.index, bge, text, eligible, query_vector=query_vector,
                        min_sim=self.min_sim, margin=self.margin, unavailable=self.status)

    def health(self, bge) -> dict:
        detail = "unavailable:no_model" if self.index is not None and bge is None else self.status
        state = detail if detail in {"off", "ready"} else "unavailable"
        return {"stills": state, "stills_warning": detail if state == "unavailable" else None,
                "stills_version": self.index.metadata.get("version") if self.index is not None else None}
