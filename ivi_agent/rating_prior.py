"""Build and use paired Иви rating observations from the offline metadata snapshot."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .data import load_catalog
from .types import Item


DATA = Path(__file__).resolve().parents[1] / "data"
SNAPSHOT = DATA / "ivi_rating_votes.csv"
FIELDS = ("uid", "title", "ivi_rating_10", "ivi_rating_10_count", "fetched_at", "source_url")
META_FIELDS = {"id", "kind", *FIELDS[1:]}


def build_snapshot(items: list[Item], raw_dir: Path, output: Path) -> Counter:
    """The directory, header and catalogue must agree on identity before a pair is eligible."""
    counts = Counter()
    with TemporaryDirectory(dir=output.parent) as temp_dir:
        temp = Path(temp_dir) / output.name
        with temp.open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, FIELDS, lineterminator="\n")
            writer.writeheader()
            for item in sorted(items, key=lambda it: it.uid):
                path = raw_dir / item.kind / f"{item.id}.md"
                if not path.is_file():
                    counts["missing"] += 1
                    continue
                with path.open(encoding="utf-8") as source:
                    if next(source, "").strip() != "---":
                        raise ValueError(f"Missing metadata header: {path}")
                    meta = {}
                    for line in source:
                        if line.strip() == "---":
                            break
                        key, _, value = line.partition(": ")
                        if key in META_FIELDS:
                            meta[key] = value.strip()
                if (meta.get("id"), meta.get("kind"), json.loads(meta["title"])) != (
                    str(item.id), item.kind, item.title
                ):
                    counts["identity_mismatch"] += 1
                    continue
                rating = float(meta.get("ivi_rating_10", 0))
                votes = int(meta.get("ivi_rating_10_count", 0))
                if not (0 < rating <= 10 and votes > 0):
                    counts["missing_pair"] += 1
                    continue
                writer.writerow(dict(uid=item.uid, title=item.title, ivi_rating_10=rating,
                                     ivi_rating_10_count=votes, fetched_at=meta["fetched_at"],
                                     source_url=json.loads(meta["source_url"])))
                counts[item.kind] += 1
        if not (counts["movie"] or counts["series"]):
            raise ValueError(f"No verified rating/count pairs in {raw_dir}")
        temp.replace(output)
    return counts


def bayesian_estimates(rows: list[dict]) -> tuple[np.ndarray, dict]:
    """C is the equal-title mean; m is the lower decile of positive vote counts in each source cohort."""
    kinds = np.array([row["uid"].split(":")[0] for row in rows])
    ratings = np.array([float(row["ivi_rating_10"]) for row in rows])
    votes = np.array([int(row["ivi_rating_10_count"]) for row in rows])
    if not np.all((ratings > 0) & (ratings <= 10) & (votes > 0)):
        raise ValueError("Invalid Иви rating/count pair")
    estimates = np.empty(len(rows))
    cohorts = {}
    for kind in sorted(set(kinds)):
        group = kinds == kind
        mean = float(ratings[group].mean())
        weight = float(np.quantile(votes[group], 0.1))
        estimates[group] = (ratings[group] * votes[group] + mean * weight) / (votes[group] + weight)
        cohorts[str(kind)] = {"titles": int(group.sum()), "mean": mean, "prior_votes": weight}
    return estimates, cohorts


def rating_percentiles(items: list[Item], fallback: np.ndarray, snapshot: Path = SNAPSHOT) -> np.ndarray:
    """Calibrate once on the full snapshot, then align to this index, preserving missing observations."""
    with snapshot.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    if not rows or len({row["uid"] for row in rows}) != len(rows):
        raise ValueError("Empty or duplicate UID in Иви rating snapshot")
    estimates, _ = bayesian_estimates(rows)
    _, inverse, counts = np.unique(estimates, return_inverse=True, return_counts=True)
    midranks = counts.cumsum() - (counts + 1) / 2
    percentiles = (midranks / max(len(rows) - 1, 1))[inverse]
    by_identity = {(row["uid"], row["title"]): value for row, value in zip(rows, percentiles)}
    return np.array([by_identity.get((it.uid, it.title), base) for it, base in zip(items, fallback)])


if __name__ == "__main__":
    print(dict(build_snapshot(load_catalog(), DATA / "ivi_scrape" / "meta", SNAPSHOT)))
