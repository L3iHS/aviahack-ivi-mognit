"""Download and verify the pinned BGE reranker for offline use."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ivi_agent.planner.rerank import MODEL, MODEL_HASHES, MODEL_REVISION


def checked(path: Path, expected: str) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def fetch(destination: Path, expected: str) -> None:
    if checked(destination, expected):
        return
    url = f"https://huggingface.co/{MODEL}/resolve/{MODEL_REVISION}/{destination.name}"
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=f".{destination.name}.", delete=False) as file:
        temporary = Path(file.name)
    try:
        with urlopen(url, timeout=60) as response, temporary.open("wb") as stream:
            shutil.copyfileobj(response, stream, length=1024 * 1024)
        if not checked(temporary, expected):
            raise ValueError(f"SHA-256 mismatch: {destination.name}")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("build/bge-reranker/model"))
    parser.add_argument("--verify-only", action="store_true", help="verify the files already on disk")
    args = parser.parse_args()
    try:
        if not args.verify_only:
            args.output.mkdir(parents=True, exist_ok=True)
        size = 0
        for name, expected in MODEL_HASHES.items():
            path = args.output / name
            if args.verify_only:
                if not checked(path, expected):
                    raise ValueError(f"Missing file or SHA-256 mismatch: {name}")
            else:
                fetch(path, expected)
            size += path.stat().st_size
        manifest = {"model": MODEL, "revision": MODEL_REVISION, "size_bytes": size, "files": MODEL_HASHES}
        if not args.verify_only:
            (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(manifest))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
