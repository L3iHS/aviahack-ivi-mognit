ARG SEANS_PYTHON_BASE=python-base
FROM node:22-bookworm-slim@sha256:be979e5523c76fa4d5ca4ebd3099078f220aa47ec39c48ad5b5df9314debd6eb AS frontend-build

WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS python-base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt ./
RUN python -m pip install --no-cache-dir --timeout 60 -r requirements.txt

FROM python-base AS scene-index

COPY ivi_agent/__init__.py ivi_agent/scene_search.py ivi_agent/lexicon.py ivi_agent/text.py ivi_agent/
COPY subtitles/ subtitles/
RUN --mount=type=tmpfs,target=/tmp/scene-build,size=734003200 \
    python -m ivi_agent.scene_search build --output /tmp/scene-build/scenes.db \
    && mkdir -p data \
    && gzip -nc /tmp/scene-build/scenes.db > data/scenes.db.gz

# The optional CPU encoder shares its pinned PyTorch stack with the model pilot.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS python-bge
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
    && python -m pip install --no-cache-dir numpy==2.5.5 snowballstemmer==3.2.1 \
       transformers==5.26.0 sentence-transformers==6.3.0
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir --timeout 60 -r requirements.txt

FROM ${SEANS_PYTHON_BASE} AS runtime
ENV PYTHONUNBUFFERED=1

COPY --from=scene-index /app/data/scenes.db.gz data/
COPY ivi_agent/ ivi_agent/
COPY web/ web/
COPY --from=frontend-build /app/frontend/dist frontend/dist/
COPY data/viewing-occasions-v1.json data/
COPY data/ivi.db data/enriched.jsonl data/cast.wikidata.jsonl data/credits.ivi.jsonl data/mood_profiles.jsonl data/film_tone_profiles.jsonl data/story_facts.jsonl data/
COPY data/ivi_rating_votes.csv data/ivi_original_titles.csv data/mood_ivi_inputs.jsonl.gz data/cast_runtime.ivi.jsonl.gz data/
COPY data/emotion_arcs.jsonl data/
COPY data/film_songs.jsonl data/
COPY data/visual_demo/collection.json data/visual_demo/manifest.jsonl data/visual_demo/captions.jsonl data/visual_demo/stills-bge-m3.json data/visual_demo/stills-bge-m3.npz data/visual_demo/
COPY data/visual_demo/images/ data/visual_demo/images/
COPY data/rotten_tomatoes/ratings.csv data/rotten_tomatoes/
COPY eval/queries.jsonl eval/__init__.py eval/bge_index.py eval/index_budget.py eval/
COPY --from=scene-index /app/subtitles/manifest.csv /app/subtitles/109726.ru.srt /app/subtitles/439400.ru.srt /app/subtitles/33531.ru.srt subtitles/

# Expand the index into writable temporary storage before starting the server.
RUN printf '%s\n' \
    'import gzip' \
    'from pathlib import Path' \
    'import shutil' \
    'import signal' \
    'import sys' \
    'from tempfile import TemporaryDirectory' \
    '' \
    'from ivi_agent.server import main' \
    '' \
    'signal.signal(signal.SIGTERM, signal.default_int_handler)' \
    'try:' \
    '    with TemporaryDirectory(prefix="ivi-scenes-") as temp_dir:' \
    '        index = Path(temp_dir) / "scenes.db"' \
    '        with gzip.open("/app/data/scenes.db.gz", "rb") as source, index.open("wb") as target:' \
    '            shutil.copyfileobj(source, target, 1024 * 1024)' \
    '        sys.argv.extend(["--scene-index", str(index), "--require-scenes"])' \
    '        main()' \
    'except KeyboardInterrupt:' \
    '    pass' \
    > /app/start_server.py

USER 10001:10001
EXPOSE 8000

CMD ["python", "/app/start_server.py", "--host", "0.0.0.0", "--port", "8000"]
