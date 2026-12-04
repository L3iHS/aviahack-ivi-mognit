FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt ./
RUN python -m pip install --no-cache-dir --timeout 60 -r requirements.txt

COPY ivi_agent/ ivi_agent/
COPY web/ web/
COPY data/ivi.db data/enriched.jsonl data/
COPY eval/queries.jsonl eval/

USER 10001:10001
EXPOSE 8000

CMD ["python", "-m", "ivi_agent.server", "--host", "0.0.0.0", "--port", "8000"]
