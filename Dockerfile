# The dispute agent: FastAPI front, LangGraph pipeline, rules read from rules_index.json.
#   Build:  python ingestion/ingest.py first (rules_index.json is built from the Visa PDF, which
#           isn't in git; it needs requirements-dev.txt). No Chroma, model or torch in here
#   Run:    docker compose up    (with Postgres), or
#           docker run -p 8080:8080 --env-file .env -e BANK_URL=http://bank:8000/mcp \
#               -v dispute-data:/data dispute-agent
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

COPY requirements.txt .
RUN pip install -r requirements.txt

# The rulebook is static and the agent's one search is constant, so both were worked out at
# build time by ingestion/ingest.py: every chunk, plus the saved CE3.0 hits
COPY rules_index.json .

# Copied, not pip installed: uvicorn and `python -m` import it from /app, and rules.py looks for
# rules_index.json in the folder above the package
COPY disputes/ disputes/

# Checkpoints and the audit log go to Postgres when DATABASE_URL is set (docker-compose.yml).
# Without it (a plain docker run) they're SQLite files under /data: mount a volume there
ENV CHECKPOINT_DB=/data/checkpoints.db AUDIT_DB=/data/audit.db
RUN mkdir /data

# Azure's DATABASE_URL says sslmode=verify-full: check the server's certificate, not just
# encrypt. The slim image has no system CA certificates, so use certifi's (httpx brings it).
# If this path goes stale the connection fails, it doesn't fall back to unverified
ENV PGSSLROOTCERT=/usr/local/lib/python3.12/site-packages/certifi/cacert.pem

EXPOSE 8080
CMD ["uvicorn", "disputes.api:app", "--host", "0.0.0.0", "--port", "8080"]
