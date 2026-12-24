# The dispute agent: FastAPI front, LangGraph pipeline, Chroma rule index, local embeddings.
#   Build:  python ingest.py first (chroma_db/ is built from the Visa PDF, which isn't in git)
#   Run:    docker run -p 8080:8080 --env-file .env -e BANK_URL=http://bank:8000/mcp \
#               -v dispute-data:/data dispute-agent      (or: docker compose up, with Postgres)
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

# CPU-only PyTorch first. sentence-transformers would otherwise pull the default build, with
# gigabytes of CUDA libraries this container never uses
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt

# Bake the embedding model into the image: no download, and no ~10s cold start, on the first
# dispute. Offline afterwards, so a missing model fails loudly instead of downloading quietly
ENV HF_HOME=/app/.hf
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"
ENV HF_HUB_OFFLINE=1

# The rulebook is static, so its index is a build artifact: built locally by ingest.py, copied in
COPY chroma_db/ chroma_db/

COPY *.py ./

# Checkpoints and the audit log go to Postgres when DATABASE_URL is set (docker-compose.yml).
# Without it (a plain docker run) they're SQLite files under /data: mount a volume there
ENV CHECKPOINT_DB=/data/checkpoints.db AUDIT_DB=/data/audit.db
RUN mkdir /data

EXPOSE 8080
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8080"]
