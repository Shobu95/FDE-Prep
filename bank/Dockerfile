FROM python:3.12-slim
WORKDIR /app
COPY bank/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY bank/ bank/
# Seeded and deterministic, so build the database into the image
RUN python bank/seed.py
# All interfaces: inside a container, 127.0.0.1 is this container only
ENV BANK_HOST=0.0.0.0 BANK_PORT=8000
EXPOSE 8000
CMD ["python", "bank/server.py"]
