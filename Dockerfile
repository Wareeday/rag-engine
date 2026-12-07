FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/opt/models API_URL=http://localhost:8000
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

# Bake the open-source models into the image: no download at start-up, works offline.
ARG EMBED_MODEL=BAAI/bge-small-en-v1.5
ARG RERANK_MODEL=Xenova/ms-marco-MiniLM-L-6-v2
RUN python -c "from fastembed import TextEmbedding; from fastembed.rerank.cross_encoder import TextCrossEncoder; TextEmbedding('$EMBED_MODEL'); TextCrossEncoder('$RERANK_MODEL')"

COPY . .
# Hugging Face Spaces runs containers as uid 1000
RUN useradd -m -u 1000 user && chown -R user /app /opt/models
USER user
EXPOSE 7860 8000
CMD ["./start.sh"]
