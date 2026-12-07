"""Open-source embeddings + cross-encoder reranker, run locally on CPU via fastembed (ONNX)."""
import hashlib
import re
import threading
from functools import lru_cache

import numpy as np

from ..config import settings


class HashEmbedder:
    """Deterministic offline embedder (feature hashing) for tests / CI. EMBED_MODEL=hash"""

    def __init__(self, dim: int):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in re.findall(r"\w+", text.lower()):
            h = int(hashlib.sha1(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 8) & 1 else -1.0
        n = np.linalg.norm(v)
        return (v / n if n else v).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class FastEmbedder:
    def __init__(self, model: str):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model_name=model)
        self._lock = threading.Lock()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        with self._lock:
            return [v.tolist() for v in self.model.embed(texts, batch_size=32)]

    def embed_query(self, text: str) -> list[float]:
        with self._lock:
            return list(self.model.query_embed(text))[0].tolist()


class Reranker:
    def __init__(self, model: str):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model = TextCrossEncoder(model_name=model)
        self._lock = threading.Lock()

    def rerank(self, query: str, docs: list[str]) -> list[float]:
        with self._lock:
            return [float(s) for s in self.model.rerank(query, docs)]


@lru_cache
def get_embedder():
    if settings.embed_model == "hash":
        return HashEmbedder(settings.embed_dim)
    return FastEmbedder(settings.embed_model)


@lru_cache
def get_reranker() -> Reranker | None:
    if settings.rerank_model.lower() in ("", "none"):
        return None
    return Reranker(settings.rerank_model)
