"""Hybrid retrieval: pgvector cosine + Postgres full-text, fused by RRF inside SQL,
then re-scored by a cross-encoder reranker."""
import time
from uuid import UUID

import psycopg

from ..config import settings
from ..db import vec_literal
from .embeddings import get_embedder, get_reranker


def search(
    conn: psycopg.Connection,
    query: str,
    doc_ids: list[UUID] | None = None,
    candidates: int | None = None,
    top_k: int | None = None,
    rerank: bool = True,
) -> tuple[list[dict], dict]:
    if top_k is None:
        top_k = settings.rerank_top_k
    if candidates is None:
        candidates = settings.retrieve_k
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if candidates <= 0:
        raise ValueError("candidates must be positive")

    t0 = time.perf_counter()
    qv = get_embedder().embed_query(query)
    rows = conn.execute(
        "SELECT * FROM hybrid_search(%s::text, %s::vector, %s::int, %s::uuid[])",
        (query, vec_literal(qv), candidates, doc_ids),
    ).fetchall()
    hits = [dict(r) for r in rows]
    t1 = time.perf_counter()

    rr = get_reranker() if rerank else None
    if rr and hits:
        for h, s in zip(hits, rr.rerank(query, [h["content"] for h in hits])):
            h["rerank_score"] = s
        hits.sort(key=lambda h: h["rerank_score"], reverse=True)
    else:
        for h in hits:
            h["rerank_score"] = None
    t2 = time.perf_counter()
    timings = {"retrieve_ms": round((t1 - t0) * 1000), "rerank_ms": round((t2 - t1) * 1000)}
    return hits[:top_k], timings


def to_source(h: dict, marker: str) -> dict:
    quote = " ".join(h["content"].split())
    return {
        "marker": marker,
        "document_id": h["document_id"],
        "filename": h["filename"],
        "page": h["page_number"],
        "chunk_type": h["chunk_type"],
        "quote": quote[:300] + ("…" if len(quote) > 300 else ""),
        "rerank_score": h.get("rerank_score"),
        "rrf_score": h["rrf_score"],
        "vector_rank": h["vec_rank"],
        "lexical_rank": h["lex_rank"],
    }
