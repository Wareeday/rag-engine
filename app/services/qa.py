"""Question answering with exact page citations."""
import re
import time
from uuid import UUID

import psycopg

from . import retrieval
from .llm import chat, llm_enabled

SYSTEM = (
    "You are a precise document analyst. Answer the question using ONLY the numbered sources. "
    "After every factual statement add the source marker(s), like [S1] or [S2][S3]. "
    'If the sources do not contain the answer, reply exactly: "I could not find this in the provided documents." '
    "Be concise. Copy numbers, dates, and names exactly as written in the sources."
)
NOT_FOUND = "I could not find this in the provided documents."


def build_prompt(question: str, hits: list[dict]) -> str:
    blocks = [f"[S{i}] ({h['filename']}, page {h['page_number']})\n{h['content']}" for i, h in enumerate(hits, 1)]
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}\nAnswer (with [S#] citations):"


def answer_question(
    conn: psycopg.Connection,
    question: str,
    doc_ids: list[UUID] | None = None,
    top_k: int | None = None,
) -> dict:
    hits, timings = retrieval.search(conn, question, doc_ids=doc_ids, top_k=top_k)
    sources = [retrieval.to_source(h, f"S{i}") for i, h in enumerate(hits, 1)]
    contexts = [h["content"] for h in hits]
    if not hits:
        return {"answer": NOT_FOUND, "mode": "none", "citations": [], "sources": [], "contexts": [],
                "timings": timings}

    if llm_enabled():
        t = time.perf_counter()
        answer = chat(SYSTEM, build_prompt(question, hits), max_tokens=700)
        timings["generate_ms"] = round((time.perf_counter() - t) * 1000)
        mode = "generative"
    else:  # zero-config fallback: return best passages verbatim, still with page citations
        best = sources[0]
        answer = f"[LLM not configured - showing best matching passage] {best['quote']} [S1]"
        mode = "extractive"

    used = []
    for m in re.findall(r"\[S(\d+)\]", answer):
        if m not in used and 1 <= int(m) <= len(sources):
            used.append(m)
    citations = [sources[int(m) - 1] for m in used]
    return {"answer": answer, "mode": mode, "citations": citations, "sources": sources,
            "contexts": contexts, "timings": timings}
