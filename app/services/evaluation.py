"""Automated accuracy scoring.
 1) RAGAS (LLM-judged): faithfulness, answer_relevancy, context_precision, context_recall
 2) Deterministic retrieval/citation metrics against your golden pages (no LLM needed)"""
import json
import warnings
from datetime import datetime, timezone
from uuid import UUID

from ..config import settings
from ..db import tenant_conn
from . import qa
from .embeddings import get_embedder
from .llm import llm_enabled

warnings.filterwarnings("ignore", category=DeprecationWarning)

RAGAS_KEYS = {
    "faithfulness": "faithfulness",
    "answer_relevancy": "answer_relevancy",
    "llm_context_precision_with_reference": "context_precision",
    "context_recall": "context_recall",
}


def ragas_scores(rows: list[dict]) -> dict:
    """rows: [{question, answer, contexts:[str], reference?}] -> {metric: mean_score}.
    Context precision/recall need `reference`; faithfulness/relevancy do not."""
    from langchain_core.embeddings import Embeddings
    from langchain_openai import ChatOpenAI
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy
    from ragas.run_config import RunConfig

    class _Emb(Embeddings):
        def embed_documents(self, texts):
            return get_embedder().embed_documents(texts)

        def embed_query(self, text):
            return get_embedder().embed_query(text)

    llm = LangchainLLMWrapper(ChatOpenAI(
        model=settings.llm_model, base_url=settings.llm_base_url,
        api_key=settings.llm_api_key or "not-needed", temperature=0, max_retries=6, timeout=120,
    ))
    emb = LangchainEmbeddingsWrapper(_Emb())

    metrics = [Faithfulness(), ResponseRelevancy(strictness=1)]   # strictness=1: no n>1 sampling (Groq-safe)
    has_ref = all(r.get("reference") for r in rows)
    if has_ref:
        metrics += [LLMContextPrecisionWithReference(), LLMContextRecall()]

    ds = EvaluationDataset.from_list([
        {"user_input": r["question"], "response": r["answer"], "retrieved_contexts": r["contexts"],
         **({"reference": r["reference"]} if has_ref else {})} for r in rows
    ])
    result = evaluate(ds, metrics=metrics, llm=llm, embeddings=emb, show_progress=False,
                      run_config=RunConfig(max_workers=settings.ragas_max_workers, timeout=180, max_retries=6))
    df = result.to_pandas()
    scores = {}
    for col, nice in RAGAS_KEYS.items():
        if col in df.columns:
            s = df[col].dropna()
            scores[nice] = round(float(s.mean()), 4) if len(s) else None
    vals = [v for v in scores.values() if v is not None]
    scores["ragas_score"] = round(sum(vals) / len(vals), 4) if vals else None
    return scores


def retrieval_metrics(items: list[dict], results: list[dict]) -> dict:
    """Deterministic: does retrieval / the final citation land on the expected page?"""
    n = hit = cite_ok = 0
    rr_sum = 0.0
    for it, res in zip(items, results):
        exp = it.get("expected_pages")
        if not exp:
            continue
        n += 1
        fn = it.get("expected_filename")

        def match(s, exp=exp, fn=fn):
            return s["page"] in exp and (not fn or s["filename"] == fn)

        ranks = [i for i, s in enumerate(res["sources"], 1) if match(s)]
        if ranks:
            hit += 1
            rr_sum += 1.0 / ranks[0]
        if any(match(c) for c in res["citations"]):
            cite_ok += 1
    if not n:
        return {}
    return {"retrieval_hit_rate": round(hit / n, 4), "retrieval_mrr": round(rr_sum / n, 4),
            "citation_page_accuracy": round(cite_ok / n, 4), "n_with_expected_pages": n}


def run_eval(tenant_id: UUID, run_id: UUID, items: list[dict], doc_ids: list[UUID] | None) -> None:
    """Background job. Writes progress/results into eval_runs."""
    try:
        results = []
        with tenant_conn(tenant_id) as conn:
            for it in items:
                results.append(qa.answer_question(conn, it["question"], doc_ids=doc_ids))
        scores = retrieval_metrics(items, results)
        if llm_enabled():
            rows = [{"question": it["question"], "answer": r["answer"], "contexts": r["contexts"],
                     "reference": it.get("reference")} for it, r in zip(items, results)]
            scores.update(ragas_scores(rows))
        else:
            scores["note"] = "LLM not configured: RAGAS skipped, retrieval metrics only"
        details = [{"question": it["question"], "answer": r["answer"],
                    "citations": [{"filename": c["filename"], "page": c["page"]} for c in r["citations"]],
                    "retrieved_pages": [{"filename": s["filename"], "page": s["page"]} for s in r["sources"]],
                    "expected_pages": it.get("expected_pages")} for it, r in zip(items, results)]
        status, error = "done", None
        payload = (json.dumps(scores), json.dumps(details))
    except Exception as e:  # noqa: BLE001
        status, error, payload = "failed", str(e)[:800], (None, None)
    with tenant_conn(tenant_id) as conn:
        conn.execute(
            "UPDATE eval_runs SET status=%s, scores=%s::jsonb, details=%s::jsonb, error=%s, finished_at=%s WHERE id=%s",
            (status, payload[0], payload[1], error, datetime.now(timezone.utc), run_id),
        )
