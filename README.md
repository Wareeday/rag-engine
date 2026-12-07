# Multi-Tenant Hybrid RAG & Structured Document Extraction Engine

A production-shaped API that turns messy PDFs (claims, RFPs, invoices, compliance policies) into
**cited answers** and **validated structured JSON**, with every customer's data isolated by
**PostgreSQL Row-Level Security**. Runs on a **$0 stack**: Postgres/pgvector (local or Supabase free tier),
open-source embeddings + reranker on CPU, any free OpenAI-compatible LLM (Groq free tier or local Ollama).

| | |
|---|---|
| **Tenant isolation** | RLS policies on every data table; the API switches to a restricted DB role and sets `app.tenant_id` per transaction. Fail-closed. |
| **Hybrid retrieval** | pgvector cosine (HNSW) + Postgres full-text (GIN), fused with Reciprocal Rank Fusion **inside one SQL function**, then re-scored by a cross-encoder reranker. |
| **Exact citations** | Chunks never cross a page. Every answer carries `[S#]` markers resolved to `file + page + quote`; `GET /v1/documents/{id}/pages/{n}` returns the cited page. |
| **Messy-PDF parsing** | PyMuPDF text blocks in reading order, tables → Markdown, running header/footer removal, optional OCR for scans. |
| **Structured extraction** | Built-in schemas (invoice, insurance claim, RFP, compliance) + custom schemas. Each field returns `value, page, evidence, verified`; evidence is checked against the page text, so hallucinations are flagged. |
| **Automated accuracy** | RAGAS (faithfulness, answer relevancy, context precision, context recall) + deterministic citation-page accuracy / hit-rate / MRR against your golden questions. |

```mermaid
flowchart LR
  PDF[PDF upload] --> P["PyMuPDF parse<br/>tables, OCR, header strip"] --> C[Page-aware chunks]
  C --> E["bge-small embeddings<br/>(local, ONNX)"] --> DB[("Postgres + pgvector<br/>RLS per tenant")]
  Q[Question] --> H["hybrid_search (SQL)<br/>vector + full-text → RRF"]
  DB --> H --> R[Cross-encoder rerank] --> L["LLM answer<br/>with [S#] page citations"]
  DB --> X["Extraction<br/>value + page + evidence + verified"]
  L --> V[RAGAS + citation metrics]
```

## Quickstart (local, free)

```bash
cp .env.example .env            # put a free Groq key in LLM_API_KEY (or use Ollama, see below)
docker compose up --build       # API http://localhost:8000/docs  ·  UI http://localhost:7860
python scripts/make_sample_pdfs.py   # (needs: pip install reportlab) sample PDFs in ./samples
python scripts/demo.py          # 2 tenants, cited answers, isolation proof, extraction
```

Without Docker: `pip install -r requirements-dev.txt`, start Postgres with pgvector, set `DATABASE_URL`,
`python scripts/migrate.py`, `uvicorn app.main:app`, `streamlit run ui/streamlit_app.py`.

With **no LLM key** everything except generation/extraction/RAGAS still works: `/v1/query` returns the best
passage verbatim (`mode: "extractive"`) with its page citation.

## Free services

* **LLM** (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`; any OpenAI-compatible API):
  Groq free tier (default; limits are per-minute and per-day, check console.groq.com),
  **Ollama** for unlimited local use (`LLM_BASE_URL=http://localhost:11434/v1`, `LLM_MODEL=llama3.1:8b`, no key),
  or OpenRouter `:free` models. Free tiers are token-rate-limited, so RAGAS runs on a free key are slow by design
  (`RAGAS_MAX_WORKERS=2`).
* **Database: Supabase free tier.** Create a project → SQL Editor → paste `supabase/migrations/001_init.sql` → run.
  Use the **Session pooler** connection string (IPv4) as `DATABASE_URL`. The code uses only
  transaction-scoped settings (`SET LOCAL ROLE`, `set_config(..., true)`) and unnamed statements, so it also works
  behind pgbouncer transaction mode. Free projects pause after a week of inactivity.
* **Demo hosting: Hugging Face Spaces (Docker SDK).** Push this repo to a Space and add this front-matter to the
  Space's README: `sdk: docker` and `app_port: 7860`. Set `DATABASE_URL`, `ADMIN_TOKEN`, `LLM_API_KEY` as Space
  secrets. `start.sh` runs FastAPI (:8000) and Streamlit (:7860) in one container; models are baked into the image.

## API tour

```bash
KEY=$(curl -s -X POST :8000/admin/tenants -H "X-Admin-Token: $ADMIN_TOKEN" -H 'content-type: application/json' \
      -d '{"name":"Acme Health"}' | jq -r .api_key)               # shown once, stored hashed

curl -X POST :8000/v1/documents -H "X-API-Key: $KEY" -F file=@samples/A_claim_CLM-77821.pdf   # 202, indexes in background

curl -X POST :8000/v1/query -H "X-API-Key: $KEY" -H 'content-type: application/json' \
     -d '{"question":"Why was the claim reduced?","evaluate":true}'
# → {"answer":"... exceeds the plan limit of 12 visits [S1]", "citations":[{"filename":"A_claim_CLM-77821.pdf","page":3,"quote":"..."}],
#    "sources":[...], "timings":{...}, "ragas":{"faithfulness":..,"answer_relevancy":..}}

curl -X POST :8000/v1/documents/$DOC/extract -H "X-API-Key: $KEY" -H 'content-type: application/json' -d '{"schema":"auto"}'
# → (illustrative shape) {"data":{"claim_number":"CLM-77821","amount_approved":2980.5,...},
#    "fields":{"amount_approved":{"value":2980.5,"page":3,"evidence":"Amount Approved: 2,980.50 USD","verified":true}},
#    "stats":{"grounding_score":1.0,"completeness":0.92}}
```

Other endpoints: `GET /v1/documents`, `GET|DELETE /v1/documents/{id}`, `GET /v1/documents/{id}/pages/{n}`,
`POST /v1/search` (retrieval debug: vector rank, lexical rank, RRF, rerank score), `GET /v1/schemas`,
`POST /v1/eval/runs` + `GET /v1/eval/runs/{id}`. Full OpenAPI at `/docs`.

## How tenant isolation works

1. Tenants authenticate with an API key; only its SHA-256 hash is stored.
2. Every tenant-scoped request opens a transaction, runs `SET LOCAL ROLE rag_app` (a role with **no** `BYPASSRLS`)
   and `set_config('app.tenant_id', <uuid>, true)`. Both vanish at COMMIT/ROLLBACK, so pooled connections cannot leak context.
3. Policies `tenant_id = current_tenant()` (USING and WITH CHECK) on `documents, pages, chunks, eval_runs`.
   If the setting is missing, `current_tenant()` is NULL and **no rows match** (fail-closed).
4. `hybrid_search` is `SECURITY INVOKER`, so RLS applies to search too. Composite foreign keys
   `(document_id, tenant_id)` stop a chunk from ever pointing at another tenant's document.
5. `rag_app` has no privileges on `tenants`/`api_keys`.

`tests/test_rls.py` proves read, write, update, delete, search and pooled-connection isolation against a real Postgres.

Honest limits: RLS defends against *application bugs* (a forgotten `WHERE`). A role that can run arbitrary SQL can
still call `set_config`, so keep all SQL parameterized (it is) and never expose a SQL console to tenants.

## Retrieval details (and one honest note on BM25)

`hybrid_search` runs a vector arm (`embedding <=> query`, HNSW) and a lexical arm (the question is turned into an OR query over a
generated `tsvector` and ranked with `ts_rank_cd`), then fuses ranks with RRF (`1/(60+rank)`). Postgres full-text ranking
is a TF-based lexical ranker in the same family as BM25 but **not exact BM25** (no IDF / length normalisation tuning).
If you need textbook BM25, swap the lexical CTE for ParadeDB `pg_search` (self-hosted) — the API doesn't change.
The lexical config is `english`; change it in the migration for other languages and pick a multilingual embedder
(see `.env.example`). On pgvector ≥ 0.8 (Supabase), iterative HNSW scans are enabled automatically so tenant filtering
doesn't starve the candidate list; on older versions the function still works but may return fewer candidates for very small tenants in very large tables.

## Evaluation

`POST /v1/eval/runs` with golden questions (see `samples/golden_*.json`):

```json
{"question": "...", "reference": "ground-truth answer", "expected_pages": [3], "expected_filename": "claim.pdf"}
```

Returns RAGAS `faithfulness`, `answer_relevancy`, `context_precision`, `context_recall`, an overall `ragas_score`,
plus deterministic `citation_page_accuracy`, `retrieval_hit_rate`, `retrieval_mrr`. `reference` is optional
(context precision/recall are skipped without it); the deterministic metrics need no LLM at all.

## Tests

```bash
pip install -r requirements-dev.txt && python scripts/make_sample_pdfs.py && python scripts/migrate.py
EMBED_MODEL=hash RERANK_MODEL=none pytest -q
```
31 tests: chunking/parsing, RLS isolation (7), full HTTP flow with page-citation assertions, extraction with
hallucination flagging, eval metrics, and the RAGAS integration (scripted fake judge; guards against RAGAS API drift).
`EMBED_MODEL=hash` is a deterministic offline embedder used **only for tests/CI**; real runs use `BAAI/bge-small-en-v1.5`.

## Known limitations / before real production

* Original PDFs are not stored (only extracted text/chunks). Add Supabase Storage if you need the file viewer.
* A paragraph that spans two pages is split at the page boundary (the price of exact page citations).
* Table detection works best on ruled tables; borderless tables fall back to plain text blocks. Scans need `ENABLE_OCR=true`.
* Add rate limiting, per-tenant quotas, API-key rotation endpoints, and restrict CORS (`allow_origins=["*"]` in `app/main.py`).
* Ingestion uses FastAPI background tasks (in-process); move to a queue (e.g. RQ/Celery) for large volumes.
* `ragas` is pinned (`0.4.4`) because its API changes quickly.

## Layout

```
app/            main.py (routes) · db.py (RLS transaction helper) · auth.py · config.py · schemas.py
app/services/   parsing · chunking · embeddings (+reranker) · ingest · retrieval · qa · llm · extraction · doc_types · evaluation
supabase/migrations/001_init.sql   schema, RLS policies, hybrid_search()
ui/             Streamlit app (Documents · Ask · Extract · Evaluate)
scripts/        migrate.py · make_sample_pdfs.py · demo.py
tests/          unit, RLS, API e2e, RAGAS wiring
```
# rag-engine
