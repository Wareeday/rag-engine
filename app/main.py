import logging
from contextlib import asynccontextmanager
from uuid import UUID

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from psycopg.errors import UniqueViolation

from . import schemas
from .auth import get_tenant_id, hash_key, new_api_key, require_admin
from .config import settings
from .db import admin_conn, close_pool, tenant_conn
from .services import doc_types, evaluation, extraction, ingest, qa, retrieval
from .services.llm import llm_enabled

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    close_pool()


app = FastAPI(
    title="Multi-Tenant Hybrid RAG & Document Extraction API",
    version="1.0.0",
    description="Hybrid (vector + full-text + RRF + rerank) RAG with PostgreSQL Row-Level Security tenant "
                "isolation, exact page citations, structured extraction and RAGAS scoring.",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/health", tags=["meta"])
def health():
    return {"status": "ok", "llm_configured": llm_enabled(), "embed_model": settings.embed_model,
            "rerank_model": settings.rerank_model, "llm_model": settings.llm_model if llm_enabled() else None}


# ------------------------------------------------------------------ admin
@app.post("/admin/tenants", response_model=schemas.TenantCreated, tags=["admin"], dependencies=[Depends(require_admin)])
def create_tenant(body: schemas.TenantCreate):
    key = new_api_key()
    with admin_conn() as conn:
        tid = conn.execute("INSERT INTO tenants (name) VALUES (%s) RETURNING id", (body.name,)).fetchone()["id"]
        conn.execute("INSERT INTO api_keys (tenant_id, key_hash, label) VALUES (%s,%s,'default')", (tid, hash_key(key)))
    return {"tenant_id": tid, "name": body.name, "api_key": key}


# ------------------------------------------------------------------ documents
@app.post("/v1/documents", status_code=202, response_model=schemas.DocumentOut, tags=["documents"])
async def upload_document(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    doc_type: str | None = Form(default=None, description="invoice | insurance_claim | rfp | compliance | generic (auto-detected if empty)"),
    tenant_id: UUID = Depends(get_tenant_id),
):
    data = await file.read()
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"File larger than {settings.max_upload_mb} MB")
    if not data.startswith(b"%PDF"):
        raise HTTPException(415, "Only PDF files are supported")
    if doc_type and doc_type not in doc_types.SCHEMAS:
        raise HTTPException(422, f"doc_type must be one of {list(doc_types.SCHEMAS)}")
    try:
        with tenant_conn(tenant_id) as conn:
            row = conn.execute(
                """INSERT INTO documents (tenant_id, filename, sha256, doc_type) VALUES (%s,%s,%s,%s)
                   RETURNING id, filename, doc_type, page_count, status, error, created_at""",
                (tenant_id, file.filename or "upload.pdf", ingest.sha256(data), doc_type),
            ).fetchone()
    except UniqueViolation:
        raise HTTPException(409, "This exact file was already uploaded") from None
    background.add_task(ingest.process_document, tenant_id, row["id"], data, doc_type)
    return row


@app.get("/v1/documents", response_model=list[schemas.DocumentOut], tags=["documents"])
def list_documents(tenant_id: UUID = Depends(get_tenant_id)):
    with tenant_conn(tenant_id) as conn:
        return conn.execute(
            "SELECT id, filename, doc_type, page_count, status, error, created_at FROM documents ORDER BY created_at DESC"
        ).fetchall()


@app.get("/v1/documents/{doc_id}", response_model=schemas.DocumentOut, tags=["documents"])
def get_document(doc_id: UUID, tenant_id: UUID = Depends(get_tenant_id)):
    with tenant_conn(tenant_id) as conn:
        row = conn.execute(
            "SELECT id, filename, doc_type, page_count, status, error, created_at FROM documents WHERE id=%s", (doc_id,)
        ).fetchone()
    if not row:
        raise HTTPException(404, "Document not found")
    return row


@app.get("/v1/documents/{doc_id}/pages/{page}", tags=["documents"])
def get_page(doc_id: UUID, page: int, tenant_id: UUID = Depends(get_tenant_id)):
    """Full text of one page: lets a UI show the exact page a citation points to."""
    with tenant_conn(tenant_id) as conn:
        row = conn.execute("SELECT page_number, text, ocr FROM pages WHERE document_id=%s AND page_number=%s",
                           (doc_id, page)).fetchone()
    if not row:
        raise HTTPException(404, "Page not found")
    return row


@app.delete("/v1/documents/{doc_id}", status_code=204, tags=["documents"])
def delete_document(doc_id: UUID, tenant_id: UUID = Depends(get_tenant_id)):
    with tenant_conn(tenant_id) as conn:
        n = conn.execute("DELETE FROM documents WHERE id=%s", (doc_id,)).rowcount
    if not n:
        raise HTTPException(404, "Document not found")


# ------------------------------------------------------------------ retrieval + QA
@app.post("/v1/search", tags=["query"])
def search(body: schemas.SearchRequest, tenant_id: UUID = Depends(get_tenant_id)):
    """Retrieval only (debug): shows vector rank, lexical rank, RRF and rerank scores."""
    with tenant_conn(tenant_id) as conn:
        hits, timings = retrieval.search(conn, body.query, doc_ids=body.document_ids, top_k=body.top_k, rerank=body.rerank)
    return {"results": [retrieval.to_source(h, f"S{i}") for i, h in enumerate(hits, 1)], "timings": timings}


@app.post("/v1/query", response_model=schemas.QueryResponse, tags=["query"])
def query(body: schemas.QueryRequest, tenant_id: UUID = Depends(get_tenant_id)):
    with tenant_conn(tenant_id) as conn:
        res = qa.answer_question(conn, body.question, doc_ids=body.document_ids, top_k=body.top_k)
    res["ragas"] = None
    if body.evaluate:
        if not llm_enabled() or res["mode"] != "generative":
            res["ragas"] = {"error": "RAGAS needs a configured LLM"}
        else:
            try:
                res["ragas"] = evaluation.ragas_scores(
                    [{"question": body.question, "answer": res["answer"], "contexts": res["contexts"]}])
            except Exception as e:  # noqa: BLE001
                res["ragas"] = {"error": str(e)[:300]}
    return res


# ------------------------------------------------------------------ structured extraction
@app.get("/v1/schemas", tags=["extraction"])
def list_schemas():
    return doc_types.public_catalog()


@app.post("/v1/documents/{doc_id}/extract", tags=["extraction"])
def extract_document(doc_id: UUID, body: schemas.ExtractRequest, tenant_id: UUID = Depends(get_tenant_id)):
    if not llm_enabled():
        raise HTTPException(503, "Extraction needs an LLM: set LLM_API_KEY (free Groq key) or point LLM_BASE_URL to Ollama")
    try:
        with tenant_conn(tenant_id) as conn:
            return extraction.extract(conn, doc_id, body.schema_name, body.custom_schema)
    except LookupError as e:
        raise HTTPException(404, str(e)) from None
    except ValueError as e:
        raise HTTPException(422, str(e)) from None


# ------------------------------------------------------------------ evaluation (RAGAS)
@app.post("/v1/eval/runs", status_code=202, tags=["evaluation"])
def start_eval(body: schemas.EvalRequest, background: BackgroundTasks, tenant_id: UUID = Depends(get_tenant_id)):
    with tenant_conn(tenant_id) as conn:
        run_id = conn.execute("INSERT INTO eval_runs (tenant_id, n_items) VALUES (%s,%s) RETURNING id",
                              (tenant_id, len(body.items))).fetchone()["id"]
    background.add_task(evaluation.run_eval, tenant_id, run_id, [i.model_dump() for i in body.items], body.document_ids)
    return {"run_id": run_id, "status": "running"}


@app.get("/v1/eval/runs/{run_id}", tags=["evaluation"])
def get_eval(run_id: UUID, tenant_id: UUID = Depends(get_tenant_id)):
    with tenant_conn(tenant_id) as conn:
        row = conn.execute("SELECT id, status, n_items, scores, details, error, created_at, finished_at "
                           "FROM eval_runs WHERE id=%s", (run_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Run not found")
    return row


@app.get("/v1/eval/runs", tags=["evaluation"])
def list_evals(tenant_id: UUID = Depends(get_tenant_id)):
    with tenant_conn(tenant_id) as conn:
        return conn.execute("SELECT id, status, n_items, scores, created_at, finished_at "
                            "FROM eval_runs ORDER BY created_at DESC LIMIT 20").fetchall()
