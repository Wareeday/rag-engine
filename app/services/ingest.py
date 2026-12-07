import hashlib
import logging
from uuid import UUID

from ..config import settings
from ..db import tenant_conn, vec_literal
from . import doc_types
from .chunking import chunk_pages
from .embeddings import get_embedder
from .parsing import parse_pdf

log = logging.getLogger(__name__)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def process_document(tenant_id: UUID, document_id: UUID, data: bytes, doc_type: str | None) -> None:
    """Background job: parse -> chunk -> embed -> store. Updates documents.status."""
    try:
        pages = parse_pdf(data, enable_ocr=settings.enable_ocr)
        chunks = chunk_pages(pages, settings.chunk_chars, settings.chunk_overlap)
        full_text = "\n\n".join(p.text for p in pages)
        if not chunks:
            raise ValueError("No extractable text found (scanned PDF? set ENABLE_OCR=true)")
        vectors = get_embedder().embed_documents([c.text for c in chunks])
        dtype = doc_type or doc_types.classify(full_text)
        with tenant_conn(tenant_id) as conn:
            conn.cursor().executemany(
                "INSERT INTO pages (tenant_id, document_id, page_number, text, ocr) VALUES (%s,%s,%s,%s,%s)",
                [(tenant_id, document_id, p.number, p.text, p.ocr) for p in pages],
            )
            conn.cursor().executemany(
                """INSERT INTO chunks (tenant_id, document_id, page_number, chunk_index, chunk_type, content, embedding)
                   VALUES (%s,%s,%s,%s,%s,%s,%s::vector)""",
                [(tenant_id, document_id, c.page, c.index, c.type, c.text, vec_literal(v))
                 for c, v in zip(chunks, vectors)],
            )
            conn.execute(
                "UPDATE documents SET status='ready', page_count=%s, doc_type=%s, error=NULL WHERE id=%s",
                (len(pages), dtype, document_id),
            )
    except Exception as e:  # noqa: BLE001
        log.exception("ingestion failed")
        with tenant_conn(tenant_id) as conn:
            conn.execute("UPDATE documents SET status='failed', error=%s WHERE id=%s", (str(e)[:500], document_id))
