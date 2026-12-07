from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field


class TenantCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)


class TenantCreated(BaseModel):
    tenant_id: UUID
    name: str
    api_key: str = Field(description="Shown ONCE. Only its SHA-256 hash is stored.")


class DocumentOut(BaseModel):
    id: UUID
    filename: str
    doc_type: str | None = None
    page_count: int | None = None
    status: Literal["processing", "ready", "failed"]
    error: str | None = None
    created_at: datetime


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    document_ids: list[UUID] | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)
    evaluate: bool = Field(default=False, description="Also compute RAGAS faithfulness + answer relevancy")


class Source(BaseModel):
    marker: str
    document_id: UUID
    filename: str
    page: int
    chunk_type: str
    quote: str
    rerank_score: float | None = None
    rrf_score: float
    vector_rank: int | None = None
    lexical_rank: int | None = None


class QueryResponse(BaseModel):
    answer: str
    mode: Literal["generative", "extractive", "none"]
    citations: list[Source]          # sources the answer actually cites ([S1] markers)
    sources: list[Source]            # everything retrieved + reranked
    timings: dict[str, int]
    ragas: dict[str, Any] | None = None


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=2000)
    document_ids: list[UUID] | None = None
    top_k: int = Field(default=10, ge=1, le=50)
    rerank: bool = True


class ExtractRequest(BaseModel):
    schema_name: str = Field(default="auto", alias="schema",
                             description="auto | invoice | insurance_claim | rfp | compliance | generic | custom")
    custom_schema: dict[str, Any] | None = None

    model_config = {"populate_by_name": True}


class EvalItem(BaseModel):
    question: str
    reference: str | None = Field(default=None, description="Ground-truth answer (enables context precision/recall)")
    expected_pages: list[int] | None = Field(default=None, description="Pages that contain the answer")
    expected_filename: str | None = None


class EvalRequest(BaseModel):
    items: list[EvalItem] = Field(min_length=1, max_length=25)
    document_ids: list[UUID] | None = None
