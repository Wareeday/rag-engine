"""End-to-end through the HTTP API (FastAPI TestClient runs background ingestion inline)."""
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.main import app

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _tenant(client, name):
    r = client.post("/admin/tenants", json={"name": f"{name}-{uuid4().hex[:5]}"}, headers={"X-Admin-Token": "change-me"})
    assert r.status_code == 200, r.text
    return {"X-API-Key": r.json()["api_key"]}


def _upload(client, h, fname):
    r = client.post("/v1/documents", files={"file": (fname, (SAMPLES / fname).read_bytes(), "application/pdf")}, headers=h)
    assert r.status_code == 202, r.text
    doc = client.get(f"/v1/documents/{r.json()['id']}", headers=h).json()
    assert doc["status"] == "ready", doc
    return doc


@pytest.fixture(scope="module")
def world(client):
    a, b = _tenant(client, "acme"), _tenant(client, "globex")
    docs = {f: _upload(client, a, f) for f in ("A_invoice_northwind.pdf", "A_claim_CLM-77821.pdf")}
    docs |= {f: _upload(client, b, f) for f in ("B_rfp_riverton_portal.pdf", "B_policy_data_retention.pdf")}
    return {"a": a, "b": b, "docs": docs}


def test_auth_required(client):
    assert client.get("/v1/documents").status_code == 422
    assert client.get("/v1/documents", headers={"X-API-Key": "sk_nope"}).status_code == 401
    assert client.post("/admin/tenants", json={"name": "x"}, headers={"X-Admin-Token": "wrong"}).status_code == 401


def test_doc_types_autodetected_and_pages_counted(world):
    d = world["docs"]
    assert d["A_invoice_northwind.pdf"]["doc_type"] == "invoice" and d["A_invoice_northwind.pdf"]["page_count"] == 1
    assert d["A_claim_CLM-77821.pdf"]["doc_type"] == "insurance_claim" and d["A_claim_CLM-77821.pdf"]["page_count"] == 3
    assert d["B_rfp_riverton_portal.pdf"]["doc_type"] == "rfp"
    assert d["B_policy_data_retention.pdf"]["doc_type"] == "compliance"


def test_duplicate_upload_rejected(client, world):
    r = client.post("/v1/documents", files={"file": ("x.pdf", (SAMPLES / "A_invoice_northwind.pdf").read_bytes(), "application/pdf")},
                    headers=world["a"])
    assert r.status_code == 409


def test_non_pdf_rejected(client, world):
    r = client.post("/v1/documents", files={"file": ("x.pdf", b"not a pdf", "application/pdf")}, headers=world["a"])
    assert r.status_code == 415


@pytest.mark.parametrize("who,question,fname,page", [
    ("a", "Why was part of the physical therapy claim reduced? plan limit visits", "A_claim_CLM-77821.pdf", 3),
    ("a", "What is the total amount due on the invoice?", "A_invoice_northwind.pdf", 1),
    ("b", "How many hours to notify the supervisory authority of a personal data breach?", "B_policy_data_retention.pdf", 2),
    ("b", "What are the evaluation criteria weights?", "B_rfp_riverton_portal.pdf", 3),
])
def test_answers_cite_exact_page(client, world, who, question, fname, page):
    r = client.post("/v1/query", json={"question": question}, headers=world[who]).json()
    assert r["mode"] == "extractive" and r["sources"]
    top = r["citations"][0]
    assert (top["filename"], top["page"]) == (fname, page), r["sources"][:3]


def test_tables_are_retrievable(client, world):
    r = client.post("/v1/search", json={"query": "CPT 97110 therapeutic exercise units billed allowed"}, headers=world["a"]).json()
    assert any(s["chunk_type"] == "table" and s["page"] == 2 for s in r["results"][:3])


def test_tenant_isolation_over_http(client, world):
    # B asks about A's claim: must never surface A's documents
    r = client.post("/v1/query", json={"question": "Jordan Ellis claim CLM-77821 shoulder"}, headers=world["b"]).json()
    assert all(s["filename"].startswith("B_") for s in r["sources"])
    assert "Jordan" not in r["answer"]
    assert {d["filename"][0] for d in client.get("/v1/documents", headers=world["b"]).json()} == {"B"}
    a_doc = world["docs"]["A_claim_CLM-77821.pdf"]["id"]
    assert client.get(f"/v1/documents/{a_doc}", headers=world["b"]).status_code == 404
    assert client.get(f"/v1/documents/{a_doc}/pages/1", headers=world["b"]).status_code == 404
    assert client.delete(f"/v1/documents/{a_doc}", headers=world["b"]).status_code == 404
    # document_ids filter pointing at another tenant's doc returns nothing instead of leaking
    r = client.post("/v1/search", json={"query": "claim", "document_ids": [a_doc]}, headers=world["b"]).json()
    assert r["results"] == []
    # ...and A still sees its own
    assert client.get(f"/v1/documents/{a_doc}", headers=world["a"]).status_code == 200


def test_page_viewer(client, world):
    d = world["docs"]["A_claim_CLM-77821.pdf"]["id"]
    p = client.get(f"/v1/documents/{d}/pages/3", headers=world["a"]).json()
    assert "Partially approved" in p["text"]


FAKE = {"fields": {
    "invoice_number": {"value": "INV-2026-0412", "page": 1, "evidence": "Invoice Number: INV-2026-0412"},
    "total_amount": {"value": "853.20", "page": 3, "evidence": "Total Amount Due: 853.20 USD"},       # wrong page -> corrected
    "vendor_name": {"value": "Contoso Ltd", "page": 1, "evidence": "Contoso Ltd issued this"},       # hallucinated
    "line_items": {"value": [{"description": "Digital thermometer", "quantity": "10", "unit_price": "18.00", "amount": "180.00"}],
                   "page": 1, "evidence": "Digital thermometer 10 18.00 180.00"},
    "due_date": {"value": "April 2, 2026", "page": 1, "evidence": "Due Date: April 2, 2026"},
}}


def test_extraction_with_page_citations_and_grounding(client, world, monkeypatch):
    import json
    import app.main as m
    from app.services import extraction
    monkeypatch.setattr(m, "llm_enabled", lambda: True)
    monkeypatch.setattr(extraction, "chat", lambda *a, **k: json.dumps(FAKE))
    d = world["docs"]["A_invoice_northwind.pdf"]["id"]
    r = client.post(f"/v1/documents/{d}/extract", json={"schema": "auto"}, headers=world["a"])
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["schema_name"] == "invoice"
    f = out["fields"]
    assert f["total_amount"]["value"] == 853.2 and f["total_amount"]["verified"] and f["total_amount"]["page"] == 1
    assert f["due_date"]["value"] == "2026-04-02"
    assert f["vendor_name"]["verified"] is False                       # hallucination flagged
    assert f["line_items"]["value"][0]["amount"] == 180.0
    assert out["stats"]["fields_found"] == 5 and out["stats"]["fields_verified"] == 4
    assert out["stats"]["grounding_score"] == 0.8
    # tenant B cannot extract tenant A's document
    assert client.post(f"/v1/documents/{d}/extract", json={"schema": "auto"}, headers=world["b"]).status_code == 404


def test_extraction_requires_llm(client, world):
    d = world["docs"]["A_invoice_northwind.pdf"]["id"]
    assert client.post(f"/v1/documents/{d}/extract", json={}, headers=world["a"]).status_code == 503


def test_eval_retrieval_metrics_without_llm(client, world):
    import time
    body = {"items": [
        {"question": "What is the total amount due on the invoice?", "expected_pages": [1], "expected_filename": "A_invoice_northwind.pdf"},
        {"question": "Why was physical therapy reduced plan limit visits", "expected_pages": [3], "expected_filename": "A_claim_CLM-77821.pdf"},
    ]}
    run = client.post("/v1/eval/runs", json=body, headers=world["a"]).json()["run_id"]
    for _ in range(20):
        r = client.get(f"/v1/eval/runs/{run}", headers=world["a"]).json()
        if r["status"] != "running":
            break
        time.sleep(0.2)
    assert r["status"] == "done", r
    assert r["scores"]["citation_page_accuracy"] == 1.0 and r["scores"]["retrieval_hit_rate"] == 1.0
    assert client.get(f"/v1/eval/runs/{run}", headers=world["b"]).status_code == 404   # isolated too
