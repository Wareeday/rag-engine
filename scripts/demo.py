"""End-to-end demo against a RUNNING API: 2 tenants, upload, cited answers, isolation proof,
structured extraction (if an LLM is configured).   python scripts/demo.py"""
import json
import os
import time
from pathlib import Path

import httpx

BASE = os.getenv("API_URL", "http://localhost:8000")
ADMIN = os.getenv("ADMIN_TOKEN", "change-me")
SAMPLES = Path(__file__).resolve().parent.parent / "samples"
http = httpx.Client(base_url=BASE, timeout=120)


def tenant(name):
    r = http.post("/admin/tenants", json={"name": name}, headers={"X-Admin-Token": ADMIN})
    r.raise_for_status()
    return {"X-API-Key": r.json()["api_key"]}


def upload(h, fname):
    r = http.post("/v1/documents", files={"file": (fname, (SAMPLES / fname).read_bytes(), "application/pdf")}, headers=h)
    if r.status_code == 409:                       # already uploaded on a previous run
        return next(d for d in http.get("/v1/documents", headers=h).json() if d["filename"] == fname)
    r.raise_for_status()
    doc = r.json()
    for _ in range(120):
        doc = http.get(f"/v1/documents/{doc['id']}", headers=h).json()
        if doc["status"] != "processing":
            break
        time.sleep(1)
    print(f"  uploaded {fname:32s} -> {doc['status']:6s} type={doc['doc_type']} pages={doc['page_count']}")
    return doc


def ask(h, q, **kw):
    r = http.post("/v1/query", json={"question": q, **kw}, headers=h)
    r.raise_for_status()
    res = r.json()
    print(f"\n  Q: {q}\n  A: {res['answer']}  [{res['mode']}]")
    for c in res["citations"] or res["sources"][:1]:
        print(f"     -> {c['filename']}, page {c['page']}  (vec#{c['vector_rank']} lex#{c['lexical_rank']} rerank={c['rerank_score']})")
    return res


print("health:", http.get("/health").json())
tag = str(int(time.time()))[-5:]
A, B = tenant(f"Acme Health {tag}"), tenant(f"Globex Gov {tag}")

print("\n[1] Ingest")
docs_a = [upload(A, f) for f in ("A_invoice_northwind.pdf", "A_claim_CLM-77821.pdf")]
docs_b = [upload(B, f) for f in ("B_rfp_riverton_portal.pdf", "B_policy_data_retention.pdf")]

print("\n[2] Cited answers")
ask(A, "What is the total amount due on the Northwind invoice?")
ask(A, "Why was part of the physical therapy claim reduced?")
ask(B, "What is the proposal submission deadline?")
ask(B, "How quickly must a data breach be reported to the authority?")

print("\n[3] Tenant isolation (Globex asks about Acme's confidential claim)")
res = ask(B, "What was claimant Jordan Ellis's claim CLM-77821 approved for?")
leaked = [s for s in res["sources"] if s["filename"].startswith("A_")]
print("  leaked Acme sources:", len(leaked))
a_id = docs_a[1]["id"]
print("  Globex GET Acme doc ->", http.get(f"/v1/documents/{a_id}", headers=B).status_code, "(expect 404)")
print("  Globex sees docs   ->", sorted(d["filename"] for d in http.get("/v1/documents", headers=B).json()))
assert not leaked

if http.get("/health").json()["llm_configured"]:
    print("\n[4] Structured extraction")
    out = http.post(f"/v1/documents/{docs_a[1]['id']}/extract", json={"schema": "auto"}, headers=A).json()
    print(json.dumps(out["data"], indent=2)[:1200])
    print("  stats:", out["stats"])
else:
    print("\n[4] Extraction skipped (set LLM_API_KEY to a free Groq key to enable)")
print("\nOK")
