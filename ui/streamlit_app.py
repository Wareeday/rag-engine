"""Streamlit front-end for the Hybrid RAG API. Run: streamlit run ui/streamlit_app.py"""
import json
import os
import time

import httpx
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Hybrid RAG Engine", page_icon="📄", layout="wide")
st.markdown("""
<style>
.cite{display:inline-block;padding:2px 11px;margin:0 6px 6px 0;border-radius:999px;background:#E3EEF2;
      color:#0F4C63;font-size:.85rem;font-weight:600;border:1px solid #C5DCE5}
.quote{border-left:3px solid #0F5C7A;padding:.45rem .85rem;background:#F1F6F8;color:#2B3A42;
       font-size:.92rem;border-radius:0 6px 6px 0;white-space:pre-wrap}
.pagebox{border:1px solid #D5DEE3;background:#fff;padding:.7rem 1rem;border-radius:6px;font-size:.88rem;
         white-space:pre-wrap;max-height:320px;overflow:auto}
</style>""", unsafe_allow_html=True)

ss = st.session_state
ss.setdefault("api_url", os.getenv("API_URL", "http://localhost:8000"))
ss.setdefault("key", os.getenv("DEMO_API_KEY", ""))


def api(method: str, path: str, **kw) -> httpx.Response:
    return httpx.request(method, ss.api_url.rstrip("/") + path, headers={"X-API-Key": ss.key}, timeout=300, **kw)


def ok(r: httpx.Response):
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except Exception:  # noqa: BLE001
            detail = r.text
        st.error(f"{r.status_code}: {detail}")
        return None
    return r.json() if r.content else {}


def chip(c) -> str:
    return f'<span class="cite">{c["filename"]} · page {c["page"]}</span>'


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Connection")
    ss.api_url = st.text_input("API URL", ss.api_url)
    ss.key = st.text_input("Workspace API key", ss.key, type="password", help="Each key sees only its own documents.")
    try:
        h = httpx.get(ss.api_url.rstrip("/") + "/health", timeout=5).json()
        st.success("API online")
        st.caption(f"Embeddings: {h['embed_model']}  \nReranker: {h['rerank_model']}  \n"
                   f"LLM: {h['llm_model'] or 'not configured (extractive answers only)'}")
    except Exception:  # noqa: BLE001
        st.error("API not reachable")
    with st.expander("Create a new workspace"):
        name = st.text_input("Workspace name", key="ws_name")
        admin = st.text_input("Admin token", type="password", key="ws_admin")
        if st.button("Create workspace") and name:
            res = ok(httpx.post(ss.api_url.rstrip("/") + "/admin/tenants", json={"name": name},
                                headers={"X-Admin-Token": admin}, timeout=30))
            if res:
                ss.key = res["api_key"]
                st.code(res["api_key"], language=None)
                st.caption("Copy this key now. It is shown once and is already filled in above.")

st.title("Hybrid RAG Engine")
st.caption("Ask questions and pull structured data out of messy PDFs, with the exact page behind every answer.")
if not ss.key:
    st.info("Enter a workspace API key in the sidebar, or create a workspace, to begin.")
    st.stop()

tab_docs, tab_ask, tab_extract, tab_eval = st.tabs(["Documents", "Ask", "Extract", "Evaluate"])

docs = ok(api("GET", "/v1/documents")) or []
ready = [d for d in docs if d["status"] == "ready"]
label = lambda d: f'{d["filename"]}  ({d["doc_type"]}, {d["page_count"]} pp)'  # noqa: E731

# ---------------------------------------------------------------- documents
with tab_docs:
    files = st.file_uploader("Upload PDFs (claims, invoices, RFPs, compliance documents)", type="pdf", accept_multiple_files=True)
    kinds = ["auto-detect"] + [s["name"] for s in (ok(api("GET", "/v1/schemas")) or [])]
    kind = st.selectbox("Document type", kinds)
    if st.button("Upload and index", disabled=not files):
        for f in files:
            r = api("POST", "/v1/documents", files={"file": (f.name, f.getvalue(), "application/pdf")},
                    data={} if kind == "auto-detect" else {"doc_type": kind})
            if r.status_code == 409:
                st.warning(f"{f.name} was already uploaded.")
            else:
                ok(r)
        st.rerun()
    if docs:
        st.dataframe(pd.DataFrame(docs)[["filename", "doc_type", "page_count", "status", "created_at"]],
                     width="stretch", hide_index=True)
        if any(d["status"] == "processing" for d in docs):
            st.caption("Some documents are still indexing.")
            if st.button("Refresh"):
                st.rerun()
        with st.expander("Delete a document"):
            victim = st.selectbox("Document", docs, format_func=lambda d: d["filename"], key="victim")
            if st.button("Delete permanently"):
                if api("DELETE", f"/v1/documents/{victim['id']}").status_code == 204:
                    st.rerun()
    else:
        st.write("No documents yet. Upload a PDF to get started.")

# ---------------------------------------------------------------- ask
with tab_ask:
    q = st.text_area("Question", placeholder="Why was the physical therapy claim reduced?", height=80)
    scope = st.multiselect("Limit to documents (optional)", ready, format_func=label)
    score = st.checkbox("Score this answer with RAGAS (slower, uses your LLM quota)")
    if st.button("Ask", type="primary", disabled=not q.strip()):
        with st.spinner("Retrieving, reranking and answering"):
            body = {"question": q, "evaluate": score}
            if scope:
                body["document_ids"] = [d["id"] for d in scope]
            ss.answer = ok(api("POST", "/v1/query", json=body))
    a = ss.get("answer")
    if a:
        st.markdown(a["answer"])
        if a["citations"]:
            st.markdown("".join(chip(c) for c in a["citations"]), unsafe_allow_html=True)
        t = a["timings"]
        st.caption(" · ".join(f"{k.replace('_ms', '')} {v} ms" for k, v in t.items()) + f" · mode: {a['mode']}")
        for c in a["citations"] or a["sources"][:1]:
            with st.expander(f'{c["filename"]}, page {c["page"]}'):
                st.markdown(f'<div class="quote">{c["quote"]}</div>', unsafe_allow_html=True)
                if st.toggle("Show the full page", key=f'pg{c["marker"]}{c["document_id"]}'):
                    p = ok(api("GET", f'/v1/documents/{c["document_id"]}/pages/{c["page"]}'))
                    if p:
                        st.markdown(f'<div class="pagebox">{p["text"]}</div>', unsafe_allow_html=True)
        if a.get("ragas"):
            if "error" in a["ragas"]:
                st.warning(a["ragas"]["error"])
            else:
                cols = st.columns(len(a["ragas"]))
                for col, (k, v) in zip(cols, a["ragas"].items()):
                    col.metric(k.replace("_", " "), "n/a" if v is None else f"{v:.2f}")
        with st.expander("Retrieval details"):
            st.dataframe(pd.DataFrame(a["sources"])[["marker", "filename", "page", "chunk_type", "vector_rank",
                                                      "lexical_rank", "rrf_score", "rerank_score"]],
                         width="stretch", hide_index=True)

# ---------------------------------------------------------------- extract
with tab_extract:
    if not ready:
        st.write("Upload a document first.")
    else:
        d = st.selectbox("Document", ready, format_func=label, key="ex_doc")
        names = ["auto", "invoice", "insurance_claim", "rfp", "compliance", "generic", "custom"]
        schema = st.selectbox("Schema", names, help="auto uses the detected document type")
        custom = None
        if schema == "custom":
            txt = st.text_area("Custom schema (JSON)", height=160, value=json.dumps(
                {"name": "my_schema", "fields": [{"name": "company", "type": "string", "description": "Company name"}]}, indent=2))
            try:
                custom = json.loads(txt)
            except json.JSONDecodeError as e:
                st.error(f"Invalid JSON: {e}")
        if st.button("Extract", type="primary"):
            with st.spinner("Extracting and verifying against the pages"):
                ss.extraction = ok(api("POST", f'/v1/documents/{d["id"]}/extract',
                                       json={"schema": schema, "custom_schema": custom}))
        x = ss.get("extraction")
        if x:
            s = x["stats"]
            c1, c2, c3 = st.columns(3)
            c1.metric("Grounding score", "n/a" if s["grounding_score"] is None else f'{s["grounding_score"]:.0%}',
                      help="Share of extracted values whose quoted evidence was found on the cited page.")
            c2.metric("Fields found", f'{s["fields_found"]} / {s["fields_total"]}')
            c3.metric("Context", s["context_strategy"].replace("_", " "))
            rows = [{"field": k, "value": json.dumps(v["value"]) if isinstance(v["value"], (list, dict)) else v["value"],
                     "page": v["page"], "verified": "yes" if v["verified"] else ("no" if v["value"] is not None else ""),
                     "evidence": v["evidence"]} for k, v in x["fields"].items()]
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            with st.expander("JSON output"):
                st.json(x["data"])
            st.download_button("Download JSON", json.dumps(x, indent=2, default=str), f'{x["filename"]}.json', "application/json")

# ---------------------------------------------------------------- evaluate
EXAMPLE = [
    {"question": "What is the total amount due on the invoice?", "reference": "853.20 USD",
     "expected_pages": [1], "expected_filename": "A_invoice_northwind.pdf"},
    {"question": "Why was part of the physical therapy claim reduced?",
     "reference": "Physical therapy exceeded the plan limit of 12 visits per calendar year.",
     "expected_pages": [3], "expected_filename": "A_claim_CLM-77821.pdf"},
]
with tab_eval:
    st.write("Score the pipeline on your own questions. Retrieval and citation accuracy are always computed; "
             "RAGAS faithfulness, answer relevancy, context precision and recall are added when an LLM is configured.")
    txt = st.text_area("Golden questions (JSON)", json.dumps(EXAMPLE, indent=2), height=240)
    if st.button("Run evaluation", type="primary"):
        try:
            res = ok(api("POST", "/v1/eval/runs", json={"items": json.loads(txt)}))
        except json.JSONDecodeError as e:
            res = None
            st.error(f"Invalid JSON: {e}")
        if res:
            ss.run_id = res["run_id"]
    if ss.get("run_id"):
        box = st.empty()
        for _ in range(200):
            run = ok(api("GET", f'/v1/eval/runs/{ss.run_id}'))
            if not run or run["status"] != "running":
                break
            box.info("Evaluation running. Free LLM tiers are rate limited, so this can take a few minutes.")
            time.sleep(3)
        box.empty()
        if run and run["status"] == "failed":
            st.error(run["error"])
        elif run and run["status"] == "done":
            sc = {k: v for k, v in run["scores"].items() if isinstance(v, (int, float)) and k != "n_with_expected_pages"}
            cols = st.columns(max(len(sc), 1))
            for col, (k, v) in zip(cols, sc.items()):
                col.metric(k.replace("_", " "), f"{v:.2f}")
            if "note" in run["scores"]:
                st.caption(run["scores"]["note"])
            st.dataframe(pd.DataFrame(run["details"]), width="stretch", hide_index=True)
