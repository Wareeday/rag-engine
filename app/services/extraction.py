"""Structured JSON extraction with per-field page citations.

Every field comes back as {value, page, evidence, verified}. `verified` means the quoted
evidence (or the value itself) was found verbatim on the cited page, so hallucinated values are
flagged instead of silently trusted. `grounding_score` = verified fields / extracted fields."""
import re
from datetime import datetime
from uuid import UUID

import psycopg

from ..config import settings
from . import doc_types, retrieval
from .llm import chat, parse_json

SYSTEM = (
    "You extract structured data from documents. Return ONLY a valid JSON object. "
    "For every requested field return an object with: "
    '"value" (typed as requested, or null if the document does not state it), '
    '"page" (the page number where you found it, from the <<PAGE n>> markers), '
    'and "evidence" (a short EXACT quote, max 25 words, copied from that page). '
    "Never guess or infer values that are not written in the document."
)
_DATE_FORMATS = ("%Y-%m-%d", "%B %d, %Y", "%b %d, %Y", "%d %B %Y", "%d %b %Y", "%d-%b-%Y", "%B %d %Y")


# ------------------------------------------------------------------ schema helpers
def resolve_schema(name: str, doc_type: str | None, custom: dict | None) -> tuple[str, list[dict]]:
    if name == "custom":
        if not custom or not custom.get("fields"):
            raise ValueError("custom_schema with a non-empty 'fields' list is required")
        return custom.get("name", "custom"), custom["fields"]
    if name == "auto":
        name = doc_type if doc_type in doc_types.SCHEMAS else "generic"
    if name not in doc_types.SCHEMAS:
        raise ValueError(f"Unknown schema '{name}'. Available: {list(doc_types.SCHEMAS)} or 'custom'/'auto'")
    return name, doc_types.SCHEMAS[name]["fields"]


def _describe(f: dict) -> str:
    t = f.get("type", "string")
    if t == "list[object]":
        keys = ", ".join(f"{x['name']} ({x.get('type', 'string')})" for x in f.get("item_fields", []))
        t = f"list of objects with keys: {keys}"
    return f'- "{f["name"]}" ({t}): {f.get("description", "")}'


# ------------------------------------------------------------------ coercion
def _num(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    m = re.search(r"-?\d[\d,]*\.?\d*", str(v).replace("\u2212", "-"))
    return float(m.group().replace(",", "")) if m else None


def coerce(value, f: dict):
    t = f.get("type", "string")
    if value is None or value == "" or value == []:
        return None
    if t in ("number", "integer"):
        n = _num(value)
        return None if n is None else (int(round(n)) if t == "integer" else n)
    if t == "boolean":
        return str(value).strip().lower() in ("true", "yes", "y", "1")
    if t == "date":
        s = str(value).strip()
        for fmt in _DATE_FORMATS:
            try:
                return datetime.strptime(s, fmt).date().isoformat()
            except ValueError:
                continue
        return s  # keep as written if not parseable
    if t == "list[string]":
        vals = value if isinstance(value, list) else [value]
        return [str(x).strip() for x in vals if str(x).strip()] or None
    if t == "list[object]":
        if not isinstance(value, list):
            return None
        subs = {x["name"]: x for x in f.get("item_fields", [])}
        rows = [{k: coerce(v.get(k), subs.get(k, {"type": "string"})) for k in (subs or v)}
                for v in value if isinstance(v, dict)]
        return rows or None
    return str(value).strip()


# ------------------------------------------------------------------ evidence verification
def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def _value_variants(value) -> list[str]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return [f"{value:,.2f}", f"{value:.2f}", f"{value:g}", f"{value:,.0f}"]
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [x if isinstance(x, str) else "" for x in value][:1]
    return []


def verify(value, evidence: str, page_hint: int | None, pages: dict[int, str]) -> tuple[bool, int | None]:
    """Is the evidence (or the value itself) literally present on a page? Returns (ok, page)."""
    order = ([page_hint] if page_hint in pages else []) + [p for p in pages if p != page_hint]
    ev = _norm(evidence)
    for p in order:
        text = _norm(pages[p])
        if len(ev) >= 3 and ev in text:
            return True, p
    for p in order:                          # fallback: the value itself appears on a page
        raw = pages[p]
        flat = _norm(raw)
        for variant in _value_variants(value):
            if variant and (_norm(variant) in flat or variant in raw):
                return True, p
        if isinstance(value, list) and value and all(_norm(x) in flat for x in value if isinstance(x, str)):
            return True, p
    return False, page_hint


# ------------------------------------------------------------------ context selection
def _select_context(conn: psycopg.Connection, doc_id: UUID, fields: list[dict], pages: dict[int, str]):
    if sum(len(t) for t in pages.values()) <= settings.extract_fulldoc_chars:
        ctx = "\n\n".join(f"<<PAGE {p}>>\n{t}" for p, t in sorted(pages.items()))
        return ctx, "full_document"
    seen: dict[int, dict] = {}
    for f in fields:                          # per-field hybrid retrieval, scoped to this document
        q = f"{f['name'].replace('_', ' ')}: {f.get('description', '')}"
        hits, _ = retrieval.search(conn, q, doc_ids=[doc_id], candidates=20, top_k=2)
        for h in hits:
            seen.setdefault(h["chunk_id"], h)
    by_page: dict[int, list[str]] = {}
    for h in list(seen.values())[:14]:
        by_page.setdefault(h["page_number"], []).append(h["content"])
    ctx = "\n\n".join(f"<<PAGE {p}>>\n" + "\n...\n".join(v) for p, v in sorted(by_page.items()))
    return ctx[:16000], "retrieval"


# ------------------------------------------------------------------ main entry
def extract(conn: psycopg.Connection, doc_id: UUID, schema: str = "auto", custom: dict | None = None) -> dict:
    doc = conn.execute("SELECT id, filename, doc_type, status FROM documents WHERE id=%s", (doc_id,)).fetchone()
    if not doc:
        raise LookupError("Document not found")
    if doc["status"] != "ready":
        raise ValueError(f"Document is {doc['status']}")
    name, fields = resolve_schema(schema, doc["doc_type"], custom)
    pages = {r["page_number"]: r["text"] for r in
             conn.execute("SELECT page_number, text FROM pages WHERE document_id=%s ORDER BY page_number",
                          (doc_id,)).fetchall()}
    ctx, strategy = _select_context(conn, doc_id, fields, pages)

    user = (
        f"Document type: {name}\nFields to extract:\n" + "\n".join(_describe(f) for f in fields)
        + '\n\nReturn JSON exactly like: {"fields": {"<field_name>": {"value": ..., "page": 1, "evidence": "..."}}}'
        + f"\n\nDOCUMENT:\n{ctx}"
    )
    data = parse_json(chat(SYSTEM, user, json_mode=True, max_tokens=2500))
    raw_fields = data.get("fields", data) if isinstance(data, dict) else {}

    out, found, verified_n = {}, 0, 0
    for f in fields:
        raw = raw_fields.get(f["name"])
        if not isinstance(raw, dict):
            raw = {"value": raw}
        value = coerce(raw.get("value"), f)
        page = raw.get("page") if isinstance(raw.get("page"), int) else None
        evidence = str(raw.get("evidence") or "")[:400]
        ok = False
        if value is not None:
            found += 1
            ok, page = verify(value, evidence, page, pages)
            verified_n += ok
        out[f["name"]] = {"value": value, "page": page if value is not None else None,
                          "evidence": evidence if value is not None else "", "verified": ok}
    return {
        "document_id": doc_id,
        "filename": doc["filename"],
        "schema_name": name,
        "data": {k: v["value"] for k, v in out.items()},
        "fields": out,
        "stats": {
            "fields_total": len(fields),
            "fields_found": found,
            "fields_verified": verified_n,
            "completeness": round(found / len(fields), 3) if fields else None,
            "grounding_score": round(verified_n / found, 3) if found else None,
            "context_strategy": strategy,
        },
    }
