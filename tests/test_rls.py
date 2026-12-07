"""Proves tenant isolation at the DATABASE level (what the API relies on)."""
from uuid import uuid4

import psycopg
import pytest

from app.db import admin_conn, pool, tenant_conn, vec_literal
from app.services.embeddings import get_embedder


@pytest.fixture(scope="module")
def two_tenants():
    emb = get_embedder()
    ids = {}
    with admin_conn() as c:
        for k in ("a", "b"):
            ids[k] = c.execute("insert into tenants (name) values (%s) returning id", (f"rls-{k}-{uuid4().hex[:6]}",)).fetchone()["id"]
    for k, secret in (("a", "tenant A secret merger plan"), ("b", "tenant B quarterly lunch menu")):
        with tenant_conn(ids[k]) as c:
            d = c.execute("insert into documents (tenant_id, filename, sha256, status) values (%s,%s,%s,'ready') returning id",
                          (ids[k], f"{k}.pdf", uuid4().hex)).fetchone()["id"]
            c.execute("insert into chunks (tenant_id, document_id, page_number, chunk_index, content, embedding) "
                      "values (%s,%s,1,0,%s,%s::vector)", (ids[k], d, secret, vec_literal(emb.embed_query(secret))))
    yield ids
    with admin_conn() as c:
        c.execute("delete from tenants where id = any(%s)", (list(ids.values()),))


def test_each_tenant_sees_only_own_rows(two_tenants):
    for k, other in (("a", "B"), ("b", "A")):
        with tenant_conn(two_tenants[k]) as c:
            rows = c.execute("select content from chunks").fetchall()
            assert len(rows) == 1 and f"tenant {k.upper()}" in rows[0]["content"]
            assert c.execute("select count(*) n from documents").fetchone()["n"] == 1


def test_no_tenant_context_means_no_rows(two_tenants):
    with pool().connection() as c:
        c.execute("SET LOCAL ROLE rag_app")          # role switched but app.tenant_id never set
        assert c.execute("select count(*) n from chunks").fetchone()["n"] == 0


def test_cannot_write_into_another_tenant(two_tenants):
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        with tenant_conn(two_tenants["b"]) as c:
            c.execute("insert into documents (tenant_id, filename, sha256) values (%s,'evil.pdf','x')", (two_tenants["a"],))


def test_cannot_update_or_delete_other_tenant_rows(two_tenants):
    with tenant_conn(two_tenants["b"]) as c:
        assert c.execute("delete from documents where tenant_id = %s", (two_tenants["a"],)).rowcount == 0
        assert c.execute("update chunks set content='pwned' where tenant_id = %s", (two_tenants["a"],)).rowcount == 0


def test_app_role_cannot_read_api_keys(two_tenants):
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        with tenant_conn(two_tenants["a"]) as c:
            c.execute("select * from api_keys")


def test_hybrid_search_respects_rls(two_tenants):
    emb = get_embedder()
    q = "merger plan secret"
    with tenant_conn(two_tenants["b"]) as c:
        rows = c.execute("select * from hybrid_search(%s::text,%s::vector,10)", (q, vec_literal(emb.embed_query(q)))).fetchall()
        assert all("tenant B" in r["content"] for r in rows)          # never tenant A's "merger plan"
    with tenant_conn(two_tenants["a"]) as c:
        rows = c.execute("select * from hybrid_search(%s::text,%s::vector,10)", (q, vec_literal(emb.embed_query(q)))).fetchall()
        assert rows and "merger plan" in rows[0]["content"]


def test_context_does_not_leak_through_pooled_connections(two_tenants):
    with tenant_conn(two_tenants["a"]) as c:
        c.execute("select 1")
    with pool().connection() as c:       # same pool, new transaction: tenant setting must be gone
        assert c.execute("select current_setting('app.tenant_id', true) as t").fetchone()["t"] in (None, "")
