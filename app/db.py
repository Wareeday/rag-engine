"""Database access. Every tenant-scoped transaction runs as the `rag_app` role with
`app.tenant_id` set, so PostgreSQL Row-Level Security does the isolation, not app code."""
import re
from contextlib import contextmanager
from typing import Iterator
from uuid import UUID

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from .config import settings

_pool: ConnectionPool | None = None
_ROLE_RE = re.compile(r"^[a-z_][a-z0-9_]*$")


def pool() -> ConnectionPool:
    global _pool
    if _pool is None:
        _pool = ConnectionPool(
            settings.database_url,
            min_size=1,
            max_size=10,
            # prepare_threshold=None -> works behind Supabase's pgbouncer (transaction mode)
            kwargs={"row_factory": dict_row, "prepare_threshold": None},
            open=True,
        )
    return _pool


def close_pool() -> None:
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


@contextmanager
def tenant_conn(tenant_id: UUID | str) -> Iterator[psycopg.Connection]:
    """Transaction scoped to one tenant. Commits on success, rolls back on error."""
    if not _ROLE_RE.match(settings.app_role):
        raise RuntimeError("APP_ROLE must be a simple lowercase identifier")
    with pool().connection() as conn:
        # SET LOCAL / set_config(..., true) are transaction-scoped: they vanish on
        # COMMIT/ROLLBACK, so a pooled connection can never leak one tenant's context.
        conn.execute(sql.SQL("SET LOCAL ROLE {}").format(sql.Identifier(settings.app_role)))
        conn.execute("SELECT set_config('app.tenant_id', %s, true)", (str(tenant_id),))
        yield conn


@contextmanager
def admin_conn() -> Iterator[psycopg.Connection]:
    """Owner-level connection. ONLY for tenant/API-key management and key lookup."""
    with pool().connection() as conn:
        yield conn


def vec_literal(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.7f}" for x in v) + "]"
