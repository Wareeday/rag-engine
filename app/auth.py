import hashlib
import hmac
import secrets
from uuid import UUID

from fastapi import Header, HTTPException

from .config import settings
from .db import admin_conn


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def new_api_key() -> str:
    return "sk_" + secrets.token_urlsafe(32)


def get_tenant_id(x_api_key: str = Header(..., description="Tenant API key")) -> UUID:
    with admin_conn() as conn:
        row = conn.execute(
            "SELECT tenant_id FROM api_keys WHERE key_hash = %s AND revoked_at IS NULL",
            (hash_key(x_api_key),),
        ).fetchone()
    if not row:
        raise HTTPException(401, "Invalid or revoked API key")
    return row["tenant_id"]


def require_admin(x_admin_token: str = Header(...)) -> None:
    if not hmac.compare_digest(x_admin_token, settings.admin_token):
        raise HTTPException(401, "Invalid admin token")
