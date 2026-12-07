import os
import subprocess
import sys
from pathlib import Path

import pytest

# Offline, deterministic test mode: no model downloads, no LLM calls.
os.environ.setdefault("EMBED_MODEL", "hash")
os.environ.setdefault("RERANK_MODEL", "none")
os.environ["LLM_API_KEY"] = ""
os.environ.setdefault("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/ragdb")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session", autouse=True)
def _db_and_samples():
    import psycopg
    try:
        with psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=3) as c:
            c.execute("select 1 from documents limit 1")
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"Postgres with migration applied not available: {e}", allow_module_level=True)
    if not (ROOT / "samples" / "A_invoice_northwind.pdf").exists():
        subprocess.run([sys.executable, str(ROOT / "scripts" / "make_sample_pdfs.py")], check=True)
