"""Apply supabase/migrations/*.sql to DATABASE_URL (local Postgres or Supabase). Idempotent."""
import sys
from pathlib import Path

import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import settings  # noqa: E402

for f in sorted((Path(__file__).resolve().parent.parent / "supabase" / "migrations").glob("*.sql")):
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        conn.execute(f.read_text())
    print("applied", f.name)
