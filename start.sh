#!/usr/bin/env bash
# One container, two processes: FastAPI on :8000 (internal) + Streamlit on $PORT (default 7860,
# the port Hugging Face Spaces exposes).
set -e
python scripts/migrate.py
uvicorn app.main:app --host 0.0.0.0 --port 8000 &
exec streamlit run ui/streamlit_app.py --server.port "${PORT:-7860}" --server.address 0.0.0.0 --server.headless true
