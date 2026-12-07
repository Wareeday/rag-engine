from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- database (local docker, or Supabase *session pooler* URI) -----------
    database_url: str = "postgresql://postgres:postgres@localhost:5432/ragdb"
    app_role: str = "rag_app"            # role used with SET LOCAL ROLE (RLS enforced)
    admin_token: str = "change-me"       # protects POST /admin/tenants

    # --- embeddings / reranker (open-source, run locally on CPU via fastembed)
    embed_model: str = "BAAI/bge-small-en-v1.5"   # 384-d. "hash" = offline test embedder
    embed_dim: int = 384                          # must match vector(384) in the SQL
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"  # "none" disables reranking

    # --- LLM: any OpenAI-compatible endpoint (Groq free tier / Ollama / OpenRouter / Gemini)
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_api_key: str = ""
    llm_model: str = "llama-3.3-70b-versatile"

    # --- ingestion ------------------------------------------------------------
    chunk_chars: int = 1000
    chunk_overlap: int = 150
    max_upload_mb: int = 25
    enable_ocr: bool = False             # needs tesseract (installed in the Docker image)

    # --- retrieval / generation ----------------------------------------------
    retrieve_k: int = 30                 # candidates from hybrid search
    rerank_top_k: int = 6                # contexts sent to the LLM
    extract_fulldoc_chars: int = 14000   # docs shorter than this are sent whole for extraction
    ragas_max_workers: int = 2           # keep low on free LLM tiers (rate limits)


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
