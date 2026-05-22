from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore")

    app_env: str = "local"
    log_level: str = "INFO"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    langsmith_tracing: bool = True
    langsmith_api_key: str = ""
    langsmith_project: str = "hiring-intelligence-local"
    database_url: str = "postgresql://postgres:postgres@localhost:5432/hiring_intelligence"
    db_backend: str = "postgres"
    sqlite_path: str = "data/local/hiring_intelligence.sqlite3"
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    job_resume_embedding_model: str = "BAAI/bge-base-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    fine_tuned_reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    spark_app_name: str = "HiringIntelligencePipeline"
    spark_master: str = "local[*]"
    data_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    api_base_url: str = "http://localhost:8000"
    cors_origins: List[str] = Field(default_factory=lambda: ["http://localhost:8501", "http://localhost:3000"])


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
