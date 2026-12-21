"""Typed application configuration, loaded from env vars / .env and validated at startup."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", env_prefix="CI_", extra="ignore"
    )
    app_name: str = "contract-intel"
    environment: Literal["local", "test", "staging", "production"] = "local"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_json: bool = True
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/contract_intel"
    # Ingestion
    upload_dir: Path = Path("data/uploads")
    max_upload_mb: int = 25
    chunk_max_chars: int = 1200
    chunk_overlap_chars: int = 150
    ##LLM
    llm_provider: Literal["ollama", "openai_compatible"] = "ollama"
    llm_base_url: str = "http://localhost:11434"
    llm_model: str = "qwen2.5:7b-instruct"
    llm_api_key: str | None = None

    @property
    def is_production(self) -> bool:
        return self.environment == "production"


@lru_cache
def get_settings() -> Settings:
    return Settings()
