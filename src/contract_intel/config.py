"""Typed application configuration, loaded from env vars / .env and validated at startup."""

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", env_prefix="CI_", extra="ignore"
    )

    # Application
    app_name: str = "contract-intel"
    environment: Literal["local", "test", "staging", "production"] = "local"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_json: bool = True

    # Database
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/contract_intel"

    # Ingestion
    upload_dir: Path = Path("data/uploads")
    max_upload_mb: int = 25
    chunk_max_chars: int = 1200
    chunk_overlap_chars: int = 150

    # Retrieval (Module 4). Models run on CPU through ONNX, so the GPU stays free for Ollama.
    embedding_model: str = "BAAI/bge-small-en-v1.5"  # 384 dimensions, about 67 MB
    # Set to an empty string to turn reranking off. bge-reranker-base is more accurate
    # but about 1 GB, so the small MiniLM cross-encoder (about 80 MB) is the default.
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    model_cache_dir: Path = Path("data/models")
    index_batch_size: int = 32
    search_candidates: int = 30  # per retriever (vector and keyword)
    rerank_candidates: int = 20  # fused results passed to the reranker

    # LLM (Module 5): provider-agnostic, Ollama by default
    llm_provider: Literal["ollama", "openai_compatible"] = "ollama"
    llm_base_url: str = "http://localhost:11434"
    llm_model: str = "qwen2.5:7b-instruct"
    llm_api_key: str | None = None  # only for hosted OpenAI-compatible endpoints
    llm_timeout_s: float = 300.0  # a 7B model on a laptop GPU can take a while per field
    extraction_top_k: int = 6  # excerpts shown to the model for each field
    qa_top_k: int = 6  # excerpts shown to the model when answering a question
    qa_max_retries: int = 2
    risk_top_k: int = 5  # excerpts shown to the model for each risk rule
    risk_max_retries: int = 2
    # A second, short model call that checks the quotes really answer the question (a quote can
    # be genuine yet about something else). Turn off to halve the latency.
    qa_verify_answers: bool = True
    llm_num_ctx: int = 6144  # context window; Ollama's small default silently cuts long prompts
    extraction_max_retries: int = 2  # extra attempts when the model returns invalid JSON

    # Security and operations (Module 9)
    rate_limit_per_min: int = 240  # all requests from one client; 0 turns the limit off
    rate_limit_heavy_per_min: int = 30  # uploads, questions, extraction, risk scans, search
    trust_proxy_headers: bool = False  # read the client address from X-Forwarded-For
    metrics_enabled: bool = True  # serve /metrics and /usage
    # What the model costs, for the usage report. A local model is free (the default).
    llm_price_in_per_m: float = 0.0  # per million prompt tokens
    llm_price_out_per_m: float = 0.0  # per million completion tokens

    # Deployment (Module 11)
    demo_mode: bool = False  # shows a "sample contracts only" notice in the web app
    max_pages: int = 0  # refuse PDFs with more pages than this; 0 means no limit
    # One shared limit on the costly calls across all clients: protects a free model quota.
    rate_limit_global_heavy_per_min: int = 0  # 0 means off
    llm_rate_limit_retries: int = 5  # waits and retries when a hosted model says "slow down"
    llm_extra_body: dict[str, Any] = {}  # extra request fields, e.g. {"reasoning_effort": "low"}

    @field_validator("database_url")
    @classmethod
    def _use_psycopg_driver(cls, value: str) -> str:
        """Hosts hand out ``postgres://`` or ``postgresql://`` URLs; we use the psycopg 3 driver."""
        for prefix in ("postgres://", "postgresql://"):
            if value.startswith(prefix):
                return "postgresql+psycopg://" + value[len(prefix) :]
        return value

    @property
    def is_production(self) -> bool:
        return self.environment == "production"


@lru_cache
def get_settings() -> Settings:
    return Settings()
