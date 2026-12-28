"""FastAPI dependency for the language model (overridden with a fake in tests)."""

from functools import lru_cache

from contract_intel.config import get_settings
from contract_intel.llm.base import LLMClient
from contract_intel.llm.clients import OllamaClient, OpenAICompatibleClient


@lru_cache
def get_llm_client() -> LLMClient:
    settings = get_settings()
    if settings.llm_provider == "ollama":
        return OllamaClient(
            settings.llm_base_url,
            settings.llm_model,
            settings.llm_timeout_s,
            num_ctx=settings.llm_num_ctx,
        )
    return OpenAICompatibleClient(
        settings.llm_base_url,
        settings.llm_model,
        settings.llm_api_key,
        settings.llm_timeout_s,
        max_rate_limit_retries=settings.llm_rate_limit_retries,
        extra_body=settings.llm_extra_body,
    )
