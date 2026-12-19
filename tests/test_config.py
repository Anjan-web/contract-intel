import pytest
from pydantic import ValidationError

from contract_intel.config import Settings


def test_defaults() -> None:
    s = Settings(_env_file=None)
    assert s.environment == "local"
    assert s.llm_provider == "ollama"


def test_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CI_ENVIRONMENT", "production")
    assert Settings(_env_file=None).is_production


def test_invalid_environment_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CI_ENVIRONMENT", "banana")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
