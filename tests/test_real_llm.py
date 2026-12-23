"""Checks the real language model through Ollama. Off by default (needs Ollama running).

Run with:   $env:RUN_LLM_TESTS = "1"; pytest tests/test_real_llm.py
"""

import os

import pytest

from contract_intel.config import get_settings
from contract_intel.extraction.prompts import SYSTEM_PROMPT
from contract_intel.extraction.schemas import FieldAnswer, answer_schema
from contract_intel.llm.providers import get_llm_client

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_LLM_TESTS") != "1", reason="set RUN_LLM_TESTS=1 to run LLM tests"
)

EXCERPT = (
    "[Page 4]\n12. GOVERNING LAW. This Agreement shall be governed by and construed in "
    "accordance with the laws of the State of New York, without regard to conflict of laws."
)


def test_model_follows_the_extraction_schema() -> None:
    get_settings.cache_clear()
    reply = get_llm_client().generate_json(
        system=SYSTEM_PROMPT,
        user=(
            "Field: Governing law\nWhat to find: the jurisdiction whose law governs.\n\n"
            f"Contract excerpts:\n<excerpts>\n{EXCERPT}\n</excerpts>"
        ),
        schema=answer_schema(),
    )
    parsed = FieldAnswer.model_validate_json(reply)
    assert parsed.found is True
    assert "new york" in parsed.value.lower()
    assert parsed.page == 4
