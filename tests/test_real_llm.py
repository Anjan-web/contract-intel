"""Checks the real language model through Ollama. Off by default (needs Ollama running).

Run with:   $env:RUN_LLM_TESTS = "1"; pytest tests/test_real_llm.py
"""

import os
import uuid

import pytest

from contract_intel.config import get_settings
from contract_intel.extraction.prompts import SYSTEM_PROMPT
from contract_intel.extraction.schemas import FieldAnswer, answer_schema
from contract_intel.llm.providers import get_llm_client
from contract_intel.qa.schemas import QAAnswer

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


def _ask_real(question: str) -> QAAnswer:
    from contract_intel.qa.prompts import SYSTEM_PROMPT as QA_SYSTEM
    from contract_intel.qa.prompts import build_user_prompt as qa_prompt
    from contract_intel.qa.schemas import answer_schema as qa_schema
    from contract_intel.retrieval.search import SearchHit

    hit = SearchHit(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        filename="c.pdf",
        page_number=4,
        chunk_index=0,
        text=EXCERPT.split("\n", 1)[1],
        score=0.0,
        vector_rank=None,
        keyword_rank=None,
    )
    get_settings.cache_clear()
    reply = get_llm_client().generate_json(
        system=QA_SYSTEM, user=qa_prompt(question, [hit], None), schema=qa_schema()
    )
    return QAAnswer.model_validate_json(reply)


def test_model_answers_a_covered_question_with_a_real_quote() -> None:
    from contract_intel.grounding import normalise

    result = _ask_real("Which law governs this agreement?")
    assert result.answerable is True
    assert "new york" in result.answer.lower()
    assert result.quotes
    assert all(normalise(q) in normalise(EXCERPT) for q in result.quotes)


def test_model_declines_a_question_the_text_does_not_cover() -> None:
    result = _ask_real("What is the maximum liability of the consultant?")
    assert result.answerable is False


def test_model_check_rejects_an_insurance_minimum_as_a_liability_cap() -> None:
    from contract_intel.qa.prompts import VERIFY_SYSTEM_PROMPT, build_verify_prompt
    from contract_intel.qa.schemas import Verdict, verdict_schema

    get_settings.cache_clear()
    reply = get_llm_client().generate_json(
        system=VERIFY_SYSTEM_PROMPT,
        user=build_verify_prompt(
            "What is the maximum liability cap?",
            "The maximum liability cap is one million dollars.",
            [
                "Liability Insurance coverage in the minimum amount of one million dollars "
                "($1,000,000) combined single limit"
            ],
            None,
        ),
        schema=verdict_schema(),
    )
    assert Verdict.model_validate_json(reply).directly_answers is False


def test_model_check_accepts_a_direct_answer() -> None:
    from contract_intel.qa.prompts import VERIFY_SYSTEM_PROMPT, build_verify_prompt
    from contract_intel.qa.schemas import Verdict, verdict_schema

    get_settings.cache_clear()
    reply = get_llm_client().generate_json(
        system=VERIFY_SYSTEM_PROMPT,
        user=build_verify_prompt(
            "How much notice is needed to terminate?",
            "Thirty days written notice.",
            [
                "COMMISSION may terminate this Agreement by giving CONSULTANT "
                "thirty-day written notice"
            ],
            None,
        ),
        schema=verdict_schema(),
    )
    assert Verdict.model_validate_json(reply).directly_answers is True


def test_model_check_accepts_an_answer_with_two_parties_periods() -> None:
    from contract_intel.qa.prompts import VERIFY_SYSTEM_PROMPT, build_verify_prompt
    from contract_intel.qa.schemas import Verdict, verdict_schema

    get_settings.cache_clear()
    reply = get_llm_client().generate_json(
        system=VERIFY_SYSTEM_PROMPT,
        user=build_verify_prompt(
            "How much notice is needed to terminate the agreement?",
            "The Commission needs 30 days written notice; the Consultant needs 120 days.",
            [
                "COMMISSION may terminate this Agreement for its convenience by giving "
                "CONSULTANT thirty-day (30-day) written notice thereof.",
                "CONSULTANT may terminate this Agreement by giving the COMMISSION at least "
                "one hundred and twenty (120) days advance written notice.",
            ],
            None,
        ),
        schema=verdict_schema(),
    )
    assert Verdict.model_validate_json(reply).directly_answers is True


def _risk_check(rule_name: str, excerpt: str):  # type: ignore[no-untyped-def]
    from contract_intel.retrieval.search import SearchHit
    from contract_intel.risk.prompts import SYSTEM_PROMPT as RISK_SYSTEM
    from contract_intel.risk.prompts import build_user_prompt as risk_prompt
    from contract_intel.risk.rules import PRESENCE_RULES
    from contract_intel.risk.schemas import RiskAnswer, risk_schema

    rule = next(r for r in PRESENCE_RULES if r.name == rule_name)
    hit = SearchHit(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        filename="c.pdf",
        page_number=2,
        chunk_index=0,
        text=excerpt,
        score=0.0,
        vector_rank=None,
        keyword_rank=None,
    )
    get_settings.cache_clear()
    reply = get_llm_client().generate_json(
        system=RISK_SYSTEM, user=risk_prompt(rule, [hit], None), schema=risk_schema()
    )
    return RiskAnswer.model_validate_json(reply)


def test_model_flags_unequal_termination_rights_with_a_real_quote() -> None:
    from contract_intel.grounding import normalise

    excerpt = (
        "A. COMMISSION may terminate this Agreement for its convenience any time, in whole or "
        "part, by giving CONSULTANT thirty-day (30-day) written notice thereof. C. CONSULTANT "
        "may terminate this Agreement by giving the COMMISSION at least one hundred and twenty "
        "(120) days advance written notice."
    )
    answer = _risk_check("one_sided_termination", excerpt)
    assert answer.risky is True
    assert answer.quote
    assert all(
        normalise(part) in normalise(excerpt)
        for part in answer.quote.split("...")
        if len(normalise(part)) > 8
    )


def test_model_does_not_flag_balanced_termination() -> None:
    excerpt = (
        "Either party may terminate this Agreement for convenience by giving the other party "
        "thirty (30) days written notice."
    )
    assert _risk_check("one_sided_termination", excerpt).risky is False


def test_model_does_not_invent_a_renewal_risk() -> None:
    excerpt = "The Agreement ends on 31 December 2027. Any extension must be agreed in writing."
    assert _risk_check("auto_renewal", excerpt).risky is False
