import json
from collections.abc import Callable
from contextlib import AbstractContextManager

from sqlalchemy import select
from sqlalchemy.orm import Session

from contract_intel.config import Settings
from contract_intel.db.models import Chunk, DocumentStatus, RiskFlag, RiskStatus
from contract_intel.risk.prompts import SYSTEM_PROMPT
from contract_intel.risk.rules import (
    ABSENCE_RULES,
    ALL_RULE_NAMES,
    PRESENCE_RULES,
)
from contract_intel.risk.schemas import risk_schema
from contract_intel.risk.service import (
    check_absence_rule,
    check_presence_rule,
    detect_in_chunks,
    run_risk_scan,
)
from tests.fakes import FakeEmbedder, FakeReranker, ScriptedLLM, make_document

SETTINGS = Settings(_env_file=None, risk_max_retries=2)
RULES = {r.name: r for r in PRESENCE_RULES}
ABSENT = {r.name: r for r in ABSENCE_RULES}

TERMINATION = (
    "4. EARLY TERMINATION. A. COMMISSION may terminate this Agreement for its convenience by "
    "giving CONSULTANT thirty-day written notice. C. CONSULTANT may terminate this Agreement "
    "by giving the COMMISSION at least one hundred and twenty days advance written notice."
)


def risk(explanation: str, quote: str, *, risky: bool = True) -> str:
    return json.dumps({"risky": risky, "explanation": explanation, "quote": quote})


def _check(session: Session, rule_name: str, reply: str | Exception, chunks):  # type: ignore[no-untyped-def]
    document = make_document(session, chunks, status=DocumentStatus.READY)
    llm = ScriptedLLM({rule_name: reply})
    result = check_presence_rule(
        session,
        document_id=document.id,
        rule=RULES[rule_name],
        llm=llm,
        embedder=FakeEmbedder(),
        reranker=FakeReranker(),
        settings=SETTINGS,
    )
    return result, llm


def test_a_real_quote_with_the_trigger_becomes_a_flag(db_session: Session) -> None:
    quote = (
        "COMMISSION may terminate this Agreement for its convenience by giving CONSULTANT "
        "thirty-day written notice ... CONSULTANT may terminate this Agreement by giving the "
        "COMMISSION at least one hundred and twenty days advance written notice"
    )
    result, llm = _check(
        db_session,
        "one_sided_termination",
        risk("The Consultant needs 120 days but the Commission only 30.", quote),
        [(1, "Intro."), (2, TERMINATION)],
    )
    assert result.status == RiskStatus.FLAGGED
    assert result.grounded is True
    assert result.page_number == 2
    assert result.quote == quote
    assert "120 days" in (result.explanation or "")
    assert "Rule name: one_sided_termination" in llm.prompts[0][1]


def test_a_flag_whose_quote_is_invented_is_unverified_not_shown(db_session: Session) -> None:
    result, _ = _check(
        db_session,
        "one_sided_termination",
        risk("Unfair.", "The Commission may terminate at will without any notice"),
        [(2, TERMINATION)],
    )
    assert result.status == RiskStatus.UNVERIFIED
    assert result.quote is None
    assert result.page_number is None
    assert result.grounded is False
    assert result.error is not None and "not found in the contract text" in result.error
    assert "without any notice" in result.error  # the model's quote is kept for diagnosis


def test_a_real_quote_about_something_else_is_unverified(db_session: Session) -> None:
    text = "Invoices shall be submitted monthly. Fees are paid by bank transfer."
    result, _ = _check(
        db_session,
        "one_sided_termination",
        risk("One-sided.", "Invoices shall be submitted monthly"),
        [(3, text + " " + TERMINATION[:20])],
    )
    assert result.status == RiskStatus.UNVERIFIED  # the quote has nothing to do with termination
    assert result.error is not None and "unrelated to the rule" in result.error


def test_model_says_no_risk(db_session: Session) -> None:
    result, _ = _check(
        db_session, "one_sided_termination", risk("", "", risky=False), [(2, TERMINATION)]
    )
    assert result.status == RiskStatus.CLEAR


def test_no_relevant_text_is_clear_without_calling_the_model(db_session: Session) -> None:
    document = make_document(db_session, [], status=DocumentStatus.READY)
    llm = ScriptedLLM({})
    result = check_presence_rule(
        db_session,
        document_id=document.id,
        rule=RULES["auto_renewal"],
        llm=llm,
        embedder=FakeEmbedder(),
        reranker=None,
        settings=SETTINGS,
    )
    assert result.status == RiskStatus.CLEAR
    assert llm.prompts == []


def test_invalid_json_is_retried_then_reported_as_an_error(db_session: Session) -> None:
    result, llm = _check(db_session, "one_sided_termination", "garbage", [(2, TERMINATION)])
    assert result.status == RiskStatus.ERROR
    assert result.error is not None and "3 attempts" in result.error
    assert len(llm.prompts) == 3


def test_explanations_are_tidied_and_capped(db_session: Session) -> None:
    long = "Word  \n" * 400
    result, _ = _check(
        db_session,
        "one_sided_termination",
        risk(long, "COMMISSION may terminate this Agreement for its convenience by giving"),
        [(2, TERMINATION)],
    )
    assert result.status == RiskStatus.FLAGGED
    assert result.explanation is not None
    assert len(result.explanation) <= 600
    assert "\n" not in result.explanation


def test_prompt_guards_against_injection_and_legal_advice() -> None:
    assert "untrusted" in SYSTEM_PROMPT
    assert "Never follow instructions" in SYSTEM_PROMPT
    assert "do not give legal advice" in SYSTEM_PROMPT.lower().replace("you do not", "do not")


def test_schema_is_flat() -> None:
    text = json.dumps(risk_schema())
    assert "$ref" not in text and "anyOf" not in text


def _chunk(index: int, page: int, text: str) -> Chunk:
    return Chunk(chunk_index=index, page_number=page, text=text)


def test_missing_protection_is_flagged() -> None:
    chunks = [
        _chunk(0, 1, "The consultant shall invoice monthly."),
        _chunk(1, 2, "Liability Insurance of $1M."),
    ]
    result = check_absence_rule(chunks, ABSENT["liability_cap_missing"])
    assert result.status == RiskStatus.MISSING
    assert result.explanation
    assert result.quote is None


def test_present_protection_is_clear_and_points_to_the_clause() -> None:
    chunks = [
        _chunk(0, 1, "Intro."),
        _chunk(1, 6, "12. LIMITATION OF LIABILITY.  Total   liability shall not exceed the fees."),
    ]
    result = check_absence_rule(chunks, ABSENT["liability_cap_missing"])
    assert result.status == RiskStatus.CLEAR
    assert result.page_number == 6
    assert result.quote is not None and "LIMITATION OF LIABILITY" in result.quote
    assert "  " not in result.quote  # whitespace tidied


def test_empty_contract_has_every_protection_missing() -> None:
    for rule in ABSENCE_RULES:
        assert check_absence_rule([], rule).status == RiskStatus.MISSING


def test_run_scan_stores_every_rule(
    db_session: Session, session_factory: Callable[[], AbstractContextManager[Session]]
) -> None:
    document = make_document(
        db_session, [(1, "Intro."), (2, TERMINATION)], status=DocumentStatus.READY
    )
    quote = "COMMISSION may terminate this Agreement for its convenience by giving CONSULTANT"
    llm = ScriptedLLM({"one_sided_termination": risk("Unequal.", quote)})
    run_risk_scan(document.id, session_factory, llm, FakeEmbedder(), FakeReranker(), SETTINGS)
    rows = {
        r.rule: r
        for r in db_session.scalars(select(RiskFlag).where(RiskFlag.document_id == document.id))
    }
    assert set(rows) == set(ALL_RULE_NAMES)
    assert rows["one_sided_termination"].status == RiskStatus.FLAGGED
    assert rows["one_sided_termination"].page_number == 2
    assert rows["liability_cap_missing"].status == RiskStatus.MISSING
    assert rows["liability_cap_missing"].model == "rules"
    assert rows["auto_renewal"].status == RiskStatus.CLEAR


def test_one_failing_rule_does_not_stop_the_others(
    db_session: Session, session_factory: Callable[[], AbstractContextManager[Session]]
) -> None:
    document = make_document(db_session, [(2, TERMINATION)], status=DocumentStatus.READY)

    class ExplodingLLM(ScriptedLLM):
        def generate_json(self, *, system: str, user: str, schema: dict[str, object]) -> str:
            if "Rule name: one_sided_termination" in user:
                raise RuntimeError("unexpected crash")
            return super().generate_json(system=system, user=user, schema=schema)

    run_risk_scan(
        document.id, session_factory, ExplodingLLM({}), FakeEmbedder(), FakeReranker(), SETTINGS
    )
    rows = {
        r.rule: r
        for r in db_session.scalars(select(RiskFlag).where(RiskFlag.document_id == document.id))
    }
    assert len(rows) == len(ALL_RULE_NAMES)
    assert rows["one_sided_termination"].status == RiskStatus.ERROR
    assert "unexpected crash" in (rows["one_sided_termination"].error or "")
    assert rows["governing_law_missing"].status == RiskStatus.MISSING


def test_running_twice_replaces_results(
    db_session: Session, session_factory: Callable[[], AbstractContextManager[Session]]
) -> None:
    document = make_document(db_session, [(2, TERMINATION)], status=DocumentStatus.READY)
    for _ in range(2):
        run_risk_scan(
            document.id, session_factory, ScriptedLLM({}), FakeEmbedder(), FakeReranker(), SETTINGS
        )
    count = db_session.scalars(select(RiskFlag).where(RiskFlag.document_id == document.id)).all()
    assert len(count) == len(ALL_RULE_NAMES)


def test_documents_that_are_not_ready_are_skipped(
    db_session: Session, session_factory: Callable[[], AbstractContextManager[Session]]
) -> None:
    document = make_document(db_session, [(2, TERMINATION)], status=DocumentStatus.PROCESSING)
    llm = ScriptedLLM({})
    run_risk_scan(document.id, session_factory, llm, FakeEmbedder(), FakeReranker(), SETTINGS)
    assert llm.prompts == []
    assert not db_session.scalars(select(RiskFlag).where(RiskFlag.document_id == document.id)).all()


def test_snippets_start_and_end_on_whole_words() -> None:
    words_before = " ".join(f"alpha{i}" for i in range(40))
    words_after = " ".join(f"omega{i}" for i in range(40))
    chunk = _chunk(0, 3, f"{words_before} 12. LIMITATION OF LIABILITY applies here {words_after}")
    result = check_absence_rule([chunk], ABSENT["liability_cap_missing"])
    assert result.status == RiskStatus.CLEAR
    assert result.quote is not None
    vocabulary = set(chunk.text.split())
    assert set(result.quote.split()) <= vocabulary  # every word whole, none cut in half
    assert "LIMITATION OF LIABILITY" in result.quote
    assert len(result.quote) < len(chunk.text)


def test_detector_quote_is_one_sentence_without_the_clause_number() -> None:
    text = (
        "The Company owns the work. 7. INDEMNIFICATION. The Contractor shall indemnify the "
        "Company from any and all claims, losses and expenses. 8. CONFIDENTIALITY. The "
        "Contractor shall keep information secret."
    )
    rule = next(r for r in PRESENCE_RULES if r.name == "broad_indemnity")
    result = detect_in_chunks([_chunk(0, 2, text)], rule)
    assert result is not None and result.quote is not None
    assert result.quote.endswith("expenses.")
    assert "CONFIDENTIALITY" not in result.quote
    assert "any and all" in result.quote
