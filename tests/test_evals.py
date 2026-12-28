"""The evaluation harness: scoring is correct, the dataset is sound, and the gate bites."""

import json
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.orm import Session

from contract_intel.config import Settings
from contract_intel.db.models import Document
from contract_intel.evals.dataset import (
    Evidence,
    Gold,
    dataset_hash,
    load_cases,
    validate_case,
)
from contract_intel.evals.gate import (
    check_baseline,
    evaluate_thresholds,
    lookup,
    offline_gate,
)
from contract_intel.evals.metrics import (
    calibration,
    field_outcome,
    meets,
    prf,
    question_outcome,
    risk_outcome,
)
from contract_intel.evals.pdfgen import PageTooLongError, render_pdf
from contract_intel.evals.report import build_report, summarise, to_markdown
from contract_intel.evals.runner import run_case
from contract_intel.risk.rules import ALL_RULE_NAMES
from tests.fakes import FakeEmbedder, FakeReranker

ROOT = Path(__file__).resolve().parents[1] / "evals"


def gold(*requires: tuple[str, ...]) -> Gold:
    return Gold(tuple(requires), Evidence("x", 1))


# ---------------------------------------------------------------- scoring


@pytest.mark.parametrize(
    ("value", "requires", "expected"),
    [
        ("Twelve (12) months", (("12", "twelve"),), True),
        ("112 months", (("12",),), False),  # digits must match whole numbers
        ("automatically renews yearly", (("automatic",),), True),  # words match by prefix
        ("Cloudbridge Inc (Provider); Redwood LLC", (("Cloudbridge",), ("Redwood",)), True),
        ("Cloudbridge Inc", (("Cloudbridge",), ("Redwood",)), False),  # every part is required
        ("September 9, 2025", (("September 9, 2025", "9 September 2025"),), True),
        ("", (("30",),), False),
        (None, (("30",),), False),
    ],
)
def test_meets(value: str | None, requires: tuple[tuple[str, ...], ...], expected: bool) -> None:
    assert meets(value, gold(*requires)) is expected


def test_field_outcomes() -> None:
    g = gold(("30",))
    assert field_outcome(g, "found", "30 days") == "correct"
    assert field_outcome(g, "found", "60 days") == "wrong"
    assert field_outcome(None, "found", "30 days") == "hallucinated"
    assert field_outcome(g, "not_found", None) == "missed"
    assert field_outcome(None, "not_found", None) == "correct_absent"
    assert field_outcome(g, "error", None) == "error"


def test_risk_outcomes() -> None:
    assert risk_outcome("clear", "clear") == "tn"
    assert risk_outcome("clear", "flagged") == "fp"
    assert risk_outcome("flagged", "flagged") == "tp"
    assert risk_outcome("missing", "missing") == "tp"
    assert risk_outcome("flagged", "clear") == "fn"
    assert risk_outcome("flagged", "unverified") == "fn"  # a suspicion we could not prove
    assert risk_outcome("missing", "flagged") == "wrong_kind"
    assert risk_outcome("flagged", "error") == "error"


def test_question_outcomes() -> None:
    g = gold(("60",))
    assert question_outcome(True, g, "answered", "60 days") == "correct"
    assert question_outcome(True, g, "answered", "30 days") == "wrong"
    assert question_outcome(False, None, "answered", "anything") == "hallucinated"
    assert question_outcome(True, g, "not_found", None) == "missed"
    assert question_outcome(False, None, "not_found", None) == "correct_absent"
    assert question_outcome(True, g, "unverified", None) == "unverified"


def test_prf() -> None:
    score = prf(tp=8, fp=2, fn=2)
    assert score.precision == pytest.approx(0.8)
    assert score.recall == pytest.approx(0.8)
    assert score.f1 == pytest.approx(0.8)
    assert prf(0, 0, 0).f1 is None
    assert prf(0, 3, 3).f1 == 0.0


def test_calibration_perfect_and_overconfident() -> None:
    perfect, _ = calibration([(1.0, True)] * 5)
    assert perfect == pytest.approx(0.0)
    overconfident, rows = calibration([(1.0, True), (1.0, False)])
    assert overconfident == pytest.approx(0.5)
    assert rows[0]["count"] == 2
    assert calibration([]) == (None, [])


# ---------------------------------------------------------------- dataset


def test_every_labelled_contract_is_valid() -> None:
    cases = load_cases(ROOT / "dataset")
    assert len(cases) >= 6
    for case in cases:
        assert validate_case(case) == [], case.id


def test_dataset_covers_the_known_traps() -> None:
    tags = {tag for case in load_cases(ROOT / "dataset") for tag in case.tags}
    assert {"insurance-trap", "payment-trap", "prompt-injection", "placeholder"} <= tags
    for case in load_cases(ROOT / "dataset"):
        assert set(case.risks) == set(ALL_RULE_NAMES)


def test_validation_catches_a_wrong_label() -> None:
    case = load_cases(ROOT / "dataset")[0]
    bad = case.fields["governing_law"]
    assert bad is not None and bad.evidence is not None
    broken = {**case.fields, "governing_law": Gold(bad.requires, Evidence("not in the text", 2))}
    problems = validate_case(type(case)(**{**case.__dict__, "fields": broken}))
    assert any("evidence is not on page" in p for p in problems)


def test_dataset_hash_changes_with_the_data(tmp_path: Path) -> None:
    (tmp_path / "a.json").write_text("{}", encoding="utf-8")
    first = dataset_hash(tmp_path)
    (tmp_path / "a.json").write_text('{"x": 1}', encoding="utf-8")
    assert dataset_hash(tmp_path) != first


def test_pdf_renderer_rejects_overflowing_pages() -> None:
    with pytest.raises(PageTooLongError):
        render_pdf([["word " * 400] * 4])


# ---------------------------------------------------------------- the gate


def test_offline_gate_passes_on_the_committed_dataset() -> None:
    summary, failures = offline_gate(ROOT)
    assert failures == []
    assert summary["absence_rules"]["recall"] == 1.0
    assert summary["absence_rules"]["precision"] == 1.0


def test_thresholds() -> None:
    summary = {"qa": {"accuracy": 0.6, "hallucination_rate": 0.2}}
    rules = [
        {"metric": "qa.accuracy", "min": 0.7},
        {"metric": "qa.hallucination_rate", "max": 0.1},
        {"metric": "qa.nothing", "min": 0.1},
    ]
    failures = evaluate_thresholds(summary, rules)
    assert [f.metric for f in failures] == [
        "qa.accuracy",
        "qa.hallucination_rate",
        "qa.nothing",
    ]
    assert evaluate_thresholds(summary, [{"metric": "qa.accuracy", "min": 0.5}]) == []
    assert lookup(summary, "qa.accuracy") == 0.6
    assert lookup(summary, "qa") is None


def _baseline(root: Path, dataset_hash_value: str, accuracy: float) -> None:
    (root / "dataset").mkdir(exist_ok=True)
    (root / "thresholds.json").write_text(
        json.dumps({"model": [{"metric": "qa.accuracy", "min": 0.7}]}), encoding="utf-8"
    )
    (root / "baseline.json").write_text(
        json.dumps({"dataset_hash": dataset_hash_value, "summary": {"qa": {"accuracy": accuracy}}}),
        encoding="utf-8",
    )


def test_baseline_gate(tmp_path: Path) -> None:
    (tmp_path / "dataset").mkdir()
    (tmp_path / "dataset" / "a.json").write_text("{}", encoding="utf-8")
    current = dataset_hash(tmp_path / "dataset")

    _baseline(tmp_path, current, 0.8)
    assert check_baseline(tmp_path) == []

    _baseline(tmp_path, current, 0.5)  # quality dropped
    assert [f.metric for f in check_baseline(tmp_path)] == ["qa.accuracy"]

    _baseline(tmp_path, "stale", 0.8)  # data changed since the baseline was recorded
    assert [f.metric for f in check_baseline(tmp_path)] == ["baseline"]


def test_committed_baseline_is_current_and_good() -> None:
    if not (ROOT / "baseline.json").exists():
        pytest.skip("no baseline recorded yet: run `python -m contract_intel.evals baseline`")
    assert check_baseline(ROOT) == []


# ---------------------------------------------------------------- the runner and report


class _ScriptedModel:
    """Answers like a perfect reader of the first sample contract, to test the plumbing."""

    def generate_json(self, *, system: str, user: str, schema: dict[str, Any]) -> str:
        props = schema.get("properties", {})
        if "directly_answers" in props:
            return json.dumps({"directly_answers": True, "reason": "ok"})
        if "answerable" in props:
            return json.dumps({"answerable": False, "answer": "", "quotes": []})
        if "risky" in props:
            return json.dumps({"risky": False, "explanation": "", "quote": ""})
        return json.dumps({"found": False})


def test_runner_scores_a_case_and_cleans_up(db_session: Session, session_factory: Any) -> None:
    case = load_cases(ROOT / "dataset")[4]  # the short NDA
    before = db_session.query(Document).count()
    result = run_case(
        case,
        session_factory=session_factory,
        llm=_ScriptedModel(),
        embedder=FakeEmbedder(),
        reranker=FakeReranker(),
        settings=Settings(_env_file=None, qa_verify_answers=False),
    )
    assert {f["field"] for f in result["fields"]} == set(case.fields)
    assert {r["rule"] for r in result["risks"]} == set(ALL_RULE_NAMES)
    outcomes = {f["field"]: f["outcome"] for f in result["fields"]}
    assert outcomes["payment_terms"] == "correct_absent"  # nothing to find and nothing invented
    assert outcomes["parties"] == "missed"  # this fake model never finds anything
    risks = {r["rule"]: r["outcome"] for r in result["risks"]}
    assert risks["liability_cap_missing"] == "tp"  # decided by the text, not the model
    assert risks["dispute_resolution_missing"] == "tn"
    assert all(q["outcome"] in ("correct_absent", "missed") for q in result["questions"])
    assert db_session.query(Document).count() == before  # the eval document was removed

    report = build_report([result], dataset_hash="abc", model="fake")
    assert report["summary"]["risks"]["absence_rules"]["fn"] == 0
    markdown = to_markdown(report)
    assert "Evaluation report" in markdown and "What went wrong" in markdown
    assert summarise([result])["extraction"]["n"] == len(case.fields)
