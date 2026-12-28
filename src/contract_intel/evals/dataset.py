"""The labelled contracts. One JSON file per contract; the files are the source of truth."""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from contract_intel.extraction.fields import FIELDS
from contract_intel.grounding import normalise
from contract_intel.ingestion.pdf import extract_pages
from contract_intel.risk.rules import ALL_RULE_NAMES

from .pdfgen import render_pdf

RISK_LABELS = ("flagged", "missing", "clear")


@dataclass(frozen=True)
class Evidence:
    quote: str
    page: int


@dataclass(frozen=True)
class Gold:
    """A correct answer is a list of requirements; each is a list of acceptable spellings.
    A value passes when it contains one spelling of every requirement."""

    requires: tuple[tuple[str, ...], ...]
    evidence: Evidence | None


@dataclass(frozen=True)
class Question:
    question: str
    answerable: bool
    gold: Gold | None


@dataclass(frozen=True)
class EvalCase:
    id: str
    title: str
    tags: tuple[str, ...]
    pages: list[list[str]]
    fields: dict[str, Gold | None]  # None: the contract does not state it
    risks: dict[str, str]
    questions: list[Question] = field(default_factory=list)

    def pdf(self) -> bytes:
        return render_pdf(self.pages)


def _evidence(raw: dict[str, Any] | None) -> Evidence | None:
    return Evidence(raw["quote"], int(raw["page"])) if raw else None


def _gold(raw: dict[str, Any]) -> Gold:
    return Gold(tuple(tuple(alts) for alts in raw["requires"]), _evidence(raw.get("evidence")))


def parse_case(raw: dict[str, Any]) -> EvalCase:
    return EvalCase(
        id=raw["id"],
        title=raw["title"],
        tags=tuple(raw.get("tags", [])),
        pages=raw["pages"],
        fields={name: (_gold(g) if g else None) for name, g in raw["fields"].items()},
        risks=dict(raw["risks"]),
        questions=[
            Question(
                q["q"],
                bool(q["answerable"]),
                Gold(tuple(tuple(a) for a in q["requires"]), _evidence(q.get("evidence")))
                if q["answerable"]
                else None,
            )
            for q in raw.get("questions", [])
        ],
    )


def dataset_files(directory: Path) -> list[Path]:
    return sorted(directory.glob("*.json"))


def load_cases(directory: Path) -> list[EvalCase]:
    return [parse_case(json.loads(p.read_text(encoding="utf-8"))) for p in dataset_files(directory)]


def dataset_hash(directory: Path) -> str:
    """Fingerprint of the dataset, so a stored report can be tied to the data it measured."""
    digest = hashlib.sha256()
    for path in dataset_files(directory):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def validate_case(case: EvalCase) -> list[str]:
    """Labelling mistakes are bugs in the test, not in the product: catch them early."""
    problems: list[str] = []
    expected_fields = {spec.name for spec in FIELDS}
    if set(case.fields) != expected_fields:
        problems.append(f"fields must be exactly {sorted(expected_fields)}")
    if set(case.risks) != set(ALL_RULE_NAMES):
        problems.append(f"risks must cover exactly {sorted(ALL_RULE_NAMES)}")
    for rule, label in case.risks.items():
        if label not in RISK_LABELS:
            problems.append(f"risk {rule}: {label!r} is not one of {RISK_LABELS}")

    try:
        rendered = [normalise(p.text) for p in extract_pages(case.pdf())]
    except Exception as exc:  # a page that does not fit, or an unreadable PDF
        return [*problems, f"cannot render: {exc}"]
    if len(rendered) != len(case.pages):
        problems.append(f"rendered {len(rendered)} pages, expected {len(case.pages)}")

    def check(label: str, gold: Gold | None) -> None:
        if gold is None or gold.evidence is None:
            return
        page = gold.evidence.page
        if not 1 <= page <= len(rendered):
            problems.append(f"{label}: page {page} does not exist")
        elif normalise(gold.evidence.quote) not in rendered[page - 1]:
            problems.append(f"{label}: evidence is not on page {page}")

    for name, gold in case.fields.items():
        check(f"field {name}", gold)
    for q in case.questions:
        check(f"question {q.question!r}", q.gold)
    return problems
