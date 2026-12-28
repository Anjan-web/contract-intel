"""The quality gate: thresholds, the model-free evaluation, and the stored baseline."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from contract_intel.db.models import Chunk
from contract_intel.ingestion.chunking import chunk_pages
from contract_intel.ingestion.pdf import extract_pages
from contract_intel.risk.rules import ABSENCE_RULES
from contract_intel.risk.service import check_absence_rule

from .dataset import EvalCase, dataset_hash, load_cases, validate_case
from .metrics import risk_outcome
from .report import risk_scores


@dataclass(frozen=True)
class Failure:
    metric: str
    message: str


def lookup(summary: dict[str, Any], dotted: str) -> float | None:
    node: Any = summary
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node if isinstance(node, int | float) else None


def evaluate_thresholds(summary: dict[str, Any], rules: list[dict[str, Any]]) -> list[Failure]:
    """Each rule is {"metric": "qa.accuracy", "min": 0.7} or {"metric": ..., "max": 0.1}."""
    failures: list[Failure] = []
    for rule in rules:
        metric = rule["metric"]
        value = lookup(summary, metric)
        if value is None:
            failures.append(Failure(metric, "no value was measured"))
        elif "min" in rule and value < rule["min"]:
            failures.append(Failure(metric, f"{value:.3f} is below the minimum {rule['min']}"))
        elif "max" in rule and value > rule["max"]:
            failures.append(Failure(metric, f"{value:.3f} is above the maximum {rule['max']}"))
    return failures


def load_thresholds(root: Path) -> dict[str, list[dict[str, Any]]]:
    data: dict[str, list[dict[str, Any]]] = json.loads(
        (root / "thresholds.json").read_text(encoding="utf-8")
    )
    return data


def offline_results(cases: list[EvalCase]) -> list[dict[str, Any]]:
    """Score the rules that need no model: whether an expected clause is missing is decided by
    scanning the text, so it is exact, free and safe to run on every commit."""
    results: list[dict[str, Any]] = []
    for case in cases:
        pages = extract_pages(case.pdf())
        chunks = [
            Chunk(chunk_index=c.chunk_index, page_number=c.page_number, text=c.text)
            for c in chunk_pages(pages, max_chars=1200, overlap_chars=150)
        ]
        rows = []
        for rule in ABSENCE_RULES:
            status = check_absence_rule(chunks, rule).status.value
            expected = case.risks[rule.name]
            rows.append(
                {
                    "rule": rule.name,
                    "expected": expected,
                    "status": status,
                    "outcome": risk_outcome(expected, status),
                }
            )
        results.append({"id": case.id, "risks": rows})
    return results


def offline_summary(cases: list[EvalCase]) -> dict[str, Any]:
    rows = [row for result in offline_results(cases) for row in result["risks"]]
    return {"absence_rules": risk_scores(rows)}


def offline_gate(root: Path) -> tuple[dict[str, Any], list[Failure]]:
    cases = load_cases(root / "dataset")
    failures = [
        Failure("dataset", f"{case.id}: {problem}")
        for case in cases
        for problem in validate_case(case)
    ]
    summary = offline_summary(cases)
    failures += evaluate_thresholds(summary, load_thresholds(root).get("offline", []))
    return summary, failures


def check_baseline(root: Path) -> list[Failure]:
    """The last full run (made locally with the real model) must be for today's dataset and
    must meet the model thresholds. No baseline yet is reported by the caller, not failed."""
    path = root / "baseline.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    failures: list[Failure] = []
    if report.get("dataset_hash") != dataset_hash(root / "dataset"):
        failures.append(
            Failure(
                "baseline",
                "the dataset changed since the baseline was recorded; "
                "run `python -m contract_intel.evals baseline` and commit the new baseline",
            )
        )
    failures += evaluate_thresholds(report["summary"], load_thresholds(root).get("model", []))
    return failures
