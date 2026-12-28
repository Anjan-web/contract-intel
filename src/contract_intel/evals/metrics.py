"""Scoring. Pure functions, so they are easy to test and to trust."""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from contract_intel.grounding import normalise

from .dataset import Gold


def _contains(haystack: str, alt: str) -> bool:
    """Whole-number match for digits ("2" must not match "12"); prefix match for words, so
    "automatic" matches "automatically"."""
    needle = normalise(alt)
    if not needle:
        return False
    tail = r"(?![a-z0-9])" if needle[-1].isdigit() else r"(?![0-9])"
    return re.search(r"(?<![a-z0-9])" + re.escape(needle) + tail, haystack) is not None


def meets(value: str | None, gold: Gold) -> bool:
    """True when the value contains one accepted spelling of every requirement."""
    if not value:
        return False
    haystack = normalise(value)
    return all(any(_contains(haystack, alt) for alt in alts) for alts in gold.requires)


def field_outcome(gold: Gold | None, status: str, value: str | None) -> str:
    """One of: correct, wrong, hallucinated, missed, correct_absent, error."""
    if status == "error":
        return "error"
    if status == "found":
        if gold is None:
            return "hallucinated"
        return "correct" if meets(value, gold) else "wrong"
    return "missed" if gold is not None else "correct_absent"


def risk_outcome(expected: str, status: str) -> str:
    """One of: tp, fp, fn, tn, wrong_kind, error.

    ``flagged`` and ``missing`` both count as raising an alert. An alert of the wrong kind is
    still caught, so it is not a false negative, but it is reported separately."""
    if status in ("error", "pending"):
        return "error"
    alerted = status in ("flagged", "missing")
    if expected == "clear":
        return "fp" if alerted else "tn"
    if not alerted:
        return "fn"  # includes "unverified": a suspicion we could not prove is not an alert
    return "tp" if status == expected else "wrong_kind"


def question_outcome(answerable: bool, gold: Gold | None, status: str, answer: str | None) -> str:
    """One of: correct, wrong, hallucinated, missed, correct_absent, unverified."""
    if status == "unverified":
        return "unverified"
    if status == "answered":
        if not answerable or gold is None:
            return "hallucinated"
        return "correct" if meets(answer, gold) else "wrong"
    return "missed" if answerable else "correct_absent"


def ratio(numerator: float, denominator: float) -> float | None:
    return None if denominator == 0 else numerator / denominator


@dataclass(frozen=True)
class PRF:
    precision: float | None
    recall: float | None
    f1: float | None


def prf(tp: int, fp: int, fn: int) -> PRF:
    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    if precision is None or recall is None or precision + recall == 0:
        f1 = None if precision is None or recall is None else 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return PRF(precision, recall, f1)


def calibration(
    pairs: Sequence[tuple[float, bool]], bins: int = 5
) -> tuple[float | None, list[dict[str, float | int]]]:
    """Expected calibration error: do answers given with confidence 0.9 come out right 90% of
    the time? Returns the error and one row per confidence bucket."""
    if not pairs:
        return None, []
    rows: list[dict[str, float | int]] = []
    error = 0.0
    for b in range(bins):
        low, high = b / bins, (b + 1) / bins
        members = [(c, ok) for c, ok in pairs if low <= c < high or (b == bins - 1 and c == 1.0)]
        if not members:
            continue
        confidence = sum(c for c, _ in members) / len(members)
        accuracy = sum(1 for _, ok in members if ok) / len(members)
        error += len(members) / len(pairs) * abs(confidence - accuracy)
        rows.append(
            {
                "from": low,
                "to": high,
                "count": len(members),
                "confidence": round(confidence, 3),
                "accuracy": round(accuracy, 3),
            }
        )
    return error, rows
