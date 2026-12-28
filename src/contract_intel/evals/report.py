"""Turn per-case results into headline numbers and a readable report."""

from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

from contract_intel.risk.rules import ABSENCE_RULES

from .metrics import PRF, calibration, prf, ratio

ABSENCE_NAMES = {rule.name for rule in ABSENCE_RULES}
_GOOD = frozenset(["correct", "correct_absent", "tp", "tn", "wrong_kind"])


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 4)


def _prf_dict(p: PRF) -> dict[str, float | None]:
    return {"precision": _round(p.precision), "recall": _round(p.recall), "f1": _round(p.f1)}


def risk_scores(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(r["outcome"] for r in rows)
    tp = counts["tp"] + counts["wrong_kind"]  # an alert of the wrong kind still caught the risk
    scores = _prf_dict(prf(tp, counts["fp"], counts["fn"]))
    scores.update({k: counts[k] for k in ("tp", "fp", "fn", "tn", "wrong_kind", "error")})
    return scores


def summarise(results: list[dict[str, Any]]) -> dict[str, Any]:
    fields = [f for r in results for f in r["fields"]]
    risks = [x for r in results for x in r["risks"]]
    questions = [q for r in results for q in r["questions"]]

    fc = Counter(f["outcome"] for f in fields)
    found = fc["correct"] + fc["wrong"] + fc["hallucinated"]
    grounded = [f for f in fields if f["outcome"] in ("correct", "wrong", "hallucinated")]
    paged = [f for f in fields if f["page_ok"] is not None]
    per_field: dict[str, Counter[str]] = {}
    for f in fields:
        slot = per_field.setdefault(f["field"], Counter())
        slot[f["outcome"]] += 1
    pairs = [
        (float(f["confidence"]), f["outcome"] == "correct")
        for f in fields
        if f["confidence"] is not None and f["outcome"] in ("correct", "wrong", "hallucinated")
    ]
    ece, buckets = calibration(pairs)

    qc = Counter(q["outcome"] for q in questions)
    answerable = [q for q in questions if q["answerable"]]
    unanswerable = [q for q in questions if not q["answerable"]]
    retrieved = [q for q in answerable if q["retrieved_evidence"] is not None]
    cited = [q for q in questions if q["citation_page_ok"] is not None]

    by_tag: dict[str, dict[str, float | None]] = {}
    for tag in sorted({t for r in results for t in r["tags"]}):
        outcomes = [
            (item["outcome"], kind)
            for r in results
            if tag in r["tags"]
            for kind in ("fields", "risks", "questions")
            for item in r[kind]
        ]
        good = sum(1 for outcome, _ in outcomes if outcome in _GOOD)
        by_tag[tag] = {"checks": len(outcomes), "accuracy": _round(ratio(good, len(outcomes)))}

    return {
        "extraction": {
            "n": len(fields),
            "accuracy": _round(ratio(fc["correct"] + fc["correct_absent"], len(fields))),
            "recall": _round(ratio(fc["correct"], fc["correct"] + fc["wrong"] + fc["missed"])),
            "precision": _round(ratio(fc["correct"], found)),
            "hallucination_rate": _round(
                ratio(fc["hallucinated"], fc["hallucinated"] + fc["correct_absent"])
            ),
            "grounded_rate": _round(
                ratio(sum(1 for f in grounded if f["grounded"]), len(grounded))
            ),
            "page_accuracy": _round(ratio(sum(1 for f in paged if f["page_ok"]), len(paged))),
            "error_rate": _round(ratio(fc["error"], len(fields))),
            "counts": dict(fc),
            "per_field": {k: dict(v) for k, v in sorted(per_field.items())},
        },
        "risks": {
            "n": len(risks),
            **risk_scores(risks),
            "absence_rules": risk_scores(r for r in risks if r["rule"] in ABSENCE_NAMES),
            "presence_rules": risk_scores(r for r in risks if r["rule"] not in ABSENCE_NAMES),
        },
        "qa": {
            "n": len(questions),
            "accuracy": _round(ratio(qc["correct"] + qc["correct_absent"], len(questions))),
            "answer_recall": _round(ratio(qc["correct"], len(answerable))),
            "refusal_accuracy": _round(ratio(qc["correct_absent"], len(unanswerable))),
            "hallucination_rate": _round(ratio(qc["hallucinated"], len(unanswerable))),
            "unverified_rate": _round(ratio(qc["unverified"], len(questions))),
            "retrieval_recall": _round(
                ratio(sum(1 for q in retrieved if q["retrieved_evidence"]), len(retrieved))
            ),
            "citation_page_accuracy": _round(
                ratio(sum(1 for q in cited if q["citation_page_ok"]), len(cited))
            ),
            "counts": dict(qc),
        },
        "calibration": {"ece": _round(ece), "buckets": buckets},
        "by_tag": by_tag,
    }


def build_report(results: list[dict[str, Any]], *, dataset_hash: str, model: str) -> dict[str, Any]:
    return {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset_hash": dataset_hash,
        "model": model,
        "cases": len(results),
        "summary": summarise(results),
        "results": results,
    }


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.0f}%"


def to_markdown(report: dict[str, Any]) -> str:
    s = report["summary"]
    e, r, q, c = s["extraction"], s["risks"], s["qa"], s["calibration"]

    def row(area: str, measure: str, result: str) -> str:
        return f"| {area} | {measure} | {result} |"

    lines = [
        "# Evaluation report",
        "",
        f"Model `{report['model']}`, {report['cases']} contracts, run {report['created_at']}.",
        "",
        "| Area | Measure | Result |",
        "|---|---|---|",
        row("Key terms", "Correct (found right, or rightly absent)", _pct(e["accuracy"])),
        row(
            "Key terms", "Invented a value for a term that is absent", _pct(e["hallucination_rate"])
        ),
        row("Key terms", "Quote found word for word in the text", _pct(e["grounded_rate"])),
        row("Key terms", "Cited the right page", _pct(e["page_accuracy"])),
        row("Risks", "Precision / recall", f"{_pct(r['precision'])} / {_pct(r['recall'])}"),
        row(
            "Risks",
            "Missing-clause rules (no model) precision / recall",
            f"{_pct(r['absence_rules']['precision'])} / {_pct(r['absence_rules']['recall'])}",
        ),
        row(
            "Risks",
            "Risky-clause rules (model) precision / recall",
            f"{_pct(r['presence_rules']['precision'])} / {_pct(r['presence_rules']['recall'])}",
        ),
        row("Q&A", "Correct (answered right, or rightly declined)", _pct(q["accuracy"])),
        row("Q&A", "Answered what the contract cannot answer", _pct(q["hallucination_rate"])),
        row("Q&A", "Retrieval brought back the evidence", _pct(q["retrieval_recall"])),
        row("Q&A", "Cited the right page", _pct(q["citation_page_accuracy"])),
        row(
            "Confidence",
            "Calibration error (0 is perfect)",
            str(c["ece"] if c["ece"] is not None else "n/a"),
        ),
        "",
    ]
    if s["by_tag"]:
        lines += ["## By kind of contract", "", "| Tag | Checks | Correct |", "|---|---|---|"]
        lines += [
            f"| {t} | {v['checks']} | {_pct(v['accuracy'])} |" for t, v in s["by_tag"].items()
        ]
        lines.append("")
    lines += ["## What went wrong", ""]
    misses: list[str] = []
    for res in report["results"]:
        for f in res["fields"]:
            if f["outcome"] not in ("correct", "correct_absent"):
                misses.append(
                    f"- `{res['id']}` term **{f['field']}**: {f['outcome']}"
                    f"{' (got ' + repr(f['value']) + ')' if f['value'] else ''}"
                )
        for x in res["risks"]:
            if x["outcome"] not in ("tp", "tn"):
                misses.append(
                    f"- `{res['id']}` risk **{x['rule']}**: expected {x['expected']}, "
                    f"got {x['status']} ({x['outcome']})"
                )
        for item in res["questions"]:
            if item["outcome"] not in ("correct", "correct_absent"):
                misses.append(
                    f"- `{res['id']}` question {item['question']!r}: {item['outcome']}"
                    f"{' (answer ' + repr(item['answer']) + ')' if item['answer'] else ''}"
                )
    lines += misses or ["Nothing: every check passed."]
    return "\n".join(lines) + "\n"
