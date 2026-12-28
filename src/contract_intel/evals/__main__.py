"""Command line for the evaluations.

python -m contract_intel.evals validate            check the labelled contracts
python -m contract_intel.evals offline             model-free checks (what CI runs)
python -m contract_intel.evals run [--only ID]     full run with the real model
python -m contract_intel.evals baseline            full run, saved as the baseline
python -m contract_intel.evals check               is the saved baseline current and good?
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .dataset import dataset_hash, load_cases, validate_case
from .gate import (
    Failure,
    check_baseline,
    evaluate_thresholds,
    load_thresholds,
    offline_gate,
)
from .report import build_report, to_markdown


def _print_failures(failures: list[Failure]) -> None:
    for failure in failures:
        print(f"  FAIL {failure.metric}: {failure.message}")


def cmd_validate(root: Path) -> int:
    problems = [
        f"{case.id}: {problem}"
        for case in load_cases(root / "dataset")
        for problem in validate_case(case)
    ]
    for problem in problems:
        print("  PROBLEM", problem)
    print("dataset is valid" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


def cmd_offline(root: Path) -> int:
    summary, failures = offline_gate(root)
    rules = summary["absence_rules"]
    print(
        f"missing-clause rules: precision {rules['precision']}, recall {rules['recall']} "
        f"({rules['tp']} caught, {rules['fp']} false alarms, {rules['fn']} missed)"
    )
    _print_failures(failures)
    print("offline gate passed" if not failures else "offline gate FAILED")
    return 1 if failures else 0


def _full_run(root: Path, only: str | None, with_qa: bool) -> dict[str, Any]:
    from contract_intel.config import get_settings
    from contract_intel.llm.providers import get_llm_client
    from contract_intel.retrieval.providers import get_embedder, get_reranker, get_session_factory

    from .runner import run_case

    settings = get_settings()
    cases = [c for c in load_cases(root / "dataset") if only in (None, c.id)]
    if not cases:
        raise SystemExit(f"no case called {only!r}")
    llm, embedder, reranker = get_llm_client(), get_embedder(), get_reranker()
    factory = get_session_factory()
    results = []
    for number, case in enumerate(cases, start=1):
        print(f"[{number}/{len(cases)}] {case.id}", flush=True)
        results.append(
            run_case(
                case,
                session_factory=factory,
                llm=llm,
                embedder=embedder,
                reranker=reranker,
                settings=settings,
                with_qa=with_qa,
                log=lambda m: print(m, flush=True),
            )
        )
        print(f"  done in {results[-1]['seconds']}s", flush=True)
    return build_report(
        results, dataset_hash=dataset_hash(root / "dataset"), model=settings.llm_model
    )


def _write(report: dict[str, Any], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    out.with_suffix(".md").write_text(to_markdown(report), encoding="utf-8")
    print(f"wrote {out} and {out.with_suffix('.md')}")


def cmd_run(root: Path, only: str | None, with_qa: bool, out: Path | None, strict: bool) -> int:
    report = _full_run(root, only, with_qa)
    _write(report, out or root / "reports" / "latest.json")
    print()
    print(to_markdown(report))
    failures = evaluate_thresholds(report["summary"], load_thresholds(root).get("model", []))
    _print_failures(failures)
    print("meets thresholds" if not failures else "below thresholds")
    return 1 if (failures and strict) else 0


def cmd_baseline(root: Path) -> int:
    report = _full_run(root, None, True)
    _write(report, root / "baseline.json")
    failures = evaluate_thresholds(report["summary"], load_thresholds(root).get("model", []))
    _print_failures(failures)
    print("Commit evals/baseline.json and evals/baseline.md to record this result.")
    return 0


def cmd_check(root: Path) -> int:
    if not (root / "baseline.json").exists():
        print("no baseline recorded yet: run `python -m contract_intel.evals baseline` once")
        return 0
    failures = check_baseline(root)
    _print_failures(failures)
    print("baseline is current and meets thresholds" if not failures else "baseline FAILED")
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m contract_intel.evals")
    parser.add_argument("--root", type=Path, default=Path("evals"), help="the evals folder")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("validate")
    sub.add_parser("offline")
    run = sub.add_parser("run")
    run.add_argument("--only", help="run a single case id")
    run.add_argument("--no-qa", action="store_true", help="skip the questions (faster)")
    run.add_argument("--out", type=Path)
    run.add_argument("--strict", action="store_true", help="exit 1 when below thresholds")
    sub.add_parser("baseline")
    sub.add_parser("check")
    args = parser.parse_args(argv)
    if args.command == "validate":
        return cmd_validate(args.root)
    if args.command == "offline":
        return cmd_offline(args.root)
    if args.command == "run":
        return cmd_run(args.root, args.only, not args.no_qa, args.out, args.strict)
    if args.command == "baseline":
        return cmd_baseline(args.root)
    return cmd_check(args.root)


if __name__ == "__main__":
    sys.exit(main())
