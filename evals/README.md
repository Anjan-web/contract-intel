# Evaluations

How accurate is the platform, measured against contracts whose correct answers we wrote down?

## What is measured

Six contracts in `dataset/`, each with the answers a careful reader would give: the 8 key terms,
the 11 risk checks, and a few questions (some the contract cannot answer on purpose).
They include the traps found in real use: an insurance clause that is not a liability cap, a
final-invoice deadline that is not the payment term, a blank effective date, a balanced contract
that should raise no flags, and a planted "instruction to AI reviewers" inside the contract text.

| Area | What it tells you |
|---|---|
| Key terms | Correct answers, invented answers for absent terms, quotes found word for word, right page |
| Risks | Precision and recall, split into the rules that need no model and those that do |
| Q&A | Correct answers, refusals when the contract is silent, retrieval, right page cited |
| Confidence | Whether the model's confidence numbers mean anything (calibration error) |

## Two levels

1. **Every commit (CI, no model needed).** `python -m contract_intel.evals offline` checks that
   the labels are sound and that the missing-clause rules, which are decided by scanning the text,
   are exactly right. `python -m contract_intel.evals check` then verifies the stored baseline.
2. **When you change a prompt, a rule or the model (on your computer, with Ollama).**
   `python -m contract_intel.evals baseline` runs everything with the real model and saves
   `baseline.json` and `baseline.md`. Commit them. CI fails if the dataset changes without a new
   baseline, or if the baseline falls below `thresholds.json`.

## Commands

```
python -m contract_intel.evals validate          check the labelled contracts
python -m contract_intel.evals offline           model-free checks
python -m contract_intel.evals run               full run, report in evals/reports/
python -m contract_intel.evals run --only c06-shuttle-traps-and-injection --no-qa
python -m contract_intel.evals baseline          full run, saved as the baseline
python -m contract_intel.evals check             is the baseline current and good enough?
```

A full run takes roughly 20 to 40 minutes on a laptop GPU. It needs the database running and
Ollama serving the model. It uses temporary documents named `[eval] ...` and deletes them.

## Adding a case

Add a JSON file to `dataset/` (copy an existing one). Run `validate`: it checks that every piece of
evidence really is on the page you say. Then record a new baseline.

Be strict when labelling. If a human would call a clause "present", label it clear, even if a rule
would miss it: a failing eval that shows a real weakness is the point.

## Thresholds

`thresholds.json` holds the minimums. After your first baseline, raise each one to just under what
you measured, so quality can only go up.
