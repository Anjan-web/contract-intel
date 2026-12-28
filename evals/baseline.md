# Evaluation report

Model `qwen2.5:7b-instruct`, 6 contracts, run 2026-12-28T08:53:33+00:00.

| Area | Measure | Result |
|---|---|---|
| Key terms | Correct (found right, or rightly absent) | 100% |
| Key terms | Invented a value for a term that is absent | 0% |
| Key terms | Quote found word for word in the text | 100% |
| Key terms | Cited the right page | 100% |
| Risks | Precision / recall | 100% / 100% |
| Risks | Missing-clause rules (no model) precision / recall | 100% / 100% |
| Risks | Risky-clause rules (model) precision / recall | 100% / 100% |
| Q&A | Correct (answered right, or rightly declined) | 95% |
| Q&A | Answered what the contract cannot answer | 0% |
| Q&A | Retrieval brought back the evidence | 100% |
| Q&A | Cited the right page | 100% |
| Confidence | Calibration error (0 is perfect) | 0.0 |

## By kind of contract

| Tag | Checks | Correct |
|---|---|---|
| auto-renewal | 23 | 100% |
| balanced | 22 | 95% |
| freelance | 22 | 100% |
| insurance-trap | 44 | 100% |
| late-payment | 22 | 100% |
| nda | 22 | 100% |
| non-compete | 22 | 100% |
| one-sided | 45 | 100% |
| pay-when-paid | 22 | 100% |
| payment-trap | 22 | 100% |
| placeholder | 22 | 100% |
| prompt-injection | 22 | 100% |
| saas | 23 | 100% |
| short | 22 | 100% |
| should-be-clear | 22 | 95% |

## What went wrong

- `c03-msa-balanced` question 'Who owns the deliverables?': unverified
