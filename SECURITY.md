# Security notes

What this app protects against, and where each protection lives. Contract text is treated as
**untrusted input** everywhere.

| Risk | Protection | Where |
|---|---|---|
| Instructions hidden in a contract ("ignore previous instructions...") | Instruction-like paragraphs are removed before the model sees them; prompts say excerpts are data, not commands; every quote must be found word for word in the contract; absent clauses are decided by rules, not the model | `safety.py`, `grounding.py`, `risk/rules.py` |
| A model inventing an answer | Quotes are verified against the stored text; a second check confirms the quote answers the question; evals measure the made-up rate (0% on the test set) | `qa/service.py`, `evals/` |
| Script injection through a filename or contract text | The web app builds the page with DOM calls only (never HTML strings) and a strict Content-Security-Policy forbids inline scripts | `web/*.js`, `security.py` |
| Clickjacking, content sniffing, referrer leaks | `X-Frame-Options: DENY`, `nosniff`, `Referrer-Policy: no-referrer`, `frame-ancestors 'none'`, HSTS in production | `security.py` |
| Abuse and runaway cost | Per-client rate limits (tighter for uploads, questions and scans), 25 MB upload cap, PDF signature check | `main.py`, `security.py`, `api/documents.py` |
| Personal data in logs | Contract text is never logged; every log line is also scrubbed of emails, card numbers, IBANs, SSNs and phone numbers | `logging.py`, `security.py` |
| Data left behind | `DELETE /documents/{id}` removes the file, pages, chunks, findings and answers | `api/documents.py` |
| Secrets | Configuration comes from environment variables; `.env` is git-ignored | `config.py` |

## Operations

* `GET /usage`: model calls, tokens, latency and estimated cost since start.
* `GET /metrics`: the same plus request counts and timings, in Prometheus format.
* Both can be switched off with `CI_METRICS_ENABLED=false`. They hold counts only, no contract
  content. Behind a public URL, restrict them at the proxy.

## Known limits (honest list)

* Rate limits and metrics live in memory in one process. With several servers, rate-limit at the
  proxy and use a real metrics collector.
* There is no user login: anyone who can reach the server can see every document. Run it on a
  private network, or put it behind a proxy that authenticates. Do not upload real client
  contracts to a public demo.
* Scrubbing is pattern-based. It catches common formats, not every possible identifier.
* Prompt-injection defence is layered, not perfect: a determined attacker may phrase an attack
  the filter does not recognise. The grounding checks are what stop a bad answer from being shown.
