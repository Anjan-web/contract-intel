# Contract Intelligence Platform

Upload a contract, get structured key terms, risk flags and a Q&A chat with page-level citations.
Runs fully on open-source models (Ollama), so contract data never leaves your servers.

> Status: in development (Module 1 of 11: project foundation).

## Quick start

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -e ".[dev]"
    uvicorn contract_intel.main:app --reload
