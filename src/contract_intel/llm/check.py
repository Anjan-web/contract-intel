"""Checks that the configured language model is reachable.

Run with:   python -m contract_intel.llm.check
"""

import json
import sys
import time

from contract_intel.llm.base import LLMError
from contract_intel.llm.providers import get_llm_client

SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
}


def main() -> int:
    from contract_intel.config import get_settings

    settings = get_settings()
    print(f"LLM: {settings.llm_provider} / {settings.llm_model} at {settings.llm_base_url}")
    started = time.perf_counter()
    try:
        reply = get_llm_client().generate_json(
            system="Reply with JSON only.",
            user='Return {"answer": "ok"}.',
            schema=SCHEMA,
        )
        json.loads(reply)
    except (LLMError, ValueError) as exc:
        print(f"  FAILED: {exc}")
        return 1
    seconds = time.perf_counter() - started
    print(f"  ok: {reply.strip()} in {seconds:.1f}s (the first call loads the model)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
